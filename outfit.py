"""AR Christmas outfit renderer.

Draws CC0 Santa artwork (assets/*.png, anchors in assets/anchors.json) warped to
COCO-17 pose keypoints. Every part has a procedural 2x-supersampled fallback.

Public API:
    draw_outfit(img, person, scale=1.0)
    name_tag(img, person, text, scale=1.0)

`scale` maps person.keypoints (pose-frame pixels) to img pixels. Pass a float or
an (sx, sy) pair when the display aspect differs from the pose frame.
"""
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

SCORE_MIN = 0.3
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
FEATHER_SIGMA = 1.1        # px at display scale
FACE_FEATHER_PX = 2.5      # feather outside the face-protection ellipse
HAT_BRIM_UP = 0.45         # brim bottom line above the eye midpoint, in hw
HAT_BRIM_WIDTH = 1.10      # rendered brim width, in hw
SCARF_WIDTH = 0.90         # rendered scarf width, in shoulder widths
JACKET_WIDEN = 1.10        # widen the shoulder/hip quad 10% so the coat covers the body
SHADOW_STRENGTH = 0.38
TAG_GREEN_TOP = (72, 178, 62)     # BGR
TAG_GREEN_BOT = (28, 122, 38)     # BGR
WHITE_BGR = (250, 250, 250)

# Temporal stability (time based, so it does not depend on fps).
HOLD_S = 0.6               # keep drawing a lost part this long
FADE_IN_S = 0.2            # fade a appearing part in over this
FADE_OUT_S = 0.3           # fade a held part out over this
SMOOTH_ALPHA_20 = 0.16     # exponential smoothing weight at 20 fps (low = steadier CCTV sizes)
SMOOTH_TAU = (1.0 / 20.0) / -math.log(1.0 - SMOOTH_ALPHA_20)
SIZE_STEP_MAX = 0.05       # max relative size change per frame
FIRST_DT = 1.0 / 20.0      # nominal step on a track's first frame

# Body-frame plausibility (used by both sticker and recolor renderers).
UPRIGHT_MAX_TILT_DEG = 50.0
GATE_CONF = 0.5            # stricter keypoint confidence when the pose gate trips
SHIN_THIGH_MAX = 1.6       # shin longer than this x thigh is implausible
FACE_ELLIPSE_PAD = 1.35    # covering ellipse padded 35% around visible face keypoints

# Robust head estimate.
HEAD_EAR_FACTOR = 1.25
HEAD_EYE_FACTOR = 2.6
HEAD_SW_FACTOR = 0.55      # head width ~0.5-0.6 x shoulder width
HEAD_SW_CLAMP_LO = 0.35
HEAD_SW_CLAMP_HI = 0.80
HEAD_MIN_TORSO_FACTOR = 0.35 * 0.5  # never smaller than 0.35 * torso_h * 0.5

# Facing ratio (shoulder width / torso height) and profile jacket.
PROFILE_RATIO = 0.55
PROFILE_BLEND_BAND = 0.12  # smooth transition from ratio 0.55 down to 0.43
PROFILE_WIDTH_MIN = 0.45   # profile shoulder width >= 0.45 x torso height
PROFILE_HIP_FACTOR = 0.90  # profile hip width = 0.9 x profile shoulder width

# Limbs and waist.
SLEEVE_WIDTH_FACTOR = 0.27  # sleeve shoulder width / effective shoulder width
THIGH_WIDTH_FACTOR = 0.55   # thigh width / hip width
SHIN_WIDTH_FACTOR = 0.42    # shin width / hip width
BOOT_WIDTH_FACTOR = 0.42    # boot scale reference = shin width
BELT_HEIGHT_FACTOR = 0.14   # belt band height / effective shoulder width
BELT_OUTLINE = (22, 22, 26)       # BGR very dark grey outline/band
BELT_BLACK = (34, 34, 40)         # BGR
BELT_SHINE = (62, 62, 70)         # BGR
GOLD_BRIGHT = (46, 198, 246)      # BGR
GOLD_DARK = (18, 138, 196)        # BGR
GOLD_EDGE = (10, 88, 132)         # BGR

_CACHE = {}

_CAMERA_DOWN = np.array([0.0, 1.0], dtype=np.float64)


def _smoothstep(t):
    t = min(1.0, max(0.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


def _profile_weight(facing):
    """0 for frontal (ratio >= 0.55), 1 for full profile (ratio <= 0.43)."""
    return _smoothstep((PROFILE_RATIO - float(facing)) / PROFILE_BLEND_BAND)


class _Part:
    __slots__ = ("alpha", "last_seen", "geom")

    def __init__(self):
        self.alpha = 0.0
        self.last_seen = None
        self.geom = None


class _OutfitState:
    """Per-track derived drawing parameters and part hold/fade state."""

    def __init__(self):
        self.t_last = None
        self.params = {}
        self.parts = {}
        self.nose_side = 1
        self.head_fallback = False
        self.last_head_alpha = 0.0

    def part(self, name):
        p = self.parts.get(name)
        if p is None:
            p = _Part()
            self.parts[name] = p
        return p


# --------------------------------------------------------------------------- utils
def _scales(scale):
    if isinstance(scale, (tuple, list, np.ndarray)):
        return float(scale[0]), float(scale[1])
    s = float(scale)
    return s, s


def _valid(sc, i):
    return float(sc[i]) > SCORE_MIN


def _pt(kp, i):
    return float(kp[i][0]), float(kp[i][1])


def _dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _unit(v):
    n = float(np.hypot(v[0], v[1]))
    if n < 1e-6:
        return None
    return np.array([v[0] / n, v[1] / n], dtype=np.float64)


def _pad3(M):
    M = np.asarray(M, dtype=np.float64)
    if M.shape == (3, 3):
        return M
    return np.vstack([M, [0.0, 0.0, 1.0]])


def _anchors(asset_name):
    if "anchors" not in _CACHE:
        try:
            _CACHE["anchors"] = json.loads((ASSETS_DIR / "anchors.json").read_text(encoding="utf-8"))
        except Exception:
            _CACHE["anchors"] = {}
    entry = _CACHE["anchors"].get(asset_name)
    if not entry:
        return None
    return entry.get("anchors")


def _asset(name):
    key = "asset:" + name
    if key in _CACHE:
        return _CACHE[key]
    im = None
    try:
        im = cv2.imread(str(ASSETS_DIR / name), cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim != 3 or im.shape[2] != 4:
            im = None
        else:
            im = np.ascontiguousarray(im)
    except Exception:
        im = None
    _CACHE[key] = im
    return im


# --------------------------------------------------------------------------- warping
def _opaque_info(name, asset):
    """Cached opaque extents and convex hull of an asset (alpha > 16)."""
    key = "opaque:" + name
    if key in _CACHE:
        return _CACHE[key]
    info = None
    try:
        mask = asset[..., 3] > 16
        ys, xs = np.where(mask)
        if len(xs):
            pts = np.stack([xs, ys], axis=1).astype(np.int32)
            hull = cv2.convexHull(pts).reshape(-1, 2).astype(np.float64)
            info = {
                "bounds": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
                "hull": hull,
            }
    except Exception:
        info = None
    _CACHE[key] = info
    return info


_PROTECT_CACHE = {}


def _face_protect(shape, face, feather=FACE_FEATHER_PX):
    """Return (mask_uint8, x0, y0) protecting a face ellipse.

    mask is 0 inside the ellipse and ramps to 255 over `feather` px outside it."""
    if face is None:
        return None
    ck = None
    if isinstance(shape, (tuple, list)) or hasattr(shape, "__len__"):
        try:
            ck = (int(shape[0]), int(shape[1]), round(float(face[0])), round(float(face[1])),
                  round(float(face[2])), round(float(face[3])), round(float(face[4]) * 25.0),
                  float(feather))
            hit = _PROTECT_CACHE.get(ck)
            if hit is not None:
                return hit
        except Exception:
            ck = None
    cx, cy, a, b, ang = face
    H, W = shape[:2]
    rad = max(a, b) + float(feather) + 2.0
    x0 = max(0, int(math.floor(cx - rad)))
    x1 = min(W, int(math.ceil(cx + rad)) + 1)
    y0 = max(0, int(math.floor(cy - rad)))
    y1 = min(H, int(math.ceil(cy + rad)) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    xs = np.arange(x0, x1, dtype=np.float32) - float(cx)
    ys = np.arange(y0, y1, dtype=np.float32) - float(cy)
    ca, sn = math.cos(ang), math.sin(ang)
    u = xs[None, :] * ca + ys[:, None] * sn
    v = -xs[None, :] * sn + ys[:, None] * ca
    a2, b2 = float(a) * float(a), float(b) * float(b)
    f = (u * u) / a2 + (v * v) / b2
    dfdx = 2.0 * (u * ca / a2 - v * sn / b2)
    dfdy = 2.0 * (u * sn / a2 + v * ca / b2)
    grad = np.maximum(np.hypot(dfdx, dfdy), 1e-6)
    dist = (f - 1.0) / grad
    prot = np.clip(dist / max(1e-3, float(feather)), 0.0, 1.0)
    prot = prot * prot * (3.0 - 2.0 * prot)
    mask = np.clip(prot * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    res = (mask, x0, y0)
    if ck is not None:
        if len(_PROTECT_CACHE) > 64:
            _PROTECT_CACHE.clear()
        _PROTECT_CACHE[ck] = res
    return res


def _apply_protect(a, x1, y1, protect=None, clip_top_y=None, fade=1.0):
    """Apply the face-protection mask, fade and optional top clip to warped alpha `a`."""
    if protect is not None:
        mask, mx0, my0 = protect
        h, w = a.shape[:2]
        mh, mw = mask.shape
        ax1, ay1 = max(x1, mx0), max(y1, my0)
        ax2, ay2 = min(x1 + w, mx0 + mw), min(y1 + h, my0 + mh)
        if ax2 > ax1 and ay2 > ay1:
            sub = a[ay1 - y1:ay2 - y1, ax1 - x1:ax2 - x1]
            m = np.ascontiguousarray(mask[ay1 - my0:ay2 - my0, ax1 - mx0:ax2 - mx0])
            a[ay1 - y1:ay2 - y1, ax1 - x1:ax2 - x1] = cv2.multiply(sub, m, scale=1.0 / 255.0)
    if clip_top_y is not None and y1 < clip_top_y:
        rows = int(math.ceil(float(clip_top_y))) - int(y1)
        if rows > 0:
            if rows >= a.shape[0]:
                a[:] = 0
            else:
                a[:rows, :] = 0
    fade = float(fade)
    if fade < 0.999:
        fade = max(0.0, fade)
        if fade <= 0.0:
            a[:] = 0
        else:
            a[:] = cv2.convertScaleAbs(a, alpha=fade)
    return a


def _warp_composite(img, asset_bgra, M, sigma=FEATHER_SIGMA, protect=None, clip_top_y=None, fade=1.0):
    """Warp BGRA asset by 3x3 transform M into img's pixel space and alpha-composite
    it through a tightly clipped ROI. Feathers the warped alpha by `sigma` px."""
    if asset_bgra is None or M is None:
        return False
    H, W = img.shape[:2]
    h, w = asset_bgra.shape[:2]
    M = _pad3(M)
    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], dtype=np.float64) @ M.T
    if float(np.abs(corners[:, 2]).min()) < 1e-6:
        return False
    pts = corners[:, :2] / corners[:, 2:3]
    if not np.all(np.isfinite(pts)):
        return False
    pad = int(math.ceil(max(2.0, 2.5 * float(sigma)))) + 1
    x1 = max(0, int(math.floor(float(pts[:, 0].min()))) - pad)
    y1 = max(0, int(math.floor(float(pts[:, 1].min()))) - pad)
    x2 = min(W, int(math.ceil(float(pts[:, 0].max()))) + pad)
    y2 = min(H, int(math.ceil(float(pts[:, 1].max()))) + pad)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return False
    T = np.array([[1.0, 0.0, -float(x1)], [0.0, 1.0, -float(y1)], [0.0, 0.0, 1.0]], dtype=np.float64)
    M2 = T @ M
    warped = cv2.warpPerspective(
        asset_bgra,
        M2,
        (x2 - x1, y2 - y1),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    rgb = np.ascontiguousarray(warped[..., :3])
    a = np.ascontiguousarray(warped[..., 3])
    if sigma and sigma > 0.0:
        a = cv2.GaussianBlur(a, (0, 0), float(sigma))
    a = _apply_protect(a, x1, y1, protect, clip_top_y, fade=fade)
    if int(a.max()) < 2:
        return False
    a3 = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    inv = cv2.bitwise_not(a3)
    dst = img[y1:y2, x1:x2]
    fg = cv2.multiply(rgb, a3, scale=1.0 / 255.0)
    bg = cv2.multiply(dst, inv, scale=1.0 / 255.0)
    img[y1:y2, x1:x2] = cv2.add(fg, bg)
    return True


def _darken_mask(img, mask, strength, x, y):
    """Darken img ROI at (x, y) by strength*mask (mask uint8, 1 channel)."""
    H, W = img.shape[:2]
    h, w = mask.shape[:2]
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(W, int(x) + w), min(H, int(y) + h)
    if x2 <= x1 or y2 <= y1:
        return
    m = np.ascontiguousarray(mask[y1 - y:y2 - y, x1 - x:x2 - x])
    m3 = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    roi = img[y1:y2, x1:x2]
    dark = cv2.multiply(roi, m3, scale=float(strength) / 255.0)
    img[y1:y2, x1:x2] = cv2.subtract(roi, dark)
    # strength is the darkened fraction at mask peak 255 (0..1)


def _composite_rgba(img, rgba, x, y, protect=None, clip_top_y=None, fade=1.0):
    H, W = img.shape[:2]
    h, w = rgba.shape[:2]
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(W, int(x) + w), min(H, int(y) + h)
    if x2 <= x1 or y2 <= y1:
        return
    sub = rgba[y1 - y:y2 - y, x1 - x:x2 - x]
    a = np.ascontiguousarray(sub[..., 3])
    a = _apply_protect(a, x1, y1, protect, clip_top_y, fade=fade)
    if int(a.max()) == 0:
        return
    a3 = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    inv = cv2.bitwise_not(a3)
    dst = img[y1:y2, x1:x2]
    fg = cv2.multiply(np.ascontiguousarray(sub[..., :3]), a3, scale=1.0 / 255.0)
    bg = cv2.multiply(dst, inv, scale=1.0 / 255.0)
    img[y1:y2, x1:x2] = cv2.add(fg, bg)


# --------------------------------------------------------------------------- temporal state
def _touch_part(part, present, t, dt):
    """Update a part's hold/fade state and return its effective alpha for this frame."""
    if present:
        if part.last_seen is None:
            part.alpha = min(1.0, FIRST_DT / FADE_IN_S)
        else:
            part.alpha = min(1.0, part.alpha + max(0.0, dt) / FADE_IN_S)
        part.last_seen = t
        return part.alpha
    if part.last_seen is None:
        return 0.0
    age = t - part.last_seen
    if age <= HOLD_S:
        return part.alpha
    fade = 1.0 - (age - HOLD_S) / FADE_OUT_S
    if fade <= 0.0:
        part.last_seen = None
        part.alpha = 0.0
        part.geom = None
        return 0.0
    return part.alpha * fade


def _touch_part_gated(part, present, now, dt, quick_fade=False):
    if present:
        return _touch_part(part, True, now, dt)
    if quick_fade and part.last_seen is not None:
        # Plausibility-gated parts fade out immediately instead of holding 0.6 s.
        part.last_seen = min(part.last_seen, now - HOLD_S)
    return _touch_part(part, False, now, dt)


def _rate(dt):
    if dt <= 0.0:
        return 0.0
    return 1.0 - math.exp(-float(dt) / SMOOTH_TAU)


def _sm_scalar(st, key, raw, a, limit=False):
    if raw is None:
        return st.params.get(key)
    prev = st.params.get(key)
    if prev is None:
        val = float(raw)
    else:
        val = prev + (float(raw) - prev) * a
        if limit:
            lo = prev * (1.0 - SIZE_STEP_MAX)
            hi = prev * (1.0 + SIZE_STEP_MAX)
            val = min(max(val, lo), hi)
    st.params[key] = float(val)
    return float(val)


def _sm_vec(st, key, raw, a):
    if raw is None:
        return st.params.get(key)
    raw = np.asarray(raw, dtype=np.float64)
    prev = st.params.get(key)
    val = raw.copy() if prev is None else prev + (raw - prev) * a
    st.params[key] = val
    return val


def _sm_dir(st, key, raw, a, default=None):
    if raw is None:
        return st.params.get(key)
    raw = np.asarray(raw, dtype=np.float64)
    prev = st.params.get(key)
    if prev is None:
        n = float(np.hypot(raw[0], raw[1]))
        if n > 1e-6:
            val = raw / n
        else:
            val = np.array(default if default is not None else [1.0, 0.0], dtype=np.float64)
    else:
        v = prev + (raw - prev) * a
        n = float(np.hypot(v[0], v[1]))
        val = v / n if n > 1e-6 else prev.copy()
    st.params[key] = val
    return val


def _sm_angle(st, key, raw, a):
    if raw is None:
        return st.params.get(key)
    prev = st.params.get(key)
    raw = float(raw)
    if prev is None:
        val = raw
    else:
        d = (raw - prev + math.pi) % (2.0 * math.pi) - math.pi
        val = prev + d * a
    st.params[key] = float(val)
    return float(val)


def _head_from_state(st):
    p = st.params
    if "head_c" not in p or "head_w" not in p:
        return None
    c = p["head_c"]
    return float(c[0]), float(c[1]), float(p["head_w"]), float(p.get("head_ang", 0.0))


# --------------------------------------------------------------------------- body frame / plausibility
def _ang_from_up(up):
    """Hat/head angle whose local up vector [sin(ang), -cos(ang)] equals `up`."""
    u = _unit(up)
    if u is None:
        return 0.0
    return math.atan2(float(u[0]), -float(u[1]))


def _perp_right(up, ref=None):
    """Body-right unit vector: perpendicular to up, aligned with `ref` when given."""
    u = _unit(up)
    if u is None:
        return np.array([1.0, 0.0], dtype=np.float64)
    r = np.array([-u[1], u[0]], dtype=np.float64)
    if ref is not None:
        ref = np.asarray(ref, dtype=np.float64)
        if float(np.dot(r, ref)) < 0.0:
            r = -r
    elif r[0] < 0.0:
        r = -r
    n = float(np.hypot(r[0], r[1]))
    return r / n if n > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)


def _visible_face_pts(kp, sc):
    pts = []
    for i in range(5):
        if i < len(sc) and float(sc[i]) > SCORE_MIN:
            pts.append((i, np.asarray(_pt(kp, i), dtype=np.float64)))
    return pts


def _face_frame(kp, sc, body_up=None, body_right=None):
    """Face axes from the visible face keypoints only.

    Returns (centre_ref, right_u, down_v) or None. `right_u` runs across the
    face (eye line when both eyes are visible); `down_v` points from forehead
    toward the nose/chin. Nothing here assumes image-up is body-up."""
    vis = _visible_face_pts(kp, sc)
    if not vis:
        return None
    pts = {i: p for i, p in vis}
    allp = np.array([p for _i, p in vis], dtype=np.float64)
    ref_u = _unit(body_right) if body_right is not None else None

    # Across-face axis: eye line, then ear line, then body right.
    u = None
    if 1 in pts and 2 in pts:
        d = pts[1] - pts[2]
        if float(np.hypot(d[0], d[1])) > 2.0:
            u = _unit(d)
    if u is None and 3 in pts and 4 in pts:
        d = pts[3] - pts[4]
        if float(np.hypot(d[0], d[1])) > 2.0:
            u = _unit(d)
    if u is None:
        u = ref_u if ref_u is not None else np.array([1.0, 0.0], dtype=np.float64)
    # Keep a consistent sign where possible (does not affect the ellipse).
    if ref_u is not None and abs(float(np.dot(u, ref_u))) > 0.25:
        if float(np.dot(u, ref_u)) < 0.0:
            u = -u
    elif u[0] < -1e-3 or (abs(u[0]) <= 1e-3 and u[1] < 0.0):
        u = -u
    v = np.array([-u[1], u[0]], dtype=np.float64)
    eye_center = None
    if 1 in pts and 2 in pts:
        eye_center = 0.5 * (pts[1] + pts[2])
    elif 3 in pts and 4 in pts:
        eye_center = 0.5 * (pts[3] + pts[4])
    if 0 in pts and eye_center is not None:
        if float(np.dot(pts[0] - eye_center, v)) < 0.0:
            v = -v
    elif body_up is not None:
        down_body = -np.asarray(body_up, dtype=np.float64)
        if float(np.dot(down_body, v)) < 0.0:
            v = -v
    elif v[1] < 0.0:
        v = -v
    center_ref = eye_center.copy() if eye_center is not None else allp.mean(axis=0)
    if 0 in pts and eye_center is not None:
        center_ref = 0.5 * (center_ref + pts[0])
    return center_ref, u, v


def _segments_intersect(a, b, c, d):
    def cross(u, v):
        return float(u[0] * v[1] - u[1] * v[0])
    r = b - a
    s = d - c
    den = cross(r, s)
    if abs(den) < 1e-6:
        return False
    t = cross(c - a, s) / den
    u = cross(c - a, r) / den
    return (0.05 < t < 0.95) and (0.05 < u < 0.95)


def _limb_inconsistent(kp, sc):
    """Implausible limbs: a shin > 1.6x its thigh, or crossed low-score limbs."""
    def ok(i):
        return float(sc[i]) > SCORE_MIN if i < len(sc) else False

    for hi, ki, ai in ((11, 13, 15), (12, 14, 16)):
        if ok(hi) and ok(ki) and ok(ai):
            hp_, kp_, ap_ = (np.asarray(_pt(kp, i), dtype=np.float64) for i in (hi, ki, ai))
            thigh = _dist(hp_, kp_)
            shin = _dist(kp_, ap_)
            # Foreshortened seated thighs (knee pointing toward the camera) are
            # not a reliable length ratio; skip the length check for those legs.
            thigh_horizontal = abs(float(kp_[0] - hp_[0])) > 0.8 * max(abs(float(kp_[1] - hp_[1])), 1e-3)
            if thigh > 4.0 and shin > SHIN_THIGH_MAX * thigh and not thigh_horizontal:
                return True
    # Crossed limbs only count when at least one crossing keypoint is low score.
    limb_pairs = (
        ((11, 13), (12, 14)), ((13, 15), (14, 16)),
        ((5, 7), (6, 8)), ((7, 9), (8, 10)),
        ((5, 9), (6, 10)),
    )
    for (i0, i1), (j0, j1) in limb_pairs:
        if not (ok(i0) and ok(i1) and ok(j0) and ok(j1)):
            continue
        a, b = np.asarray(_pt(kp, i0), dtype=np.float64), np.asarray(_pt(kp, i1), dtype=np.float64)
        c, d = np.asarray(_pt(kp, j0), dtype=np.float64), np.asarray(_pt(kp, j1), dtype=np.float64)
        if _dist(a, b) < 4.0 or _dist(c, d) < 4.0:
            continue
        if _segments_intersect(a, b, c, d):
            if min(float(sc[i0]), float(sc[i1]), float(sc[j0]), float(sc[j1])) < GATE_CONF:
                return True
    return False


def _pose_gate_from(kp, sc, body_up):
    """Return (tilt_deg, non_upright, inconsistent, pose_gate)."""
    u = _unit(body_up)
    if u is None:
        tilt = 0.0
    else:
        c = float(np.clip(-u[1], -1.0, 1.0))  # dot(up, image_up=[0,-1])
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, c))))
    non_upright = tilt > UPRIGHT_MAX_TILT_DEG
    inconsistent = _limb_inconsistent(kp, sc)
    return float(tilt), bool(non_upright), bool(inconsistent), bool(non_upright or inconsistent)


def _extract_and_smooth(kp, sc, person, st, sx, sy, dt):
    """Derive raw head/torso geometry from this frame and update per-track smoothed
    parameters. Returns presence flags observed this frame."""
    a = _rate(dt)
    p = st.params

    sh5, sh6 = _valid(sc, 5), _valid(sc, 6)
    hp11, hp12 = _valid(sc, 11), _valid(sc, 12)
    shoulders_visible = False
    sw_raw = sh_mid_raw = sh_dir_raw = None

    if sh5 and sh6:
        sL = np.array(_pt(kp, 5), dtype=np.float64)
        sR = np.array(_pt(kp, 6), dtype=np.float64)
        sw_raw = max(_dist(sL, sR), 1.0)
        d = _unit(sL - sR)
        sh_dir_raw = d if d is not None else np.array([1.0, 0.0])
        sh_mid_raw = 0.5 * (sL + sR)
        shoulders_visible = True
    elif sh5 or sh6:
        single = np.array(_pt(kp, 5 if sh5 else 6), dtype=np.float64)
        tv = None
        if hp11 and hp12:
            hm = 0.5 * (np.array(_pt(kp, 11), dtype=np.float64) + np.array(_pt(kp, 12), dtype=np.float64))
            tv = hm - single
        prev_dir = p.get("sh_dir")
        if prev_dir is not None:
            sh_dir_raw = np.asarray(prev_dir, dtype=np.float64)
        elif tv is not None and float(np.hypot(tv[0], tv[1])) > 1e-3:
            td = _unit(tv)
            d = np.array([td[1], -td[0]], dtype=np.float64)
            if d[0] < 0.0:
                d = -d
            sh_dir_raw = d
        else:
            sh_dir_raw = np.array([1.0, 0.0])
        if "sw" in p:
            sw_est = float(p["sw"])
        elif hp11 and hp12:
            sw_est = max(_dist(_pt(kp, 11), _pt(kp, 12)), 4.0)
        elif tv is not None and float(np.hypot(tv[0], tv[1])) > 4.0:
            sw_est = 0.35 * float(np.hypot(tv[0], tv[1]))
        else:
            sw_est = 8.0
        sw_raw = max(float(sw_est), 1.0)
        if sh5:
            sL = single
            sR = single - sh_dir_raw * sw_raw
        else:
            sR = single
            sL = single + sh_dir_raw * sw_raw
        sh_mid_raw = 0.5 * (sL + sR)
        shoulders_visible = True

    # Hips (raw or estimated from one visible hip).
    hips_missing = False
    hip_mid_raw = hip_w_raw = hip_dir_raw = None
    if hp11 and hp12:
        hL = np.array(_pt(kp, 11), dtype=np.float64)
        hR = np.array(_pt(kp, 12), dtype=np.float64)
        hip_w_raw = max(_dist(hL, hR), 1.0)
        d = _unit(hL - hR)
        hip_dir_raw = d if d is not None else np.array([1.0, 0.0])
        hip_mid_raw = 0.5 * (hL + hR)
    elif hp11 or hp12:
        single = np.array(_pt(kp, 11 if hp11 else 12), dtype=np.float64)
        hd = p.get("hip_dir")
        if hd is None:
            hd = sh_dir_raw if sh_dir_raw is not None else np.array([1.0, 0.0])
        hd = np.asarray(hd, dtype=np.float64)
        hw_est = float(p["hip_w"]) if "hip_w" in p else (0.75 * float(sw_raw) if sw_raw else 20.0)
        if hp11:
            hL, hR = single, single - hd * hw_est
        else:
            hR, hL = single, single + hd * hw_est
        hip_mid_raw = 0.5 * (hL + hR)
        hip_w_raw = max(float(hw_est), 1.0)
        hip_dir_raw = hd
    else:
        hips_missing = True

    # ---- BODY FRAME: up = hip midpoint -> shoulder midpoint (fallback shoulders ->
    # visible face midpoint); right = perpendicular. Smoothed per track.
    face_pts_raw = [np.asarray(_pt(kp, i), dtype=np.float64) for i in range(5) if _valid(sc, i)]
    face_mid_raw = (np.mean(np.asarray(face_pts_raw), axis=0) if face_pts_raw else None)
    body_up_raw = None
    if sh_mid_raw is not None and hip_mid_raw is not None:
        tv_up = sh_mid_raw - hip_mid_raw
        if float(np.hypot(tv_up[0], tv_up[1])) > max(3.0, 0.12 * float(sw_raw or 8.0)):
            body_up_raw = _unit(tv_up)
    if body_up_raw is None and sh_mid_raw is not None and face_mid_raw is not None:
        fv = face_mid_raw - sh_mid_raw
        if float(np.hypot(fv[0], fv[1])) > 3.0:
            body_up_raw = _unit(fv)
    if body_up_raw is None:
        prev_up = p.get("body_up")
        body_up_raw = (np.asarray(prev_up, dtype=np.float64) if prev_up is not None
                       else np.array([0.0, -1.0], dtype=np.float64))
    sm_up = _sm_dir(st, "body_up", body_up_raw, a, default=[0.0, -1.0])
    ref_dir = sh_dir_raw if sh_dir_raw is not None else hip_dir_raw
    raw_right = _perp_right(body_up_raw, ref_dir)
    sm_right = _sm_dir(st, "body_right", raw_right, a, default=[1.0, 0.0])
    # Keep the smoothed axes orthogonal with a right-handed body frame.
    dr = float(np.dot(sm_right, sm_up))
    sm_right = sm_right - sm_up * dr
    u_r = _unit(sm_right)
    if u_r is None or float(np.dot(u_r, raw_right)) < 0.0:
        u_r = raw_right if float(np.dot(raw_right, sm_up)) < 0.99 else _perp_right(sm_up, ref_dir)
    sm_right = u_r
    p["body_up"] = np.asarray(sm_up, dtype=np.float64)
    p["body_right"] = np.asarray(sm_right, dtype=np.float64)
    tilt_deg, non_upright, inconsistent, pose_gate = _pose_gate_from(kp, sc, p["body_up"])
    p["tilt_deg"] = float(tilt_deg)
    p["non_upright"] = bool(non_upright)
    p["inconsistent"] = bool(inconsistent)
    p["pose_gate"] = bool(pose_gate)

    if shoulders_visible:
        sm_sh_mid = _sm_vec(st, "sh_mid", sh_mid_raw, a)
        sm_sh_dir = _sm_dir(st, "sh_dir", sh_dir_raw, a, default=[1.0, 0.0])
        sm_sw = _sm_scalar(st, "sw", sw_raw, a, limit=True)
        _sm_vec(st, "sL", sL, a)
        _sm_vec(st, "sR", sR, a)
        if not hips_missing:
            _sm_vec(st, "hL", hL, a)
            _sm_vec(st, "hR", hR, a)

        # Torso height / hip position.
        prev_th = p.get("torso_h")
        hip_mid_est = hip_mid_raw
        ratio_h_raw = None
        torso_h_raw = None
        if hip_mid_raw is not None:
            tv = hip_mid_raw - sh_mid_raw
            th = float(np.hypot(tv[0], tv[1]))
            if th > 3.0:
                torso_h_raw = th
                ratio_h_raw = th
        if torso_h_raw is None:
            # Hips missing: hold the last torso axis for drawing, and use
            # 1.4 x last smoothed torso height for the facing ratio.
            body_down_raw = -np.asarray(body_up_raw, dtype=np.float64)
            if "torso_vec" in p:
                tv_est = np.asarray(p["torso_vec"], dtype=np.float64)
            elif "hip_mid" in p and "sh_mid" in p:
                tv_est = p["hip_mid"] - p["sh_mid"]
            elif prev_th is not None:
                tv_est = body_down_raw * float(prev_th)
            else:
                tv_est = body_down_raw * 1.3 * float(sw_raw)
            hip_mid_est = sh_mid_raw + tv_est
            torso_h_raw = max(float(np.hypot(tv_est[0], tv_est[1])), 1.0)
            ratio_h_raw = 1.4 * float(prev_th) if prev_th is not None else torso_h_raw

        sm_torso_h = _sm_scalar(st, "torso_h", torso_h_raw, a, limit=True)
        sm_hip_mid = _sm_vec(st, "hip_mid", hip_mid_est, a)
        if not hips_missing and hip_dir_raw is not None:
            sm_hip_dir = _sm_dir(st, "hip_dir", hip_dir_raw, a, default=[1.0, 0.0])
            sm_hip_w = _sm_scalar(st, "hip_w", hip_w_raw, a, limit=True)
        else:
            if "hip_dir" not in p:
                _sm_dir(st, "hip_dir", sh_dir_raw, a, default=[1.0, 0.0])
            sm_hip_w = p.get("hip_w")
            if sm_hip_w is None:
                _sm_scalar(st, "hip_w", 0.8 * float(sm_sw), a, limit=True)
        p["torso_vec"] = (sm_hip_mid - sm_sh_mid).astype(np.float64)

        ratio_raw = max(0.02, float(sw_raw) / max(float(ratio_h_raw), 1e-3))
        facing = _sm_scalar(st, "facing", ratio_raw, a)
        # Smooth the blend weight too, so crossing 0.55 never flips the mode in one frame.
        w_prof = _sm_scalar(st, "profile_w", _profile_weight(facing), a, limit=False)
        p["profile_w"] = float(w_prof)
        eff_raw = float(sm_sw) + (max(float(sm_sw), PROFILE_WIDTH_MIN * float(sm_torso_h)) - float(sm_sw)) * w_prof
        sm_eff = float(_sm_scalar(st, "sw_eff", eff_raw, a, limit=True))
        p["sw_eff"] = sm_eff
        target_sleeve_w = SLEEVE_WIDTH_FACTOR * sm_eff
        _sm_scalar(st, "sleeve_w_l", target_sleeve_w, a, limit=True)
        _sm_scalar(st, "sleeve_w_r", target_sleeve_w, a, limit=True)

    # ---- head: robust width from eye, ear and shoulder estimates
    eye_ok1, eye_ok2 = _valid(sc, 1), _valid(sc, 2)
    ear_ok1, ear_ok2 = _valid(sc, 3), _valid(sc, 4)
    nose_ok = _valid(sc, 0)
    head_evidence = eye_ok1 or eye_ok2 or ear_ok1 or ear_ok2 or nose_ok

    raw_centre = None
    raw_ang = None
    ests = []
    eye_pair = None
    ear_pair = None
    if eye_ok1 and eye_ok2:
        a_pt, b_pt = sorted([_pt(kp, 1), _pt(kp, 2)], key=lambda q: q[0])
        d = _dist(a_pt, b_pt)
        if d > 4.0:
            eye_pair = (a_pt, b_pt)
            raw_centre = (0.5 * (a_pt[0] + b_pt[0]), 0.5 * (a_pt[1] + b_pt[1]))
            raw_ang = math.atan2(b_pt[1] - a_pt[1], b_pt[0] - a_pt[0])
            ests.append(HEAD_EYE_FACTOR * d)
    if ear_ok1 and ear_ok2:
        a_pt, b_pt = sorted([_pt(kp, 3), _pt(kp, 4)], key=lambda q: q[0])
        d = _dist(a_pt, b_pt)
        if d > 4.0:
            ear_pair = (a_pt, b_pt)
            ests.append(HEAD_EAR_FACTOR * d)
            if raw_centre is None:
                raw_centre = (0.5 * (a_pt[0] + b_pt[0]), 0.5 * (a_pt[1] + b_pt[1]))
                raw_ang = math.atan2(b_pt[1] - a_pt[1], b_pt[0] - a_pt[0])
    if raw_centre is None:
        if nose_ok:
            raw_centre = _pt(kp, 0)
        elif eye_ok1 or eye_ok2:
            raw_centre = _pt(kp, 1 if eye_ok1 else 2)
        elif ear_ok1 or ear_ok2:
            raw_centre = _pt(kp, 3 if ear_ok1 else 4)
    if raw_centre is not None and "body_up" in p:
        # Hat/head frame follows the smoothed body frame, not image-up.
        raw_ang = _ang_from_up(p["body_up"])

    torso_available = shoulders_visible or ("sw_eff" in p and "torso_h" in p)
    sw_ref = p.get("sw_eff") if torso_available else None
    if sw_ref is not None:
        ests.append(HEAD_SW_FACTOR * float(sw_ref))
    # Round 10: detect a real body-size change (tracker bbox height in display
    # px, or raw shoulder width) so a head-size limit does not block walking
    # toward/away from the mirror.
    body_scale_chg = 0.0
    cur_bh = 0.0
    try:
        cur_bh = float(person.bbox[3] - person.bbox[1]) * float(sy)
    except Exception:
        cur_bh = 0.0
    prev_bh = p.get("bbox_h_disp")
    if cur_bh > 4.0 and prev_bh is not None and float(prev_bh) > 4.0:
        body_scale_chg = abs(cur_bh - float(prev_bh)) / float(prev_bh)
    if cur_bh > 4.0:
        p["bbox_h_disp"] = float(cur_bh)
    p["body_scale_chg"] = float(body_scale_chg)
    raw_hw = float(np.median(ests)) if ests else None
    if raw_hw is not None:
        if sw_ref is not None:
            raw_hw = float(np.clip(raw_hw, HEAD_SW_CLAMP_LO * sw_ref, HEAD_SW_CLAMP_HI * sw_ref))
        if "torso_h" in p:
            raw_hw = max(raw_hw, HEAD_MIN_TORSO_FACTOR * float(p["torso_h"]))
        # Limit frame-to-frame head-size change to ~15%/s unless the person
        # really changed size (bbox scale).  A collapsed face-keypoint set on a
        # turned/back head can no longer shrink a 91 px head to 35 px in a
        # second; the segmenter/front features keep the real head covered.
        prev_hw = p.get("head_w")
        if prev_hw is not None and float(prev_hw) > 1.0 and float(dt) > 1e-6:
            allow_f = 0.15 * float(dt) + min(0.5, float(body_scale_chg))
            if allow_f > 0.0:
                raw_hw = float(np.clip(raw_hw, float(prev_hw) * (1.0 - allow_f),
                                       float(prev_hw) * (1.0 + allow_f)))

    head_present = bool(head_evidence)
    if head_evidence:
        st.head_fallback = False
    elif shoulders_visible and st.head_fallback:
        # Person whose face is never detected: keep the shoulder-derived head.
        head_present = True
        raw_centre = None
    elif (not head_evidence) and shoulders_visible and "head_w" not in p:
        st.head_fallback = True
        head_present = True
        raw_centre = None
    if st.head_fallback and shoulders_visible and not head_evidence:
        if sw_ref is not None and "sh_mid" in p and "sw" in p:
            raw_hw = float(np.clip(HEAD_SW_FACTOR * sw_ref, HEAD_SW_CLAMP_LO * sw_ref, HEAD_SW_CLAMP_HI * sw_ref))
            if "torso_h" in p:
                raw_hw = max(raw_hw, HEAD_MIN_TORSO_FACTOR * float(p["torso_h"]))
            sh_cur = np.asarray(p["sh_mid"], dtype=np.float64)
            up_cur = np.asarray(p["body_up"], dtype=np.float64)
            c_fb = sh_cur + up_cur * (0.85 * float(p["sw"]))
            raw_centre = (float(c_fb[0]), float(c_fb[1]))
            raw_ang = _ang_from_up(up_cur)

    if raw_hw is None and head_present and "head_w" not in p:
        try:
            bw = float(person.bbox[2] - person.bbox[0]) * max(sx, sy)
        except Exception:
            bw = 0.0
        if bw > 0.0:
            raw_hw = max(18.0 * max(sx, sy), 0.45 * bw)

    if head_present:
        if raw_centre is not None:
            _sm_vec(st, "head_c", np.array(raw_centre, dtype=np.float64), a)
        if raw_hw is not None:
            sm_hw = _sm_scalar(st, "head_w", raw_hw, a, limit=True)
            # Hard floor so the hat never shrinks below 0.35 x torso height x 0.5.
            if "torso_h" in p:
                floor_hw = HEAD_MIN_TORSO_FACTOR * float(p["torso_h"])
                if sm_hw < floor_hw:
                    p["head_w"] = float(floor_hw)
        if raw_ang is not None:
            _sm_angle(st, "head_ang", raw_ang, a)
        elif "head_ang" not in p:
            p["head_ang"] = 0.0

    # Nose side relative to the torso centre line (the side facing the camera in profile).
    side_pt = None
    if nose_ok:
        side_pt = np.array(_pt(kp, 0), dtype=np.float64)
    elif eye_pair is not None:
        side_pt = np.array(raw_centre, dtype=np.float64)
    if shoulders_visible and side_pt is not None and "sh_mid" in p and "hip_mid" in p:
        tv = p["hip_mid"] - p["sh_mid"]
        td = _unit(tv)
        if td is not None:
            n = np.array([td[1], -td[0]], dtype=np.float64)
            off = float(np.dot(side_pt - p["sh_mid"], n))
            thr = 0.04 * max(float(p.get("sw_eff", 8.0)), 6.0)
            if abs(off) > thr:
                st.nose_side = 1 if off > 0.0 else -1

    return {
        "torso_present": shoulders_visible,
        "head_present": bool(head_present),
    }


# --------------------------------------------------------------------------- head geometry
def _head_info(kp, sc, person, sx, sy, body_up=None, body_right=None):
    """Robust raw (unsmoothed) head estimate (cx, cy, head_width, tilt_angle) in
    display pixels, or None.

    Width is the median of ear-to-ear x1.25, eye-to-eye x2.6 and shoulder
    width x0.55 (using the profile-corrected shoulder width when side-on),
    clamped to [0.35, 0.8] x shoulder width and floored at 0.35 x torso_h x 0.5.
    The tilt angle follows the body frame (or the visible face direction), never
    an assumed image-up axis."""
    eye = ear = None
    eye_d = ear_d = 0.0
    if _valid(sc, 1) and _valid(sc, 2):
        a, b = _pt(kp, 1), _pt(kp, 2)
        d = _dist(a, b)
        if d > 4.0:
            eye, eye_d = (a, b), d
    if _valid(sc, 3) and _valid(sc, 4):
        a, b = _pt(kp, 3), _pt(kp, 4)
        d = _dist(a, b)
        if d > 4.0:
            ear, ear_d = (a, b), d

    sh_ok = _valid(sc, 5) and _valid(sc, 6)
    one_sh = (not sh_ok) and (_valid(sc, 5) or _valid(sc, 6))
    sw = None
    torso_h = None
    if sh_ok:
        s5, s6 = _pt(kp, 5), _pt(kp, 6)
        sw = _dist(s5, s6)
        if _valid(sc, 11) and _valid(sc, 12):
            smid = (0.5 * (s5[0] + s6[0]), 0.5 * (s5[1] + s6[1]))
            hmid = (0.5 * (float(kp[11][0]) + float(kp[12][0])), 0.5 * (float(kp[11][1]) + float(kp[12][1])))
            torso_h = _dist(smid, hmid)
    elif one_sh:
        single = _pt(kp, 5 if _valid(sc, 5) else 6)
        if _valid(sc, 11) and _valid(sc, 12):
            sw = _dist(_pt(kp, 11), _pt(kp, 12))
            hmid = (0.5 * (float(kp[11][0]) + float(kp[12][0])), 0.5 * (float(kp[11][1]) + float(kp[12][1])))
            torso_h = _dist(single, hmid)
        else:
            sw = None
    prof_w = 0.0
    if sw is not None and torso_h is not None and torso_h > 1.0:
        prof_w = _profile_weight(sw / torso_h)
    sw_ref = None
    if sw is not None and sw > 4.0:
        if torso_h is not None:
            sw_ref = sw + (max(sw, PROFILE_WIDTH_MIN * torso_h) - sw) * prof_w
        else:
            sw_ref = sw

    ests = []
    if eye is not None:
        ests.append(HEAD_EYE_FACTOR * eye_d)
    if ear is not None:
        ests.append(HEAD_EAR_FACTOR * ear_d)
    if sw_ref is not None:
        ests.append(HEAD_SW_FACTOR * sw_ref)
    hw = float(np.median(ests)) if ests else None
    if hw is not None:
        if sw_ref is not None:
            hw = float(np.clip(hw, HEAD_SW_CLAMP_LO * sw_ref, HEAD_SW_CLAMP_HI * sw_ref))
        if torso_h is not None and torso_h > 1.0:
            hw = max(hw, HEAD_MIN_TORSO_FACTOR * torso_h)

    face_ff = _face_frame(kp, sc, body_up=body_up, body_right=body_right)
    if body_up is not None:
        ang = _ang_from_up(body_up)
    elif face_ff is not None:
        ang = _ang_from_up(-face_ff[2])
    else:
        ang = 0.0
    if eye is not None:
        a, b = eye
        cx, cy = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
    elif ear is not None:
        a, b = ear
        cx, cy = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
    elif _valid(sc, 0):
        cx, cy = _pt(kp, 0)
    elif _valid(sc, 1) or _valid(sc, 2):
        cx, cy = _pt(kp, 1 if _valid(sc, 1) else 2)
    elif _valid(sc, 3) or _valid(sc, 4):
        cx, cy = _pt(kp, 3 if _valid(sc, 3) else 4)
    elif sh_ok and sw > 4.0:
        sh_m = np.array([0.5 * (float(kp[5][0]) + float(kp[6][0])),
                         0.5 * (float(kp[5][1]) + float(kp[6][1]))], dtype=np.float64)
        up = np.asarray(body_up, dtype=np.float64) if body_up is not None else np.array([0.0, -1.0])
        cfb = sh_m + up * (0.85 * sw)
        cx, cy = float(cfb[0]), float(cfb[1])
    else:
        return None

    if hw is None:
        try:
            bw = float(person.bbox[2] - person.bbox[0]) * max(sx, sy)
        except Exception:
            bw = 0.0
        if bw > 0.0:
            hw = max(18.0 * max(sx, sy), 0.45 * bw)
            if hw < 12.0:
                hw = 40.0 * max(sx, sy)
        elif sh_ok and sw > 4.0:
            hw = HEAD_SW_FACTOR * sw
        else:
            hw = 40.0 * max(sx, sy)
    return float(cx), float(cy), float(max(8.0, hw)), float(ang)


def _chin_point(head):
    """Chin estimate: eye midpoint + face-down * 0.75*hw."""
    if head is None:
        return None
    hcx, hcy, hw, ang = head
    down = np.array([-math.sin(ang), math.cos(ang)], dtype=np.float64)
    return np.array([hcx, hcy], dtype=np.float64) + down * (0.75 * hw)


def _face_ellipse(kp, sc, head, body_up=None, body_right=None):
    """Covering face-protection ellipse (cx, cy, a, b, ang), or None.

    Built from ALL visible face keypoints (nose, both eyes, both ears) in their
    own face frame (eye line + direction toward the nose, or body frame when the
    nose is hidden), then padded 35% on both axes. Works for any head rotation
    (90, 180 degrees, upside down, lying) and never assumes image-up."""
    if head is None:
        return None
    vis = _visible_face_pts(kp, sc)
    if not vis:
        return None
    ff = _face_frame(kp, sc, body_up=body_up, body_right=body_right)
    if ff is None:
        return None
    ref0, u, v = ff
    hw = float(head[2]) if head is not None and len(head) >= 3 else 40.0
    hw = max(8.0, hw)
    pts = np.array([p for _i, p in vis], dtype=np.float64)
    rel = pts - ref0[None, :]
    pu = rel @ u
    pv = rel @ v
    # Centre on the anatomical face point (eye/nose midpoint, shifted slightly
    # toward the chin), then make the half-axes cover every visible keypoint plus
    # the base face ellipse (0.5*hw across, 0.7*hw forehead-to-chin). Keeping the
    # centre anchored here stops one ear from pulling the ellipse off the face.
    cen = ref0 + v * (0.08 * hw)
    rel2 = pts - cen[None, :]
    pu2 = rel2 @ u
    pv2 = rel2 @ v
    need_u = float(np.abs(pu2).max()) if len(pts) else 0.0
    need_v = float(np.abs(pv2).max()) if len(pts) else 0.0
    # Anatomical base half-axes: across-face 0.45*hw, forehead-chin 0.52*hw
    # (the old 0.7*hw + 35% pad reached the shoulders and blocked torso recolour).
    a = max(0.45 * hw, need_u, 4.0) * FACE_ELLIPSE_PAD
    b = max(0.52 * hw, need_v, 4.0) * FACE_ELLIPSE_PAD
    ang = math.atan2(float(u[1]), float(u[0]))
    return float(cen[0]), float(cen[1]), float(a), float(b), float(ang)


# --------------------------------------------------------------------------- jacket
def _jacket_geometry(st):
    """Return (dst_start_corners, profile_corners, profile_weight, morph_quad).

    Both quads use the order [image-left top, image-right top, image-right bottom,
    image-left bottom] (source window boundary x0, asset outer edge, outer hip, x0).
    `morph_quad` interpolates smoothly from the widened frontal quad (w=0) to the
    profile quad (w=1)."""
    p = st.params
    if "sw" not in p or "sh_mid" not in p or "hip_mid" not in p:
        return None
    sm_sw = float(p["sw"])
    w = float(p.get("profile_w", 0.0))
    sh_mid = np.asarray(p["sh_mid"], dtype=np.float64)
    sh_dir = _unit(np.asarray(p["sh_dir"], dtype=np.float64))
    if sh_dir is None:
        sh_dir = np.array([1.0, 0.0], dtype=np.float64)
    hip_mid = np.asarray(p["hip_mid"], dtype=np.float64)
    hip_dir = _unit(np.asarray(p.get("hip_dir", sh_dir), dtype=np.float64))
    if hip_dir is None:
        hip_dir = sh_dir
    hip_w = float(p.get("hip_w", 0.8 * sm_sw))

    # Prefer the real smoothed shoulder / hip keypoints, so the quad follows
    # the body frame in any orientation (lying, reclining, slumped).
    sL = np.asarray(p["sL"], dtype=np.float64) if "sL" in p else sh_mid + sh_dir * (0.5 * sm_sw)
    sR = np.asarray(p["sR"], dtype=np.float64) if "sR" in p else sh_mid - sh_dir * (0.5 * sm_sw)
    hL = np.asarray(p["hL"], dtype=np.float64) if "hL" in p else hip_mid + hip_dir * (0.5 * hip_w)
    hR = np.asarray(p["hR"], dtype=np.float64) if "hR" in p else hip_mid - hip_dir * (0.5 * hip_w)
    fr = np.array([sL, sR, hR, hL], dtype=np.float64)
    c = fr.mean(axis=0)
    fr_w = c + (fr - c) * JACKET_WIDEN
    # Start order matching the jacket asset columns [0, 428, 425, 0].
    dst0 = np.array([fr_w[1], fr_w[0], fr_w[3], fr_w[2]], dtype=np.float64)

    up_bf = _unit(np.asarray(p.get("body_up", [0.0, -1.0]), dtype=np.float64))
    if up_bf is None:
        up_bf = np.array([0.0, -1.0], dtype=np.float64)
    tv = hip_mid - sh_mid
    td = _unit(tv)
    if td is None:
        td = -up_bf
    n = _perp_right(up_bf, hip_dir)
    w_s = max(sm_sw, PROFILE_WIDTH_MIN * float(p.get("torso_h", sm_sw)))
    w_h = PROFILE_HIP_FACTOR * w_s
    side = 1.0 if st.nose_side >= 0 else -1.0
    front_top = sh_mid + n * (side * 0.5 * w_s)
    back_top = sh_mid - n * (side * 0.5 * w_s)
    front_bot = hip_mid + n * (side * 0.5 * w_h)
    back_bot = hip_mid - n * (side * 0.5 * w_h)
    # Order [placket/front top, outer/back top, outer/back bottom, placket/front bottom].
    prof = np.array([front_top, back_top, back_bot, front_bot], dtype=np.float64)
    dst = dst0 + (prof - dst0) * w
    return dst, w, dst0, prof


def _warp_jacket_quad(img, asset, src, dst, seed, protect=None, clip_top_y=None, fade=1.0):
    if asset is not None and src is not None:
        try:
            M = cv2.getPerspectiveTransform(
                np.asarray(src, dtype=np.float32), np.asarray(dst, dtype=np.float32)
            ).astype(np.float64)
            if _warp_composite(img, asset, M, protect=protect, clip_top_y=clip_top_y, fade=fade):
                return np.asarray(dst, dtype=np.float32)
        except Exception:
            pass
    _fallback_jacket(img, np.asarray(dst, dtype=np.float32), seed, protect=protect,
                     clip_top_y=clip_top_y, fade=fade)
    return np.asarray(dst, dtype=np.float32)


def _draw_jacket_state(img, st, seed, alpha, head, protect=None, back_view=False):
    """Draw the jacket as one continuous shape. As the smoothed facing ratio moves
    from frontal to profile, the source window slides across the jacket art (from
    full width to the half from the placket centre), so the front trim strip moves
    smoothly from the centre to the nose-side edge while the quad narrows to the
    profile torso. One opaque warp, so there is never a ghost or floating strip.
    Back views use jacket_back.png (plain red with fur hem, no placket)."""
    geo = _jacket_geometry(st)
    if geo is None:
        return None
    dst, w, _dst0, _prof = geo
    chin = _chin_point(head)
    clip_top_y = (float(chin[1]) if (chin is not None and not st.params.get("non_upright", False))
                  else None)
    asset = _asset("jacket_back.png" if back_view else "jacket.png")
    an = _anchors("jacket.png")
    src_asset = asset
    src = None
    if asset is not None and an is not None:
        try:
            ls = an["left_shoulder"]   # asset right edge (wearer's left)
            rs = an["right_shoulder"]  # asset left edge (wearer's right)
            lh = an["left_hip"]
            rh = an["right_hip"]
            cx = 0.5 * (float(ls[0]) + float(rs[0]))
            top_y = 0.5 * (float(ls[1]) + float(rs[1]))
            bot_y = 0.5 * (float(lh[1]) + float(rh[1]))
            x0 = int(round(cx * max(0.0, min(1.0, w))))
            if x0 <= 0:
                x0 = 0
            elif x0 >= asset.shape[1] - 2:
                x0 = asset.shape[1] - 3
            if x0 == 0:
                src_asset = asset
            else:
                src_asset = np.ascontiguousarray(asset[:, x0:])
            src = np.array(
                [
                    [0.0, top_y],
                    [float(ls[0]) - x0, float(ls[1])],
                    [float(lh[0]) - x0, float(lh[1])],
                    [0.0, bot_y],
                ],
                dtype=np.float32,
            )
        except Exception:
            src = None
            src_asset = asset
    quad = _warp_jacket_quad(img, src_asset, src, dst, seed, protect=protect,
                             clip_top_y=clip_top_y, fade=alpha)
    return {"quad": quad, "belt_a": dst[3], "belt_b": dst[2]}


# --------------------------------------------------------------------------- sleeves
def _sleeve_asset(mirror):
    key = "sleeve:m" if mirror else "sleeve:o"
    if key in _CACHE:
        return _CACHE[key]
    asset = _asset("sleeve.png")
    an = _anchors("sleeve.png")
    info = None
    if asset is not None and an is not None:
        try:
            h, w = asset.shape[:2]
            if mirror:
                base = np.ascontiguousarray(asset[:, ::-1])

                def mp(p):
                    return (float(w - 1 - p[0]), float(p[1]))
            else:
                base = asset

                def mp(p):
                    return (float(p[0]), float(p[1]))

            S = np.array(mp(an["shoulder"]), dtype=np.float64)
            E = np.array(mp(an["elbow"]), dtype=np.float64)
            W = np.array(mp(an["wrist"]), dtype=np.float64)
            wS = float(an["width_at_shoulder"])
            wE = float(an.get("width_at_elbow", wS * 0.95))
            len_a = float(np.linalg.norm(E - S) + np.linalg.norm(W - E))
            if len_a > 1.0:
                # Split the sleeve at the elbow. The upper segment stops at the elbow
                # (1px feather) and the forearm segment is drawn after it, starting a
                # little above the elbow, so the joint never shows a see-through seam.
                ey = float(E[1])
                ov = max(6.0, 0.022 * h)
                yy = np.arange(h, dtype=np.float32)[:, None]
                t1 = np.clip((yy - (ey - 1.0)) / 2.0, 0.0, 1.0)
                s1 = t1 * t1 * (3.0 - 2.0 * t1)
                t2 = np.clip((yy - (ey - ov)) / max(2.0, 0.012 * h), 0.0, 1.0)
                s2 = t2 * t2 * (3.0 - 2.0 * t2)
                a = base[..., 3].astype(np.float32)
                seg1 = base.copy()
                seg1[..., 3] = np.clip(a * (1.0 - s1) + 0.5, 0.0, 255.0).astype(np.uint8)
                seg2 = base.copy()
                seg2[..., 3] = np.clip(a * s2 + 0.5, 0.0, 255.0).astype(np.uint8)
                info = {
                    "seg1": seg1,
                    "seg2": seg2,
                    "S": S,
                    "E": E,
                    "W": W,
                    "wS": wS,
                    "wE": wE,
                    "len_a": len_a,
                }
        except Exception:
            info = None
    _CACHE[key] = info
    return info


def _segment_affine(A0, A1, width, P0, P1, scale):
    va = A1 - A0
    vp = P1 - P0
    la = float(np.linalg.norm(va))
    lp = float(np.linalg.norm(vp))
    if la < 1e-3 or lp < 1e-3 or width <= 0.0 or scale <= 0.0:
        return None
    na = np.array([-va[1], va[0]], dtype=np.float64) / la
    np_ = np.array([-vp[1], vp[0]], dtype=np.float64) / lp
    src = np.array([A0, A1, A0 + na * (width * 0.5)], dtype=np.float32)
    dst = np.array([P0, P1, P0 + np_ * (width * 0.5 * scale)], dtype=np.float32)
    try:
        M = cv2.getAffineTransform(src, dst).astype(np.float64)
    except Exception:
        return None
    return _pad3(M)


def _draw_sleeves(img, arms, seed, protect=None):
    """Draw visible sleeves. `arms` is a list of dicts with alpha, S, E, W, mirror."""
    if not arms:
        return
    # Draw arms whose wrist lies over the torso last so they sit on top.
    front = []
    for arm in arms:
        if arm.get("over_torso"):
            front.append(arm)
    arms = [a for a in arms if not a.get("over_torso")] + front
    for ai, arm in enumerate(arms):
        alpha = float(arm["alpha"])
        if alpha <= 0.004:
            continue
        S_p = np.asarray(arm["S"], dtype=np.float64)
        E_p = np.asarray(arm["E"], dtype=np.float64)
        W_p = np.asarray(arm["W"], dtype=np.float64)
        if float(np.linalg.norm(E_p - S_p) + np.linalg.norm(W_p - E_p)) < 6.0:
            continue
        w_target = max(4.0, float(arm["width"]))
        var = _sleeve_asset(bool(arm["mirror"]))
        if var is not None:
            scale1 = w_target / max(1e-3, var["wS"])
            wE_target = w_target * (float(var["wE"]) / max(1e-3, var["wS"]))
            scale2 = wE_target / max(1e-3, var["wE"])
            M1 = _segment_affine(var["S"], var["E"], var["wS"], S_p, E_p, scale1)
            M2 = _segment_affine(var["E"], var["W"], var["wE"], E_p, W_p, scale2)
            ok = False
            if M1 is not None:
                ok = _warp_composite(img, var["seg1"], M1, protect=protect, fade=alpha) or ok
            if M2 is not None:
                ok = _warp_composite(img, var["seg2"], M2, protect=protect, fade=alpha) or ok
            if ok:
                continue
        _fallback_sleeve(img, S_p, E_p, W_p, w_target, seed + 31 * ai, protect=protect, fade=alpha)


# --------------------------------------------------------------------------- scarf
def _draw_scarf_state(img, st, head, seed, alpha, protect=None):
    p = st.params
    if "sh_mid" not in p or "sw_eff" not in p or "sh_dir" not in p:
        return
    if alpha <= 0.004:
        return
    mid = np.asarray(p["sh_mid"], dtype=np.float64)
    sh_dir = _unit(np.asarray(p["sh_dir"], dtype=np.float64))
    if sh_dir is None:
        sh_dir = np.array([-1.0, 0.0], dtype=np.float64)
    sw = max(float(p["sw_eff"]), 8.0)
    body_up = _unit(np.asarray(p.get("body_up", [0.0, -1.0]), dtype=np.float64))
    if body_up is None:
        body_up = np.array([0.0, -1.0], dtype=np.float64)
    # Right-handed body axes: right = perp(up), down = -up, so the scarf asset's
    # +x/+y axes rotate with the body without mirroring.
    body_right = np.array([-body_up[1], body_up[0]], dtype=np.float64)
    dvec = -body_up
    u = _unit(-body_right)
    if u is None:
        return
    hw = 0.0
    hcx, hcy = float(mid[0]), float(mid[1])
    if head is not None:
        hcx, hcy, hw, _hang = head
    u_center = 0.5 * float(np.dot(mid, body_right)) + 0.5 * float(np.dot(np.array([hcx, hcy]), body_right))
    v_sh = float(np.dot(mid, body_up))
    gap = max(1.5, 0.02 * hw)
    chin = _chin_point(head)
    v_floor = v_sh + 0.15 * sw
    if chin is not None:
        v_top = min(float(np.dot(chin, body_up)), v_floor) - gap
    else:
        v_top = v_floor - gap

    asset = _asset("scarf.png")
    an = _anchors("scarf.png")
    if asset is not None and an is not None and "neck_top" in an:
        try:
            info = _opaque_info("scarf.png", asset)
            if info is not None:
                nt = np.array(an["neck_top"], dtype=np.float64)
                x0, _y0, x1, _y1 = info["bounds"]
                src_w = max(1.0, float(x1 - x0 + 1))
                scale = SCARF_WIDTH * sw / src_w
                R = np.column_stack([body_right, -body_up]) * scale
                # Put the necklace anchor on the neck centre line and the top-most
                # opaque pixel against the chin along the body-up axis.
                hull_t = info["hull"] @ R.T
                support_up = float((hull_t @ body_up).max())
                t = (body_right * (u_center - float((R @ nt) @ body_right))
                     + body_up * (v_top - support_up))
                M = np.eye(3, dtype=np.float64)
                M[:2, :2] = R
                M[:2, 2] = t
                if _warp_composite(img, asset, M, protect=protect, fade=alpha):
                    return
        except Exception:
            pass
    v_line = v_top - 0.13 * sw
    neck_center = body_right * u_center + body_up * v_line
    half = 0.30 * sw
    dst_l = neck_center + u * half
    dst_r = neck_center - u * half
    dst_tail = neck_center + dvec * (0.54 * sw)
    _fallback_scarf(img, dst_l, dst_r, dst_tail, sw, seed, protect=protect, fade=alpha)


# --------------------------------------------------------------------------- hat
def _contact_shadow(img, brim_center, r, down, hw, strength=SHADOW_STRENGTH, protect=None, fade=1.0):
    H, W = img.shape[:2]
    center = brim_center + down * (0.045 * hw)
    half_w = 0.42 * hw
    half_t = 0.075 * hw
    corners = np.array(
        [
            center - r * half_w - down * half_t,
            center + r * half_w - down * half_t,
            center + r * half_w + down * half_t,
            center - r * half_w + down * half_t,
        ],
        dtype=np.float64,
    )
    x1 = max(0, int(math.floor(float(corners[:, 0].min()))) - 3)
    y1 = max(0, int(math.floor(float(corners[:, 1].min()))) - 3)
    x2 = min(W, int(math.ceil(float(corners[:, 0].max()))) + 3)
    y2 = min(H, int(math.ceil(float(corners[:, 1].max()))) + 3)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    s = 2
    mask = np.zeros(((y2 - y1) * s, (x2 - x1) * s), dtype=np.uint8)
    poly = np.round((corners - np.array([x1, y1], dtype=np.float64)) * s).astype(np.int32)
    cv2.fillPoly(mask, [poly], 255, cv2.LINE_AA)
    m = cv2.resize(mask, (x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)
    sigma = max(1.2, 0.038 * hw)
    m = cv2.GaussianBlur(m, (0, 0), sigma)
    m = _apply_protect(m, x1, y1, protect)
    _darken_mask(img, m, strength * max(0.0, float(fade)), x1, y1)


def _hat_top_factor():
    """Rendered hat height above the eye midpoint, in units of hw."""
    key = "hat_top_factor"
    if key in _CACHE:
        return _CACHE[key]
    val = HAT_BRIM_UP + 0.97  # procedural fallback hat
    asset = _asset("hat.png")
    an = _anchors("hat.png")
    if asset is not None and an is not None and "brim_left" in an and "brim_right" in an:
        try:
            info = _opaque_info("hat.png", asset)
            bl = np.array(an["brim_left"], dtype=np.float64)
            br = np.array(an["brim_right"], dtype=np.float64)
            sv = br - bl
            ls = float(np.linalg.norm(sv))
            if info is not None and ls > 1e-3:
                n = np.array([-sv[1], sv[0]], dtype=np.float64) / ls
                if n[1] > 0.0:
                    n = -n
                top_asset = float(((info["hull"] - bl) @ n).max())
                span = max(1e-3, float(an.get("brim_span", ls)))
                val = HAT_BRIM_UP + top_asset * HAT_BRIM_WIDTH / span
        except Exception:
            pass
    _CACHE[key] = val
    return val


def _draw_hat(img, head, seed, protect=None, alpha=1.0):
    if head is None or alpha <= 0.004:
        return
    cx, cy, hw, ang = head
    r = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
    up = np.array([math.sin(ang), -math.cos(ang)], dtype=np.float64)
    down = -up
    brim_center = np.array([cx, cy], dtype=np.float64) + up * (HAT_BRIM_UP * hw)
    brim_w = HAT_BRIM_WIDTH * hw

    asset = _asset("hat.png")
    an = _anchors("hat.png")
    if asset is not None and an is not None:
        try:
            bl = np.array(an["brim_left"], dtype=np.float64)
            br = np.array(an["brim_right"], dtype=np.float64)
            sv = br - bl
            ls = float(np.linalg.norm(sv))
            if ls > 1e-3 and brim_w > 1.0:
                span = max(1e-3, float(an.get("brim_span", ls)))
                s = brim_w / span
                dtheta = math.atan2(r[1], r[0]) - math.atan2(sv[1], sv[0])
                c, sn = math.cos(dtheta) * s, math.sin(dtheta) * s
                R = np.array([[c, -sn], [sn, c]], dtype=np.float64)
                t = brim_center - R @ (0.5 * (bl + br))
                M = np.eye(3, dtype=np.float64)
                M[:2, :2] = R
                M[:2, 2] = t
                _contact_shadow(img, brim_center, r, down, hw, protect=protect, fade=alpha)
                if _warp_composite(img, asset, M, protect=protect, fade=alpha):
                    return
        except Exception:
            pass
    _contact_shadow(img, brim_center, r, down, hw, protect=protect, fade=alpha)
    _fallback_hat(img, brim_center, r, up, hw, seed, protect=protect, fade=alpha)


# --------------------------------------------------------------------------- procedural fallbacks
def _seg_points(a, b, spacing):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = float(np.linalg.norm(b - a))
    n = max(1, int(d / max(1.0, spacing)))
    return [a + (b - a) * ((i + 0.5) / n) for i in range(n)]


def _fill_gradient(canvas, poly, c_top, c_bot, y_top, y_bot):
    h, w = canvas.shape[:2]
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 255, cv2.LINE_AA)
    ys = np.clip((np.arange(h, dtype=np.float32) - y_top) / max(1.0, y_bot - y_top), 0.0, 1.0)[:, None]
    top = np.array(c_top, dtype=np.float32)
    bot = np.array(c_bot, dtype=np.float32)
    grad = top[None, :] * (1.0 - ys) + bot[None, :] * ys
    grad = np.broadcast_to(grad[:, None, :], (h, w, 3))
    a = (m.astype(np.float32) / 255.0)[..., None]
    canvas[..., :3] = np.clip(grad * a + canvas[..., :3].astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)
    canvas[..., 3] = np.maximum(canvas[..., 3], m)


def _paint_fur(canvas, pts, radius, rng):
    for p in pts:
        x = p[0] + rng.uniform(-0.35, 0.35) * radius
        y = p[1] + rng.uniform(-0.35, 0.35) * radius
        rr = max(1, int(round(radius * rng.uniform(0.75, 1.15))))
        cv2.circle(canvas, (int(round(x + radius * 0.18)), int(round(y + radius * 0.25))), rr, (170, 190, 215, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (int(round(x)), int(round(y))), rr, (250, 250, 250, 255), -1, cv2.LINE_AA)


def _fallback_canvas(img, x1, y1, x2, y2, draw_fn, S=2, protect=None, clip_top_y=None, fade=1.0):
    H, W = img.shape[:2]
    x1 = max(0, int(math.floor(x1)))
    y1 = max(0, int(math.floor(y1)))
    x2 = min(W, int(math.ceil(x2)))
    y2 = min(H, int(math.ceil(y2)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    big = np.zeros(((y2 - y1) * S, (x2 - x1) * S, 4), dtype=np.uint8)
    draw_fn(big, S, x1, y1)
    small = cv2.resize(big, (x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)
    _composite_rgba(img, small, x1, y1, protect=protect, clip_top_y=clip_top_y, fade=fade)


def _fallback_jacket(img, dst, seed, protect=None, clip_top_y=None, fade=1.0):
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    x1 = float(dst[:, 0].min()) - 6
    y1 = float(dst[:, 1].min()) - 6
    x2 = float(dst[:, 0].max()) + 6
    y2 = float(dst[:, 1].max()) + 6
    w_est = float(np.linalg.norm(dst[1] - dst[0]))

    def draw(c, S, ox, oy):
        q = (np.asarray(dst, dtype=np.float64) - np.array([ox, oy], dtype=np.float64)) * S
        _fill_gradient(c, q, (40, 40, 228), (20, 14, 150), float(q[:, 1].min()), float(q[:, 1].max()))
        # white centre placket
        pl_top = 0.5 * (q[0] + q[1])
        pl_bot = 0.5 * (q[3] + q[2])
        side = 0.085 * w_est * S
        _fill_gradient(
            c,
            [pl_top + (-side, 0), pl_top + (side, 0), pl_bot + (side, 0), pl_bot + (-side, 0)],
            (238, 242, 250),
            (215, 224, 238),
            float(q[:, 1].min()),
            float(q[:, 1].max()),
        )
        r = max(2.5, 0.045 * w_est * S)
        fur = []
        top_l = q[0] + (q[1] - q[0]) * 0.16
        top_r = q[1] + (q[0] - q[1]) * 0.16
        fur += _seg_points(top_l, top_r, r * 0.85)
        fur += _seg_points(q[3], q[2], r * 0.85)
        fur += _seg_points(pl_top - (side, 0), pl_bot - (side, 0), r * 0.9)
        fur += _seg_points(pl_top + (side, 0), pl_bot + (side, 0), r * 0.9)
        _paint_fur(c, fur, r, rng)

    _fallback_canvas(img, x1, y1, x2, y2, draw, protect=protect, clip_top_y=clip_top_y, fade=fade)


def _fallback_sleeve(img, S, E, W, width, seed, protect=None, fade=1.0):
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    width = max(6.0, float(width))
    xs = [S[0], E[0], W[0]]
    ys = [S[1], E[1], W[1]]
    x1, x2 = min(xs) - width, max(xs) + width
    y1, y2 = min(ys) - width, max(ys) + width

    def draw(c, S2, ox, oy):
        off = np.array([ox, oy], dtype=np.float64)
        pS, pE, pW = (S - off) * S2, (E - off) * S2, (W - off) * S2
        for a, b, w0, w1 in ((pS, pE, 0.5 * width, 0.46 * width), (pE, pW, 0.46 * width, 0.42 * width)):
            u = _unit(b - a)
            if u is None:
                continue
            n = np.array([-u[1], u[0]])
            quad = [a + n * w0 * S2, b + n * w1 * S2, b - n * w1 * S2, a - n * w0 * S2]
            _fill_gradient(c, quad, (40, 40, 228), (20, 14, 150), float(min(a[1], b[1])), float(max(a[1], b[1])) + 1.0)
        u = _unit(pW - pE)
        if u is not None:
            n = np.array([-u[1], u[0]])
            r = max(2.5, 0.16 * width * S2)
            pts = _seg_points(pW - n * 0.42 * width * S2, pW + n * 0.42 * width * S2, r * 0.85)
            _paint_fur(c, pts, r, rng)

    _fallback_canvas(img, x1, y1, x2, y2, draw, protect=protect, fade=fade)


def _fallback_hat(img, brim_center, r, up, hw, seed, protect=None, fade=1.0):
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    ext = 0.95 * hw
    x1 = brim_center[0] - ext
    x2 = brim_center[0] + ext
    y1 = brim_center[1] - ext
    y2 = brim_center[1] + 0.5 * ext

    def draw(c, S, ox, oy):
        off = np.array([ox, oy], dtype=np.float64)
        bc = (brim_center - off) * S
        rr = r * S
        uu = up * S
        half = 0.5 * HAT_BRIM_WIDTH * hw * S
        bl = bc - rr * half
        br = bc + rr * half
        apex = bc + uu * (0.85 * hw * S) + rr * (0.20 * hw * S)
        _fill_gradient(c, [bl, br, apex], (45, 42, 232), (22, 12, 152), float(apex[1]), float(bc[1] + 20))
        fur_r = max(2.5, 0.06 * hw * S)
        _paint_fur(c, _seg_points(bl, br, fur_r * 0.8), fur_r, rng)
        _paint_fur(c, [bc + uu * (0.45 * hw * S)], 0.12 * hw * S, rng)

    _fallback_canvas(img, x1, y1, x2, y2, draw, protect=protect, fade=fade)


def _fallback_scarf(img, dst_l, dst_r, dst_tail, sw, seed, protect=None, fade=1.0):
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    x1 = min(dst_l[0], dst_r[0], dst_tail[0]) - 0.3 * sw
    x2 = max(dst_l[0], dst_r[0], dst_tail[0]) + 0.3 * sw
    y1 = min(dst_l[1], dst_r[1], dst_tail[1]) - 0.3 * sw
    y2 = max(dst_l[1], dst_r[1], dst_tail[1]) + 0.3 * sw

    def draw(c, S, ox, oy):
        off = np.array([ox, oy], dtype=np.float64)
        L, R, T = (dst_l - off) * S, (dst_r - off) * S, (dst_tail - off) * S
        band = 0.13 * sw * S
        mid = 0.5 * (L + R)
        _fill_gradient(
            c,
            [L + (0, -band), R + (0, -band * 0.8), R + (0, band * 0.8), L + (0, band)],
            (38, 38, 205),
            (22, 18, 150),
            float(min(L[1], R[1]) - band),
            float(max(L[1], R[1]) + band),
        )
        tw = 0.10 * sw * S
        tail = [mid + (-tw, 0), mid + (tw, 0), T + (tw * 1.15, 0), T + (-tw * 1.15, 0)]
        _fill_gradient(c, tail, (38, 38, 205), (20, 15, 140), float(mid[1]), float(T[1]) + 1.0)
        r = max(2.5, 0.035 * sw * S)
        fur = _seg_points(L, R, r * 0.9) + _seg_points(T + (-tw, 0), T + (tw, 0), r * 0.9)
        _paint_fur(c, fur, r, rng)

    _fallback_canvas(img, x1, y1, x2, y2, draw, protect=protect, fade=fade)


# --------------------------------------------------------------------------- legs, boots, belt
def _leg_asset(mirror):
    key = "leg:m" if mirror else "leg:o"
    if key in _CACHE:
        return _CACHE[key]
    asset = _asset("leg.png")
    an = _anchors("leg.png")
    info = None
    if asset is not None and an is not None:
        try:
            h, w = asset.shape[:2]
            if mirror:
                base = np.ascontiguousarray(asset[:, ::-1])

                def mp(p):
                    return (float(w - 1 - p[0]), float(p[1]))
            else:
                base = asset

                def mp(p):
                    return (float(p[0]), float(p[1]))

            H = np.array(mp(an["hip"]), dtype=np.float64)
            K = np.array(mp(an["knee"]), dtype=np.float64)
            A = np.array(mp(an["ankle"]), dtype=np.float64)
            wH = float(an["width_at_hip"])
            wK = float(an["width_at_knee"])
            ky = float(K[1])
            ov = max(6.0, 0.03 * h)
            yy = np.arange(h, dtype=np.float32)[:, None]
            t1 = np.clip((yy - (ky - 1.0)) / 2.0, 0.0, 1.0)
            s1 = t1 * t1 * (3.0 - 2.0 * t1)
            t2 = np.clip((yy - (ky - ov)) / max(2.0, 0.02 * h), 0.0, 1.0)
            s2 = t2 * t2 * (3.0 - 2.0 * t2)
            a = base[..., 3].astype(np.float32)
            seg1 = base.copy()
            seg1[..., 3] = np.clip(a * (1.0 - s1) + 0.5, 0.0, 255.0).astype(np.uint8)
            seg2 = base.copy()
            seg2[..., 3] = np.clip(a * s2 + 0.5, 0.0, 255.0).astype(np.uint8)
            info = {
                "seg1": seg1,
                "seg2": seg2,
                "H": H,
                "K": K,
                "A": A,
                "wH": wH,
                "wK": wK,
            }
        except Exception:
            info = None
    _CACHE[key] = info
    return info


def _boot_asset(mirror):
    key = "boot:m" if mirror else "boot:o"
    if key in _CACHE:
        return _CACHE[key]
    asset = _asset("boot.png")
    an = _anchors("boot.png")
    info = None
    if asset is not None and an is not None:
        try:
            h, w = asset.shape[:2]
            if mirror:
                base = np.ascontiguousarray(asset[:, ::-1])

                def mp(p):
                    return (float(w - 1 - p[0]), float(p[1]))
            else:
                base = asset

                def mp(p):
                    return (float(p[0]), float(p[1]))

            ankle = np.array(mp(an["ankle"]), dtype=np.float64)
            toe = np.array(mp(an["toe"]), dtype=np.float64)
            heel = np.array(mp(an["heel"]), dtype=np.float64)
            v = toe - heel
            info = {
                "asset": base,
                "ankle": ankle,
                "toe_ang": math.atan2(float(v[1]), float(v[0])),
                "width": max(1.0, float(an["width_at_ankle"])),
            }
        except Exception:
            info = None
    _CACHE[key] = info
    return info


def _draw_boots(img, st, boots, torso_alpha, protect=None):
    p = st.params
    if "hip_w" not in p:
        return
    shin_w = SHIN_WIDTH_FACTOR * float(p["hip_w"])
    for name, side_sign in (("legR", -1.0), ("legL", 1.0)):
        info = boots.get(name)
        if info is None:
            continue
        alpha = float(info["alpha"]) * torso_alpha
        geom = info["geom"]
        if alpha <= 0.004 or geom is None:
            continue
        ankle_p, knee_p = geom
        ankle_p = np.asarray(ankle_p, dtype=np.float64)
        non_up = bool(p.get("non_upright", False))
        shin = None
        if knee_p is not None:
            shin = _unit(ankle_p - np.asarray(knee_p, dtype=np.float64))
        if non_up and shin is None:
            # Never float a boot without the knee->ankle shin in a non-upright pose.
            continue
        if shin is not None and (non_up or abs(float(shin[0])) > 0.35 * max(abs(float(shin[1])), 1e-3)):
            # Toe/heel axis extends away from the knee along the shin direction.
            var = _boot_asset(False)
            if var is None:
                continue
            scale = shin_w / var["width"]
            target_ang = math.atan2(float(shin[1]), float(shin[0]))
        else:
            # Upright vertical shin: toe points outward from the torso centre line.
            sign = side_sign
            if "hip_mid" in p:
                sign = 1.0 if float(ankle_p[0]) >= float(p["hip_mid"][0]) else -1.0
            want_mirror = sign < 0.0
            var = _boot_asset(want_mirror)
            if var is None:
                continue
            scale = shin_w / var["width"]
            target_ang = math.pi if want_mirror else 0.0
        dtheta = target_ang - var["toe_ang"]
        c, sn = math.cos(dtheta) * scale, math.sin(dtheta) * scale
        R = np.array([[c, -sn], [sn, c]], dtype=np.float64)
        t = ankle_p - R @ var["ankle"]
        M = np.eye(3, dtype=np.float64)
        M[:2, :2] = R
        M[:2, 2] = t
        _warp_composite(img, var["asset"], M, protect=protect, fade=alpha)


def _draw_legs(img, st, legs, torso_alpha, protect=None):
    p = st.params
    if "hip_w" not in p:
        return
    hip_w = float(p["hip_w"])
    thigh_w = THIGH_WIDTH_FACTOR * hip_w
    shin_w = SHIN_WIDTH_FACTOR * hip_w
    for name, mirror in (("legR", False), ("legL", True)):
        info = legs.get(name)
        if info is None:
            continue
        var = _leg_asset(mirror)
        if var is None:
            continue
        a_up = float(info["up_alpha"]) * torso_alpha
        a_lo = float(info["lo_alpha"]) * torso_alpha
        if a_up > 0.004 and info["up_geom"] is not None:
            H_p, K_p = info["up_geom"]
            M1 = _segment_affine(var["H"], var["K"], var["wH"], H_p, K_p, thigh_w / max(1e-3, var["wH"]))
            if M1 is not None:
                _warp_composite(img, var["seg1"], M1, protect=protect, fade=a_up)
        if a_lo > 0.004 and info["lo_geom"] is not None:
            _H_p, K_p, A_p = info["lo_geom"]
            M2 = _segment_affine(var["K"], var["A"], var["wK"], K_p, A_p, shin_w / max(1e-3, var["wK"]))
            if M2 is not None:
                _warp_composite(img, var["seg2"], M2, protect=protect, fade=a_lo)


def _draw_belt(img, jacket, st, alpha, protect=None, buckle=True):
    if alpha <= 0.004 or jacket is None:
        return
    left_bot = np.asarray(jacket["belt_a"], dtype=np.float64)
    right_bot = np.asarray(jacket["belt_b"], dtype=np.float64)
    edge = right_bot - left_bot
    L = float(np.hypot(edge[0], edge[1]))
    if L < 8.0:
        return
    ex = edge / L
    nv = np.array([-ex[1], ex[0]], dtype=np.float64)
    body_up = _unit(np.asarray(st.params.get("body_up", [0.0, -1.0]), dtype=np.float64))
    if body_up is None:
        body_up = np.array([0.0, -1.0], dtype=np.float64)
    if float(np.dot(nv, -body_up)) < 0.0:
        nv = -nv
    sw_eff = float(st.params.get("sw_eff", 60.0))
    h_b = max(4.0, BELT_HEIGHT_FACTOR * sw_eff)
    ext = 0.035 * L
    pL = left_bot - ex * ext
    pR = right_bot + ex * ext
    half = 0.5 * h_b
    band = np.array([pL - nv * half, pR - nv * half, pR + nv * half, pL + nv * half], dtype=np.float64)
    mid = 0.5 * (left_bot + right_bot)
    # Square buckle in the middle, slightly taller than the band.
    b_half = 0.58 * h_b
    bk = np.array(
        [
            mid - ex * b_half - nv * b_half,
            mid + ex * b_half - nv * b_half,
            mid + ex * b_half + nv * b_half,
            mid - ex * b_half + nv * b_half,
        ],
        dtype=np.float64,
    )
    all_pts = np.vstack([band, bk])
    ol = max(1.4, 0.055 * h_b)
    outer_band = band.mean(axis=0) + (band - band.mean(axis=0)) * (1.0 + 2.0 * ol / max(h_b, 1e-3))
    all_pts = np.vstack([all_pts, outer_band])
    x0 = int(math.floor(float(all_pts[:, 0].min()))) - 3
    y0 = int(math.floor(float(all_pts[:, 1].min()))) - 3
    x1 = int(math.ceil(float(all_pts[:, 0].max()))) + 3
    y1 = int(math.ceil(float(all_pts[:, 1].max()))) + 3
    Wc, Hc = x1 - x0, y1 - y0
    if Wc < 2 or Hc < 2:
        return
    c = np.zeros((Hc, Wc, 4), dtype=np.uint8)
    off = np.array([float(x0), float(y0)], dtype=np.float64)

    def Q(arr):
        return np.round(np.asarray(arr, dtype=np.float64) - off).astype(np.int32)

    # band with a thin dark outline and a subtle top highlight
    cv2.fillPoly(c, [Q(outer_band)], (14, 14, 18, 255), cv2.LINE_AA)
    cv2.fillPoly(c, [Q(band)], (26, 26, 32, 255), cv2.LINE_AA)
    hi = np.array([pL, pR]) + nv * (-half + h_b * 0.30)
    cv2.line(c, tuple(Q(hi[0])), tuple(Q(hi[1])), (52, 52, 60, 255),
             max(1, int(round(0.10 * h_b))), cv2.LINE_AA)
    if buckle:
        # buckle: dark gold edge, two-tone gold face, dark inset hole, gold prong
        cv2.fillPoly(c, [Q(bk)], GOLD_EDGE + (255,), cv2.LINE_AA)
        inset = b_half - 0.5 * ol
        corn = lambda r: np.array(
            [
                mid - ex * r - nv * r,
                mid + ex * r - nv * r,
                mid + ex * r + nv * r,
                mid - ex * r + nv * r,
            ],
            dtype=np.float64,
        )
        bk_in = corn(inset)
        cv2.fillPoly(c, [Q(bk_in)], GOLD_DARK + (255,), cv2.LINE_AA)
        # upper 62% of the buckle face in bright gold
        top_a = 0.5 * (bk_in[0] + bk_in[3])
        top_b = 0.5 * (bk_in[1] + bk_in[2])
        split_a = top_a + (bk_in[3] - top_a) * 0.62
        split_b = top_b + (bk_in[2] - top_b) * 0.62
        cv2.fillPoly(c, [Q(np.array([bk_in[0], bk_in[1], split_b, split_a]))], GOLD_BRIGHT + (255,), cv2.LINE_AA)
        hole = 0.42 * inset
        cv2.fillPoly(c, [Q(corn(hole))], GOLD_EDGE + (255,), cv2.LINE_AA)
        hole_in = 0.24 * inset
        cv2.fillPoly(c, [Q(corn(hole_in))], GOLD_BRIGHT + (255,), cv2.LINE_AA)
        # re-apply the thin dark edge around the buckle so the gold reads as framed
        cv2.polylines(c, [Q(bk)], True, GOLD_EDGE + (255,), max(1, int(round(0.06 * h_b))), cv2.LINE_AA)
    _composite_rgba(img, c, x0, y0, protect=protect, fade=alpha)


# --------------------------------------------------------------------------- public: outfit
def draw_outfit(img, person, scale=1.0, now=None, draw_scarf=False, draw_legs=True,
                back_view=False):
    """Draw jacket, sleeves and hat for one person onto img (in place).
    Sticker style drops the scarf by default; callers may pass draw_legs=False
    and back_view=True (plain back jacket, no buckle).

    Derived drawing parameters are smoothed per track (alpha ~0.25 at 20 fps,
    size changes capped at +/-8% per frame). Lost parts are held for 0.6 s and
    fade out over 0.3 s; appearing parts fade in over 0.2 s. `now` is seconds
    (time.perf_counter clock); omit to use the current time."""
    sx, sy = _scales(scale)
    kp = np.asarray(person.keypoints, dtype=np.float32) * np.array([sx, sy], dtype=np.float32)
    sc = person.scores
    now = time.perf_counter() if now is None else float(now)
    st = getattr(person, "outfit_state", None)
    if not isinstance(st, _OutfitState):
        st = _OutfitState()
        person.outfit_state = st
    if st.t_last is None:
        dt = FIRST_DT
    else:
        dt = min(max(now - st.t_last, 0.0), 0.5)
    st.t_last = now
    seed = 1009 * int(getattr(person, "track_id", 0)) + 17

    obs = _extract_and_smooth(kp, sc, person, st, sx, sy, dt)
    gate = bool(st.params.get("pose_gate", False))
    non_up = bool(st.params.get("non_upright", False))
    thr = GATE_CONF if gate else SCORE_MIN

    def score_ok(idx, t=thr):
        return idx < len(sc) and float(sc[idx]) > t

    raw_head = _head_info(kp, sc, person, sx, sy,
                          body_up=st.params.get("body_up"),
                          body_right=st.params.get("body_right"))
    face = _face_ellipse(kp, sc, raw_head,
                         body_up=st.params.get("body_up"),
                         body_right=st.params.get("body_right"))
    protect = _face_protect(img.shape, face)

    face_conf = any(score_ok(i) for i in range(5))
    head_sh_conf = score_ok(5) and score_ok(6)
    head_present = obs["head_present"] and (not gate or face_conf or (st.head_fallback and head_sh_conf))
    alpha_head = _touch_part_gated(st.part("head"), head_present, now, dt, quick_fade=gate)
    st.last_head_alpha = alpha_head
    torso_conf = (score_ok(5) and score_ok(6) and score_ok(11) and score_ok(12)) if gate else True
    torso_present = obs["torso_present"] and torso_conf
    alpha_torso = _touch_part_gated(st.part("torso"), torso_present, now, dt, quick_fade=gate)

    arm_defs = (
        ("armR", 6, 8, 10, False),   # wearer's right arm, unmirrored art
        ("armL", 5, 7, 9, True),     # wearer's left arm, mirrored art
    )
    arms_geom = {}
    for name, si, ei, wi, mirror in arm_defs:
        present = score_ok(si) and score_ok(ei) and score_ok(wi)
        part = st.part(name)
        alpha = _touch_part_gated(part, present, now, dt, quick_fade=gate)
        if present:
            part.geom = (
                np.array(_pt(kp, si), dtype=np.float64),
                np.array(_pt(kp, ei), dtype=np.float64),
                np.array(_pt(kp, wi), dtype=np.float64),
            )
        arms_geom[name] = (alpha, part.geom, ei, mirror)

    # Legs and boots: upper leg needs hip + knee; lower leg and boot need the ankle.
    # In a gated (non-upright / inconsistent) pose every leg part needs confident
    # hip+knee+ankle (>0.5), so low-score legs never get pants or floating boots.
    leg_defs = (
        ("legR", 12, 14, 16, False),
        ("legL", 11, 13, 15, True),
    )
    legs = {}
    boots = {}
    for name, hi_idx, ki_idx, ai_idx, _mirror in leg_defs:
        if gate:
            up_present = score_ok(hi_idx) and score_ok(ki_idx) and score_ok(ai_idx)
            lo_present = up_present
            boot_present = lo_present
        else:
            up_present = _valid(sc, hi_idx) and _valid(sc, ki_idx)
            lo_present = up_present and _valid(sc, ai_idx)
            boot_present = _valid(sc, ai_idx)
        up_part = st.part(name + "_up")
        lo_part = st.part(name + "_lo")
        a_up = _touch_part_gated(up_part, up_present, now, dt, quick_fade=gate)
        a_lo = _touch_part_gated(lo_part, lo_present, now, dt, quick_fade=gate)
        if up_present:
            up_part.geom = (
                np.array(_pt(kp, hi_idx), dtype=np.float64),
                np.array(_pt(kp, ki_idx), dtype=np.float64),
            )
        if lo_present:
            lo_part.geom = (
                np.array(_pt(kp, hi_idx), dtype=np.float64),
                np.array(_pt(kp, ki_idx), dtype=np.float64),
                np.array(_pt(kp, ai_idx), dtype=np.float64),
            )
        legs[name] = {
            "up_alpha": a_up,
            "up_geom": up_part.geom,
            "lo_alpha": a_lo,
            "lo_geom": lo_part.geom,
        }
        boot_part = st.part(name + "_boot")
        a_boot = _touch_part_gated(boot_part, boot_present, now, dt, quick_fade=gate)
        if boot_present:
            ankle_p = np.array(_pt(kp, ai_idx), dtype=np.float64)
            if score_ok(ki_idx):
                knee_p = np.array(_pt(kp, ki_idx), dtype=np.float64)
            elif boot_part.geom is not None and not non_up:
                knee_p = boot_part.geom[1]
            else:
                knee_p = None
            boot_part.geom = (ankle_p, knee_p)
        boots[name] = {"alpha": a_boot, "geom": boot_part.geom}

    w_prof = float(st.params.get("profile_w", 0.0))
    side = 1 if st.nose_side >= 0 else -1
    near_name = "armR" if side > 0 else "armL"

    head = _head_from_state(st) if alpha_head > 0.0 else None
    if alpha_torso > 0.004:
        # Legs and boots first, behind the jacket (boots under the trouser cuffs).
        if draw_legs:
            _draw_boots(img, st, boots, alpha_torso, protect=protect)
            _draw_legs(img, st, legs, alpha_torso, protect=protect)
        jacket = _draw_jacket_state(img, st, seed, alpha_torso, head, protect=protect,
                                    back_view=back_view)
        if jacket is not None:
            if not gate:
                _draw_belt(img, jacket, st, alpha_torso, protect=protect,
                           buckle=not back_view)
                if draw_scarf:
                    _draw_scarf_state(img, st, head, seed + 1, alpha_torso, protect=protect)
            poly = jacket["quad"].reshape(-1, 1, 2)
            arms = []
            for name, si, ei, wi, mirror in arm_defs:
                alpha_arm, geom, e_idx, mir = arms_geom[name]
                if geom is None or alpha_arm <= 0.004:
                    continue
                far = name != near_name
                if w_prof > 0.5 and far and float(sc[e_idx]) <= 0.5:
                    continue
                S_p, E_p, W_p = geom
                over = cv2.pointPolygonTest(poly, (float(W_p[0]), float(W_p[1])), False) >= 0.0
                width_key = "sleeve_w_l" if name == "armL" else "sleeve_w_r"
                width = st.params.get(
                    width_key, SLEEVE_WIDTH_FACTOR * float(st.params.get("sw_eff", 40.0))
                )
                arms.append(
                    {
                        "alpha": alpha_arm * alpha_torso,
                        "S": S_p,
                        "E": E_p,
                        "W": W_p,
                        "mirror": mir,
                        "width": width,
                        "over_torso": over,
                    }
                )
            _draw_sleeves(img, arms, seed + 2, protect=protect)
    _draw_hat(img, head, seed + 3, protect=protect, alpha=alpha_head)


# --------------------------------------------------------------------------- public: name tag
def _round_rect_mask(h, w, x1, y1, x2, y2, r):
    m = np.zeros((h, w), dtype=np.uint8)
    _round_rect_into(m, x1, y1, x2, y2, r)
    return m


def _round_rect_into(m, x1, y1, x2, y2, r):
    x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
    r = int(max(0, min(r, (x2 - x1) // 2, (y2 - y1) // 2)))
    if x2 <= x1 or y2 <= y1:
        return
    cv2.rectangle(m, (x1 + r, y1), (x2 - r, y2), 255, -1, cv2.LINE_AA)
    cv2.rectangle(m, (x1, y1 + r), (x2, y2 - r), 255, -1, cv2.LINE_AA)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(m, (cx, cy), r, 255, -1, cv2.LINE_AA)


def name_tag(img, person, text, scale=1.0):
    """Draw a rounded green name pill with a soft shadow above the person's hat."""
    if not text:
        return
    sx, sy = _scales(scale)
    kp = np.asarray(person.keypoints, dtype=np.float32) * np.array([sx, sy], dtype=np.float32)
    sc = person.scores
    st = getattr(person, "outfit_state", None)
    if isinstance(st, _OutfitState) and st.last_head_alpha <= 0.004:
        return
    mt = getattr(person, "mascot_tag", None)
    mascot_gap = None
    if mt is not None:
        # Mascot style: sit above the rendered mascot head (top of its art).
        cx, hat_top_y, hw = float(mt[0]), float(mt[1]), max(8.0, float(mt[2]))
        mascot_gap = max(14.0, 0.11 * hw)
    else:
        head = _head_from_state(st) if isinstance(st, _OutfitState) else None
        if head is None:
            head = _head_info(kp, sc, person, sx, sy)
        if head is None:
            return
        cx, cy, hw, _ang = head
        hat_top_y = cy - _hat_top_factor() * hw
    H, W = img.shape[:2]

    font = cv2.FONT_HERSHEY_DUPLEX
    fs = float(np.clip(hw / 155.0, 0.46, 1.60))
    thick = max(1, int(round(fs * 2.0)))
    (tw, th), baseline = cv2.getTextSize(text, font, fs, thick)
    pad_x = max(9, int(round(hw * 0.10)))
    pad_y = max(5, int(round(hw * 0.046)))
    bw = tw + 2 * pad_x
    bh = th + baseline + 2 * pad_y
    radius = bh / 2.0

    # Sit above the rendered hat / mascot head top.
    gap = mascot_gap if mascot_gap is not None else max(3.0, 0.03 * hw)
    pill_x1 = cx - bw / 2.0
    pill_y1 = hat_top_y - gap - bh
    pill_x1 = max(4.0, min(float(W - bw - 4), pill_x1))
    pill_y1 = max(4.0, min(float(H - bh - 4), pill_y1))
    px, py = int(round(pill_x1)), int(round(pill_y1))

    S = 2
    margin = max(8, int(round(bh * 0.42)))
    ox, oy = px - margin, py - margin
    rw = bw + 2 * margin
    rh = bh + 2 * margin + max(2, int(round(bh * 0.10)))
    big = np.zeros((rh * S, rw * S, 4), dtype=np.uint8)
    dx, dy = margin * S, margin * S

    # green gradient pill (2x supersampled)
    pm = _round_rect_mask(rh * S, rw * S, dx, dy, dx + bw * S, dy + bh * S, radius * S)
    ys = np.linspace(0.0, 1.0, bh * S, dtype=np.float32)[:, None]
    top = np.array(TAG_GREEN_TOP, dtype=np.float32)
    bot = np.array(TAG_GREEN_BOT, dtype=np.float32)
    grad = top[None, :] * (1.0 - ys) + bot[None, :] * ys
    big[dy:dy + bh * S, :, :3] = np.broadcast_to(grad[:, None, :], (bh * S, rw * S, 3)).astype(np.uint8)
    big[..., 3] = pm

    # subtle top highlight inside the pill
    hl_y = dy + max(2, int(bh * 0.15 * S))
    cv2.line(big, (dx + int(radius * S * 0.8), hl_y), (dx + bw * S - int(radius * S * 0.8), hl_y),
             (150, 232, 135, 255), max(1, S - 1), cv2.LINE_AA)

    # text with a tiny dark offset for legibility
    tx = dx + pad_x * S
    ty = dy + pad_y * S + th * S
    cv2.putText(big, text, (tx, ty + max(1, S)), font, fs * S, (10, 58, 16, 255), thick, cv2.LINE_AA)
    cv2.putText(big, text, (tx, ty), font, fs * S, (255, 255, 255, 255), thick, cv2.LINE_AA)
    small = cv2.resize(big, (rw, rh), interpolation=cv2.INTER_AREA)

    # soft shadow, blurred at 1x and composited onto img first
    sh_off = max(2, int(round(bh * 0.10)))
    sm = np.zeros((rh, rw), dtype=np.uint8)
    _round_rect_into(sm, margin, margin + sh_off, margin + bw, margin + sh_off + bh, radius)
    sm = cv2.GaussianBlur(sm, (0, 0), max(1.3, bh * 0.11))
    _darken_mask(img, sm, 0.40, ox, oy)
    _composite_rgba(img, small, ox, oy)
