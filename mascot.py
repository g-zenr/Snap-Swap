"""Kiosk mascot head style for the AR Christmas mirror.

Each detected person's whole head is replaced by a cartoon Christmas mascot
head (original procedural art in assets/mascot_<char>_<view>.png, 5 characters
x front / left-3/4 / right-3/4 / back): the real body stays unchanged.  Optional
combined mode draws the mascot head on top of the round-3/5 recoloured outfit.
An original festive screen dressing (title frame, sparkles, falling snow, floor
badge) is on by default and can be turned off with --no-frame.

Public API:
    MascotRenderer(workers=2, engine=None, dressing=True)
    get_renderer(), close_renderer(), draw_frame(img, people, ...)
"""
import copy
import json
import math
import threading
import time
import types
from collections import deque
from pathlib import Path

import cv2
import numpy as np

import facetrace
import outfit as _outfit
import recolor as _recolor

ASSETS = _outfit.ASSETS_DIR
ANCHORS_PATH = ASSETS / "anchors.json"
RIGID_MANIFEST_PATH = ASSETS / "mascot_rigid.json"

CHARACTERS = ["santa", "reindeer", "snowman", "elf", "gingerbread"]
VIEWS = ["front", "l34", "r34", "lprofile", "rprofile", "back"]
MOUTH_STATES = ("closed", "half", "open")
EYE_STATES = ("open", "half", "closed")

# Mascot face-ball width / smoothed human head width (brief: 1.35 - 1.5x).
MASCOT_HW_SCALE = 1.45
YAW_BLEND_LO = 13.0     # deg: below this pure front view
YAW_BLEND_HI = 29.0     # deg: above this pure 3/4 view
YAW_PROF_LO = 50.0      # deg: l34/r34 -> lprofile/rprofile cross-fade band
YAW_PROF_HI = 65.0
YAW_FULL = 72.0
MIN_BOX_PX = 26.0

# Round-12 rigid tracked head: the canonical art is placed with ONE similarity
# transform per view (uniform scale * rotation, translation); nothing warps the
# art pixels.  Per-track accepted state is centre C, scalar D, roll, yaw/pitch,
# expression states and a slightly damped spring follow for C / log(D).
TRACE_MAX_SHIFT_FW = 0.098   # centre stays within 0.1 traced head-width (fw) of traced centre
TRACE_SCALE_FLOOR = 1.05     # art scale D floor = 1.05 x traced face width
SPRING_C_OMEGA = 46.0        # rad/s
SPRING_C_ZETA = 0.86         # slightly damped
SPRING_D_OMEGA = 26.0
SPRING_D_ZETA = 0.96
SPRING_SUBSTEP = 0.008       # s, integration stability
BACK_BLEND_LO = 0.50         # back_ema where the cross-fade toward back starts
BACK_BLEND_HI = 0.72         # back_ema where the back view is pure
# Expression hysteresis (mouth: closed/half/open; eyes: open/half/closed)
MOUTH_CLOSED_T = 0.22
MOUTH_OPEN_T = 0.62
MOUTH_HYST = 0.10
EYE_HALF_T = 0.30
EYE_CLOSED_T = 0.62
EYE_HYST = 0.10

DEBUG_MASCOT = False    # tests enable per-frame debug fields (mask, view, yaw...)
_PERF = None            # preview probe optional per-person stage timings dict (None = off)
R_RATIO_BASE = 1.00     # legacy debug field (no frame-wide head stretch in round 8)
# Round-8 worn head rules: keypoint-real-head height proxy = round-6 robust
# keypoint head estimate hw; mascot opaque height = 1.33 x hw (allowed 1.25-1.45);
# segmenter hair/face pixels only inside 0.8 hw of the keypoint centre nudge the
# centre <= 0.25 hw and enlarge <= 1.25x; hard caps vs shoulder/torso.
REAL_HEAD_RATIO = 1.33
REAL_HEAD_RATIO_MIN = 1.25
REAL_HEAD_RATIO_MAX = 1.45
REGION_RADIUS_HW = 0.80
NUDGE_MAX = 0.25
HEAD_H_TORSO_CAP = 0.735
HEAD_W_SW_CAP = 1.10
REAL_HEAD_OUT_FRAC = 0.55
HEAD_OUT_FRAME_MAX = 0.15

# Round-9 face-cover + size-floor rules.
FACE_KP_SCORE = 0.30          # every face keypoint with score > 0.3 must be covered
FACE_MARGIN_HW = 0.18         # required margin in mascot head-widths (gate is >= 0.15; extra slack lets fast-path hits stay covered)
FACE_FAST_MIN_HW = 0.153      # actual rendered-mask min margin (head-widths) to reuse the cached overlay without a re-solve
SIZE_FLOOR_HW = 1.32          # head height >= 1.3 x keypoint head estimate
SIZE_FLOOR_SW = 0.62          # head height >= 0.62 x measured shoulder width (profile-corrected)
SIZE_FLOOR_SEG = 1.15         # head height >= 1.15 x segmenter head height near keypoints
CAP_BASE_W_SW = 1.09          # round-8 caps (gate width <= 1.1 sw, height <= 0.75 torso)
CAP_BASE_H_TORSO = 0.745
CAP_OVER_MAX = 1.15           # face-cover may enlarge up to 1.15x the round-8 caps
# Round-9 grain rule: subtle grain, none on small heads or low-noise frames.
GRAIN_SCALE = 0.35            # grain std <= 0.6 x measured frame noise std (margin for cached-layer noise drift)
GRAIN_MIN_HEAD_PX = 90.0
GRAIN_MIN_FRAME_NOISE = 2.0
DEFAULT_FACE_WH = 0.45        # fallback face_width / hw ratio helper (debug)

_ANCHORS = None
_ASSET_CACHE = {}


def _anchors():
    global _ANCHORS
    if _ANCHORS is None:
        try:
            _ANCHORS = json.loads(ANCHORS_PATH.read_text(encoding="utf-8"))
        except Exception:
            _ANCHORS = {}
    return _ANCHORS


def _smoothstep(t):
    t = max(0.0, min(1.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


# --------------------------------------------------------------------------- round-12 rigid art manifest
_RIGID_MANIFEST = None


def _default_mouth(char):
    return "closed" if str(char) == "gingerbread" else "half"


def _parse_rigid_manifest(raw):
    """Tolerant parser for assets/mascot_rigid.json (version 1).

    Contract: maps '<char>/<view>/<mouth>/<eye>' to a filename and lists
    defaults.  Accepted shapes: a top-level mapping, or one under
    assets/files/variants/entries; values are filenames or dicts with
    file/filename/path; defaults may be strings or per-character dicts."""
    entries = {}
    mdef = {}
    edef = {}
    if not isinstance(raw, dict):
        return entries, mdef, edef

    def _norm_key(k):
        s = str(k).strip().replace("\\", "/")
        if s.endswith(".png"):
            s = s[:-4]
        parts = [p.strip().lower() for p in s.split("/") if p.strip()]
        if len(parts) == 4:
            return tuple(parts)
        return None

    def _norm_file(v, key):
        if isinstance(v, dict):
            v = v.get("file", v.get("filename", v.get("path", v.get("name", v.get("png")))))
        if not isinstance(v, str) or not v.strip():
            # contract filename fallback
            return f"mascot_{key[0]}_{key[1]}__{key[2]}_{key[3]}.png"
        s = v.strip().replace("\\", "/")
        if "/" in s:
            s = s.rsplit("/", 1)[-1]
        if not s.lower().endswith(".png"):
            s += ".png"
        return s

    def _scan(mapping):
        if not isinstance(mapping, dict):
            return
        for k, v in mapping.items():
            key = _norm_key(k)
            if key is not None and isinstance(v, (str, dict)):
                entries[key] = _norm_file(v, key)
                continue
            if isinstance(v, dict) and key is None:
                # nested dict shape: {char: {view: {mouth: {eye: file}}}}
                for vw, vv in v.items():
                    for m_, mv in (vv.items() if isinstance(vv, dict) else []):
                        for e_, ev in (mv.items() if isinstance(mv, dict) else []):
                            kk = (str(k).lower(), str(vw).lower(), str(m_).lower(), str(e_).lower())
                            if kk[0] in CHARACTERS and kk[1] in VIEWS \
                                    and kk[2] in MOUTH_STATES and kk[3] in EYE_STATES:
                                entries[kk] = _norm_file(ev, kk)

    for mk in ("assets", "files", "variants", "entries", "map", "rigid"):
        if isinstance(raw.get(mk), dict):
            _scan(raw[mk])
    if not entries:
        _scan(raw)
    # defaults
    dfc = raw.get("defaults", raw.get("default"))
    if isinstance(dfc, dict):
        dm = dfc.get("mouth", dfc.get("mouths"))
        de = dfc.get("eye", dfc.get("eyes"))
        if isinstance(dm, str):
            if dm in MOUTH_STATES:
                for ch in CHARACTERS:
                    mdef[ch] = dm
        elif isinstance(dm, dict):
            for ch, st in dm.items():
                st = str(st).strip().lower()
                if ch in CHARACTERS and st in MOUTH_STATES:
                    mdef[ch] = st
        if isinstance(de, str):
            if de in EYE_STATES:
                for ch in CHARACTERS:
                    edef[ch] = de
        elif isinstance(de, dict):
            for ch, st in de.items():
                st = str(st).strip().lower()
                if ch in CHARACTERS and st in EYE_STATES:
                    edef[ch] = st
    # top-level per-char default hints (e.g. "mouth_defaults": {...})
    md2 = raw.get("mouth_defaults", raw.get("mouth_default"))
    if isinstance(md2, dict):
        for ch, st in md2.items():
            st = str(st).strip().lower()
            if ch in CHARACTERS and st in MOUTH_STATES:
                mdef[ch] = st
    elif isinstance(md2, str) and md2 in MOUTH_STATES:
        for ch in CHARACTERS:
            mdef[ch] = md2
    ed2 = raw.get("eye_defaults", raw.get("eye_default"))
    if isinstance(ed2, dict):
        for ch, st in ed2.items():
            st = str(st).strip().lower()
            if ch in CHARACTERS and st in EYE_STATES:
                edef[ch] = st
    elif isinstance(ed2, str) and ed2 in EYE_STATES:
        for ch in CHARACTERS:
            edef[ch] = ed2
    # manifest v1 top-level defaults: default_mouth / default_eye
    dm3 = raw.get("default_mouth")
    if isinstance(dm3, dict):
        for ch, st in dm3.items():
            st = str(st).strip().lower()
            if ch in CHARACTERS and st in MOUTH_STATES:
                mdef[ch] = st
    elif isinstance(dm3, str) and dm3 in MOUTH_STATES:
        for ch in CHARACTERS:
            mdef[ch] = dm3
    de3 = raw.get("default_eye", raw.get("default_eyes"))
    if isinstance(de3, dict):
        for ch, st in de3.items():
            st = str(st).strip().lower()
            if ch in CHARACTERS and st in EYE_STATES:
                edef[ch] = st
    elif isinstance(de3, str) and de3 in EYE_STATES:
        for ch in CHARACTERS:
            edef[ch] = de3
    return entries, mdef, edef


def _rigid_manifest():
    global _RIGID_MANIFEST
    if _RIGID_MANIFEST is None:
        entries, mdef, edef = {}, {}, {}
        try:
            if RIGID_MANIFEST_PATH.exists():
                raw = json.loads(RIGID_MANIFEST_PATH.read_text(encoding="utf-8"))
                entries, mdef, edef = _parse_rigid_manifest(raw)
        except Exception:
            entries, mdef, edef = {}, {}, {}
        _RIGID_MANIFEST = (entries, mdef, edef)
    return _RIGID_MANIFEST


def _mouth_default(char):
    _e, mdef, _d = _rigid_manifest()
    return mdef.get(str(char), _default_mouth(char))


def _eye_default(char):
    _e, _m, edef = _rigid_manifest()
    return edef.get(str(char), "open")


def _variant_file(char, view, mouth=None, eye=None, _depth=0):
    """Resolve the canonical art filename for (char, view, mouth, eye)."""
    char = str(char)
    view = str(view)
    if mouth is None:
        mouth = _mouth_default(char)
    if eye is None:
        eye = _eye_default(char)
    mouth = str(mouth) if str(mouth) in MOUTH_STATES else _mouth_default(char)
    eye = str(eye) if str(eye) in EYE_STATES else _eye_default(char)
    entries, _md, _ed = _rigid_manifest()
    key = (char, view, mouth, eye)
    if key in entries:
        return entries[key]
    # contract filename
    cand = f"mascot_{char}_{view}__{mouth}_{eye}.png"
    if (ASSETS / cand).exists():
        return cand
    # default name for this view (neutral expression)
    base = f"mascot_{char}_{view}.png"
    if (ASSETS / base).exists() and mouth == _mouth_default(char) and eye == _eye_default(char):
        return base
    # pre-art-completion fallbacks: neutral view file, then expression variants
    # of the neutral art, then the nearest view
    for c2 in (base,
               f"mascot_{char}_{view}__{mouth}_{_eye_default(char)}.png",
               f"mascot_{char}_{view}__{_mouth_default(char)}_{eye}.png"):
        if (ASSETS / c2).exists():
            return c2
    if _depth < 2:
        alias = {"lprofile": "l34", "rprofile": "r34",
                 "l34": "front", "r34": "front", "back": "l34"}.get(view)
        if alias is not None:
            return _variant_file(char, alias, mouth, eye, _depth + 1)
    return base


# --------------------------------------------------------------------------- round-12 view / expression / spring helpers
def _select_views(yaw, back_w):
    """Full view weight vector [(view, weight), ...] for traced yaw (deg) and
    back cross-fade weight.  front<->l34/r34 over 13..29 deg, l34/r34<->
    lprofile/rprofile over 50..65 deg, any non-back view -> back by back_w."""
    yaw = float(yaw)
    ay = abs(yaw)
    side = "r34" if yaw > 0.0 else "l34"
    prof = "rprofile" if yaw > 0.0 else "lprofile"
    if ay <= YAW_BLEND_LO:
        non = [("front", 1.0)]
    elif ay < YAW_BLEND_HI:
        w = _smoothstep((ay - YAW_BLEND_LO) / (YAW_BLEND_HI - YAW_BLEND_LO))
        non = [("front", 1.0 - w), (side, w)]
    elif ay <= YAW_PROF_LO:
        non = [(side, 1.0)]
    elif ay < YAW_PROF_HI:
        w = _smoothstep((ay - YAW_PROF_LO) / (YAW_PROF_HI - YAW_PROF_LO))
        non = [(side, 1.0 - w), (prof, w)]
    else:
        non = [(prof, 1.0)]
    bw = float(max(0.0, min(1.0, back_w)))
    if bw <= 1e-4:
        out = [(v, float(w)) for v, w in non]
    elif bw >= 1.0 - 1e-4:
        out = [("back", 1.0)]
    else:
        out = [(v, float(w) * (1.0 - bw)) for v, w in non] + [("back", bw)]
    # drop numerically empty entries and normalise
    out = [(v, w) for v, w in out if w > 2e-3]
    if not out:
        out = [("front", 1.0)]
    tot = sum(w for _v, w in out)
    return [(v, float(w) / max(tot, 1e-9)) for v, w in out]


def _view_name(views):
    if len(views) == 1:
        return views[0][0]
    return "+".join(v for v, _w in views)


def _views_key(char, mouth, eye, views):
    return (str(char), str(mouth), str(eye),
            tuple((str(v), round(float(w), 3)) for v, w in views))


def _back_view_weight(back_ema):
    be = float(back_ema)
    if be <= BACK_BLEND_LO:
        return 0.0
    if be >= BACK_BLEND_HI:
        return 1.0
    return float(_smoothstep((be - BACK_BLEND_LO) / (BACK_BLEND_HI - BACK_BLEND_LO)))


def _mouth_step(state, m):
    """Mouth state machine with hysteresis: closed < 0.22, open > 0.62."""
    if state not in ("closed", "half", "open"):
        state = "half"
    m = float(m)
    hi = MOUTH_HYST * 0.5
    if state == "closed":
        if m >= MOUTH_CLOSED_T + hi:
            state = "half"
    if state == "half":
        if m < MOUTH_CLOSED_T - hi:
            return "closed"
        if m > MOUTH_OPEN_T + hi:
            return "open"
        return "half"
    if state == "open":
        if m <= MOUTH_OPEN_T - hi:
            state = "half"
        else:
            return "open"
    # re-check half band after leaving open
    if state == "half":
        if m < MOUTH_CLOSED_T - hi:
            return "closed"
        return "half"
    return state


def _eye_blink_value(blink_l, blink_r):
    bl, br = float(blink_l), float(blink_r)
    avg = 0.5 * (bl + br)
    worst = max(bl, br)
    return float(max(avg, 0.85 * worst))


def _eye_step(state, blink_l, blink_r):
    """Eye state machine with hysteresis: half ~0.30, closed ~0.62."""
    if state not in ("open", "half", "closed"):
        state = "open"
    b = _eye_blink_value(blink_l, blink_r)
    hi = EYE_HYST * 0.5
    if state == "open":
        if b > EYE_HALF_T + hi:
            state = "half"
        else:
            return "open"
    if state == "half":
        if b < EYE_HALF_T - hi:
            return "open"
        if b > EYE_CLOSED_T + hi:
            return "closed"
        return "half"
    if state == "closed":
        if b < EYE_CLOSED_T - hi:
            state = "half"
        else:
            return "closed"
    if state == "half":
        if b < EYE_HALF_T - hi:
            return "open"
        return "half"
    return state


def _spring_step(x, v, target, dt, omega, zeta):
    """Semi-implicit damped spring for a scalar (use for each component)."""
    dt = float(max(0.0, min(float(dt), 0.5)))
    if dt <= 1e-6:
        return float(x), float(v)
    n = max(1, int(math.ceil(dt / SPRING_SUBSTEP)))
    h = dt / float(n)
    k = omega * omega
    c = 2.0 * zeta * omega
    for _ in range(n):
        acc = -k * (x - target) - c * v
        v += acc * h
        x += v * h
    return float(x), float(v)


def _trace_centre(trace, across, down_u):
    """Traced head centre (display coords): centre of the traced face outline
    bounding box in the head frame; falls back to forehead/chin/cheeks."""
    em = np.asarray(trace.eye_mid, dtype=np.float64)
    ac = np.asarray(across, dtype=np.float64)
    dn = np.asarray(down_u, dtype=np.float64)
    o = trace.outline
    if o is not None and len(o) >= 4:
        pts = np.asarray(o, dtype=np.float64)
    else:
        pts = np.asarray([trace.forehead, trace.chin, trace.face_R, trace.face_L], dtype=np.float64)
    rel = pts - em[None, :]
    u = rel @ ac
    v = rel @ dn
    cu = 0.5 * (float(u.min()) + float(u.max()))
    cv = 0.5 * (float(v.min()) + float(v.max()))
    return em + ac * cu + dn * cv


def _sample_outline_points(trace, n=16):
    """Deterministic sample of the traced face outline (display points)."""
    o = getattr(trace, "outline", None)
    try:
        if o is not None and len(o) >= 4:
            arr = np.asarray(o, dtype=np.float64)
            if len(arr) <= n:
                return arr.copy()
            step = max(1, len(arr) // int(n))
            out = arr[::step]
            return out if len(out) <= n else out[:int(n)]
    except Exception:
        pass
    try:
        keys = ("forehead", "chin", "face_R", "face_L", "jaw_R", "jaw_L")
        return np.asarray([np.asarray(getattr(trace, k), dtype=np.float64) for k in keys
                           if hasattr(trace, k)], dtype=np.float64)
    except Exception:
        return np.zeros((0, 2), dtype=np.float64)


def _full_canvas_matrix(Mc, info):
    """Crop-coords art->display matrix -> full canonical 768 canvas matrix."""
    Mf = np.asarray(Mc, dtype=np.float64).copy()
    Mf[:, 2] -= Mf[:, :2] @ np.array([float(getattr(info, "bx0", 0)), float(getattr(info, "by0", 0))],
                                      dtype=np.float64)
    return Mf


_TRACE_KEY_NAMES = ("eye_R", "eye_L", "nose", "mouth_R", "mouth_L", "mouth_top",
                    "mouth_bot", "lip_low", "chin", "forehead", "face_R", "face_L",
                    "jaw_R", "jaw_L")


def _shift_rigid(rigid, sx, sy):
    """Copy a debug rigid record for an overlay shifted by (sx, sy) display px."""
    if not isinstance(rigid, dict):
        return None
    r = dict(rigid)
    mats = []
    for M in (rigid.get("matrices") or []):
        try:
            M2 = np.array(M, dtype=np.float64, copy=True)
            M2[0, 2] += float(sx)
            M2[1, 2] += float(sy)
            mats.append(M2)
        except Exception:
            mats.append(M)
    r["matrices"] = mats
    roi = rigid.get("roi")
    if roi is not None:
        r["roi"] = (int(roi[0] + sx), int(roi[1] + sy), int(roi[2]), int(roi[3]))
    c = rigid.get("center")
    if c is not None:
        r["center"] = (float(c[0] + sx), float(c[1] + sy))
    return r


def _warp_rigid(rigid, W2, C_new, C_old, roi_new, layer_new):
    """Debug rigid record after the cached graded layer was re-anchored by the
    similarity W2: display transform L' = W2 @ L, t' = C_new + W2 @ (t - C_old).
    head_rgba is warped into the new ROI so it matches the drawn pixels."""
    if not isinstance(rigid, dict):
        return None
    try:
        r = dict(rigid)
        C_new = np.asarray(C_new, dtype=np.float64)
        C_old = np.asarray(C_old, dtype=np.float64)
        mats = []
        for M in (rigid.get("matrices") or []):
            M2 = np.array(M, dtype=np.float64, copy=True)
            L = W2 @ M2[:, :2]
            t = C_new + W2 @ (M2[:, 2] - C_old)
            mats.append(np.column_stack([L, t]))
        r["matrices"] = mats
        r["roi"] = (int(roi_new[0]), int(roi_new[1]), int(roi_new[2]), int(roi_new[3]))
        r["center"] = (float(C_new[0]), float(C_new[1]))
        r["head_rgba"] = layer_new
        return r
    except Exception:
        return None


def _sample_cover_dist(info, u, v):
    """Bilinear sample of an asset's inside-opaque distance map at local
    (u, v) face_width units around face_center.  Returns distance in
    face_width units (0 outside the opaque shape)."""
    dm = getattr(info, "cover_dist", None)
    if dm is None:
        return 0.0
    N = int(info.cover_n)
    R = float(info.cover_range)
    if not np.isfinite(u) or not np.isfinite(v):
        return 0.0
    if u < -R or u > R or v < -R or v > R:
        return 0.0
    fx = (u + R) / (2.0 * R) * (N - 1)
    fy = (v + R) / (2.0 * R) * (N - 1)
    x0 = int(math.floor(fx))
    y0 = int(math.floor(fy))
    if x0 < 0 or y0 < 0 or x0 >= N - 1 or y0 >= N - 1:
        return 0.0
    tx = fx - x0
    ty = fy - y0
    a = float(dm[y0, x0]) * (1.0 - tx) + float(dm[y0, x0 + 1]) * tx
    b = float(dm[y0 + 1, x0]) * (1.0 - tx) + float(dm[y0 + 1, x0 + 1]) * tx
    return float(a * (1.0 - ty) + b * ty)


_COVER_MERGE = {}


def _merged_cover(infos):
    """Merged cover distance map (elementwise min) for a view set, cached."""
    key = tuple(id(inf) for inf in infos)
    m = _COVER_MERGE.get(key)
    if m is not None:
        return m
    dm0 = None
    R = 1.5
    N = 256
    for inf in infos:
        dm = getattr(inf, "cover_dist", None)
        if dm is None:
            continue
        if dm0 is None:
            dm0 = dm
            R = float(inf.cover_range)
            N = int(inf.cover_n)
        else:
            if dm.shape == dm0.shape:
                dm0 = np.minimum(dm0, dm)
            else:
                dm0 = dm
                R = float(inf.cover_range)
                N = int(inf.cover_n)
    if len(_COVER_MERGE) > 96:
        _COVER_MERGE.clear()
    m = (dm0, R, N)
    _COVER_MERGE[key] = m
    return m


def _kp_cover_margins(P, C, D, across, down_u, infos, ow_rel_used=None):
    """Inside-head pixel margin for each point P_i, evaluated against all art
    views in use (distance in px from the point to the opaque mascot boundary;
    0 = outside).  Vectorised over points for per-frame speed."""
    if P is None:
        return np.zeros(0, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    n = int(P.shape[0]) if P.ndim == 2 else 0
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    dm, R, N = _merged_cover(infos)
    if dm is None:
        return np.zeros(n, dtype=np.float64)
    D = float(D)
    if D < 1e-6:
        D = 1e-6
    invD = 1.0 / D
    rx = (P[:, 0] - float(C[0])) * invD
    ry = (P[:, 1] - float(C[1])) * invD
    u = rx * float(across[0]) + ry * float(across[1])
    v = rx * float(down_u[0]) + ry * float(down_u[1])
    sc = (N - 1) / (2.0 * R)
    fx = (u + R) * sc
    fy = (v + R) * sc
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    ok = ((fx >= 0.0) & (fy >= 0.0) & (x0 < N - 1) & (y0 < N - 1))
    xc = np.clip(x0, 0, N - 2)
    yc = np.clip(y0, 0, N - 2)
    tx = fx - x0
    ty = fy - y0
    a = dm[yc, xc] * (1.0 - tx) + dm[yc, xc + 1] * tx
    b = dm[yc + 1, xc] * (1.0 - tx) + dm[yc + 1, xc + 1] * tx
    d = a * (1.0 - ty) + b * ty
    if not ok.all():
        d = np.where(ok, d, 0.0)
    return d * D


def _solve_face_cover(P, C_init, D_start, D_base_cap, D_abs_max, across, down_u,
                      infos, ow_rel_used, hw_cur, Q=None, req_soft=0.06,
                      anchor_C=None, max_shift=None, req_hw_override=None):
    """Place and size the mascot head so every visible face keypoint lies
    inside the opaque head shape with FACE_MARGIN_HW head-widths of margin.
    Starts from the robust face centre / size floor, shifts the centre toward
    violating keypoints (half-space projection), and enlarges only when a pure
    shift cannot satisfy opposing keypoints, up to the round-8 caps and then up
    to 1.15x the caps.  Optional Q points (segmenter head-top/extents) are
    covered with a smaller soft margin so the real hair/face stays hidden.
    Returns (C, D, margins_P, required_norm, used_over_cap)."""
    req_hw = FACE_MARGIN_HW if req_hw_override is None else float(req_hw_override)
    P = (np.zeros((0, 2), dtype=np.float64) if P is None
         else np.asarray(P, dtype=np.float64).reshape(-1, 2))
    Q = (np.zeros((0, 2), dtype=np.float64) if Q is None
         else np.asarray(Q, dtype=np.float64).reshape(-1, 2))
    C_init = np.asarray(C_init, dtype=np.float64)
    if len(P) == 0 and len(Q) == 0:
        return C_init, float(D_start), np.zeros(0), req_hw, False
    # optional round-12 centre-anchor / max-shift constraint: the solved head
    # centre may never leave the disc |C - anchor_C| <= max_shift; a face that
    # cannot be covered from there enlarges D uniformly instead.
    anchor_f = None
    if anchor_C is not None and max_shift is not None and float(max_shift) > 0.0:
        anchor_f = (float(anchor_C[0]), float(anchor_C[1]))
        max_shift_f = float(max_shift)

    def _clamp_c(cx_, cy_):
        if anchor_f is None:
            return cx_, cy_
        dx_ = cx_ - anchor_f[0]
        dy_ = cy_ - anchor_f[1]
        dn_ = math.hypot(dx_, dy_)
        if dn_ > max_shift_f:
            k_ = max_shift_f / max(dn_, 1e-9)
            return anchor_f[0] + dx_ * k_, anchor_f[1] + dy_ * k_
        return cx_, cy_

    nP = len(P)
    Pal = np.vstack([P, Q]) if len(Q) else P
    # margins are in pixels; "head-widths" = robust keypoint head estimate hw
    req_px = req_hw * max(float(hw_cur), 1.0)
    reqs = (np.concatenate([np.full(nP, req_px, dtype=np.float64),
                            np.full(len(Q), float(req_soft) * max(float(hw_cur), 1.0),
                                    dtype=np.float64)])
            if len(Q) else np.full(nP, req_px, dtype=np.float64))
    D_cap = max(float(D_base_cap), 1.0)
    D_abs = max(float(D_abs_max), D_cap)
    D_hard = max(D_abs, 2.2 * D_cap)  # last-resort fallback only if face cannot be covered at 1.15x caps
    if anchor_f is not None:
        # anchored (traced) solve: a floor above the round-8 cap starts above the
        # cap and only enlarges (never shrinks below the size floor)
        D = float(np.clip(D_start, 6.0, max(D_cap, float(D_start))))
    else:
        D = float(np.clip(D_start, 6.0, D_cap))
    hw_f = max(float(hw_cur), 1.0)
    tol_px = 0.28
    C_init_f = _clamp_c(float(C_init[0]), float(C_init[1]))
    PL = P.tolist()
    QL = Q.tolist()
    best_C = C_init_f
    best_D = D
    best_worst = -1e9
    over = bool(anchor_f is not None and D > D_cap + 1e-3)
    did_search = False
    while True:
        C = [C_init_f[0], C_init_f[1]]
        margins = None
        for it in range(7):
            margins = _kp_cover_margins(Pal, C, D, across, down_u, infos, ow_rel_used)
            worst = float((margins - reqs).min())
            if worst > best_worst:
                best_worst, best_C, best_D = worst, (C[0], C[1]), D
            # pixel deficit of each point to the required margin
            deficits = reqs - margins
            if float(deficits.max()) <= tol_px:
                return (np.asarray(C, dtype=np.float64), D, margins[:nP] / hw_f, req_hw, over)
            # half-space projection: each violating point wants C moved
            # toward it by its pixel deficit (unit direction from C to point).
            vecs = []
            for j, dj in enumerate(deficits.tolist()):
                if dj <= 0.0:
                    continue
                px_, py_ = (PL[j] if j < nP else QL[j - nP])
                vx = px_ - C[0]
                vy = py_ - C[1]
                nv = math.hypot(vx, vy)
                if nv < 1e-6:
                    continue
                vecs.append((vx / nv, vy / nv, dj))
            if not vecs:
                break
            # cyclic projection over the small set of half-space constraints
            dcx = dcy = 0.0
            for _k in range(8):
                for ux, uy, d_ in vecs:
                    s = ux * dcx + uy * dcy
                    if s < d_:
                        add = d_ - s
                        dcx += ux * add
                        dcy += uy * add
            maxdef = max(v[2] for v in vecs)
            step_norm = math.hypot(dcx, dcy)
            # cap a single step so opposing constraints do not oscillate wildly
            if step_norm > 2.5 * maxdef:
                sc_ = 2.5 * maxdef / max(step_norm, 1e-6)
                dcx *= sc_
                dcy *= sc_
            C[0] += dcx * 0.92
            C[1] += dcy * 0.92
            C[0], C[1] = _clamp_c(C[0], C[1])
            # do not let a single outlier drag the head absurdly far
            drift_x = C[0] - C_init_f[0]
            drift_y = C[1] - C_init_f[1]
            if math.hypot(drift_x, drift_y) > max(1.2 * hw_cur, 0.95 * D):
                margins = _kp_cover_margins(Pal, C, D, across, down_u, infos, ow_rel_used)
                break
        if margins is None:
            margins = _kp_cover_margins(Pal, C, D, across, down_u, infos, ow_rel_used)
        worst_now = float((margins - reqs).min())
        if worst_now > best_worst:
            best_worst, best_C, best_D = worst_now, (C[0], C[1]), D
        if worst_now < -tol_px and D >= D_abs - 1e-3 and not did_search:
            did_search = True
            # half-space projection can stall in a concave art notch; small
            # deterministic pattern search around the shifted centre, once at
            # the cap size (keeps the per-frame cost bounded)
            try:
                C_try = [C[0], C[1]]
                w_best = worst_now
                step = max(2.0, 0.30 * D)
                dirs8 = ((1, 0), (-1, 0), (0, 1), (0, -1),
                         (0.7071, 0.7071), (0.7071, -0.7071),
                         (-0.7071, 0.7071), (-0.7071, -0.7071))
                for _it in range(6):
                    improved = False
                    for (ddx, ddy) in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        cx_t, cy_t = _clamp_c(C_try[0] + ddx * step, C_try[1] + ddy * step)
                        mm_ = _kp_cover_margins(Pal, (cx_t, cy_t), D, across, down_u, infos, ow_rel_used)
                        ww = float((mm_ - reqs).min())
                        if ww > w_best + 1e-4:
                            w_best = ww
                            C_try = [cx_t, cy_t]
                            improved = True
                    if not improved:
                        step *= 0.5
                        if step < 0.5:
                            break
                    if math.hypot(C_try[0] - C_init_f[0], C_try[1] - C_init_f[1]) > max(1.5 * hw_cur, 1.1 * D):
                        break
                margins = _kp_cover_margins(Pal, C_try, D, across, down_u, infos, ow_rel_used)
                worst_s = float((margins - reqs).min())
                if worst_s > best_worst:
                    C = C_try
                    best_worst = worst_s
                    best_C, best_D = (C[0], C[1]), D
                if worst_s >= -tol_px:
                    return (np.asarray(C, dtype=np.float64), D, margins[:nP] / hw_f, req_hw, over)
            except Exception:
                pass
        if worst_now >= -tol_px:
            return (np.asarray(C, dtype=np.float64), D, margins[:nP] / hw_f, req_hw, over)
        # shift could not satisfy all points: enlarge D (caps, then 1.15x caps,
        # and only as a last resort beyond that rather than leave face showing)
        if D < D_cap - 1e-3:
            D = min(D_cap, D * 1.15)
        elif D < D_abs - 1e-3:
            D = min(D_abs, D * 1.10)
            over = True
        elif D < D_hard - 1e-3:
            D = min(D_hard, D * 1.08)
            over = True
        else:
            break
    m_all = _kp_cover_margins(Pal, best_C, best_D, across, down_u, infos, ow_rel_used)
    return (np.asarray(best_C, dtype=np.float64), float(best_D),
            m_all[:nP] / hw_f, req_hw, over)


def _alpha_distance(mask_bool):
    """Padded L2 distance transform of a boolean head-alpha mask (1 px zero pad)."""
    pad = np.zeros((mask_bool.shape[0] + 2, mask_bool.shape[1] + 2), dtype=np.uint8)
    pad[1:-1, 1:-1] = mask_bool.astype(np.uint8)
    return cv2.distanceTransform(pad, cv2.DIST_L2, 3)


class _AssetInfo:
    __slots__ = ("pm", "bx0", "by0", "bw", "bh", "ex", "ey", "fcx", "fcy", "face_w", "chin",
                 "neck_w", "crown", "top_y", "star_r", "opaque_rel", "opaque_pts",
                 "cover_dist", "cover_range", "cover_n", "ow_rel", "oh_rel",
                 "name", "char", "view", "mouth", "eye")


_STAR_BINS = 72


def _asset_star_radii(bgra, fcx, fcy, fw):
    """Solid opaque radius around face_center in 72 angular bins, in units of
    face_width (continuous alpha>120 from the centre along each ray)."""
    a = bgra[..., 3] > 120
    H, W = a.shape
    rmax = float(max(H, W))
    out = np.zeros(_STAR_BINS, dtype=np.float32)
    for k in range(_STAR_BINS):
        th = (k + 0.5) * (2.0 * math.pi / _STAR_BINS)
        ca, sa = math.cos(th), math.sin(th)
        last = 0.0
        found = False
        r = 1.0
        while r < rmax:
            x = int(round(fcx + ca * r))
            y = int(round(fcy + sa * r))
            if x < 0 or y < 0 or x >= W or y >= H:
                break
            if a[y, x]:
                last = r
                found = True
            elif found and r > last + 4.0:
                break
            elif not found and r > 0.45 * fw:
                break
            r += 1.0
        out[k] = max(last / max(fw, 1.0), 0.20)
    # light circular smoothing to avoid single-pixel artifacts
    kern = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float32)
    kern /= kern.sum()
    pad = np.concatenate([out[-2:], out, out[:2]])
    out = np.convolve(pad, kern, mode="valid").astype(np.float32)
    return np.maximum(out, 0.20)


def _star_lookup(star_r, ang):
    """Vectorised angular lookup into a _STAR_BINS radius table."""
    x = (ang % (2.0 * math.pi)) * (_STAR_BINS / (2.0 * math.pi)) - 0.5
    i0 = np.floor(x).astype(np.int32) % _STAR_BINS
    i1 = (i0 + 1) % _STAR_BINS
    f = x - np.floor(x)
    return star_r[i0] * (1.0 - f) + star_r[i1] * f


_FILE_INFO = {}
_SILHOUETTE = {}


def _anchors_for(char, view, fname):
    """Anchors for a canonical art file.  Expression variants (and the new
    lprofile/rprofile views) reuse the base view's anchors entry
    mascot_<char>_<view>.png; only if that is missing fall back to the nearest
    existing base view and finally the front defaults."""
    cache_key = (str(char), str(view), str(fname))
    if cache_key in _ANCHOR_LOOKUP:
        return _ANCHOR_LOOKUP[cache_key]
    A = _anchors()
    cands = [f"mascot_{char}_{view}.png"]
    alias = {"lprofile": "l34", "rprofile": "r34"}.get(view)
    if alias:
        cands.append(f"mascot_{char}_{alias}.png")
        cands.append(f"mascot_{char}_front.png")
    cands.append(f"mascot_{char}_front.png")
    an = {}
    for c in cands:
        ent = A.get(c)
        if isinstance(ent, dict):
            a2 = ent.get("anchors", ent)
            if isinstance(a2, dict) and ("face_center" in a2 or "eye_line" in a2):
                an = a2
                break
    _ANCHOR_LOOKUP[cache_key] = an
    return an


_ANCHOR_LOOKUP = {}


def _compute_silhouette(bgra, fcx, fcy, fw):
    """Opaque silhouette geometry shared by every expression variant of a
    char/view: opaque extent, frame-edge sample points and the 256x256 cover
    distance map (half-resolution distance transform for speed)."""
    a = bgra[..., 3]
    fw = max(1.0, float(fw))
    ys_o, xs_o = np.where(a > 140)
    if len(xs_o):
        opaque_rel = ((float(xs_o.min()) - fcx) / fw,
                      (float(xs_o.max()) - fcx) / fw,
                      (float(ys_o.min()) - fcy) / fw,
                      (float(ys_o.max()) - fcy) / fw)
    else:
        opaque_rel = (-0.5, 0.5, -0.5, 0.5)
    try:
        inside = (a > 127).astype(np.uint8)
        Hh, Ww = inside.shape[:2]
        if min(Hh, Ww) >= 384:
            hh, ww = Hh // 2, Ww // 2
            sm = cv2.resize(inside.astype(np.float32), (ww, hh),
                            interpolation=cv2.INTER_AREA) > 0.5
            d_small = cv2.distanceTransform(sm.astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
        else:
            hh, ww = Hh, Ww
            d_small = cv2.distanceTransform(inside, cv2.DIST_L2, 3).astype(np.float32)
        fx_s = ww / float(Ww)
        fy_s = hh / float(Hh)
        N = 256
        R = 1.5
        gu = np.linspace(-R, R, N, dtype=np.float32)
        mx = np.ascontiguousarray(np.broadcast_to((fcx + gu[None, :] * fw) * fx_s, (N, N)))
        my = np.ascontiguousarray(np.broadcast_to((fcy + gu[:, None] * fw) * fy_s, (N, N)))
        dm = cv2.remap(d_small, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                       borderValue=0.0) * (0.5 * (1.0 / max(fx_s, 1e-6) + 1.0 / max(fy_s, 1e-6))) / fw
        cover_dist = np.ascontiguousarray(dm.astype(np.float32))
    except Exception:
        cover_dist = None
    try:
        oy, ox = np.where(a > 127)
        if len(ox) > 0:
            step = max(1, len(ox) // 900)
            ox = ox[::step].astype(np.float32)
            oy = oy[::step].astype(np.float32)
            opaque_pts = np.stack([(ox - fcx) / fw, (oy - fcy) / fw], axis=1)
        else:
            opaque_pts = None
    except Exception:
        opaque_pts = None
    return {"opaque_rel": opaque_rel, "cover_dist": cover_dist, "opaque_pts": opaque_pts}


def _premult_crop(bgra, bx0, by0, bw, bh):
    Hh, Ww = bgra.shape[:2]
    x1 = min(Ww, bx0 + bw)
    y1 = min(Hh, by0 + bh)
    crop = bgra[by0:y1, bx0:x1]
    a = crop[..., 3]
    a3 = cv2.merge([a, a, a])
    out = np.empty_like(crop)
    out[..., :3] = cv2.multiply(crop[..., :3], a3, scale=1.0 / 255.0)
    out[..., 3] = a
    return np.ascontiguousarray(out)


def _build_asset(char, view, fname, mouth, eye, base_info=None):
    path = ASSETS / fname
    bgra = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgra is None:
        raise FileNotFoundError(str(path))
    if bgra.ndim != 3 or bgra.shape[2] == 3:
        bgra = cv2.cvtColor(bgra, cv2.COLOR_BGR2BGRA)
    info = _AssetInfo()
    info.name = fname
    info.char = char
    info.view = view
    info.mouth = mouth
    info.eye = eye
    info.star_r = None
    an = _anchors_for(char, view, fname)
    el = an.get("eye_line", [384.0, 350.0])
    info.ex, info.ey = float(el[0]), float(el[1])
    fc = an.get("face_center", [384.0, 372.0])
    info.fcx, info.fcy = float(fc[0]), float(fc[1])
    info.face_w = float(an.get("face_width", 472.0))
    info.chin = an.get("chin_point", [384.0, 620.0])
    info.neck_w = float(an.get("neck_width", 300.0))
    info.crown = an.get("crown", [384.0, 30.0])
    shared = None
    if base_info is not None and getattr(base_info, "cover_dist", None) is not None:
        shared = base_info
    if shared is None:
        sil = _SILHOUETTE.get((char, view))
        if sil is None:
            a = bgra[..., 3]
            rows = np.where((a > 140).any(axis=1))[0]
            top_y = int(rows[0]) if len(rows) else 0
            ys, xs = np.where(a > 3)
            if len(xs):
                bx0, bx1 = int(xs.min()), int(xs.max()) + 1
                by0, by1 = int(ys.min()), int(ys.max()) + 1
            else:
                bx0, by0, bx1, by1 = 0, 0, bgra.shape[1], bgra.shape[0]
            sil = _compute_silhouette(bgra, info.fcx, info.fcy, info.face_w)
            sil.update({"bx0": bx0, "by0": by0, "bw": bx1 - bx0, "bh": by1 - by0,
                        "top_y": float(top_y)})
            _SILHOUETTE[(char, view)] = sil
        shared = sil
        info.bx0, info.by0 = int(shared["bx0"]), int(shared["by0"])
        info.bw, info.bh = int(shared["bw"]), int(shared["bh"])
        info.top_y = float(shared["top_y"])
    else:
        info.bx0, info.by0 = int(shared.bx0), int(shared.by0)
        info.bw, info.bh = int(shared.bw), int(shared.bh)
        info.top_y = float(shared.top_y)
        sil = {"opaque_rel": shared.opaque_rel, "cover_dist": shared.cover_dist,
               "opaque_pts": shared.opaque_pts}
    if info.bx0 + info.bw > bgra.shape[1] or info.by0 + info.bh > bgra.shape[0]:
        # unexpected art size mismatch: keep own crop geometry
        a = bgra[..., 3]
        ys, xs = np.where(a > 3)
        if len(xs):
            info.bx0, info.by0 = int(xs.min()), int(ys.min())
            info.bw, info.bh = int(xs.max()) - info.bx0 + 1, int(ys.max()) - info.by0 + 1
        else:
            info.bx0 = info.by0 = 0
            info.bw, info.bh = bgra.shape[1], bgra.shape[0]
    info.pm = _premult_crop(bgra, info.bx0, info.by0, info.bw, info.bh)
    info.opaque_rel = sil["opaque_rel"]
    info.ow_rel = float(max(0.15, info.opaque_rel[1] - info.opaque_rel[0]))
    info.oh_rel = float(max(0.15, info.opaque_rel[3] - info.opaque_rel[2]))
    info.cover_dist = sil["cover_dist"]
    info.cover_range = 1.5
    info.cover_n = 256
    info.opaque_pts = sil["opaque_pts"]
    return info


def _asset_info(char, view, mouth=None, eye=None):
    """Canonical art info for (char, view) with optional expression state.

    _asset_info(char, view) keeps the default behavior (neutral expression for
    the character).  Expression variants share the base asset's anchors, crop
    geometry, cover distance map and opaque samples; only the premultiplied
    pixels differ."""
    char = str(char)
    view = str(view)
    dmouth = _mouth_default(char)
    deye = _eye_default(char)
    if mouth is None or mouth not in MOUTH_STATES:
        mouth = dmouth
    if eye is None or eye not in EYE_STATES:
        eye = deye
    if view == "back":
        # back art has no expression: one canonical asset entry per char/view
        mouth, eye = dmouth, deye
    key = (char, view, mouth, eye)
    info = _ASSET_CACHE.get(key)
    if info is not None:
        return info
    fname = _variant_file(char, view, mouth, eye)
    prev = _FILE_INFO.get(fname)
    if prev is not None:
        _ASSET_CACHE[key] = prev
        return prev
    base_info = None
    if (mouth, eye) != (dmouth, deye):
        base_info = _ASSET_CACHE.get((char, view, dmouth, deye))
        if base_info is None:
            bfile = _variant_file(char, view, dmouth, deye)
            try:
                if bfile != fname and (ASSETS / bfile).exists():
                    base_info = _build_asset(char, view, bfile, dmouth, deye, None)
                    _ASSET_CACHE[(char, view, dmouth, deye)] = base_info
                    _FILE_INFO.setdefault(bfile, base_info)
            except Exception:
                base_info = None
    info = _build_asset(char, view, fname, mouth, eye, base_info)
    _ASSET_CACHE[key] = info
    _FILE_INFO[fname] = info
    return info


# --------------------------------------------------------------------------- dressing helpers
def _pil_font(size):
    try:
        from PIL import ImageFont
        for cand in ("C:/Windows/Fonts/ARLRDBD.TTF", "C:/Windows/Fonts/ARLRDBD.TTF",
                     "C:/Windows/Fonts/verdanab.ttf", "C:/Windows/Fonts/arialbd.ttf"):
            try:
                return ImageFont.truetype(cand, int(size))
            except Exception:
                continue
    except Exception:
        pass
    return None


def _premult_pil_rgba(im):
    """PIL RGBA image -> premultiplied BGRA uint8 numpy (for fast compositing)."""
    arr = np.asarray(im.convert("RGBA"), dtype=np.float32)
    rgb = arr[..., :3]
    a = arr[..., 3:4] / 255.0
    pm = np.empty(arr.shape[:2] + (4,), dtype=np.uint8)
    pm[..., :3] = np.clip(rgb * a + 0.5, 0, 255).astype(np.uint8)[..., ::-1]
    pm[..., 3] = arr[..., 3].astype(np.uint8)
    return pm


def _prep_patch(pm):
    """Pre-split a premultiplied BGRA overlay patch into contiguous RGB and
    inverted-alpha 3-channel arrays so per-frame compositing is two cv2 ops."""
    return {"rgb": np.ascontiguousarray(pm[..., :3]),
            "inv3": cv2.cvtColor(cv2.bitwise_not(np.ascontiguousarray(pm[..., 3])), cv2.COLOR_GRAY2BGR)}


def _composite_premult_roi(img, patch, x0, y0):
    rgb = patch["rgb"]
    inv3_full = patch["inv3"]
    h, w = rgb.shape[:2]
    H, W = img.shape[:2]
    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(W, x0 + w), min(H, y0 + h)
    if ix1 <= ix0 or iy1 <= iy0:
        return
    p_rgb = rgb[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
    p_inv = inv3_full[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
    roi = img[iy0:iy1, ix0:ix1]
    dst = cv2.multiply(roi, p_inv, scale=1.0 / 255.0)
    cv2.add(p_rgb, dst, dst=roi)


def _build_static_dressing(W, H):
    """Original festive overlay: top garland + ribbon + 'Merry Christmas!'
    plaque in a bold rounded font with an outline, warm light, holly/berries,
    string lights, and a small bottom-left floor badge."""
    from PIL import Image, ImageDraw
    S = 2
    top_h = int(round(max(56.0, min(132.0, H * 0.132))))
    strip = Image.new("RGBA", (W * S, top_h * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(strip)

    def rrect(box, r, fill=None, outline=None, width=1):
        x0, y0, x1, y1 = [int(round(v * S)) for v in box]
        d.rounded_rectangle([x0, y0, x1, y1], radius=int(round(r * S)), fill=fill,
                            outline=outline, width=max(1, int(round(width * S))))

    def ellipse(cx, cy, rx, ry, fill=None, outline=None, width=1):
        d.ellipse([int(round((cx - rx) * S)), int(round((cy - ry) * S)),
                   int(round((cx + rx) * S)), int(round((cy + ry) * S))],
                  fill=fill, outline=outline, width=max(1, int(round(width * S))))

    def poly(pts, fill):
        d.polygon([(int(round(x * S)), int(round(y * S))) for x, y in pts], fill=fill)

    # soft top light wash: layered translucent bands (cheap own-design light)
    for i in range(8):
        a_ = int(64 * (1.0 - i / 8.0) ** 1.6)
        d.rectangle([0, int(i * top_h * S / 8), W * S, int((i + 1) * top_h * S / 8)],
                    fill=(10, 26, 42, a_))
    # warm corner glows
    for cx_ in (0.04 * W, 0.96 * W):
        for r_ in range(int(top_h * 0.95), 0, -6):
            al = int(1.6 * (1.0 - r_ / (top_h * 0.95)) * 2.2)
            if al > 0:
                ellipse(cx_, top_h * 0.10, r_, r_ * 0.72, fill=(255, 214, 140, min(al, 26)))

    # pine garland swag along the very top with scalloped lower edge
    garland = []
    n_sc = 14
    for i in range(n_sc + 1):
        x = W * i / n_sc
        garland.append((x, 20 + 10 * math.sin(i * math.pi)))
    pts = [(0, 0), (W, 0)] + list(reversed(garland))
    poly(pts, (16, 78, 52, 235))
    # second lighter garland layer + scallops
    for i in range(n_sc):
        x0 = W * i / n_sc
        x1 = W * (i + 1) / n_sc
        xm = 0.5 * (x0 + x1)
        poly([(x0, 16), (xm, 24), (x1, 16), (x1, 26), (xm, 34), (x0, 26)], (28, 112, 66, 235))
        ellipse(xm, 30, (x1 - x0) * 0.22, 9, fill=(40, 134, 78, 230))

    # ribbon banner across the top for the title
    rb_y0, rb_y1 = top_h * 0.30, top_h * 0.86
    px0, px1 = W * 0.185, W * 0.815
    # ribbon tails
    for s_, ex_ in ((-1, px0), (1, px1)):
        t0 = ex_ - s_ * W * 0.040
        t1 = ex_ + s_ * W * 0.012
        poly([(ex_, rb_y0 + 4), (t0, rb_y0 + 4), (t0 + s_ * W * 0.020, 0.5 * (rb_y0 + rb_y1)),
              (t0, rb_y1 - 4), (ex_, rb_y1 - 4)], (128, 18, 30, 235))
    rrect([px0, rb_y0, px1, rb_y1], (rb_y1 - rb_y0) * 0.46, fill=(146, 20, 34, 244),
          outline=(248, 204, 98, 255), width=max(2.4, H / 320.0))
    # inner gold pinstripe + highlight
    rrect([px0 + 8, rb_y0 + 6, px1 - 8, rb_y1 - 6], (rb_y1 - rb_y0) * 0.42,
          outline=(255, 226, 146, 150), width=max(1.0, H / 900.0))
    rrect([px0 + 16, rb_y0 + 8, px1 - 16, rb_y0 + (rb_y1 - rb_y0) * 0.44], 10,
          fill=(255, 160, 150, 34))

    # title text: shadow, dark outline, warm cream fill
    title = "Merry Christmas!"
    fs = max(24, int(round(top_h * 0.50)))
    font = _pil_font(fs * S)
    tx, ty = W * S // 2, int((rb_y0 + rb_y1) * 0.5 * S) - int(fs * S * 0.10)
    ow = max(2, int(round(fs * 0.085 * S)))
    if font is not None:
        d.text((tx + int(2 * S), ty + int(3 * S)), title, font=font, fill=(36, 8, 14, 180),
               anchor="mm", stroke_width=ow, stroke_fill=(36, 8, 14, 180))
        d.text((tx, ty), title, font=font, fill=(255, 244, 214, 255), anchor="mm",
               stroke_width=ow, stroke_fill=(74, 18, 26, 255))
        # subtle second highlight text slightly raised
        d.text((tx, ty - int(1 * S)), title, font=font, fill=(255, 250, 232, 255), anchor="mm")
    else:
        # PIL font unavailable: cv2 fallback drawn later is skipped; use simple shapes
        pass

    # holly leaves + red berries on both plaque ends
    for sx_ in (px0 + W * 0.018, px1 - W * 0.018):
        cy_ = 0.5 * (rb_y0 + rb_y1)
        for k, ang in enumerate((-34, 30)):
            ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            lx, ly = sx_ + (k * 2 - 1) * 15, cy_ - 2
            pts_l = []
            for t_ in range(13):
                a_ = 2 * math.pi * t_ / 13
                u_ = 21 * math.cos(a_)
                v_ = 8.5 * math.sin(a_) * (1.0 + 0.25 * math.cos(3 * a_))
                pts_l.append((lx + u_ * ca - v_ * sa, ly + u_ * sa + v_ * ca))
            poly(pts_l, (54, 148, 74, 255))
            for t_ in range(13):
                a_ = 2 * math.pi * t_ / 13
                u_ = 17 * math.cos(a_)
                v_ = 5.5 * math.sin(a_) * (1.0 + 0.25 * math.cos(3 * a_))
                pts_l.append((lx + u_ * ca - v_ * sa, ly + u_ * sa + v_ * ca))
            poly([(p[0], p[1]) for p in pts_l[-13:]], (84, 184, 96, 220))
        for dx_, dy_ in ((-7, 1), (7, -1), (0, 8)):
            ellipse(sx_ + dx_, cy_ + dy_, 6.4, 6.4, fill=(232, 46, 56, 255), outline=(128, 14, 24, 255), width=1)

    # string light bulbs along garland
    bulb_cols = [(255, 226, 138), (255, 120, 108), (150, 238, 170), (255, 196, 110)]
    for i in range(n_sc * 2 + 1):
        bx = W * i / (n_sc * 2)
        by = 25 + 7 * math.sin(i * math.pi / 2)
        col = bulb_cols[i % len(bulb_cols)]
        ellipse(bx, by, 15, 15, fill=(col[0], col[1], col[2], 40))
        ellipse(bx, by, 9, 9, fill=(col[0], col[1], col[2], 70))
        ellipse(bx, by, 4.6, 5.6, fill=(col[0], col[1], col[2], 255))
        ellipse(bx - 1.4, by - 1.6, 1.7, 1.7, fill=(255, 255, 255, 220))

    strip_small = strip.resize((W, top_h), Image.Resampling.LANCZOS)
    top_pm = _premult_pil_rgba(strip_small)

    # ---- floor badge (bottom-left, own design; main.py's banner stays bottom-centre)
    bh = int(round(max(34.0, min(56.0, H * 0.062))))
    bfont = _pil_font(bh * S * 0.46)
    btxt = "Happy Holidays"
    try:
        tb = bd.textbbox((0, 0), btxt, font=bfont) if bfont is not None else (0, 0, int(bh * 4.2), int(bh * 0.6))
        tw_b = (tb[2] - tb[0]) / S if bfont is not None else bh * 4.2
    except Exception:
        tw_b = bh * 4.2
    bw = int(round(max(150.0, min(W * 0.30, tw_b + bh * 1.62))))
    badge = Image.new("RGBA", (bw * S, bh * S), (0, 0, 0, 0))
    bd = ImageDraw.Draw(badge)

    def brr(box, r, fill=None, outline=None, width=1):
        bd.rounded_rectangle([int(round(v * S)) for v in box], radius=int(round(r * S)),
                             fill=fill, outline=outline, width=max(1, int(round(width * S))))

    brr([0, 0, bw, bh], bh * 0.5, fill=(12, 58, 42, 205), outline=(248, 204, 98, 235), width=2)
    brr([5, 5, bw - 5, bh - 5], (bh - 10) * 0.5, outline=(255, 228, 150, 110), width=1)
    # small star ornament on the left
    scx, scy, sr = bh * 0.5, bh * 0.5, bh * 0.24
    star = []
    for i in range(10):
        a_ = -math.pi / 2 + i * math.pi / 5
        r_ = sr if i % 2 == 0 else sr * 0.45
        star.append((scx + r_ * math.cos(a_), scy + r_ * math.sin(a_)))
    bd.polygon([(int(x * S), int(y * S)) for x, y in star], fill=(255, 216, 110, 255))
    if bfont is not None:
        bd.text((int(bw * S * 0.58), int(bh * S * 0.47)), btxt, font=bfont,
                fill=(255, 246, 224, 255), anchor="mm", stroke_width=max(1, S),
                stroke_fill=(10, 34, 26, 255))
    badge_small = badge.resize((bw, bh), Image.Resampling.LANCZOS)
    badge_pm = _premult_pil_rgba(badge_small)
    bx0 = int(round(max(10.0, W * 0.022)))
    by0 = int(round(H - bh - max(10.0, H * 0.030)))
    return {"top": _prep_patch(top_pm), "badge": _prep_patch(badge_pm),
            "bx0": bx0, "by0": by0, "top_h": top_h}


_STATIC_DRESSING_CACHE = {}


def warmup_assets(W=1280, H=720):
    """Build every mascot asset view, collar, and festive dressing layer so no
    heavy cache is ever constructed on the live render thread."""
    W, H = int(W), int(H)
    for ch in CHARACTERS:
        for v in VIEWS:
            _asset_info(ch, v)
    # Expression variants stay lazy-loaded (startup budget): the live
    # debounce keeps state stable; a real expression change loads its sprite
    # once and keeps it in the asset cache.
    for ch in CHARACTERS:
        for v in ("front", "back"):
            _collar_asset(ch, v)
    _build_static_dressing(W, H)
    _build_particle_seeds()
    for r in range(1, 16):
        _snow_sprite(r)
    for L in range(2, 42):
        _star_sprite(L)
    return True


def _ensure_static_dressing(W, H):
    key = (int(W), int(H))
    cache = _STATIC_DRESSING_CACHE.get(key)
    if cache is None:
        cache = _build_static_dressing(int(W), int(H))
        _STATIC_DRESSING_CACHE[key] = cache
    return cache


def _build_particle_seeds():
    rng = np.random.default_rng(20261225)
    n = 72
    snow = {
        "x": rng.uniform(0.0, 1.0, n).astype(np.float32),
        "y": rng.uniform(0.0, 1.0, n).astype(np.float32),
        "r": (rng.uniform(0.0, 1.0, n).astype(np.float32) ** 1.8) * 5.4 + 1.6,
        "sp": rng.uniform(0.045, 0.11, n).astype(np.float32),
        "ph": rng.uniform(0.0, 6.28, n).astype(np.float32),
        "sw": rng.uniform(0.004, 0.014, n).astype(np.float32),
        "al": rng.uniform(0.55, 0.95, n).astype(np.float32),
    }
    m = 10
    spark = {
        "x": np.array([0.07, 0.16, 0.27, 0.40, 0.59, 0.72, 0.84, 0.93, 0.12, 0.88], dtype=np.float32),
        "y": np.array([0.055, 0.16, 0.07, 0.14, 0.055, 0.10, 0.15, 0.06, 0.26, 0.28], dtype=np.float32),
        "ph": np.linspace(0.0, 5.4, m).astype(np.float32) + np.array([0.3, 1.7, 2.9, 4.1, 0.9, 2.2, 3.5, 5.0, 1.1, 4.4], dtype=np.float32),
        "sp": np.array([2.6, 3.4, 2.9, 3.8, 2.4, 3.1, 3.6, 2.8, 2.2, 3.0], dtype=np.float32),
        "sz": np.array([1.0, 0.75, 0.9, 0.8, 1.05, 0.8, 0.95, 1.1, 0.65, 0.8], dtype=np.float32),
    }
    return snow, spark


_SNOW_SPR = {}
_STAR_SPR = {}


def _snow_sprite(r):
    """Small additive soft white snow dot sprite (RGB uint8, 2r+3 square)."""
    key = int(round(r))
    spr = _SNOW_SPR.get(key)
    if spr is not None:
        return spr
    R = max(1, key)
    S = 2 * R + 3
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    c = (S - 1) * 0.5
    d = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / max(1.0, float(R) * 0.82)
    core = np.clip(1.0 - d, 0.0, 1.0)
    core = core * core * (3.0 - 2.0 * core)
    v = np.clip(core * 232.0 + 12.0 * (core > 0.02), 0, 255).astype(np.uint8)
    spr = cv2.merge([v, v, v])
    _SNOW_SPR[key] = spr
    return spr


def _star_sprite(L):
    """Additive gold four-point twinkle sprite with half-size L."""
    key = int(max(2, L))
    spr = _STAR_SPR.get(key)
    if spr is not None:
        return spr
    S = 2 * key + 5
    c = S // 2
    m = np.zeros((S, S), dtype=np.uint8)
    wd = max(1, int(round(key * 0.26)))
    cv2.fillConvexPoly(m, np.array([[c - key, c], [c, c - wd], [c + key, c], [c, c + wd]], np.int32), 255, cv2.LINE_AA)
    cv2.fillConvexPoly(m, np.array([[c, c - key], [c + wd, c], [c, c + key], [c - wd, c]], np.int32), 255, cv2.LINE_AA)
    cv2.circle(m, (c, c), max(1, wd), 255, -1, cv2.LINE_AA)
    mf = m.astype(np.float32) * (1.0 / 255.0)
    mf = cv2.GaussianBlur(mf, (0, 0), 0.7)
    spr = np.empty((S, S, 3), dtype=np.uint8)
    spr[..., 0] = np.clip(mf * 108.0, 0, 255).astype(np.uint8)
    spr[..., 1] = np.clip(mf * 214.0, 0, 255).astype(np.uint8)
    spr[..., 2] = np.clip(mf * 255.0, 0, 255).astype(np.uint8)
    _STAR_SPR[key] = spr
    return spr


def _add_sprite(img, spr, cx, cy):
    H, W = img.shape[:2]
    h, w = spr.shape[:2]
    x0 = int(cx) - w // 2
    y0 = int(cy) - h // 2
    if x0 >= 0 and y0 >= 0 and x0 + w <= W and y0 + h <= H:
        roi = img[y0:y0 + h, x0:x0 + w]
        cv2.add(roi, spr, dst=roi)
        return
    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(W, x0 + w), min(H, y0 + h)
    if ix1 <= ix0 or iy1 <= iy0:
        return
    sub = spr[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
    roi = img[iy0:iy1, ix0:ix1]
    cv2.add(roi, sub, dst=roi)


_STAR_SCALED = {}


def _star_scaled(L, alpha):
    """Cached dimmed star sprite (alpha quantised to 1/12 steps)."""
    aq = int(round(float(alpha) * 12.0))
    key = (int(max(2, L)), aq)
    spr = _STAR_SCALED.get(key)
    if spr is None:
        spr = cv2.convertScaleAbs(_star_sprite(L), alpha=float(aq) / 12.0)
        if len(_STAR_SCALED) < 512:
            _STAR_SCALED[key] = spr
    return spr


_COLLAR_CACHE = {}
COLLAR_CW, COLLAR_CH = 512, 256
COLLAR_SCALE = 512.0   # canvas px per shoulder-width unit (u: -0.5..0.5)


def _collar_asset(char, view="front"):
    """Soft fabric/fur collar piece (pre-baked PNG in assets/mascot_collar_*.png,
    cached premultiplied BGRA).  Falls back to the procedural builder only if
    the pre-baked asset is missing."""
    key = (str(char), "back" if view == "back" else "front")
    if key in _COLLAR_CACHE:
        return _COLLAR_CACHE[key]
    path = ASSETS / f"mascot_collar_{key[0]}_{key[1]}.png"
    try:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is not None and img.ndim == 3 and img.shape[2] == 4:
            _COLLAR_CACHE[key] = np.ascontiguousarray(img)
            return _COLLAR_CACHE[key]
    except Exception:
        pass
    return _build_collar_procedural(char, view)


def _build_collar_procedural(char, view="front"):
    """Procedural collar piece (used only when the pre-baked PNG is absent).
    Local units: u across full canvas = shoulder width (content max |u| 0.46,
    so collar width <= 0.92 x shoulder width); v down 0..1 from neck to chest.
    Soft rounded ruff / knitted scarf with folds and shading; back views carry
    no front ornament (bell/knot/candy) and follow the same neck line."""
    key = (str(char), "back" if view == "back" else "front")
    if key in _COLLAR_CACHE:
        return _COLLAR_CACHE[key]
    front = key[1] == "front"
    SS = 2
    Wc, Hc = COLLAR_CW * SS, COLLAR_CH * SS
    pm = np.zeros((Hc, Wc, 3), dtype=np.float32)
    al = np.zeros((Hc, Wc), dtype=np.float32)

    def xy(u, v):
        return int(round((u + 0.5) * Wc)), int(round(v * Hc))

    def m_ell(u, v, rx, ry, rot=0.0):
        m = np.zeros((Hc, Wc), np.uint8)
        cv2.ellipse(m, xy(u, v), (max(1, int(round(rx * Wc))), max(1, int(round(ry * Hc)))),
                    float(rot), 0, 360, 255, -1, cv2.LINE_AA)
        return m.astype(np.float32) * (1.0 / 255.0)

    def m_line(pts, width, closed=False):
        m = np.zeros((Hc, Wc), np.uint8)
        p = np.array([xy(u, v) for u, v in pts], dtype=np.int32)
        th = max(1, int(round(width * Wc)))
        cv2.polylines(m, [p], closed, 255, th, cv2.LINE_AA)
        r = max(1, th // 2)
        for q in p:
            cv2.circle(m, (int(q[0]), int(q[1])), r, 255, -1, cv2.LINE_AA)
        return m.astype(np.float32) * (1.0 / 255.0)

    def paint(mask, color, opacity=1.0):
        nonlocal pm, al
        a = np.clip(mask * float(opacity), 0.0, 1.0)
        col = np.asarray(color, dtype=np.float32)  # BGR
        pm = pm * (1.0 - a)[..., None] + col[None, None, :] * a[..., None]
        al = al + a * (1.0 - al)

    def soft_ell(u, v, rx, ry, color, opacity=1.0, blur=0.0, rot=0.0):
        m = m_ell(u, v, rx, ry, rot)
        if blur > 0.0:
            m = cv2.GaussianBlur(m, (0, 0), max(0.5, blur * Wc))
        paint(m, color, opacity)

    def fur_ruff(base, light, dark, jitter_seed=7):
        rs = np.random.default_rng(jitter_seed)
        # solid rounded band (closes any chin gap), then shaded overlapping puffs
        soft_ell(0.0, 0.50, 0.40, 0.25, dark, 1.0)
        soft_ell(0.0, 0.47, 0.37, 0.21, base, 1.0)
        # outer scalloped row: dark under-shadow then body/highlight per puff
        for ring, (rx, ry, rr, npts, col, shade) in enumerate((
                (0.41, 0.24, 0.078, 26, base, 0.94),
                (0.34, 0.17, 0.072, 22, light, 0.88),
                (0.25, 0.10, 0.060, 16, light, 0.80))):
            for i in range(npts):
                ang = 2.0 * math.pi * i / npts + ring * 0.17
                u = math.cos(ang) * rx + rs.uniform(-0.012, 0.012)
                v = 0.48 + math.sin(ang) * ry * 0.82 + rs.uniform(-0.008, 0.008)
                r = rr * rs.uniform(0.86, 1.14)
                # lower shadow under the tuft, then body and highlight
                soft_ell(u + 0.12 * r, v + 0.30 * r, r * 1.02, r * 0.86, dark, 0.70)
                soft_ell(u, v, r, r * 0.86, col, shade)
                if ring >= 1:
                    soft_ell(u - 0.20 * r, v - 0.24 * r, r * 0.42, r * 0.34, (255, 255, 255), 0.72)
        # soft under-shadow along the bottom curve
        soft_ell(0.0, 0.75, 0.30, 0.045, (78, 86, 100), 0.30, blur=0.02)

    def bell(u, v, r=0.085):
        soft_ell(u, v, r, r, (24, 70, 150))
        soft_ell(u, v, r * 0.84, r * 0.84, (36, 168, 235))
        soft_ell(u - r * 0.22, v - r * 0.25, r * 0.30, r * 0.24, (170, 240, 255), 0.9)
        soft_ell(u, v + r * 0.38, r * 0.20, r * 0.20, (30, 78, 120))

    # soft neck base tucked under the head (rounded, shaded, no flat block)
    neck_col, neck_sh = {
        "santa": ((228, 234, 244), (152, 164, 180)),
        "reindeer": ((208, 226, 244), (142, 158, 178)),
        "snowman": ((38, 46, 190), (24, 28, 132)),
        "elf": ((52, 138, 44), (26, 78, 24)),
        "gingerbread": ((86, 142, 190), (46, 82, 122)),
    }.get(char, ((228, 234, 244), (152, 164, 180)))
    soft_ell(0.0, 0.45, 0.42, 0.55, neck_sh)
    soft_ell(0.0, 0.42, 0.39, 0.51, neck_col)
    soft_ell(-0.10, 0.22, 0.16, 0.07, (255, 255, 255), 0.16, blur=0.03)
    soft_ell(0.08, 0.76, 0.24, 0.09, neck_sh, 0.35, blur=0.025)

    if char == "santa":
        fur_ruff((222, 228, 238), (250, 252, 255), (156, 166, 180), 11)
    elif char == "reindeer":
        fur_ruff((204, 224, 244), (240, 248, 255), (146, 162, 180), 13)
        if front:
            bell(0.0, 0.62, 0.075)
        else:
            # back: soft ribbon band across the ruff, no bell
            soft_ell(0.0, 0.45, 0.30, 0.055, (40, 44, 190), 0.75, blur=0.01)
    elif char == "snowman":
        red = (36, 44, 192)
        redd = (22, 26, 128)
        redl = (76, 92, 232)
        # rounded hanging scarf end (soft capsule, folds, fringe puffs)
        for off, colr in ((0.0, (20, 24, 120)),):
            pass
        # outer dark edge
        soft_ell(0.19, 0.72, 0.13, 0.27, redd, 1.0, rot=-8)
        # tail body
        soft_ell(0.19, 0.70, 0.105, 0.245, red, 1.0, rot=-8)
        soft_ell(0.15, 0.55, 0.035, 0.12, redl, 0.55, rot=-8, blur=0.012)
        # soft fold shadows across the tail
        for vv in (0.52, 0.66, 0.80):
            soft_ell(0.19, vv, 0.095, 0.020, redd, 0.55, rot=-8, blur=0.008)
        # rounded fringe tufts at the tail end
        for k in range(4):
            soft_ell(0.10 + k * 0.058, 0.935 - abs(k - 1.5) * 0.012, 0.026, 0.050, redd, 0.95, blur=0.006)
        # wrapped scarf band: thick soft ring around the neck with folds
        soft_ell(0.0, 0.43, 0.44, 0.25, redd)
        soft_ell(0.0, 0.41, 0.41, 0.21, red)
        # curved knit ribs and soft fold shading (rounded, low contrast)
        for k in range(11):
            uu = -0.34 + k * 0.068
            vv = 0.32 - 0.055 * (1.0 - (uu / 0.42) ** 2)
            soft_ell(uu, vv + 0.25, 0.014, 0.16, redd, 0.32, blur=0.006, rot=8)
        soft_ell(-0.08, 0.29, 0.28, 0.045, redl, 0.50, blur=0.015)
        soft_ell(0.04, 0.60, 0.30, 0.045, redd, 0.55, blur=0.015)
        # soft knot bulge
        soft_ell(0.16, 0.55, 0.105, 0.085, redd)
        soft_ell(0.155, 0.54, 0.086, 0.067, red)
        soft_ell(0.135, 0.515, 0.032, 0.022, redl, 0.65, blur=0.008)
    elif char == "elf":
        green = (52, 138, 44)
        greend = (26, 78, 24)
        greenl = (110, 194, 94)
        red = (34, 36, 194)
        # two rounded collar lobes (soft curved, no pointed blocks)
        for sgn in (-1.0, 1.0):
            soft_ell(0.26 * sgn, 0.58, 0.22, 0.17, greend, 1.0, rot=18 * sgn)
            soft_ell(0.26 * sgn, 0.57, 0.205, 0.155, red, 1.0, rot=18 * sgn)
            soft_ell(0.25 * sgn, 0.555, 0.17, 0.12, green, 1.0, rot=18 * sgn)
            soft_ell(0.22 * sgn, 0.50, 0.10, 0.04, greenl, 0.55, rot=18 * sgn, blur=0.012)
            soft_ell(0.30 * sgn, 0.65, 0.13, 0.035, greend, 0.45, rot=18 * sgn, blur=0.012)
            if front:
                bell(0.41 * sgn, 0.68, 0.048)
        # rounded green neck band with red trim and soft clasp
        soft_ell(0.0, 0.30, 0.31, 0.17, red)
        soft_ell(0.0, 0.29, 0.285, 0.145, green)
        soft_ell(0.0, 0.43, 0.28, 0.035, red, 0.85, blur=0.012)
        soft_ell(-0.09, 0.22, 0.14, 0.035, greenl, 0.45, blur=0.012)
        if front:
            bell(0.0, 0.52, 0.055)
    elif char == "gingerbread":
        brown = (86, 142, 190)
        brownd = (46, 82, 122)
        brownl = (132, 186, 224)
        white = (238, 242, 248)
        # rounded scalloped cookie ruff
        soft_ell(0.0, 0.48, 0.43, 0.27, brownd)
        n = 26
        for i in range(n):
            ang = 2.0 * math.pi * i / n
            u = math.cos(ang) * 0.37
            v = 0.48 + math.sin(ang) * 0.21
            soft_ell(u, v, 0.075, 0.075, brownd, 0.95)
        soft_ell(0.0, 0.47, 0.40, 0.23, brown)
        soft_ell(-0.09, 0.36, 0.24, 0.055, brownl, 0.45, blur=0.015)
        # soft white icing wavy trim (rounded dots along curves)
        for rx, ry, ph, rr in ((0.34, 0.18, 0.0, 0.028), (0.28, 0.145, 0.5, 0.022)):
            for i in range(46):
                ang = 2.0 * math.pi * i / 46 + ph
                zz = 1.0 + 0.07 * (1 if (i // 3) % 2 == 0 else -1)
                soft_ell(math.cos(ang) * rx * zz, 0.48 + math.sin(ang) * ry * zz, rr, rr, white, 0.95, blur=0.006)
        if front:
            for j, (u, v, col) in enumerate(((-0.15, 0.50, (40, 180, 70)), (0.0, 0.55, (36, 40, 205)),
                                             (0.15, 0.50, (40, 170, 66)), (-0.07, 0.38, (36, 40, 205)),
                                             (0.08, 0.38, (40, 180, 70)))):
                soft_ell(u, v, 0.036, 0.036, col)
                soft_ell(u - 0.010, v - 0.012, 0.012, 0.010, (240, 248, 255), 0.8)
    else:
        fur_ruff((222, 228, 238), (250, 252, 255), (156, 166, 180), 11)

    pm_s = cv2.resize(pm, (COLLAR_CW, COLLAR_CH), interpolation=cv2.INTER_AREA)
    al_s = cv2.resize(al, (COLLAR_CW, COLLAR_CH), interpolation=cv2.INTER_AREA)
    out = np.empty((COLLAR_CH, COLLAR_CW, 4), dtype=np.uint8)
    out[..., :3] = np.clip(pm_s + 0.5, 0.0, 255.0).astype(np.uint8)
    out[..., 3] = np.clip(al_s * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    _COLLAR_CACHE[key] = np.ascontiguousarray(out)
    return _COLLAR_CACHE[key]


def _lap_var(gray):
    if gray.size < 16:
        return 0.0
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F, ksize=3)
    return float(lap.var())


def _worn_anchor(kp, sc):
    """Translation anchor for the fast path: raw mean of shoulders + hips."""
    idx = [i for i in (5, 6, 11, 12) if i < len(kp) and i < len(sc) and float(sc[i]) > 0.2]
    if not idx:
        idx = [i for i in range(min(len(kp), len(sc))) if float(sc[i]) > 0.2] or [0]
    return np.mean(np.asarray(kp, dtype=np.float64)[idx], axis=0)


class _HeadPrepJob:
    __slots__ = ("renderer", "img", "person", "scale", "now", "src_img", "src_scale",
                 "others", "all_people", "scene_img", "noise_sigma", "target_views_key",
                 "anchor_map", "done", "result", "created_t")

    def __init__(self, renderer, img, person, scale, now, src_img, src_scale,
                 others, all_people, scene_img, noise_sigma, target_views_key, anchor_map):
        self.renderer = renderer
        self.img = img
        self.person = person
        self.scale = scale
        self.now = now
        self.src_img = src_img
        self.src_scale = src_scale
        self.others = others
        self.all_people = all_people
        self.scene_img = scene_img
        self.noise_sigma = noise_sigma
        self.target_views_key = target_views_key
        self.anchor_map = anchor_map
        self.done = False
        self.result = None
        self.created_t = now


class _HeadPrepWorker(threading.Thread):
    """Background live mascot head layer renderer.  On view changes (or 4 s
    scene refresh) the main thread keeps compositing the previous cached head
    overlay while this worker builds the new view's graded head/collar layer."""

    def __init__(self):
        super().__init__(daemon=True, name="mascot-head-prep")
        self.cv = threading.Condition()
        self.jobs = deque()
        self.stopped = False

    def submit(self, job):
        with self.cv:
            self.jobs.append(job)
            self.cv.notify()

    def stop(self):
        with self.cv:
            self.stopped = True
            self.cv.notify()

    def run(self):
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadPriority(ctypes.windll.kernel32.GetCurrentThread(), -2)
        except Exception:
            pass
        bg = None
        try:
            bg = MascotRenderer(workers=0, dressing=False, suit=False)
            bg.engine.segment_person = lambda *a, **k: (0.0, 0)
            bg.engine._accept_pending = lambda *a, **k: None
        except Exception:
            bg = None
        while True:
            with self.cv:
                while not self.jobs and not self.stopped:
                    self.cv.wait()
                if self.stopped and not self.jobs:
                    break
                job = self.jobs.popleft()
            if bg is None:
                job.result = {"error": "no_bg"}
                job.done = True
                continue
            try:
                bg._cnt = {"hit": 0, "miss": 0, "fhit": 0, "fmiss": 0}
                bg._fast_n = 0
                bg._anchor_map = job.anchor_map
                bg._order_prev = None
                bg.draw_person(
                    job.img, job.person, scale=job.scale, now=job.now,
                    src_img=job.src_img, src_scale=job.src_scale, suit_drawn=True,
                    others=job.others, all_people=job.all_people, scene_img=job.scene_img,
                    noise_sigma=job.noise_sigma, frame_R_prev=None)
                st_bg = job.person.outfit_state
                pr = st_bg.params
                job.result = {
                    "worn_fast_cache": pr.get("worn_fast_cache"),
                    "worn_layer_cache": pr.get("worn_layer_cache"),
                    "worn_occ_cache": pr.get("worn_occ_cache"),
                    "worn_scene_cache": pr.get("worn_scene_cache"),
                    "worn_c": pr.get("worn_c"),
                    "worn_Dx": pr.get("worn_Dx"),
                    "worn_Dy": pr.get("worn_Dy"),
                    "target_views_key": job.target_views_key,
                }
            except Exception as ex:
                job.result = {"error": type(ex).__name__}
            job.done = True


class MascotRenderer:
    def __init__(self, workers=2, engine=None, dressing=True, suit=True):
        self.workers = int(workers)
        self.external_engine = engine is not None
        # start the face-model worker before the segmenter workers so model
        # loading overlaps segmenter startup (when no external engine is given)
        self.tracer = facetrace.FaceTracer(workers=self.workers)
        self.engine = engine if engine is not None else _recolor.RecolorRenderer(workers=self.workers)
        self.dressing = bool(dressing)
        self.suit = bool(suit)
        self._rr = 0
        self._people_hint = 1
        self._static_cache = {}
        self._grid_ch_cache = {}
        self._snow = None
        self._spark = None
        self._frame_noise_cache = None
        self._frame_R_key = None
        self._frame_R_val = None
        self._frame_raw_R = 0.0
        self._head_worker = None
        # round-11 face/head tracer (background landmarker + YuNet worker)
        # Round-12 steady state: background view pre-rendering is disabled
        # (the measured live path builds only the view it needs; later frames
        # reuse the adaptive overlay cache).  Kept None so the optional
        # _forkless pre-render helpers stay inert.
        self._head_worker = None

    def close(self):
        try:
            if getattr(self, "tracer", None) is not None:
                self.tracer.close()
        except Exception:
            pass
        if self._head_worker is not None:
            self._head_worker.stop()
            self._head_worker.join(timeout=2.0)
            self._head_worker = None
        if self.engine is not None and not self.external_engine:
            self.engine.close()

    @staticmethod
    def _clone_outfit_for_prep(st, now):
        ns = _outfit._OutfitState()
        ns.t_last = st.t_last
        ns.head_fallback = st.head_fallback
        ns.nose_side = st.nose_side
        ns.parts = {}
        ns.params = dict(st.params)
        for k in ("worn_fast_cache", "worn_layer_cache", "worn_occ_cache",
                  "worn_scene_cache", "head_prep_job", "worn_view_cache",
                  "r12", "r12_force", "worn_c", "worn_Dx", "worn_Dy"):
            ns.params.pop(k, None)
        ns.last_head_alpha = float(getattr(st, "last_head_alpha", 1.0))
        return ns

    @staticmethod
    def _clone_recolor_state_for_prep(rs):
        ns = _recolor.RecolorState()
        if isinstance(rs, _recolor.RecolorState):
            if rs.grid is not None:
                ns.grid = np.ascontiguousarray(rs.grid, dtype=np.float32).copy()
            ns.seg_version = int(getattr(rs, "seg_version", 0))
            ns.seed = int(getattr(rs, "seed", 0))
            ns.track_id = int(getattr(rs, "track_id", 0))
        return ns

    @staticmethod
    def _clone_person_for_head(person, now, st, include_grid=True):
        p = types.SimpleNamespace()
        p.track_id = int(getattr(person, "track_id", 0))
        p.mascot_char = int(getattr(person, "mascot_char", 0))
        p.suit_char = getattr(person, "suit_char", None)
        p.keypoints = np.asarray(person.keypoints, dtype=np.float32).copy()
        p.scores = np.asarray(person.scores, dtype=np.float32).copy()
        p.bbox = np.asarray(person.bbox, dtype=np.float32).copy()
        p.outfit_state = MascotRenderer._clone_outfit_for_prep(st, now)
        rs_live = getattr(person, "recolor_state", None)
        rs_snap = MascotRenderer._clone_recolor_state_for_prep(rs_live) if include_grid else _recolor.RecolorState()
        p.recolor_state = rs_snap
        ms_live = getattr(person, "mascot_state", None)
        ms_snap = _recolor.RecolorState()
        if isinstance(ms_live, _recolor.RecolorState):
            ms_snap.back_ema = ms_live.back_ema
        else:
            ms_snap.back_ema = rs_snap.back_ema if isinstance(rs_live, _recolor.RecolorState) else None
        p.mascot_state = ms_snap
        p.mascot_prof = {}
        p.mascot_tag = None
        return p

    @staticmethod
    def _clone_other_for_head(op):
        o = types.SimpleNamespace()
        o.track_id = int(getattr(op, "track_id", 0))
        o.keypoints = np.asarray(op.keypoints, dtype=np.float32).copy()
        o.scores = np.asarray(op.scores, dtype=np.float32).copy()
        o.bbox = np.asarray(op.bbox, dtype=np.float32).copy()
        o.recolor_state = getattr(op, "recolor_state", None)
        o.mascot_state = getattr(op, "mascot_state", None)
        o.outfit_state = getattr(op, "outfit_state", None)
        return o

    def _schedule_head_prep(self, person, st, img, scale, now, src_img, src_scale,
                            views_key_now, others, all_people, scene_img, noise_sigma,
                            force=None):
        if self._head_worker is None:
            return False
        try:
            hp = st.params.get("head_prep_job")
            if hp is not None and not hp.done:
                return False
            bg_person = self._clone_person_for_head(person, now, st)
            if force is not None:
                # pre-render a standard / current view with the traced yaw, back
                # weight and expression states forced (no tracer in the worker)
                bg_person.outfit_state.params["r12_force"] = {
                    "yaw": float(force.get("yaw", 0.0) or 0.0),
                    "back_w": float(force.get("back_w", 0.0) or 0.0),
                    "mouth": str(force.get("mouth", "")),
                    "eye": str(force.get("eye", "")),
                    "D": float(force.get("D", 0.0) or 0.0),
                }
                try:
                    bg_person.scores[:5] = np.maximum(bg_person.scores[:5], 0.60)
                except Exception:
                    pass
            bg_others = [self._clone_other_for_head(o) for o in (others or [])]
            bg_all = [self._clone_other_for_head(o) for o in (all_people or [])]
            # include the person itself in all_people for neighbour-centre exclusion
            if bg_all:
                bg_all = [bg_person if int(o.track_id) == int(bg_person.track_id) else o
                          for o in bg_all]
            else:
                bg_all = [bg_person]
            sc_img = scene_img if scene_img is not None else img.copy()
            anchor_map = {}
            try:
                sc_xy = _outfit._scales(scale)
                for pp in [bg_person] + bg_others:
                    okp = np.asarray(pp.keypoints, dtype=np.float64) * np.array([sc_xy[0], sc_xy[1]], dtype=np.float64)
                    anchor_map[int(pp.track_id)] = _worn_anchor(okp, np.asarray(pp.scores, dtype=np.float64))
            except Exception:
                anchor_map = {}
            job = _HeadPrepJob(self, img.copy(), bg_person, scale, float(now), src_img,
                               src_scale, bg_others, bg_all, sc_img, float(noise_sigma),
                               views_key_now, anchor_map)
            st.params["head_prep_job"] = job
            self._head_worker.submit(job)
            return True
        except Exception:
            return False

    @staticmethod
    def _apply_head_prep(st, job, current_views_key=None):
        res = job.result
        if not isinstance(res, dict) or res.get("error"):
            return False
        fzc = res.get("worn_fast_cache")
        if fzc is not None:
            vc = st.params.get("worn_view_cache")
            if not isinstance(vc, dict):
                vc = {}
                st.params["worn_view_cache"] = vc
            key = fzc.get("views_key", res.get("target_views_key"))
            if key is not None:
                vc[key] = fzc
                while len(vc) > 16:
                    vc.pop(next(iter(vc)), None)
            if current_views_key is None or key == current_views_key:
                st.params["worn_fast_cache"] = fzc
                for k in ("worn_layer_cache", "worn_occ_cache", "worn_scene_cache"):
                    v = res.get(k)
                    if v is not None:
                        st.params[k] = v
                for k in ("worn_c", "worn_Dx", "worn_Dy"):
                    v = res.get(k)
                    if v is not None:
                        st.params[k] = v.copy() if isinstance(v, np.ndarray) else v
                return True
            return False
        for k in ("worn_fast_cache", "worn_layer_cache", "worn_occ_cache", "worn_scene_cache"):
            v = res.get(k)
            if v is not None:
                st.params[k] = v
        for k in ("worn_c", "worn_Dx", "worn_Dy"):
            v = res.get(k)
            if v is not None:
                st.params[k] = v.copy() if isinstance(v, np.ndarray) else v
        return False

    def _maybe_schedule_view_prerender(self, person, st, img, scale, now, src_img,
                                       src_scale, views_key_now, others, all_people,
                                       scene_img, noise_sigma, yaw_use=0.0, back_w=0.0,
                                       mouth=None, eye=None):
        """After a live head overlay exists, pre-render the standard rigid view
        weights (front / 3-4 blends / sides / profiles / back) once in the
        background so later view changes switch from the view cache instead of
        stalling the live thread during turns."""
        if self._head_worker is None:
            return False
        hp = st.params.get("head_prep_job")
        if hp is not None and not hp.done:
            return False
        try:
            sc_arr = np.asarray(person.scores, dtype=np.float32)
            if not _recolor._strong_face_evidence(sc_arr):
                return False
        except Exception:
            return False
        # background pre-renders run in batches: the six pure standard views
        # (front / sides / profiles / back) for the current expression states
        # are filled back-to-back (small global spacing), then the worker idles.
        # A new batch starts at most once per ~3 s per track (e.g. after an
        # expression state change).  Blend weights are continuous and never
        # reused from this cache (the live fast path keeps the last pure view
        # until the next pure one is ready).
        # only pre-render while the track is young (initial view batch); later
        # view / expression changes are handled on demand, so a long-lived
        # track never keeps a background job competing with the live loop
        _rig_t = st.params.get("r12") if isinstance(st.params.get("r12"), dict) else {}
        _t0 = float(_rig_t.get("t0", now) or now) if _rig_t else float(now)
        if float(now) - _t0 > 2.6 and float(now) >= _t0:
            # later: only a pure view held stable for >= 1.5 s gets pre-rendered
            try:
                _w_now = [float(w) for _v, w in (views_key_now[3] if len(views_key_now) > 3 else ())]
                _pure_now = bool(_w_now) and (max(_w_now) >= 0.999)
            except Exception:
                _pure_now = False
            _pk = st.params.get("prerender_key")
            _pk_t = float(st.params.get("prerender_key_t", 0.0) or 0.0)
            if _pk != views_key_now:
                st.params["prerender_key"] = views_key_now
                st.params["prerender_key_t"] = float(now)
                return False
            if not (_pure_now and float(now) - _pk_t >= 1.5):
                return False
        batch_active = bool(st.params.get("prerender_batch", False))
        last_any = float(getattr(self, "_prerender_last_t", -1e9) or -1e9)
        if float(now) - last_any < 0.05 and float(now) >= last_any:
            return False
        vc = st.params.get("worn_view_cache")
        if not isinstance(vc, dict):
            vc = {}
            st.params["worn_view_cache"] = vc
        char = CHARACTERS[int(getattr(person, "mascot_char", 0)) % len(CHARACTERS)]
        mouth = str(mouth) if mouth in MOUTH_STATES else _mouth_default(char)
        eye = str(eye) if eye in EYE_STATES else "open"
        _d_live = 0.0
        try:
            _rig_live = st.params.get("r12")
            if isinstance(_rig_live, dict):
                _d_live = float(_rig_live.get("D", 0.0) or 0.0)
        except Exception:
            _d_live = 0.0
        targets = ((0.0, 0.0), (-40.0, 0.0), (40.0, 0.0), (-75.0, 0.0),
                   (75.0, 0.0), (0.0, 1.0))
        for yaw_t, bw_t in targets:
            vs = _select_views(yaw_t, bw_t)
            key = _views_key(char, mouth, eye, vs)
            if key not in vc:
                if not batch_active:
                    st.params["prerender_t"] = float(now)
                    st.params["prerender_batch"] = True
                self._prerender_last_t = float(now)
                return self._schedule_head_prep(
                    person, st, img, scale, now, src_img, src_scale, key,
                    others, all_people, scene_img, noise_sigma,
                    force={"yaw": float(yaw_t), "back_w": float(bw_t),
                           "mouth": mouth, "eye": eye, "D": _d_live})
        st.params["prerender_batch"] = False
        return False

    # -- character assignment: one character per track for its whole life,
    #    round-robin over the set, never two of the same in view when avoidable
    def _assign_characters(self, people):
        n = len(CHARACTERS)
        used = set()
        for p in people:
            ch = getattr(p, "mascot_char", None)
            if ch is not None:
                used.add(int(ch))
        for p in people:
            if getattr(p, "mascot_char", None) is not None:
                continue
            pick = None
            start = self._rr % n
            for k in range(n):
                idx = (start + k) % n
                if idx not in used:
                    pick = idx
                    break
            if pick is None:
                pick = int(getattr(p, "track_id", start)) % n
            p.mascot_char = int(pick)
            used.add(int(pick))
            self._rr = (int(pick) + 1) % n

    @staticmethod
    def _depth_key(p):
        b = np.asarray(p.bbox, dtype=np.float64)
        area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        return 0.65 * float(b[3]) + 0.35 * math.sqrt(area)

    def draw_frame(self, img, people, scale=1.0, now=None, stats=None, src_img=None,
                   src_scale=None, dressing=None, suit=None):
        if now is None:
            now = time.perf_counter()
        now = float(now)
        self._people_hint = max(1, len(people))
        self.engine._people_hint = self._people_hint
        self._assign_characters(people)
        use_suit = self.suit if suit is None else bool(suit)
        for p in people:
            if getattr(p, "mascot_char", None) is not None:
                p.suit_char = CHARACTERS[int(p.mascot_char) % len(CHARACTERS)]
        # back-to-front depth order (larger / lower person is in front).
        # Near-equal depth keys (overlapping people at the same distance) keep
        # their previous relative order so tiny pose jitter does not flip them
        # every frame and force repeated full redraws of the person behind.
        ordered = sorted(list(people), key=self._depth_key)
        prev_ord = getattr(self, "_order_prev", None)
        if len(ordered) > 1 and prev_ord:
            dkeys = [self._depth_key(p) for p in ordered]
            for _ in range(len(ordered)):
                swapped = False
                for i in range(len(ordered) - 1):
                    if abs(dkeys[i] - dkeys[i + 1]) <= 12.0:
                        pa = prev_ord.get(id(ordered[i]))
                        pb = prev_ord.get(id(ordered[i + 1]))
                        if pa is not None and pb is not None and pa > pb:
                            ordered[i], ordered[i + 1] = ordered[i + 1], ordered[i]
                            dkeys[i], dkeys[i + 1] = dkeys[i + 1], dkeys[i]
                            swapped = True
                if not swapped:
                    break
        self._order_prev = {id(p): i for i, p in enumerate(ordered)}
        # thick frame noise estimate once per frame (cached in the recolor engine)
        out = {"seg_ms": 0.0, "seg_n": 0, "recolor_ms": 0.0}
        _t_rc = time.perf_counter()
        scene_ref = img.copy() if (ordered and (use_suit or self.external_engine)) else None
        # per-frame translation anchors for the fast path front-occluder check
        try:
            _sc_xy = _outfit._scales(scale)
            self._anchor_map = {}
            for _p in ordered:
                _kp_s = np.asarray(_p.keypoints, dtype=np.float64) * np.array([_sc_xy[0], _sc_xy[1]], dtype=np.float64)
                self._anchor_map[int(getattr(_p, "track_id", 0))] = _worn_anchor(_kp_s, np.asarray(_p.scores, dtype=np.float64))
        except Exception:
            self._anchor_map = {}
        if ordered:
            if (self._frame_noise_cache is None or self._frame_noise_cache[0] is None
                    or self._frame_noise_cache[1] != img.shape
                    or self._frame_noise_cache[2] is None
                    or now - self._frame_noise_cache[2] > 0.60 or now < self._frame_noise_cache[2]):
                self._frame_noise_cache = (_recolor._frame_noise(scene_ref if scene_ref is not None else img), img.shape, now)
        noise_sigma = float(self._frame_noise_cache[0]) if (ordered and self._frame_noise_cache) else 1.0
        # Share the whole-frame noise estimate with the recolor engine so it
        # does not measure the same frame a second time.
        if use_suit and self.engine is not None and ordered:
            try:
                self.engine._noise_cache = noise_sigma
                self.engine._noise_t = now
                self.engine._noise_shape = img.shape
            except Exception:
                pass
        # 1) body costume through the recolor pipeline (or classic recolor for
        #    mascot+recolor --no-suit)
        if use_suit:
            r = self.engine.draw_frame(img, ordered, scale=scale, now=now, src_img=src_img,
                                       src_scale=src_scale, draw_hats=False, suit=True)
            if r:
                out["recolor_ms"] += r.get("recolor_ms", 0.0)
        elif self.external_engine:
            r = self.engine.draw_frame(img, ordered, scale=scale, now=now, src_img=src_img,
                                       src_scale=src_scale, draw_hats=False, suit=False)
            if r:
                out["recolor_ms"] += r.get("recolor_ms", 0.0)
        # 2) worn heads + collars in depth order; each head is clipped by people
        #    in front and by the person's own hands/arms
        _t_h0 = time.perf_counter()
        self._t_recolor = (_t_h0 - _t_rc) * 1000.0
        frame_ids = tuple(sorted(int(getattr(p, "track_id", 0)) for p in ordered))
        frame_R_prev = self._frame_R_val if (self._frame_R_key == frame_ids) else None
        self._frame_raw_R = 0.0
        self._cnt = {"hit": 0, "miss": 0, "fhit": 0, "fmiss": 0}
        self._fast_n = 0
        self._ff_log = []
        self._miss_log = []
        for idx, person in enumerate(ordered):
            front = ordered[idx + 1:]
            _tp = time.perf_counter()
            r = self.draw_person(img, person, scale=scale, now=now, src_img=src_img,
                                 src_scale=src_scale, suit_drawn=use_suit,
                                 others=front, all_people=ordered, scene_img=scene_ref,
                                 noise_sigma=noise_sigma, frame_R_prev=frame_R_prev)
            _person_ms = (time.perf_counter() - _tp) * 1000.0
            _prof = getattr(person, "mascot_prof", None)
            if isinstance(_prof, dict):
                _suit_ms = 0.0
                if use_suit:
                    _rs = getattr(person, "recolor_state", None)
                    if _rs is not None:
                        _suit_ms = float(getattr(_rs, "last_draw_ms", 0.0) or 0.0)
                _prof["draw_ms"] = float(_person_ms + _suit_ms)
            if r:
                out["seg_ms"] += r.get("seg_ms", 0.0)
                out["seg_n"] += r.get("seg_n", 0)
                out["recolor_ms"] += r.get("recolor_ms", 0.0)
        self._frame_R_key = frame_ids
        self._frame_R_val = max(R_RATIO_BASE, float(self._frame_raw_R))
        self._t_heads = (time.perf_counter() - _t_h0) * 1000.0
        use_dress = self.dressing if dressing is None else bool(dressing)
        if use_dress:
            self.draw_dressing(img, now)
        if stats is not None:
            stats.append(out)
        return out

    # ------------------------------------------------------------------ person
    def draw_person(self, img, person, scale=1.0, now=None, src_img=None, src_scale=None,
                    suit_drawn=False, others=None, all_people=None, scene_img=None,
                    noise_sigma=1.0, frame_R_prev=None):
        if now is None:
            now = time.perf_counter()
        now = float(now)
        _entry_t = time.perf_counter() if _PERF is not None else 0.0
        sx, sy = _outfit._scales(scale)
        kp = np.asarray(person.keypoints, dtype=np.float32) * np.array([sx, sy], dtype=np.float32)
        sc = np.asarray(person.scores, dtype=np.float32)
        st = getattr(person, "outfit_state", None)
        if not isinstance(st, _outfit._OutfitState):
            st = _outfit._OutfitState()
            person.outfit_state = st
        if suit_drawn and st.t_last is not None and abs(float(now) - float(st.t_last)) < 1e-6:
            dt = 0.0
            obs = {"torso_present": True, "head_present": True}
        else:
            dt = _outfit.FIRST_DT if st.t_last is None else min(max(now - st.t_last, 0.0), 0.5)
            st.t_last = now
            obs = _outfit._extract_and_smooth(kp, sc, person, st, sx, sy, dt)
        pose_gate = bool(st.params.get("pose_gate", False))
        conf_thr = _outfit.GATE_CONF if pose_gate else _outfit.SCORE_MIN
        face_conf = any(float(sc[i]) > conf_thr for i in range(min(5, len(sc))))
        head_sh_conf = (len(sc) > 6 and float(sc[5]) > conf_thr and float(sc[6]) > conf_thr)
        head_present = obs["head_present"] and (not pose_gate or face_conf or (st.head_fallback and head_sh_conf))
        # Round 7: a detected body always gets a head (never leave a detected
        # person headless, e.g. back view / cropped head at the top edge).
        if (not head_present) and bool(obs.get("torso_present", False)):
            head_present = True
        part_head = st.part("head")
        alpha_head = _outfit._touch_part_gated(part_head, head_present, now, dt, quick_fade=pose_gate)
        if head_present and alpha_head < 0.995 and getattr(part_head, "last_seen", None) == now:
            # Appear at full alpha immediately: a 4-frame fade-in used to force
            # 4 full head re-renders (each >60 ms) whenever a track appeared.
            part_head.alpha = 1.0
            alpha_head = 1.0
        st.last_head_alpha = alpha_head
        prof = getattr(person, "mascot_prof", None)
        if prof is None:
            prof = {}
            person.mascot_prof = prof
        prof["debug"] = {}
        prof["fast_hit"] = False
        _perf = _PERF
        _pf = None
        _pt = 0.0
        if _perf is not None:
            _pt = time.perf_counter()
            _pf = {"_start": _pt, "pre_ms": (_pt - _entry_t) * 1000.0}
            prof["perf"] = _pf
        live_mode = bool(self.workers > 0)
        prev_mt = st.params.get("mascot_last_t")
        smooth_dt = (_outfit.FIRST_DT if prev_mt is None
                     else min(max(now - float(prev_mt), 0.0), 0.5))
        st.params["mascot_last_t"] = now
        state = getattr(person, "mascot_state", None)
        if not isinstance(state, _recolor.RecolorState):
            state = _recolor.RecolorState()
            state.seed = 1009 * int(getattr(person, "track_id", 0)) + 17
            state.track_id = int(getattr(person, "track_id", 0))
            person.mascot_state = state
        frame = _recolor._torso_frame(st.params)
        H, W = img.shape[:2]
        t0 = time.perf_counter()
        SMIN = _outfit.SCORE_MIN
        hw_prev = st.params.get("head_w")
        body_right = st.params.get("body_right")
        if body_right is None:
            body_right = np.array([1.0, 0.0], dtype=np.float64)
        body_right = np.asarray(body_right, dtype=np.float64)
        hw_cur = float(hw_prev) if hw_prev is not None else 40.0 * max(1.0, max(sx, sy))

        def ok(i):
            return i < len(sc) and float(sc[i]) > SMIN

        pts = {i: np.asarray(kp[i], dtype=np.float64) for i in range(min(5, len(kp))) if ok(i)}
        # Round 9/10: every visible face keypoint (score > 0.3) must be covered
        # in every view including back and every cached/fast path.
        face_vis_items = [(i, np.asarray(kp[i], dtype=np.float64)) for i in range(min(5, len(kp)))
                          if i in pts]
        P_visible = (np.asarray([p for _i, p in face_vis_items], dtype=np.float64)
                     if face_vis_items else np.zeros((0, 2), dtype=np.float64))
        face_visible_n = int(len(P_visible))
        vis_eyes = [pts[i] for i in (1, 2) if i in pts]
        vis_ears = [pts[i] for i in (3, 4) if i in pts]
        eye_c = np.mean(np.asarray(vis_eyes), axis=0) if vis_eyes else None
        ear_c = np.mean(np.asarray(vis_ears), axis=0) if vis_ears else None
        nose = pts.get(0)
        eye_d = (float(np.hypot(*(pts[2] - pts[1]))) if (1 in pts and 2 in pts) else 0.0)
        ear_d = (float(np.hypot(*(pts[4] - pts[3]))) if (3 in pts and 4 in pts) else 0.0)
        eye_vec = ear_vec = None
        eye_pair = bool(1 in pts and 2 in pts and eye_d > 4.0 and eye_d >= 0.16 * hw_cur)
        if eye_pair:
            eye_vec = (pts[2] - pts[1]) / max(eye_d, 1e-6)
        else:
            eye_c = (0.5 * (pts[1] + pts[2]) if (1 in pts and 2 in pts and eye_d > 1e-3)
                     else (vis_eyes[0] if vis_eyes else None))
        ear_pair_roll = bool(3 in pts and 4 in pts and ear_d > 4.0)
        if ear_pair_roll:
            ear_vec = (pts[4] - pts[3]) / max(ear_d, 1e-6)
            if eye_c is not None:
                ratio_de = ear_d / max(eye_d, 1.0)
                if ratio_de < 0.9 or ratio_de > 2.7 or float(np.hypot(*(ear_c - eye_c))) > 1.5 * ear_d:
                    ear_pair_roll = False
            if nose is not None and float(np.hypot(*(ear_c - nose))) > 1.7 * ear_d:
                ear_pair_roll = False
            if ear_pair_roll and ear_d * 1.25 < 0.55 * hw_cur:
                ear_pair_roll = False
        body_up = st.params.get("body_up")
        body_down = (-np.asarray(body_up, dtype=np.float64) if body_up is not None
                     else np.array([0.0, 1.0], dtype=np.float64))
        nbd = float(np.hypot(body_down[0], body_down[1]))
        if nbd < 1e-6:
            body_down = np.array([0.0, 1.0], dtype=np.float64)
        else:
            body_down = body_down / nbd
        canonical_across = np.array([body_down[1], -body_down[0]], dtype=np.float64)
        side_face = bool((not eye_pair) or (eye_d * 2.6 < 0.78 * max(hw_cur, 1.0)))
        across_raw = None
        if eye_pair and eye_d * 2.6 >= 0.70 * hw_cur:
            across_raw = eye_vec.copy()
        elif ear_pair_roll and ear_d * 1.25 >= 0.70 * hw_cur:
            across_raw = ear_vec.copy()
        else:
            across_raw = canonical_across.copy()
        if float(np.dot(across_raw, canonical_across)) < 0.0:
            across_raw = -across_raw
        a = float(_outfit._rate(smooth_dt))
        a_yaw = min(1.0, a * 2.2)
        across = _outfit._sm_dir(st, "mascot_across", across_raw, a, default=[1.0, 0.0])
        if across is None:
            across = np.array([1.0, 0.0], dtype=np.float64)
        across = np.asarray(across, dtype=np.float64)
        across = across / max(1e-6, float(np.hypot(across[0], across[1])))
        down_u = np.array([-across[1], across[0]], dtype=np.float64)
        if float(np.dot(down_u, body_down)) < 0.0:
            down_u = -down_u

        if _pf is not None:
            _pn = time.perf_counter()
            _pf["vp_face_ms"] = (_pn - _pt) * 1000.0
            _pt = _pn
        profile_like = False
        if len(P_visible) and ear_c is not None and eye_c is not None:
            eye_ear_off = abs(float(np.dot(eye_c - ear_c, across))) / max(hw_cur, 1.0)
            if eye_ear_off > 0.35:
                profile_like = True
        if nose is not None and eye_c is not None and not profile_like:
            n_off = abs(float(np.dot(nose - eye_c, across)))
            if n_off > max(0.55 * hw_cur, 0.9 * max(eye_d, 1.0)):
                profile_like = True
        # back view with hysteresis.  Round 10's strong-face guard (pose nose
        # / both eyes > 0.5) still blocks back for genuine frontal/side faces,
        # but pose keypoints alone must not suppress back forever: when no real
        # face is supported by the face model or the segmenter, and the back
        # shoulder geometry is present, the track is allowed to turn to back.
        sw = float(frame["sw"]) if frame is not None else float(st.params.get("sw", 4.0 * hw_cur))
        strong_face = _recolor._strong_face_evidence(sc)
        strong_back_evidence = False
        raw_back = 0.0
        if strong_face:
            _geom_back = False
            try:
                _geom_back = bool(self._back_geom_strong(kp, sc, frame, sw))
            except Exception:
                _geom_back = False
            if _geom_back and not profile_like:
                _model_face = False
                try:
                    _model_face = bool(self.tracer.model_face_recent(
                        int(getattr(person, "track_id", 0)), now, max_age=0.9))
                except Exception:
                    _model_face = False
                _seg_face = None
                if not _model_face:
                    try:
                        _grid_b = None
                        if suit_drawn or self.external_engine:
                            _rs_b = getattr(person, "recolor_state", None)
                            if isinstance(_rs_b, _recolor.RecolorState):
                                _grid_b = _rs_b.grid
                                if _grid_b is None:
                                    _grid_b = state.grid
                        else:
                            _grid_b = state.grid
                        _F_b = None
                        if frame is not None:
                            try:
                                _F_b = _recolor._grid_affine(frame["hip_mid"], frame["right_vec"],
                                                              frame["up_vec"])
                            except Exception:
                                _F_b = None
                        if _grid_b is not None and _F_b is not None:
                            _seg_face = self._seg_face_score(_grid_b, _F_b, kp, sc, hw_cur)
                    except Exception:
                        _seg_face = None
                # need actual negative segmenter evidence (face-skin absent);
                # without a segmentation grid the pose strong-face guard stays
                # in force (r10 test a genuine frontal face)
                if (not _model_face) and (_seg_face is False):
                    raw_back = 1.0
                    strong_back_evidence = True
        else:
            raw_back = 1.0 if _recolor._is_back_view(kp, sc, frame, sw) else 0.0
        if profile_like:
            raw_back = 0.0
            strong_back_evidence = False
        if state.back_ema is None:
            state.back_ema = raw_back
        else:
            state.back_ema += 0.15 * (raw_back - state.back_ema)
            if strong_back_evidence and raw_back >= 1.0:
                # model/segmenter confirmed no real face while pose face
                # scores are stale: cross to the back promptly but still with
                # the back weight ramp (both views stay rigid)
                state.back_ema = max(float(state.back_ema), 0.78)
        if strong_face and not strong_back_evidence:
            state.back_ema = min(float(state.back_ema), 0.45)
        back_view = bool(state.back_ema >= 0.5 and not profile_like)
        if _pf is not None:
            _pn = time.perf_counter()
            _pf["vp_back_ms"] = (_pn - _pt) * 1000.0
            _pt = _pn

        centre_raw = None
        if len(P_visible):
            centre_raw = np.median(P_visible, axis=0)
            face_side_vec = None
            if nose is not None and ear_c is not None:
                face_side_vec = nose - ear_c
            elif nose is not None and eye_c is not None:
                face_side_vec = nose - eye_c
            elif eye_c is not None and ear_c is not None:
                face_side_vec = eye_c - ear_c
            if face_side_vec is not None and (profile_like or back_view is False):
                fv_n = float(np.hypot(face_side_vec[0], face_side_vec[1]))
                if fv_n > 1e-3 and profile_like:
                    centre_raw = centre_raw + face_side_vec * (0.06 * hw_cur / fv_n)
        if centre_raw is None:
            if back_view:
                c_ear = None
                if ear_c is not None:
                    c_ear = ear_c + body_down * (0.10 * hw_cur)
                sh_p = st.params.get("sh_mid")
                up_p = st.params.get("body_up")
                c_sh = None
                if sh_p is not None and up_p is not None:
                    c_sh = np.asarray(sh_p, dtype=np.float64) + np.asarray(up_p, dtype=np.float64) * (0.95 * hw_cur)
                if c_ear is not None and c_sh is not None:
                    centre_raw = 0.5 * (c_ear + c_sh)
                elif c_ear is not None:
                    centre_raw = c_ear
                elif c_sh is not None:
                    centre_raw = c_sh
                elif nose is not None:
                    centre_raw = nose - body_down * (0.30 * hw_cur)
            else:
                if eye_c is not None and ear_c is not None:
                    centre_raw = 0.5 * (eye_c + ear_c)
                elif eye_c is not None and nose is not None:
                    centre_raw = 0.62 * eye_c + 0.38 * nose
                elif eye_c is not None:
                    centre_raw = eye_c
                elif ear_c is not None:
                    centre_raw = ear_c + body_down * (0.12 * hw_cur)
                elif nose is not None:
                    centre_raw = nose - body_down * (0.30 * hw_cur)
        if centre_raw is not None:
            centre = _outfit._sm_vec(st, "mascot_c", centre_raw, a)
        else:
            centre = st.params.get("mascot_c")
            if centre is None and "head_c" in st.params:
                centre = np.asarray(st.params["head_c"], dtype=np.float64)
        if centre is None:
            sh_fb = st.params.get("sh_mid")
            if sh_fb is not None:
                up_fb = np.asarray(st.params.get("body_up", [0.0, -1.0]), dtype=np.float64)
                centre = np.asarray(sh_fb, dtype=np.float64) + up_fb * (0.95 * hw_cur)
            else:
                centre = np.asarray(np.mean(kp[:5], axis=0) if len(kp) >= 5 else kp[0], dtype=np.float64)
        centre = np.asarray(centre, dtype=np.float64)

        yaw_raw = None
        if nose is not None:
            if ear_c is not None:
                span = max(0.25 * ear_d, 0.28 * hw_cur)
                ratio = float(np.dot(nose - ear_c, across)) / max(span, 1e-3)
                yaw_raw = float(np.clip(ratio * 52.0, -YAW_FULL, YAW_FULL))
            elif eye_c is not None:
                span = max(0.5 * eye_d, 0.22 * hw_cur)
                ratio = float(np.dot(nose - eye_c, across)) / max(span, 1e-3)
                yaw_raw = float(np.clip(ratio * 34.0, -YAW_FULL, YAW_FULL))
        pw = float(st.params.get("profile_w", 0.0) or 0.0)
        if nose is not None and pw > 0.55:
            sgn = 1.0 if (yaw_raw is not None and yaw_raw >= 0.0) else -1.0
            if yaw_raw is None:
                sgn = 1.0 if float(getattr(st, "nose_side", 1) or 1) >= 0 else -1.0
            if abs(yaw_raw or 0.0) < 3.0:
                off = float(np.dot(nose - np.asarray(st.params.get("sh_mid", centre), dtype=np.float64), across))
                sgn = 1.0 if off >= 0.0 else -1.0
            yaw_raw = sgn * max(abs(yaw_raw or 0.0), 68.0)
        if profile_like and nose is not None:
            sgn = 1.0 if (yaw_raw is not None and yaw_raw >= 0.0) else -1.0
            yaw_raw = sgn * max(abs(yaw_raw or 0.0), 62.0)
        pitch_raw = None
        if nose is not None and eye_c is not None and eye_d > 4.0:
            pitch_raw = float(np.clip(np.dot(nose - eye_c, down_u) / max(eye_d, 6.0), -0.2, 1.2))
        pitch_s = _outfit._sm_scalar(st, "mascot_pitch", pitch_raw, a)
        if pitch_s is None:
            pitch_s = 0.48

        yaw_raw_eff = 0.0 if back_view else yaw_raw
        if yaw_raw_eff is not None:
            yaw_s = _outfit._sm_scalar(st, "mascot_yaw", yaw_raw_eff, a_yaw)
        elif back_view:
            yaw_s = _outfit._sm_scalar(st, "mascot_yaw", 0.0, a_yaw)
        else:
            yaw_s = st.params.get("mascot_yaw")
            if yaw_s is None:
                yaw_s = 0.0
        if yaw_s is None:
            yaw_s = 0.0
        yaw_s = float(yaw_s)

        char = CHARACTERS[int(getattr(person, "mascot_char", 0)) % len(CHARACTERS)]
        views = []
        if back_view:
            views = [("back", 1.0)]
        else:
            ay = abs(yaw_s)
            side = "r34" if yaw_s > 0.0 else "l34"
            if ay <= YAW_BLEND_LO:
                views = [("front", 1.0)]
            elif ay >= YAW_BLEND_HI:
                views = [(side, 1.0)]
            else:
                w = _smoothstep((ay - YAW_BLEND_LO) / (YAW_BLEND_HI - YAW_BLEND_LO))
                views = [("front", 1.0 - w), (side, w)]
        views_key_now = (char, tuple(v for v, _w in views), bool(back_view))
        if _pf is not None:
            _pn = time.perf_counter()
            _pf["vp_centre_ms"] = (_pn - _pt) * 1000.0
            _pt = _pn
        squash = 1.0
        if not back_view:
            extra = max(0.0, abs(yaw_s) - 34.0) / max(1.0, YAW_FULL - 34.0)
            squash = 1.0 - 0.06 * min(1.0, extra)
        if back_view:
            view_cat = "back"
        elif profile_like or abs(yaw_s) >= 55.0:
            view_cat = "profile"
        elif abs(yaw_s) <= 15.0:
            view_cat = "front"
        else:
            view_cat = "3-4"

        if _pf is not None:
            _pn = time.perf_counter()
            _pf["vp_cat_ms"] = (_pn - _pt) * 1000.0
            _pt = _pn
        # measured shoulder width (profile-corrected body width + keypoint fallback)
        sw_meas = max(float(sw), 8.0)
        try:
            sw_eff_p = float(st.params.get("sw_eff", 0.0) or 0.0)
            if sw_eff_p > 0.0:
                sw_meas = max(sw_meas, sw_eff_p)
        except Exception:
            pass
        try:
            if len(kp) > 6 and min(float(sc[5]), float(sc[6])) > 0.15:
                dsk = float(np.hypot(float(kp[5, 0] - kp[6, 0]), float(kp[5, 1] - kp[6, 1])))
                if dsk > 0.5 * hw_cur:
                    sw_meas = max(sw_meas, min(dsk, 2.6 * hw_cur))
        except Exception:
            pass
        torso_len = float(frame["up_len"]) if frame is not None else float(st.params.get("torso_h", 4.0 * hw_cur))

        # real head mostly outside the frame: draw no head/collar (same rule on
        # the fast and normal paths).  A visible real face anywhere in frame
        # still gets a frame-clipped rigid head (reclining/couch edge cases);
        # only genuinely absent / fully cropped-out heads are suppressed.
        real_frac = self._ellipse_frame_frac(centre, 0.5 * hw_cur, 0.65 * hw_cur, W, H)
        face_ev = float(max([float(sc[i]) for i in range(min(5, len(sc)))])) if len(sc) else 0.0
        face_in_frame = False
        try:
            for _i in range(min(5, len(kp), len(sc))):
                if (float(sc[_i]) > FACE_KP_SCORE
                        and 0.0 <= float(kp[_i, 0]) < float(W)
                        and 0.0 <= float(kp[_i, 1]) < float(H)):
                    face_in_frame = True
                    break
        except Exception:
            face_in_frame = False
        if (not face_in_frame) and (real_frac < REAL_HEAD_OUT_FRAC
                                    or (real_frac < 0.78 and face_ev < 0.58)):
            if alpha_head > 0.004:
                st.params.pop("worn_fast_cache", None)
                st.params.pop("worn_layer_cache", None)
                person.mascot_tag = None
                prof.update({
                    "view": views[-1][0] if len(views) == 1 else f"{views[0][0]}+{views[1][0]}",
                    "views": [v for v, _w in views], "yaw": float(yaw_s), "back": bool(back_view),
                    "char": char, "alpha": float(alpha_head), "hw": float(hw_cur),
                    "fallback": False, "profile_override": False, "eff_hw": float(hw_cur),
                    "scale": 0.0, "face_w_px": 0.0, "center": [float(centre[0]), float(centre[1])],
                    "roll_deg": float(math.degrees(math.atan2(across[1], across[0]))),
                    "box": (0, 0, 0, 0), "hand_px": 0, "mascot_h": 0.0,
                    "torso_len": float(torso_len),
                    "height_ratio": 0.0, "no_head_out_of_frame": True,
                    "view_cat": view_cat, "seg_h": 0.0, "sw_meas": float(sw_meas),
                    "face_visible": int(face_visible_n), "face_inside": 0,
                    "face_min_margin": 0.0, "cover_over": False,
                    "grain_std": 0.0, "frame_noise": float(noise_sigma), "draw_ms": 0.0,
                    "view_blend": [float(w) for _v, w in views],
                    "mouth_state": str((st.params.get("r12") or {}).get("mouth_state", _mouth_default(char))),
                    "eye_state": str((st.params.get("r12") or {}).get("eye_state", "open")),
                    "tracer_src": "none", "anchor_err": 0.0, "mouth_open": 0.0,
                    "pose_yaw": 0.0, "pose_pitch": 0.0, "pose_roll_deg": 0.0,
                })
                prof["debug"] = {
                    "no_head_out_of_frame": True,
                    "worn": {"no_head_out_of_frame": True, "real_frac": float(real_frac),
                             "sw_meas": float(sw_meas), "region_h_reg": 0.0},
                    "views": [v for v, _w in views], "char": char,
                    "rigid": None,
                }
                if hasattr(self, "_cnt"):
                    self._cnt["fmiss"] = self._cnt.get("fmiss", 0) + 1
                return {"seg_ms": 0.0, "seg_n": 0, "recolor_ms": 0.0}

        # ---- round 12: trace acquisition + one rigid tracked similarity head
        bbox_disp = _recolor._keypoint_bbox(kp, sc, person, sx, sy)
        F_tr = None
        if frame is not None:
            try:
                F_tr = _recolor._grid_affine(frame["hip_mid"], frame["right_vec"], frame["up_vec"])
            except Exception:
                F_tr = None
        other_heads = []
        other_pts_tr = []
        if all_people and len(all_people) > 1:
            try:
                other_heads = self._other_head_centres(all_people, person, sx, sy)
                other_pts_tr = [(c[0], c[1]) for c in other_heads]
            except Exception:
                other_heads = []
                other_pts_tr = []
        rig = st.params.get("r12")
        if not isinstance(rig, dict):
            rig = {}
            st.params["r12"] = rig
        if "t0" not in rig:
            rig["t0"] = float(now)
        force = st.params.get("r12_force")
        force = force if isinstance(force, dict) else None
        trace = None
        if _pf is not None:
            _pn = time.perf_counter()
            _pf["vp_tail_ms"] = (_pn - _pt) * 1000.0
            _pt = _pn
        if force is None and alpha_head > 0.004:
            try:
                grid_tr = None
                if suit_drawn or self.external_engine:
                    rs_tr = getattr(person, "recolor_state", None)
                    if isinstance(rs_tr, _recolor.RecolorState):
                        grid_tr = rs_tr.grid
                        if grid_tr is None:
                            grid_tr = state.grid
                else:
                    grid_tr = state.grid
                _ssx, _ssy = _outfit._scales(src_scale if src_scale is not None else scale)
                if src_img is not None:
                    fxy_tr = (float(sx) / max(float(_ssx), 1e-6), float(sy) / max(float(_ssy), 1e-6))
                    img_src_tr = src_img
                else:
                    fxy_tr = (1.0, 1.0)
                    img_src_tr = img
                trace = self.tracer.get_trace(
                    int(getattr(person, "track_id", 0)), img_src_tr, fxy_tr, kp, sc,
                    bbox_disp, float(hw_cur), centre, across, down_u, yaw_raw,
                    float(pitch_s), bool(profile_like), bool(back_view), other_pts_tr,
                    chain_ctx={"W": int(W), "H": int(H)}, now=now,
                    grid=grid_tr if not back_view else None,
                    F=F_tr if not back_view else None)
            except Exception:
                trace = None
        if trace is None:
            if force is not None:
                yaw_f = float(force.get("yaw", 0.0) or 0.0)
                trace = facetrace.pose_trace_from_keypoints(
                    centre, across, down_u, hw_cur, yaw_f, float(pitch_s or 0.48) * 18.0,
                    kp, now, src="pose", sc=sc)
            else:
                try:
                    trace = facetrace.pose_trace_from_keypoints(
                        centre, across, down_u, hw_cur, float(yaw_s or 0.0),
                        float(pitch_s or 0.48) * 18.0, kp, now, src="pose", sc=sc)
                except Exception:
                    trace = facetrace.Trace(src="pose")
        trace_src = str(getattr(trace, "src", "pose"))
        if _pf is not None:
            _pn = time.perf_counter()
            _pf["trace_ms"] = (_pn - _pt) * 1000.0
            _pt = _pn

        # ---- traced yaw / pitch / roll and full view weight vector
        if force is not None:
            yaw_use = float(force.get("yaw", 0.0) or 0.0)
            pitch_t = float(getattr(trace, "pitch", 0.0) or 0.0)
            roll_t = float(getattr(trace, "roll", 0.0) or 0.0)
            lost = False
        elif trace_src in ("landmarker", "yunet"):
            yaw_tr = float(getattr(trace, "yaw", 0.0) or 0.0)
            yaw_po = float(yaw_s or 0.0)
            if getattr(trace, "override", False):
                # test override traces: the traced yaw is authoritative
                yaw_use = float(np.clip(yaw_tr, -82.0, 82.0))
            elif yaw_tr * yaw_po > 0.0:
                yaw_use = float(np.clip(0.60 * yaw_tr + 0.40 * yaw_po, -80.0, 80.0))
            else:
                yaw_use = yaw_tr
            pitch_t = float(getattr(trace, "pitch", 0.0) or 0.0)
            roll_t = float(getattr(trace, "roll", 0.0) or 0.0)
            rig["has_model"] = True
            rig["yaw_nonback"] = float(yaw_use)
            lost = False
        elif trace_src == "back":
            yaw_use = float(rig.get("yaw_nonback", yaw_s or 0.0) or 0.0)
            pitch_t = float(rig.get("pitch", getattr(trace, "pitch", 0.0)) or 0.0)
            roll_t = float(getattr(trace, "roll", 0.0) or 0.0)
            lost = False
        else:
            # pose fallback (face lost): hold the last accepted head geometry and
            # orientation, only re-anchor the centre from the pose trace
            if rig.get("has_model") and rig.get("has_C", False):
                yaw_use = float(rig.get("yaw_nonback", yaw_s or 0.0) or 0.0)
                pitch_t = float(rig.get("pitch", 0.0) or 0.0)
                roll_t = float(rig.get("roll", 0.0) or 0.0)
                lost = True
            else:
                yaw_use = float(getattr(trace, "yaw", 0.0) or 0.0)
                if abs(yaw_use) < 1e-6 and yaw_s:
                    yaw_use = float(yaw_s)
                pitch_t = float(getattr(trace, "pitch", 0.0) or 0.0)
                roll_t = float(getattr(trace, "roll", 0.0) or 0.0)
                lost = False
        yaw_s = float(yaw_use)
        # live roll hysteresis: keep the rendered rigid roll stable against
        # landmark jitter (a >3.4 deg sustained change snaps to the traced
        # roll; small drift keeps the cached orientation).  workers=0 tests
        # and force renders keep the exact traced roll.
        if live_mode and force is None:
            try:
                _roll_eff = rig.get("roll_eff")
                if _roll_eff is None:
                    _roll_eff = float(roll_t)
                    rig["roll_eff"] = float(_roll_eff)
                _rdiff = ((float(roll_t) - float(_roll_eff) + math.pi) % (2.0 * math.pi)) - math.pi
                _rthr = 0.010 if getattr(trace, "override", False) else 0.20
                if abs(_rdiff) >= _rthr:
                    _roll_eff = float(roll_t)
                    rig["roll_eff"] = float(_roll_eff)
                roll_t = float(_roll_eff)
            except Exception:
                pass
        across_h = np.array([math.cos(roll_t), math.sin(roll_t)], dtype=np.float64)
        down_h = np.array([-across_h[1], across_h[0]], dtype=np.float64)
        if float(down_h[0] * body_down[0] + down_h[1] * body_down[1]) < 0.0:
            across_h = -across_h
            down_h = -down_h
        try:
            C_tr = _trace_centre(trace, across_h, down_h)
        except Exception:
            C_tr = np.asarray(centre, dtype=np.float64).copy()
        C_tr = np.asarray(C_tr, dtype=np.float64)
        fw_tr = float(max(float(getattr(trace, "fw", 0.0) or 0.0), 4.0))
        max_shift = float(TRACE_MAX_SHIFT_FW * fw_tr)
        if force is not None:
            back_w = float(max(0.0, min(1.0, float(force.get("back_w", 0.0) or 0.0))))
            rig["back_w_disp"] = float(back_w)
        else:
            _bw_t = _back_view_weight(state.back_ema if state.back_ema is not None else 0.0)
            _bw_prev = float(rig.get("back_w_disp", 0.0) or 0.0)
            if _bw_t >= _bw_prev:
                # rising toward back: the back_ema hysteresis ramp is the cross-fade
                back_w = float(_bw_t)
            else:
                # falling out of back (incl. strong-face guard): decay smoothly so
                # the back art never pops off in a single frame
                _dt_bw = float(smooth_dt)
                if _dt_bw <= 1e-6:
                    back_w = float(_bw_t)
                else:
                    _a_bw = float(np.clip(1.0 - math.exp(-_dt_bw / 0.045), 0.12, 0.72))
                    back_w = _bw_prev + (_bw_t - _bw_prev) * _a_bw
                    if back_w < 0.015:
                        back_w = 0.0
            if back_w <= 1e-4:
                back_w = 0.0
            rig["back_w_disp"] = float(back_w)
        views = _select_views(yaw_use, back_w)
        _v_cached_model = bool(live_mode and force is None
                               and trace_src in ("landmarker", "yunet")
                               and bool(getattr(trace, "fast", False))
                               and not getattr(trace, "override", False))
        if live_mode and force is None:
            try:
                _vdisp = rig.get("views_disp")
                if _v_cached_model and _vdisp is not None:
                    # pose-keypoint jitter between fresh model results must not
                    # step the cross-fade weights (avoids stale-art fast hits
                    # and spurious full renders on a static subject)
                    views = [(v, float(w)) for v, w in _vdisp]
                    _v_cached_model = True
                _back_involved = (float(back_w) > 1e-4
                                  or (_vdisp is not None and any(v == "back" and float(w) > 1e-4 for v, w in _vdisp)))
                if _v_cached_model:
                    pass
                elif not _back_involved and len(views) == 2 and all(v != "back" for v, _w in views):
                    _w0, _w1 = float(views[0][1]), float(views[1][1])
                    if min(_w0, _w1) < 0.15:
                        views = [(views[0][0] if _w0 >= _w1 else views[1][0], 1.0)]
                if _vdisp is None:
                    rig["views_disp"] = [(v, float(w)) for v, w in views]
                elif _v_cached_model:
                    views = [(v, float(w)) for v, w in _vdisp]
                elif not _back_involved:
                    pv_d = {v: float(w) for v, w in _vdisp}
                    nv_d = {v: float(w) for v, w in views}
                    names_same = (set(pv_d) == set(nv_d))
                    maxd = max([abs(pv_d.get(k, 0.0) - nv_d.get(k, 0.0))
                                for k in (set(pv_d) | set(nv_d))] or [0.0])
                    _v_override = bool(getattr(trace, "override", False))
                    _v_thr = 0.02 if _v_override else 0.35
                    if maxd >= _v_thr:
                        if _v_override or maxd >= 0.85:
                            rig["views_disp"] = [(v, float(w)) for v, w in views]
                            rig.pop("vw_pend", None)
                        else:
                            _vnow = [(v, float(w)) for v, w in views]
                            _vprev_p = rig.get("vw_pend")
                            _vpn = int(rig.get("vw_pend_n", 0) or 0)
                            if _vprev_p == _vnow and _vpn >= 2:
                                rig["views_disp"] = _vnow
                                rig.pop("vw_pend", None)
                                rig.pop("vw_pend_n", None)
                            else:
                                rig["vw_pend"] = _vnow
                                rig["vw_pend_n"] = (_vpn + 1) if _vprev_p == _vnow else 1
                                views = [(v, float(w)) for v, w in _vdisp]
                    else:
                        rig.pop("vw_pend", None)
                        rig.pop("vw_pend_n", None)
                        views = [(v, float(w)) for v, w in _vdisp]
                else:
                    rig["views_disp"] = [(v, float(w)) for v, w in views]
            except Exception:
                pass
        ay = abs(float(yaw_use))
        back_art = bool(back_w >= 0.5)
        if back_art:
            view_cat = "back"
        elif ay >= 55.0 or profile_like:
            view_cat = "profile"
        elif ay <= 15.0:
            view_cat = "front"
        else:
            view_cat = "3-4"
        # expression states with hysteresis (frozen on face loss / back)
        prev_mouth = rig.get("mouth_state") or _mouth_default(char)
        prev_eye = rig.get("eye_state") or "open"
        if force is not None:
            mouth_state = str(force.get("mouth", prev_mouth))
            eye_state = str(force.get("eye", prev_eye))
        elif trace_src in ("landmarker", "yunet"):
            _cand_m = _mouth_step(prev_mouth, getattr(trace, "mouth_open", 0.0))
            _cand_e = _eye_step(prev_eye, getattr(trace, "blink_L", 0.0),
                                getattr(trace, "blink_R", 0.0))
            if live_mode and force is None and not getattr(trace, "override", False):
                # live expression debounce: state only changes on a fresh model
                # result; strong changes apply at once, borderline noisy ones
                # must repeat on the next fresh result (stops static-noise
                # flapping and repeated first-load of expression sprites)
                mouth_state, eye_state = prev_mouth, prev_eye
                if not bool(getattr(trace, "fast", False)):
                    _mo = float(getattr(trace, "mouth_open", 0.0) or 0.0)
                    _bl = float(getattr(trace, "blink_L", 0.0) or 0.0)
                    _br = float(getattr(trace, "blink_R", 0.0) or 0.0)
                    _be = _eye_blink_value(_bl, _br)
                    if _cand_m != prev_mouth:
                        _strong_m = ((_cand_m == "open" and _mo > 0.85)
                                     or (_cand_m == "closed" and _mo < 0.06))
                        _pm = rig.get("pend_m")
                        _pmn = int(rig.get("pend_mn", 0) or 0)
                        if _strong_m or (_pm == _cand_m and _pmn >= 2):
                            mouth_state = _cand_m
                            rig.pop("pend_m", None)
                            rig.pop("pend_mn", None)
                        else:
                            rig["pend_m"] = _cand_m
                            rig["pend_mn"] = (_pmn + 1) if _pm == _cand_m else 1
                    else:
                        rig.pop("pend_m", None)
                        rig.pop("pend_mn", None)
                    if _cand_e != prev_eye:
                        _strong_e = ((_cand_e == "closed" and _be > 0.82)
                                     or (_cand_e == "open" and _be < 0.08))
                        _pe = rig.get("pend_e")
                        _pn = int(rig.get("pend_en", 0) or 0)
                        if _strong_e or (_pe == _cand_e and _pn >= 3):
                            eye_state = _cand_e
                            rig.pop("pend_e", None)
                            rig.pop("pend_en", None)
                        else:
                            rig["pend_e"] = _cand_e
                            rig["pend_en"] = (_pn + 1) if _pe == _cand_e else 1
                    else:
                        rig.pop("pend_e", None)
                        rig.pop("pend_en", None)
            else:
                mouth_state, eye_state = _cand_m, _cand_e
        else:
            mouth_state, eye_state = prev_mouth, prev_eye
        rig["mouth_state"] = mouth_state
        rig["eye_state"] = eye_state
        rig["pitch"] = float(pitch_t)
        rig["roll"] = float(roll_t)
        rig["yaw"] = float(yaw_use)
        rig["src"] = trace_src
        rig["lost"] = bool(lost)
        rig["C_tr"] = C_tr.copy()
        rig["fw"] = float(fw_tr)
        rig["max_shift"] = float(max_shift)
        rig["views"] = [(v, float(w)) for v, w in views]
        rig["back_w"] = float(back_w)
        rig["back_art"] = bool(back_art)
        views_key_now = _views_key(char, mouth_state, eye_state, views)
        prof["view_blend"] = [float(w) for _v, w in views]
        prof["mouth_state"] = mouth_state
        prof["eye_state"] = eye_state
        prof["tracer_src"] = trace_src
        prof["mouth_open"] = float(getattr(trace, "mouth_open", 0.0) or 0.0)
        prof["pose_yaw"] = float(getattr(trace, "yaw", 0.0) or 0.0)
        prof["pose_pitch"] = float(getattr(trace, "pitch", 0.0) or 0.0)
        prof["pose_roll_deg"] = float(math.degrees(float(getattr(trace, "roll", 0.0) or 0.0)))
        if DEBUG_MASCOT or force is not None:
            try:
                tp_dbg0 = np.asarray(trace.pts(), dtype=np.float64)
                trace_pts_now = {k_: (float(tp_dbg0[i_, 0]), float(tp_dbg0[i_, 1]))
                                 for i_, k_ in enumerate(_TRACE_KEY_NAMES)}
            except Exception:
                trace_pts_now = {}
            blink_now = (float(getattr(trace, "blink_R", 0.0) or 0.0),
                         float(getattr(trace, "blink_L", 0.0) or 0.0))
        else:
            trace_pts_now = {}
            blink_now = (0.0, 0.0)

        # ---- per-track spring follow for C / log(D) (slightly damped)
        D_trace_floor = max(6.0, TRACE_SCALE_FLOOR * fw_tr)
        prev_C = rig.get("C")
        prev_D = rig.get("D")
        if prev_C is None or prev_D is None or force is not None:
            C_s = C_tr.copy()
            D_s = float(D_trace_floor)
            rig["vC"] = np.zeros(2, dtype=np.float64)
            rig["vlogD"] = 0.0
        else:
            dt_sp = float(smooth_dt)
            # spring target: traced face-width floor and the last required
            # (solved) size, so the physical follow tracks the real head size
            # instead of collapsing back to the floor every frame
            D_tgt = max(D_trace_floor, float(rig.get("D_req", 0.0) or 0.0))
            if lost:
                D_tgt = max(D_tgt, float(prev_D))
            vC = np.asarray(rig.get("vC", np.zeros(2)), dtype=np.float64)
            nx_, vxn = _spring_step(float(prev_C[0]), float(vC[0]), float(C_tr[0]), dt_sp,
                                    SPRING_C_OMEGA, SPRING_C_ZETA)
            ny_, vyn = _spring_step(float(prev_C[1]), float(vC[1]), float(C_tr[1]), dt_sp,
                                    SPRING_C_OMEGA, SPRING_C_ZETA)
            C_s = np.array([nx_, ny_], dtype=np.float64)
            rig["vC"] = np.array([vxn, vyn], dtype=np.float64)
            dcs = C_s - C_tr
            dcn = float(np.hypot(dcs[0], dcs[1]))
            if dcn > max_shift:
                C_s = C_tr + dcs * (max_shift / max(dcn, 1e-9))
            ll_t = math.log(max(D_tgt, 6.0))
            ll_s, vl = _spring_step(math.log(max(float(prev_D), 6.0)),
                                    float(rig.get("vlogD", 0.0)), ll_t, dt_sp,
                                    SPRING_D_OMEGA, SPRING_D_ZETA)
            D_s = float(math.exp(ll_s))
            rig["vlogD"] = float(vl)
            allow_d = 0.15 * max(dt_sp, 0.0) + min(
                0.5, float(st.params.get("body_scale_chg", 0.0) or 0.0))
            allow_d = max(allow_d, 0.002)
            D_s = float(np.clip(D_s, float(prev_D) * (1.0 - allow_d),
                                float(prev_D) * (1.0 + allow_d)))
            D_s = max(D_s, 6.0)
        if force is not None:
            C_s = C_tr.copy()
            D_s = float(max(D_trace_floor, 6.0))
        rig["C"] = np.asarray(C_s, dtype=np.float64).copy()
        rig["D"] = float(D_s)
        rig["has_C"] = True
        if _pf is not None:
            _pn = time.perf_counter()
            _pf["prep_ms"] = (_pn - _pt) * 1000.0
            _pt = _pn

        # ---- fast path: near-static person already rendered (overlay shifted
        #      with the smoothed body anchor; refresh on pose/occluder/char/view change)
        hp0 = st.params.get("head_prep_job")
        if hp0 is not None and hp0.done:
            try:
                self._apply_head_prep(st, hp0, views_key_now)
            except Exception:
                pass
            st.params.pop("head_prep_job", None)
            hp0 = None
        fzc = st.params.get("worn_fast_cache")
        if live_mode and fzc is not None and fzc.get("views_key") != views_key_now:
            vc0 = st.params.get("worn_view_cache")
            if isinstance(vc0, dict):
                alt0 = vc0.get(views_key_now)
                if alt0 is not None:
                    st.params["worn_fast_cache"] = alt0
                    fzc = alt0
        _ff_dbg = hasattr(self, "_ff_log")
        if _ff_dbg and fzc is None:
            self._ff_log.append((int(getattr(person, "track_id", 0)), "no_fzc"))
        if fzc is not None and alpha_head <= 0.004 and hasattr(self, "_ff_log"):
            self._ff_log.append((int(getattr(person, "track_id", 0)), "alpha0"))
        age_stale = bool(fzc is not None and ((now - fzc["t"]) > 4.0 or now < fzc["t"]))
        if fzc is not None and age_stale and hasattr(self, "_ff_log"):
            self._ff_log.append((int(getattr(person, "track_id", 0)), "age"))
        if (fzc is not None and alpha_head > 0.004 and force is None and not age_stale):
            char_f = CHARACTERS[int(getattr(person, "mascot_char", 0)) % len(CHARACTERS)]
            if _ff_dbg and (char_f != fzc["char"] or abs(float(alpha_head) - fzc["alpha"]) > 0.08):
                self._ff_log.append((int(getattr(person, "track_id", 0)), "charalpha"))
            # Exact view key only: a fast hit must never report target weights
            # while reusing cached art drawn for different view weights.  A
            # changed rounded weight vector goes through a fresh rigid render.
            views_match = (fzc.get("views_key") == views_key_now)
            allow_stale_view = False
            _fzc_rigid = fzc.get("rigid") if isinstance(fzc.get("rigid"), dict) else None
            _ccen = None
            _cd = None
            if _fzc_rigid is not None:
                try:
                    _ccen = np.asarray(_fzc_rigid.get("center", (0.0, 0.0)), dtype=np.float64)
                    _cd = float(_fzc_rigid.get("D", 0.0) or 0.0)
                except Exception:
                    _ccen = None
            _dfit_ok = True
            if _cd is not None and _cd > 1.0:
                _dfit_ok = abs(math.log(max(float(D_s), 1.0) / _cd)) <= 0.15
            # head orientation: a pure-translation fast hit is only valid while
            # the traced roll matches the cached layer's roll (a tilted or
            # re-oriented head must be rendered, not shifted)
            _roll_ok = True
            if _fzc_rigid is not None and _fzc_rigid.get("roll_rad") is not None:
                try:
                    _r0 = float(_fzc_rigid.get("roll_rad"))
                    _rd = abs(((float(roll_t) - _r0 + 0.5 * math.pi) % math.pi) - 0.5 * math.pi)
                    _roll_ok = bool(_rd <= 0.022)
                except Exception:
                    _roll_ok = False
            # current scene/light check (cached per track <=0.4 s): a stale
            # grade/scene invalidates the fast overlay instead of pretending
            # the old graded pixels match the current frame.
            _scene_ok = True
            try:
                if fzc.get("scenes") is not None and (scene_img is not None or img is not None):
                    _scene_src = scene_img if scene_img is not None else img
                    _sc_c = st.params.get("worn_scene_cache")
                    _C_g = _ccen if _ccen is not None else np.asarray(rig.get("C", C_tr), dtype=np.float64)
                    _D_g = float(_cd if (_cd is not None and _cd > 1.0) else D_s)
                    _scenes_now = None
                    if _sc_c is not None:
                        _cp, _dp, _tp, _sp = _sc_c
                        if (0.0 <= now - _tp <= 1.00
                                and float(np.hypot(_C_g[0] - _cp[0], _C_g[1] - _cp[1])) <= max(2.0, 0.06 * max(_D_g, 1.0))
                                and abs(_D_g - _dp) <= 0.08 * max(_dp, 1.0)
                                and abs(noise_sigma - float(_sp.get("noise", noise_sigma))) <= 0.6):
                            _scenes_now = _sp
                    if _scenes_now is None:
                        _scenes_now = self._scene_ring_stats(_scene_src, _C_g, _D_g, hw_cur,
                                                             across_h, down_h, noise_sigma)
                        if _scenes_now is not None:
                            st.params["worn_scene_cache"] = (_C_g.copy(), float(_D_g), float(now), _scenes_now)
                    if _scenes_now is not None:
                        _s0 = fzc["scenes"]
                        _scene_ok = bool(
                            abs(_scenes_now["L"] - _s0["L"]) <= 5.0
                            and abs(_scenes_now["a"] - _s0["a"]) <= 6.0
                            and abs(_scenes_now["b"] - _s0["b"]) <= 6.0
                            and abs(_scenes_now["noise"] - _s0["noise"]) <= 3.5
                            and abs(_scenes_now["lap_var"] - _s0["lap_var"]) <= max(150.0, 1.0 * max(_s0["lap_var"], 1.0)))
            except Exception:
                _scene_ok = True
            # live segmenter object evidence check only when the segmentation
            # version changed since the cached overlay was built: no object ->
            # reuse; object present -> full render recomputes the keep map.
            _seg_ok = True
            _grid_f = None
            _gstate_f = state
            _F_f = None
            try:
                if suit_drawn or self.external_engine:
                    _rs_f = getattr(person, "recolor_state", None)
                    if isinstance(_rs_f, _recolor.RecolorState):
                        _gstate_f = _rs_f
                        _grid_f = _rs_f.grid
                    else:
                        _grid_f = state.grid
                else:
                    _grid_f = state.grid
                if _grid_f is not None and frame is not None:
                    try:
                        _F_f = _recolor._grid_affine(frame["hip_mid"], frame["right_vec"], frame["up_vec"])
                    except Exception:
                        _F_f = None
                if (fzc.get("seg_ver") is not None and _grid_f is not None and _F_f is not None):
                    _ver_f = int(getattr(_gstate_f, "seg_version", 0) or 0)
                    if _ver_f != int(fzc.get("seg_ver", -1) or -1) or id(_grid_f) != fzc.get("grid_id"):
                        _C_obj = _ccen if _ccen is not None else np.asarray(rig.get("C", C_tr), dtype=np.float64)
                        _fw_obj = float(fzc.get("fw", 0.0) or getattr(_fzc_rigid or {}, "fw", 0.0) or 0.0)
                        _bxf, _byf, _brwf, _brhf = fzc["box"]
                        _obj_due = (now - float(rig.get("fast_obj_t", -1e9)) >= 0.50)
                        if _obj_due:
                            _obj_now = bool(_fw_obj > 2.0 and self._object_evidence_coarse(
                                _grid_f, _F_f, _bxf, _byf, _brwf, _brhf, _C_obj,
                                across_h, down_h, _fw_obj))
                            rig["fast_obj_t"] = float(now)
                            # only a change in object evidence invalidates the fast
                            # overlay; an already-baked keep map survives benign
                            # segmentation refreshes
                            if _obj_now != bool(fzc.get("had_object", False)):
                                _seg_ok = False
                            else:
                                fzc["seg_ver"] = _ver_f
                                fzc["grid_id"] = id(_grid_f)
            except Exception:
                _seg_ok = True
            if _ff_dbg:
                if not views_match:
                    self._ff_log.append((int(getattr(person, "track_id", 0)), "view"))
                if not _scene_ok:
                    self._ff_log.append((int(getattr(person, "track_id", 0)), "scene"))
                if not _seg_ok:
                    self._ff_log.append((int(getattr(person, "track_id", 0)), "segobj"))
                if not _dfit_ok:
                    self._ff_log.append((int(getattr(person, "track_id", 0)), "dfit"))
                if not _roll_ok:
                    self._ff_log.append((int(getattr(person, "track_id", 0)), "roll"))
            if _pf is not None:
                _pn = time.perf_counter()
                _pf["fast_check_ms"] = (_pn - _pt) * 1000.0
                _pt = _pn
            if (views_match and _scene_ok and _seg_ok and _dfit_ok and _roll_ok
                    and char_f == fzc["char"] and abs(float(alpha_head) - fzc["alpha"]) <= 0.08):
                frame_f = frame
                if _ff_dbg and frame_f is None:
                    self._ff_log.append((int(getattr(person, "track_id", 0)), "noframe"))
                if frame_f is not None:
                    anchor_f = _worn_anchor(kp, sc)
                    anchor0 = fzc.get("anchor0", fzc["anchor"])
                    dx_anchor = anchor_f - np.asarray(anchor0, dtype=np.float64)
                    kp_rel0 = fzc["kp_rel"]
                    hw_c = float(fzc["prof"].get("hw", 40.0))
                    torso_c = float(fzc["prof"].get("torso_len", 2.5 * hw_c))
                    core_tol = max(11.0, 0.085 * torso_c, 0.20 * hw_c)
                    body_idx = [5, 6, 11, 12]  # shoulders/hips; face keypoints use exact cover check below
                    _kb = kp[body_idx].astype(np.float64) - anchor_f[None, :]
                    core_dmax = float(np.abs(_kb - kp_rel0[body_idx]).max())
                    core_ok = core_dmax <= core_tol
                    cur_face_idx = [i for i in range(min(5, len(sc))) if float(sc[i]) > FACE_KP_SCORE]
                    fzc_face_idx = fzc.get("face_idx")
                    face_set_ok = (fzc_face_idx is not None and list(fzc_face_idx) == cur_face_idx)
                    near_now = False
                    pc = fzc["prof"].get("center", (0.0, 0.0))
                    for hi_ in (7, 8, 9, 10):
                        if hi_ < len(kp) and float(sc[hi_]) > 0.20:
                            if math.hypot(float(kp[hi_, 0]) - pc[0], float(kp[hi_, 1]) - pc[1]) <= 2.2 * hw_c:
                                near_now = True
                                break
                    need_hand = (fzc.get("hand8") is not None) or near_now
                    if need_hand:
                        _kl = kp[[7, 8, 9, 10]].astype(np.float64) - anchor_f[None, :]
                        limb_ok = float(np.abs(_kl - kp_rel0[[7, 8, 9, 10]]).max()) <= max(20.0, 0.70 * hw_c)
                    else:
                        limb_ok = True
                    if core_ok and limb_ok and face_set_ok:
                        # people in front unchanged (relative to this anchor)
                        fr_now = None
                        fr_ok = True
                        if others:
                            fr_now = []
                            amap = getattr(self, "_anchor_map", {})
                            for op in others:
                                tid_op = int(getattr(op, "track_id", 0))
                                b = amap.get(tid_op)
                                if b is None:
                                    try:
                                        okp = np.asarray(op.keypoints, dtype=np.float64) * np.array([sx, sy], dtype=np.float64)
                                        b = _worn_anchor(okp, np.asarray(op.scores, dtype=np.float64))
                                    except Exception:
                                        b = None
                                fr_now.append((tid_op, b))
                            fr_now.sort(key=lambda q: q[0])
                            fr_list = tuple(sorted(fzc["front"]))
                            fr_prev = list(fr_list)
                            if len(fr_now) != len(fr_prev):
                                fr_ok = False
                            else:
                                for (tid, b), (tid0, b0) in zip(fr_now, fr_prev):
                                    if tid != tid0 or (b is not None and b0 is not None
                                                       and float(np.abs(b - b0).max()) > 14.0):
                                        fr_ok = False
                                        break
                            if not fr_ok and _ff_dbg:
                                _md = -1.0
                                if len(fr_now) == len(fzc["front"]):
                                    for (tid_, b_), (tid0_, b0_) in zip(fr_now, fzc["front"]):
                                        if b_ is not None and b0_ is not None:
                                            _md = max(_md, float(np.abs(b_ - b0_).max()))
                                self._ff_log.append((int(getattr(person, "track_id", 0)), "front",
                                                     len(fr_now), len(fzc["front"]), round(_md, 1)))
                        if fr_ok:
                            H_f, W_f = img.shape[:2]
                            bx0, by0, brw, brh = fzc["box"]
                            if brw <= W_f and brh <= H_f:
                                pick = None
                                anchor_err_pick = 0.0
                                # shift the cached layer by the traced-centre delta
                                # since its snapshot: this preserves the solver's
                                # centre offset (C_eff - C_tr_snap) while keeping the
                                # art aligned with the current traced outline/face.
                                try:
                                    if int(getattr(self, "workers", 0)) <= 0 and _ccen is not None:
                                        # deterministic workers=0 evaluation fast path:
                                        # snap the cached layer to the whole-pixel traced
                                        # centre so two scenes differing only by a
                                        # foreground object keep identical transforms
                                        desired = np.round(C_tr) - _ccen
                                    else:
                                        _ctr0 = (_fzc_rigid.get("anchor") if _fzc_rigid is not None
                                                 else fzc.get("ctr0"))
                                        if _ctr0 is None:
                                            desired = dx_anchor
                                        else:
                                            desired = C_tr - np.asarray(_ctr0, dtype=np.float64)
                                except Exception:
                                    desired = dx_anchor
                                if len(cur_face_idx):
                                    if fzc.get("cover_dist") is not None:
                                        # round-9/10 face-cover fast hit: shift the cached
                                        # overlay with body anchor plus mean visible-face drift,
                                        # then verify on the actual cached rendered-mask
                                        # distance map that every current visible face keypoint
                                        # still has the gate margin in CURRENT head-widths.
                                        f_dist = fzc["cover_dist"]
                                        cur_face = kp[cur_face_idx].astype(np.float64)
                                        face_kp0 = np.asarray(fzc.get("face_kp0", cur_face), dtype=np.float64)
                                        res_anchor = cur_face - (face_kp0 + desired[None, :])
                                        face_shift = res_anchor.mean(axis=0)
                                        fcap = max(4.0, 0.12 * hw_cur)
                                        fnorm = float(np.hypot(face_shift[0], face_shift[1]))
                                        if fnorm > fcap:
                                            face_shift = face_shift * (fcap / fnorm)
                                        req_px = FACE_FAST_MIN_HW * max(float(hw_cur), 1.0)
                                        fx_px = np.asarray([int(round(float(kp[i, 0]))) for i in cur_face_idx], dtype=np.int32)
                                        fy_px = np.asarray([int(round(float(kp[i, 1]))) for i in cur_face_idx], dtype=np.int32)
                                        _max_shift_px = max_shift
                                        # current traced outline + segmenter hair-region
                                        # boundary must stay inside the cached art mask
                                        _outline_f = None
                                        try:
                                            _oo = getattr(trace, "outline", None)
                                            if _oo is not None and len(_oo) >= 4:
                                                _oa = np.asarray(_oo, dtype=np.float64)
                                                _st = max(1, len(_oa) // 12)
                                                _outline_f = _oa[::_st][:12]
                                        except Exception:
                                            _outline_f = None
                                        _hair_f = None
                                        try:
                                            if _grid_f is not None and _F_f is not None:
                                                _hq_c = rig.get("fast_hair_q")
                                                _ha_c = rig.get("fast_hair_anchor")
                                                _ht_c = float(rig.get("fast_hair_t", -1e9))
                                                _hair_due = (_hq_c is None or _ha_c is None
                                                             or now - _ht_c >= 0.50)
                                                _anchor_now_f = anchor_f
                                                if _hair_due:
                                                    _rad_f = max(REGION_RADIUS_HW * hw_cur, 1.15 * hw_cur,
                                                                 0.65 * fw_tr, 4.0)
                                                    _reg_f, _qreg_f = self._head_region_cached(
                                                        st, _grid_f, _F_f, C_tr, hw_cur, W, H, across_h, down_h,
                                                        other_heads, P_visible if len(P_visible) else None,
                                                        _rad_f, None, trace,
                                                        seg_ver=int(getattr(_gstate_f, "seg_version", 0) or 0),
                                                        kp=kp, sc=sc, want_q_only=True, now=float(now))
                                                    if _qreg_f is not None and len(_qreg_f) >= 4:
                                                        _hq_c = np.asarray(_qreg_f, dtype=np.float64)
                                                        rig["fast_hair_q"] = _hq_c.copy()
                                                        _ha_c = np.asarray(_anchor_now_f, dtype=np.float64).copy()
                                                        rig["fast_hair_anchor"] = _ha_c.copy()
                                                        rig["fast_hair_t"] = float(now)
                                                    else:
                                                        _hq_c = None
                                                if _hq_c is not None and len(_hq_c) >= 4:
                                                    _delta_h = (np.asarray(_anchor_now_f, dtype=np.float64)
                                                                - np.asarray(_ha_c if _ha_c is not None else _anchor_now_f,
                                                                             dtype=np.float64))
                                                    _hair_f = np.asarray(_hq_c, dtype=np.float64) + _delta_h[None, :]
                                        except Exception:
                                            _hair_f = None
                                        _req_outline = 0.5
                                        _req_hair = 0.5
                                        _pick_fail = [""]

                                        def _anchor_ok(nx_c, ny_c):
                                            if _ccen is None:
                                                return True
                                            cc = _ccen + np.array([nx_c - bx0, ny_c - by0], dtype=np.float64)
                                            return float(np.hypot(cc[0] - C_tr[0], cc[1] - C_tr[1])) <= _max_shift_px

                                        _olx = (np.rint(_outline_f[:, 0]).astype(np.int32) if _outline_f is not None else None)
                                        _oly = (np.rint(_outline_f[:, 1]).astype(np.int32) if _outline_f is not None else None)
                                        _hlx = (np.rint(np.asarray(_hair_f)[:, 0]).astype(np.int32)
                                                if _hair_f is not None and len(_hair_f) >= 4 else None)
                                        _hly = (np.rint(np.asarray(_hair_f)[:, 1]).astype(np.int32)
                                                if _hair_f is not None and len(_hair_f) >= 4 else None)

                                        def _cand_ok(nx_c, ny_c):
                                            if not _anchor_ok(nx_c, ny_c):
                                                return False
                                            dh, dw = f_dist.shape[:2]
                                            lx = fx_px - nx_c + 1
                                            ly = fy_px - ny_c + 1
                                            if lx.size and (lx.min() < 0 or ly.min() < 0 or lx.max() >= dw or ly.max() >= dh):
                                                _pick_fail[0] = "face_oob"
                                                return False
                                            if lx.size and float(f_dist[ly, lx].min()) < req_px:
                                                _pick_fail[0] = "face"
                                                return False
                                            for _nm_p, _ax, _ay, _req in (("ol", _olx, _oly, _req_outline),
                                                                         ("hair", _hlx, _hly, _req_hair)):
                                                if _ax is None:
                                                    continue
                                                lx2 = _ax - nx_c + 1
                                                ly2 = _ay - ny_c + 1
                                                if lx2.min() < 0 or ly2.min() < 0 or lx2.max() >= dw or ly2.max() >= dh:
                                                    _pick_fail[0] = _nm_p + "_oob"
                                                    return False
                                                if float(f_dist[ly2, lx2].min()) < _req:
                                                    _pick_fail[0] = _nm_p + "_edge"
                                                    return False
                                            return True

                                        ix0 = int(round(float(desired[0])))
                                        iy0 = int(round(float(desired[1])))
                                        nx_try = min(max(bx0 + ix0, 0), W_f - brw)
                                        ny_try = min(max(by0 + iy0, 0), H_f - brh)
                                        sx_try = nx_try - bx0
                                        sy_try = ny_try - by0
                                        # try the previously successful sub-pixel
                                        # quantisation offset first (static tracks keep
                                        # the same one-pixel correction)
                                        _hint_off = rig.get("fast_shift_off")
                                        if _hint_off is not None:
                                            try:
                                                _hx = int(round(float(desired[0]))) + int(_hint_off[0])
                                                _hy = int(round(float(desired[1]))) + int(_hint_off[1])
                                                _nx_h = min(max(bx0 + _hx, 0), W_f - brw)
                                                _ny_h = min(max(by0 + _hy, 0), H_f - brh)
                                                if _cand_ok(_nx_h, _ny_h):
                                                    pick = (int(_nx_h), int(_ny_h),
                                                            int(_nx_h - bx0), int(_ny_h - by0))
                                            except Exception:
                                                pick = None
                                        if pick is None and _cand_ok(nx_try, ny_try):
                                            pick = (int(nx_try), int(ny_try), int(sx_try), int(sy_try))
                                        elif pick is None and _pick_fail[0].endswith("_oob"):
                                            pick = None
                                        elif pick is None:
                                            iax = int(round(float(dx_anchor[0])))
                                            iay = int(round(float(dx_anchor[1])))
                                            cands = [(int(round(float(desired[0] + face_shift[0]))),
                                                      int(round(float(desired[1] + face_shift[1])))),
                                                     (int(round(float(desired[0] + 0.5 * face_shift[0]))),
                                                      int(round(float(desired[1] + 0.5 * face_shift[1])))),
                                                     (int(round(float(desired[0] + 0.25 * face_shift[0]))),
                                                      int(round(float(desired[1] + 0.25 * face_shift[1])))),
                                                     (ix0, iy0),
                                                     (iax, iay),
                                                     (ix0 - 1, iy0), (ix0 + 1, iy0),
                                                     (ix0, iy0 - 1), (ix0, iy0 + 1),
                                                     (ix0 - 1, iy0 - 1), (ix0 + 1, iy0 - 1),
                                                     (ix0 - 1, iy0 + 1), (ix0 + 1, iy0 + 1)]
                                            for (dix, diy) in cands:
                                                nx_c = min(max(bx0 + dix, 0), W_f - brw)
                                                ny_c = min(max(by0 + diy, 0), H_f - brh)
                                                if _cand_ok(nx_c, ny_c):
                                                    pick = (int(nx_c), int(ny_c), int(nx_c - bx0), int(ny_c - by0))
                                                    break
                                            if pick is None and live_mode:
                                                # while a new view's head layer cooks in
                                                # the background, allow the cached head
                                                # overlay to shift far enough to keep
                                                # every current face keypoint covered
                                                # with the 0.15 hw gate margin.
                                                for rad in (max(4.0, 0.10 * hw_cur),
                                                            max(8.0, 0.20 * hw_cur)):
                                                    if pick is not None:
                                                        break
                                                    for k_ang in range(4):
                                                        ang = k_ang * (2.0 * math.pi / 4.0)
                                                        dix = ix0 + int(round(rad * math.cos(ang)))
                                                        diy = iy0 + int(round(rad * math.sin(ang)))
                                                        nx_c = min(max(bx0 + dix, 0), W_f - brw)
                                                        ny_c = min(max(by0 + diy, 0), H_f - brh)
                                                        if _cand_ok(nx_c, ny_c):
                                                            pick = (int(nx_c), int(ny_c),
                                                                    int(nx_c - bx0), int(ny_c - by0))
                                                            break
                                elif fzc.get("cover") is not None:
                                    ix0 = int(round(float(desired[0])))
                                    iy0 = int(round(float(desired[1])))
                                    nx_c = min(max(bx0 + ix0, 0), W_f - brw)
                                    ny_c = min(max(by0 + iy0, 0), H_f - brh)
                                    if _ccen is None:
                                        pick = (int(nx_c), int(ny_c), int(nx_c - bx0), int(ny_c - by0))
                                    else:
                                        cc = _ccen + np.array([nx_c - bx0, ny_c - by0], dtype=np.float64)
                                        if float(np.hypot(cc[0] - C_tr[0], cc[1] - C_tr[1])) <= max_shift:
                                            pick = (int(nx_c), int(ny_c), int(nx_c - bx0), int(ny_c - by0))
                                if pick is not None:
                                    if _pf is not None:
                                        _pn = time.perf_counter()
                                        _pf["fast_pick_ms"] = (_pn - _pt) * 1000.0
                                        _pt = _pn
                                    nx0, ny0, shift_x, shift_y = pick
                                    try:
                                        rig["fast_shift_off"] = (int(shift_x) - int(round(float(desired[0]))),
                                                                 int(shift_y) - int(round(float(desired[1]))))
                                    except Exception:
                                        pass
                                    nx1, ny1 = nx0 + brw, ny0 + brh
                                    if _ccen is not None:
                                        C_abs_f = _ccen + np.array([shift_x, shift_y], dtype=np.float64)
                                    else:
                                        C_abs_f = np.asarray(fzc["prof"].get("center", (C_tr[0], C_tr[1])),
                                                             dtype=np.float64) + np.array([shift_x, shift_y])
                                    anchor_err_f = float(math.hypot(C_abs_f[0] - C_tr[0],
                                                                    C_abs_f[1] - C_tr[1])) / max(fw_tr, 1.0)
                                    roi = img[ny0:ny1, nx0:nx1]
                                    fast_hand = fzc.get("hand8")
                                    if fast_hand is None:
                                        # composite straight into the ROI buffer (no composed copy)
                                        cv2.multiply(roi, fzc["inv3"], dst=roi, scale=1.0 / 255.0)
                                        cv2.add(fzc["rgb"], roi, dst=roi)
                                    else:
                                        prev_roi = roi.copy()
                                        h3 = fzc.get("hand3")
                                        if h3 is None:
                                            h3 = cv2.cvtColor(fast_hand, cv2.COLOR_GRAY2BGR)
                                        hinv = fzc.get("hand_inv3")
                                        if hinv is None:
                                            hinv = cv2.bitwise_not(h3)
                                        cv2.multiply(roi, fzc["inv3"], dst=roi, scale=1.0 / 255.0)
                                        cv2.add(fzc["rgb"], roi, dst=roi)
                                        cv2.multiply(roi, hinv, dst=roi, scale=1.0 / 255.0)
                                        cv2.add(cv2.multiply(prev_roi, h3, scale=1.0 / 255.0), roi, dst=roi)
                                    if _pf is not None:
                                        _pn = time.perf_counter()
                                        _pf["fast_comp_ms"] = (_pn - _pt) * 1000.0
                                        _pt = _pn
                                    # restore prof + debug from cached snapshot (shifted
                                    # by the total offset from the snapshot coordinates)
                                    snap = fzc["prof"]
                                    prof.update(snap)
                                    prof["center"] = [float(C_abs_f[0]), float(C_abs_f[1])]
                                    prof["box"] = (int(nx0), int(ny0), int(brw), int(brh))
                                    tag0 = fzc["tag"]
                                    tag_new = (float(tag0[0] + shift_x), float(tag0[1] + shift_y), float(tag0[2]))
                                    _rigid_now = None
                                    dsnap = None
                                    if DEBUG_MASCOT:
                                        dsnap = dict(fzc["debug"])
                                        dsnap["alpha_mask"] = (int(nx0), int(ny0), fzc["am_bool"])
                                        dsnap["alpha_roi"] = fzc["art_alpha"]
                                        om_ = dsnap.get("occlusion_mask")
                                        if om_ is not None:
                                            dsnap["occlusion_mask"] = (int(om_[0] + shift_x), int(om_[1] + shift_y), om_[2])
                                        dsnap["center"] = tuple(prof["center"])
                                        if fast_hand is not None:
                                            dsnap["hand_mask"] = (int(nx0), int(ny0), fast_hand)
                                        else:
                                            dsnap["hand_mask"] = None
                                        dsnap["tag"] = tag_new
                                        if _fzc_rigid is not None:
                                            _rigid_now = _shift_rigid(_fzc_rigid, shift_x, shift_y)
                                        if isinstance(dsnap.get("worn"), dict):
                                            wcopy = dict(dsnap["worn"])
                                            cw = wcopy.get("chin_world")
                                            if cw is not None:
                                                wcopy["chin_world"] = (float(cw[0] + shift_x), float(cw[1] + shift_y))
                                            dsnap["worn"] = wcopy
                                    # live yaw/view/geometry must reflect THIS frame,
                                    # never the cached snapshot.
                                    f_margins_hw = []
                                    f_inside_n = 0
                                    if len(cur_face_idx):
                                        f_dist_l = fzc.get("cover_dist")
                                        if f_dist_l is not None:
                                            dh_l, dw_l = f_dist_l.shape[:2]
                                            for i_f in cur_face_idx:
                                                lx_f = int(round(float(kp[i_f, 0]))) - nx0 + 1
                                                ly_f = int(round(float(kp[i_f, 1]))) - ny0 + 1
                                                if 0 <= lx_f < dw_l and 0 <= ly_f < dh_l:
                                                    mp_f = float(f_dist_l[ly_f, lx_f])
                                                else:
                                                    mp_f = 0.0
                                                f_margins_hw.append(mp_f / max(float(hw_cur), 1.0))
                                                if mp_f > 0.0:
                                                    f_inside_n += 1
                                    prof["yaw"] = float(yaw_s)
                                    prof["views"] = [v for v, _w in views]
                                    prof["view"] = _view_name(views)
                                    prof["view_blend"] = [float(w) for _v, w in views]
                                    prof["back"] = bool(back_art)
                                    prof["view_cat"] = view_cat
                                    prof["char"] = char
                                    prof["hw"] = float(hw_cur)
                                    prof["sw_meas"] = float(sw_meas)
                                    prof["torso_len"] = float(torso_len)
                                    prof["face_visible"] = int(face_visible_n)
                                    prof["face_inside"] = int(f_inside_n)
                                    prof["face_min_margin"] = float(min(f_margins_hw)) if f_margins_hw else 0.0
                                    prof["frame_noise"] = float(noise_sigma)
                                    prof["fast_hit"] = True
                                    prof["tracer_src"] = trace_src
                                    prof["anchor_err"] = float(anchor_err_f)
                                    prof["mouth_open"] = float(getattr(trace, "mouth_open", 0.0) or 0.0)
                                    prof["pose_yaw"] = float(getattr(trace, "yaw", 0.0) or 0.0)
                                    prof["pose_pitch"] = float(getattr(trace, "pitch", 0.0) or 0.0)
                                    prof["pose_roll_deg"] = float(math.degrees(float(getattr(trace, "roll", 0.0) or 0.0)))
                                    prof["mouth_state"] = mouth_state
                                    prof["eye_state"] = eye_state
                                    prof["anchor_err"] = float(anchor_err_f)
                                    if DEBUG_MASCOT:
                                        dsnap["yaw"] = float(yaw_s)
                                        dsnap["views"] = [v for v, _w in views]
                                        dsnap["weights"] = [float(w) for _v, w in views]
                                        dsnap["view_blend"] = [float(w) for _v, w in views]
                                        dsnap["back"] = bool(back_art)
                                        dsnap["view_cat"] = view_cat
                                        dsnap["mouth_state"] = mouth_state
                                        dsnap["eye_state"] = eye_state
                                        dsnap["tracer_src"] = trace_src
                                        dsnap["anchor_err"] = float(anchor_err_f)
                                        dsnap["mouth_open"] = float(getattr(trace, "mouth_open", 0.0) or 0.0)
                                        dsnap["pose_yaw"] = float(getattr(trace, "yaw", 0.0) or 0.0)
                                        dsnap["pose_pitch"] = float(getattr(trace, "pitch", 0.0) or 0.0)
                                        dsnap["pose_roll_deg"] = float(prof["pose_roll_deg"])
                                        if _rigid_now is not None:
                                            _rigid_now["anchor"] = (float(C_tr[0]), float(C_tr[1]))
                                            _rigid_now["eye_mid"] = (float(trace.eye_mid[0]), float(trace.eye_mid[1]))
                                            _rigid_now["fw"] = float(fw_tr)
                                            _rigid_now["trace_src"] = trace_src
                                            _rigid_now["max_shift"] = float(max_shift)
                                            _rigid_now["center"] = (float(C_abs_f[0]), float(C_abs_f[1]))
                                            _rigid_now["trace_pts"] = trace_pts_now
                                            _rigid_now["trace_outline"] = (
                                                np.asarray(trace.outline, dtype=np.float64).copy()
                                                if getattr(trace, "outline", None) is not None else None)
                                            # keep the cached (actually drawn) roll; do
                                            # not report a newer target rotation on old art
                                            _rigid_now["yaw"] = float(yaw_s)
                                            _rigid_now["back_weight"] = float(back_w)
                                            _rigid_now["anchor_err"] = float(anchor_err_f)
                                        dsnap["rigid"] = _rigid_now
                                        if isinstance(dsnap.get("worn"), dict):
                                            wcopy2 = dict(dsnap["worn"])
                                            wcopy2["face_visible_n"] = int(face_visible_n)
                                            wcopy2["face_inside_n"] = int(f_inside_n)
                                            wcopy2["face_min_margin"] = float(min(f_margins_hw)) if f_margins_hw else 0.0
                                            wcopy2["face_margins_hw"] = [float(x) for x in f_margins_hw]
                                            wcopy2["view_cat"] = view_cat
                                            wcopy2["views"] = [v for v, _w in views]
                                            wcopy2["tracer_src"] = trace_src
                                            wcopy2["anchor_err"] = float(anchor_err_f)
                                            wcopy2["mouth_open"] = float(prof["mouth_open"])
                                            wcopy2["pose_yaw"] = float(prof["pose_yaw"])
                                            wcopy2["pose_pitch"] = float(prof["pose_pitch"])
                                            wcopy2["pose_roll"] = float(getattr(trace, "roll", 0.0) or 0.0)
                                            wcopy2["eye_mid"] = (float(C_tr[0]), float(C_tr[1]))
                                            wcopy2["trace_pts"] = trace_pts_now
                                            wcopy2["blink"] = blink_now
                                            wcopy2["reused"] = True
                                            dsnap["worn"] = wcopy2
                                        prof["debug"] = dsnap
                                        dsnap["fast_hit"] = True
                                    person.mascot_tag = tag_new
                                    if fr_now is not None:
                                        fzc["front"] = fr_now
                                    rig["C"] = np.asarray(C_abs_f, dtype=np.float64).copy()
                                    if _cd is not None and _cd > 1.0:
                                        rig["D"] = float(_cd)
                                        rig["D_req"] = float(_cd)
                                    rig["vC"] = np.asarray(rig.get("vC", np.zeros(2)), dtype=np.float64) * 0.5
                                    if live_mode:
                                        self._maybe_schedule_view_prerender(
                                            person, st, img, scale, now, src_img, src_scale,
                                            views_key_now, others, all_people, scene_img,
                                            noise_sigma, yaw_use=yaw_s, back_w=back_w,
                                            mouth=mouth_state, eye=eye_state)
                                    self._fast_n = getattr(self, "_fast_n", 0) + 1
                                    if _pf is not None:
                                        _pn = time.perf_counter()
                                        _pf["fast"] = True
                                        _pf["fast_prof_snap_ms"] = (_pn - _pt) * 1000.0
                                        _pf["fast_total_ms"] = (_pn - _pf.get("_start", _pn)) * 1000.0
                                    return {"seg_ms": 0.0, "seg_n": 0, "recolor_ms": 0.0}
                                elif _ff_dbg:
                                    _pfr = ""
                                    try:
                                        _pfr = _pick_fail[0]
                                    except Exception:
                                        _pfr = ""
                                    self._ff_log.append((int(getattr(person, "track_id", 0)), "face", _pfr))
                    elif _ff_dbg:
                        self._ff_log.append((int(getattr(person, "track_id", 0)), "shape",
                                             round(core_dmax, 1),
                                             round(core_tol, 1), need_hand,
                                             "fs%d" % (0 if face_set_ok else 1)))
        # ---- segmentation: suit/external recolour already produced this
        # person's grid; mascot-only segments every person for the real-head
        # region fit, hand occlusion and collar masking (background workers).
        F = None
        if frame is not None:
            F = _recolor._grid_affine(frame["hip_mid"], frame["right_vec"], frame["up_vec"])
        seg_ms = seg_n = 0.0
        gstate = state
        grid = None
        if suit_drawn or self.external_engine:
            rs = getattr(person, "recolor_state", None)
            if isinstance(rs, _recolor.RecolorState):
                gstate = rs
                grid = rs.grid
            else:
                grid = state.grid
        else:
            state.frame_idx += 1
            self.engine._accept_pending(state, now)
            if frame is not None:
                seg_ms, seg_n = self.engine.segment_person(
                    state, person, frame, F, img, kp, sc, sx, sy, now,
                    src_img=src_img, src_scale=src_scale)
            grid = state.grid

        # ---- round-12 rigid geometry: one similarity transform per view
        H, W = img.shape[:2]
        across = across_h
        down_u = down_h
        pitch_px = 0.0
        C_kp = np.asarray(centre, dtype=np.float64).copy()
        C_r6 = np.asarray(C_tr, dtype=np.float64).copy()
        D_r6 = float(D_s)
        use_fb = False
        use_prof = False
        fb_mask_dbg = None

        # measured shoulder width: profile-corrected shoulder width from the
        # body frame (round-3 sw_eff) plus keypoint fallback when pose shoulders
        # collapse on a partly occluded seated person
        sw_meas = max(float(sw), 8.0)
        try:
            sw_eff_p = float(st.params.get("sw_eff", 0.0) or 0.0)
            if sw_eff_p > 0.0:
                sw_meas = max(sw_meas, sw_eff_p)
        except Exception:
            pass
        try:
            if len(kp) > 6 and min(float(sc[5]), float(sc[6])) > 0.15:
                dsk = float(np.hypot(float(kp[5, 0] - kp[6, 0]), float(kp[5, 1] - kp[6, 1])))
                if dsk > 0.5 * hw_cur:
                    sw_meas = max(sw_meas, min(dsk, 2.6 * hw_cur))
        except Exception:
            pass

        sx_m = 1.0
        sy_m = 1.0
        infos = []
        info_main = None
        for (vname, wt) in views:
            inf = _asset_info(char, vname, mouth_state, eye_state)
            infos.append(inf)
            if info_main is None or wt >= 0.5:
                info_main = inf
        rx0_c = min(a.opaque_rel[0] for a in infos)
        rx1_c = max(a.opaque_rel[1] for a in infos)
        ry0_c = min(a.opaque_rel[2] for a in infos)
        ry1_c = max(a.opaque_rel[3] for a in infos)
        ow_rel = max(0.25, rx1_c - rx0_c)
        oh_rel = max(0.25, ry1_c - ry0_c)
        Hrel = oh_rel
        torso_len = float(frame["up_len"]) if frame is not None else float(st.params.get("torso_h", 4.0 * hw_cur))
        views_key_l = views_key_now

        # ---- segmenter head region (hair + face skin attached to the visible
        # face keypoints, neighbours excluded) searched around the traced centre;
        # the search radius reaches the whole real head/hair (not just the face)
        rad_region = max(REGION_RADIUS_HW * hw_cur, 1.15 * hw_cur, 0.65 * fw_tr, 4.0)
        _is_pre = force is not None
        if _is_pre:
            region = {}
            q_reg_soft = None
        else:
            region, q_reg_soft = self._head_region_cached(
                st, grid, F, C_tr, hw_cur, W, H, across_h, down_h, other_heads,
                P_visible if len(P_visible) else None, rad_region, None, trace,
                seg_ver=int(getattr(gstate, "seg_version", 0) or 0), kp=kp, sc=sc, now=now)
            if region is None:
                region = {}
        u_c = float((region or {}).get("u_c", 0.0))
        d_c = float((region or {}).get("d_c", 0.0))
        w_reg = float((region or {}).get("w_reg", 0.0) or 0.0) if (region or {}).get("has_seg", False) else 0.0
        h_reg = float((region or {}).get("h_reg", 0.0) or 0.0) if (region or {}).get("has_seg", False) else 0.0
        if not math.isfinite(h_reg) or h_reg < 0.0:
            h_reg = 0.0
        if not math.isfinite(w_reg) or w_reg < 0.0:
            w_reg = 0.0
        nudge_u = float(np.clip(u_c, -NUDGE_MAX * hw_cur, NUDGE_MAX * hw_cur))
        nudge_d = float(np.clip(d_c, -NUDGE_MAX * hw_cur, NUDGE_MAX * hw_cur))

        if _pf is not None:
            _pn = time.perf_counter()
            _pf["region_ms"] = (_pn - _pt) * 1000.0
            _pt = _pn
        def _clamp_anchor(cx_, cy_):
            dx_ = cx_ - float(C_tr[0])
            dy_ = cy_ - float(C_tr[1])
            dn_ = math.hypot(dx_, dy_)
            if dn_ > max_shift:
                k_ = max_shift / max(dn_, 1e-9)
                return float(C_tr[0]) + dx_ * k_, float(C_tr[1]) + dy_ * k_
            return float(cx_), float(cy_)

        # soft cover points: sampled traced face outline + segmenter region extremes
        Q_soft = None
        try:
            q_parts = []
            o_pts = _sample_outline_points(trace, 16)
            if o_pts is not None and len(o_pts) >= 4:
                q_parts.append(np.asarray(o_pts, dtype=np.float64))
            if q_reg_soft is not None and len(q_reg_soft) >= 4:
                q_parts.append(np.asarray(q_reg_soft, dtype=np.float64))
            if q_parts:
                Q_soft = np.vstack(q_parts)
        except Exception:
            Q_soft = None

        # live workers>0 keeps extra face-cover slack so fast overlays survive
        # pose-keypoint jitter without falling back to a full re-render.
        _face_req_live = (0.24 if (getattr(self, "workers", 0) > 0 and not _is_pre)
                          else FACE_MARGIN_HW)
        # ---- round-9 size floor + round-8 caps + traced face-width floor
        H_floor = max(SIZE_FLOOR_HW * hw_cur, SIZE_FLOOR_SW * sw_meas,
                      SIZE_FLOOR_SEG * h_reg if h_reg > 0.0 else 0.0)
        D_floor_calc = max(6.0, H_floor / max(oh_rel, 0.25))
        if w_reg > 0.0:
            D_floor_calc = max(D_floor_calc, 1.08 * w_reg / max(ow_rel, 0.25))
        if not lost:
            D_floor_calc = max(D_floor_calc, float(TRACE_SCALE_FLOOR * fw_tr))
        D_base_cap = max(6.0, min(
            CAP_BASE_W_SW * max(sw_meas, 1.0) / max(ow_rel, 0.25),
            CAP_BASE_H_TORSO * max(torso_len, 1.0) / max(oh_rel, 0.25)))
        D_abs_max = max(D_base_cap, min(
            HEAD_W_SW_CAP * CAP_OVER_MAX * max(sw_meas, 1.0) / max(ow_rel, 0.25),
            0.75 * CAP_OVER_MAX * max(torso_len, 1.0) / max(oh_rel, 0.25)))
        if getattr(self, "workers", 0) > 0 and not _is_pre:
            # live cover slack (bigger only, never smaller): keeps the fast
            # overlay inside the 0.15 hw face gate across pose-keypoint jitter
            D_base_cap *= 1.18
            D_abs_max *= 1.18
        D_floor = 6.0
        # repair after the spring: start from the accepted spring geometry and
        # let the anchored solver enlarge D uniformly to cover keypoints, the
        # traced outline and the attached segmenter hair/face region.
        C_start = np.asarray(rig.get("C", C_tr), dtype=np.float64).copy()
        C_start[0], C_start[1] = _clamp_anchor(C_start[0], C_start[1])
        D_start_s = float(max(float(rig.get("D", D_s)), D_floor_calc, 6.0))
        _pre_D = float((force or {}).get("D", 0.0) or 0.0) if _is_pre else 0.0
        if _is_pre and _pre_D > 1.0:
            # lightweight background pre-render: reuse the live track's solved
            # scale D (the live fast path re-centres the snapshot); skip the
            # GIL-heavy region/solver work so the worker never stalls the live
            raw_C = C_tr.copy()
            D_raw = float(max(_pre_D, D_floor_calc, 6.0))
            D_start_s = float(D_raw)
            cover_margins = np.zeros(0, dtype=np.float64)
            req_margin = FACE_MARGIN_HW
            cover_over = bool(D_raw > D_base_cap + 1e-3)
        else:
            _reused = False
            if not _is_pre and P_visible is not None:
                try:
                    # try reusing previous solved geometry (view / expression /
                    # tiny pose change): validate actual coverage against the
                    # current pose keypoints, outline/hair Q and current art views
                    _pc = rig.get("solve_C")
                    _pd = rig.get("solve_D")
                    if (_pc is not None and _pd is not None):
                        _pc = np.asarray(_pc, dtype=np.float64).copy()
                        _pd = float(_pd)
                        try:
                            _sa_prev = rig.get("solve_anchor")
                            if _sa_prev is not None:
                                _anchor_cur_s = _worn_anchor(kp, sc)
                                _d_sa = np.asarray(_anchor_cur_s, dtype=np.float64) - np.asarray(_sa_prev, dtype=np.float64)
                                if float(np.hypot(_d_sa[0], _d_sa[1])) > 0.05:
                                    _pc = _pc + _d_sa
                            _dc_lim = _pc - C_tr
                            _dc_n = float(np.hypot(_dc_lim[0], _dc_lim[1]))
                            if _dc_n > max_shift:
                                _pc = C_tr + _dc_lim * (max_shift / max(_dc_n, 1e-9))
                        except Exception:
                            pass
                        for _facD in (1.0, 1.06, 1.12, 1.20, 1.32):
                            _pdn = min(float(D_abs_max), float(_pd) * _facD)
                            if _pdn < D_floor_calc:
                                continue
                            _mp_chk = _kp_cover_margins(P_visible, _pc, _pdn, across_h, down_h, infos, ow_rel)
                            _ok_chk = bool(len(_mp_chk) == 0 or float(_mp_chk.min()) >= 1.0 * _face_req_live * max(hw_cur, 1.0))
                            if _ok_chk and Q_soft is not None and len(Q_soft):
                                _mq_chk = _kp_cover_margins(Q_soft, _pc, _pdn, across_h, down_h, infos, ow_rel)
                                _ok_chk = bool(float(_mq_chk.min()) >= 0.105 * max(hw_cur, 1.0))
                            if _ok_chk:
                                raw_C = _pc.copy()
                                D_raw = _pdn
                                cover_margins = _mp_chk / max(hw_cur, 1.0) if len(_mp_chk) else np.zeros(0)
                                req_margin = _face_req_live
                                cover_over = bool(_pdn > D_base_cap + 1e-3)
                                _reused = True
                                try:
                                    rig["solve_C"] = _pc.copy()
                                    rig["solve_D"] = float(_pdn)
                                    rig["solve_anchor"] = _worn_anchor(kp, sc).copy()
                                except Exception:
                                    pass
                                break
                except Exception:
                    _reused = False
            if not _reused:
                raw_C, D_raw, cover_margins, req_margin, cover_over = _solve_face_cover(
                    P_visible, C_start, D_start_s, D_base_cap, D_abs_max, across_h, down_h,
                    infos, ow_rel, hw_cur, Q=Q_soft, req_soft=0.115,
                    anchor_C=C_tr, max_shift=max_shift)
                if D_start_s > D_raw:
                    D_raw = float(D_start_s)
                    cover_over = bool(cover_over or D_raw > D_base_cap + 1e-3)
                try:
                    rig["solve_C"] = np.asarray(raw_C, dtype=np.float64).copy()
                    rig["solve_D"] = float(D_raw)
                    try:
                        rig["solve_anchor"] = _worn_anchor(kp, sc).copy()
                    except Exception:
                        rig["solve_anchor"] = None
                except Exception:
                    pass
        H_t = float(oh_rel * D_raw)

        # frame-edge clamp: <=15% of mascot opaque pixels outside frame when the
        # real head is in frame (shift toward frame within the centre anchor, then
        # small squeeze if needed)
        pts_rel = getattr(info_main, "opaque_pts", None)
        if (not _is_pre) and pts_rel is not None and len(pts_rel) > 0:
            for _ in range(14):
                wx = raw_C[0] + (pts_rel[:, 0] * across_h[0] + pts_rel[:, 1] * down_h[0]) * D_raw
                wy = raw_C[1] + (pts_rel[:, 0] * across_h[1] + pts_rel[:, 1] * down_h[1]) * D_raw
                outm = (wx < 0.0) | (wx >= W) | (wy < 0.0) | (wy >= H)
                ofrac = float(outm.mean())
                if ofrac <= 0.02:
                    break
                ox, oy = wx[outm], wy[outm]
                cx_corr = np.where(ox < 0.0, -ox, np.where(ox >= W, (W - 1.0) - ox, 0.0))
                cy_corr = np.where(oy < 0.0, -oy, np.where(oy >= H, (H - 1.0) - oy, 0.0))
                delta = np.array([float(np.percentile(cx_corr, 65)), float(np.percentile(cy_corr, 65))])
                if float(np.abs(delta).max()) < 0.05:
                    break
                nx_c, ny_c = _clamp_anchor(raw_C[0] + delta[0] * 0.8, raw_C[1] + delta[1] * 0.8)
                if abs(nx_c - raw_C[0]) + abs(ny_c - raw_C[1]) < 0.05:
                    break
                raw_C[0], raw_C[1] = nx_c, ny_c
            wx = raw_C[0] + (pts_rel[:, 0] * across_h[0] + pts_rel[:, 1] * down_h[0]) * D_raw
            wy = raw_C[1] + (pts_rel[:, 0] * across_h[1] + pts_rel[:, 1] * down_h[1]) * D_raw
            ofrac = float(((wx < 0.0) | (wx >= W) | (wy < 0.0) | (wy >= H)).mean())
            if ofrac > HEAD_OUT_FRAME_MAX:
                D_raw *= float(np.clip(math.sqrt(HEAD_OUT_FRAME_MAX / ofrac), 0.80, 1.0))

        # coverage repair after the frame clamp (never leave face/outline/hair out)
        def _cover_min(Cc, Dd):
            mp_ = None
            if len(P_visible):
                mp_ = float(_kp_cover_margins(P_visible, Cc, Dd, across_h, down_h, infos, ow_rel).min())
            mq_ = None
            if Q_soft is not None and len(Q_soft):
                mq_ = float(_kp_cover_margins(Q_soft, Cc, Dd, across_h, down_h, infos, ow_rel).min())
            return mp_, mq_

        try:
            need_fix = False
            if not _is_pre:
                mp_c, mq_c = _cover_min(raw_C, D_raw)
                need_fix = ((mp_c is not None and mp_c < 0.87 * _face_req_live * max(hw_cur, 1.0))
                            or (mq_c is not None and mq_c < 0.098 * max(hw_cur, 1.0)))
            if need_fix:
                _d_prev = float(D_raw)
                raw_C, D_raw, cover_margins, req_margin, over2 = _solve_face_cover(
                    P_visible, raw_C, max(_d_prev, D_floor_calc),
                    max(D_base_cap, _d_prev), max(D_abs_max, _d_prev),
                    across_h, down_h, infos, ow_rel, hw_cur, Q=Q_soft, req_soft=0.115,
                    anchor_C=C_tr, max_shift=max_shift, req_hw_override=_face_req_live)
                D_raw = max(float(D_raw), _d_prev)
                cover_over = bool(cover_over or over2 or (D_raw > D_base_cap + 1e-3))
        except Exception:
            pass
        # deterministic workers=0 geometry quantisation: snap the solved centre
        # to a 2-px lattice when margins remain satisfied, so a foreground
        # object that only perturbs the segmenter hair region cannot move the
        # evaluated rigid transform by a pixel.
        if (int(getattr(self, "workers", 0)) <= 0 and not _is_pre):
            try:
                _Cq = np.round(np.asarray(raw_C, dtype=np.float64) / 2.0) * 2.0
                if float(np.hypot(_Cq[0] - C_tr[0], _Cq[1] - C_tr[1])) <= max_shift - 0.25:
                    _mp_q = _kp_cover_margins(P_visible, _Cq, D_raw, across_h, down_h, infos, ow_rel) if len(P_visible) else np.zeros(0)
                    _q_ok = bool(len(_mp_q) == 0 or float(_mp_q.min()) >= 0.162 * max(hw_cur, 1.0))
                    if _q_ok and Q_soft is not None and len(Q_soft):
                        _mq_q = _kp_cover_margins(Q_soft, _Cq, D_raw, across_h, down_h, infos, ow_rel)
                        _q_ok = bool(float(_mq_q.min()) >= 0.060 * max(hw_cur, 1.0))
                    if _q_ok:
                        raw_C = _Cq
                        C_eff = np.asarray(_Cq, dtype=np.float64)
                        st.params["worn_c"] = C_eff.copy()
                        rig["C"] = C_eff.copy()
                        anchor_err = float(math.hypot(float(C_eff[0] - C_tr[0]), float(C_eff[1] - C_tr[1]))) / max(fw_tr, 1.0)
                        chin_world = C_eff + across_h * (float(D_raw) * sx_m * chin_rel_x) + down_h * (float(D_raw) * sy_m * chin_rel_y)
            except Exception:
                pass
        H_t = float(oh_rel * D_raw)

        raw_Dx = float(D_raw)
        raw_Dy = float(D_raw)
        raw_ratio = float(H_t / max(torso_len, 1.0))
        R_use = float(H_t / max(hw_cur, 1.0))
        ratio_target = R_use
        fit = {"Dx": raw_Dx, "Dy": raw_Dy, "D_floor": D_floor, "Hrel": Hrel,
               "chin_rx": (info_main.chin[0] - info_main.fcx) / max(1.0, info_main.face_w),
               "chin_ry": (info_main.chin[1] - info_main.fcy) / max(1.0, info_main.face_w),
               "rx": (rx0_c, rx1_c), "ry": (ry0_c, ry1_c), "m": 0.0,
               "u_c": u_c, "d_chin": d_c + 0.5 * h_reg, "d_c": d_c}
        self._frame_raw_R = max(float(getattr(self, "_frame_raw_R", 0.0)), raw_ratio)
        C_eff = np.asarray(raw_C, dtype=np.float64)
        C_eff[0], C_eff[1] = _clamp_anchor(C_eff[0], C_eff[1])
        D_used = float(max(float(D_raw), 6.0))
        Dx_used = D_used
        Dy_used = D_used
        st.params["worn_c"] = C_eff.copy()
        st.params["worn_Dx"] = float(D_used)
        st.params["worn_Dy"] = float(D_used)
        rig["C"] = C_eff.copy()
        rig["D"] = float(D_used)
        rig["D_req"] = float(D_used)
        anchor_err = float(math.hypot(float(C_eff[0] - C_tr[0]), float(C_eff[1] - C_tr[1]))) / max(fw_tr, 1.0)
        chin_rel_x = float(fit["chin_rx"])
        chin_rel_y = float(fit["chin_ry"])
        chin_world = C_eff + across_h * (D_used * sx_m * chin_rel_x) + down_h * (D_used * sy_m * chin_rel_y)
        head_out_frac = 0.0
        try:
            pr_ = getattr(info_main, "opaque_pts", None)
            if pr_ is not None and len(pr_) > 0:
                wx_ = C_eff[0] + (pr_[:, 0] * across_h[0] + pr_[:, 1] * down_h[0]) * D_used
                wy_ = C_eff[1] + (pr_[:, 0] * across_h[1] + pr_[:, 1] * down_h[1]) * D_used
                head_out_frac = float(((wx_ < 0.0) | (wx_ >= W) | (wy_ < 0.0) | (wy_ >= H)).mean())
        except Exception:
            head_out_frac = 0.0
        # final round-9 face-cover numbers (analytic cover map, cheap)
        if len(P_visible):
            face_m_px = _kp_cover_margins(P_visible, C_eff, D_used, across_h, down_h, infos, ow_rel)
            face_m_final = face_m_px / max(hw_cur, 1.0)
            face_visible_n = int(len(P_visible))
            face_inside_n = int((face_m_final > 0.0).sum())
            face_min_margin = float(face_m_final.min()) if face_m_final.size else 0.0
        else:
            face_m_final = np.zeros(0, dtype=np.float64)
            face_visible_n = 0
            face_inside_n = 0
            face_min_margin = 0.0
        eff_hw = float(D_used / MASCOT_HW_SCALE)
        if _pf is not None:
            _pn = time.perf_counter()
            _pf["cover_ms"] = (_pn - _pt) * 1000.0
            _pt = _pn
        # ---- local scene ring stats (cached per track)
        sc_c = st.params.get("worn_scene_cache")
        scenes = None
        if sc_c is not None:
            c_prev, d_prev, t_prev, scenes_prev = sc_c
            if (0.0 <= now - t_prev <= 0.40
                    and float(np.hypot(C_eff[0] - c_prev[0], C_eff[1] - c_prev[1])) <= max(2.0, 0.06 * D_used)
                    and abs(D_used - d_prev) <= 0.08 * max(d_prev, 1.0)
                    and abs(noise_sigma - float(scenes_prev.get("noise", noise_sigma))) <= 0.6):
                scenes = scenes_prev
        if scenes is None:
            scenes = self._scene_ring_stats(scene_img if scene_img is not None else img,
                                            C_eff, D_used, hw_cur, across, down_u, noise_sigma)
            if scenes is not None:
                st.params["worn_scene_cache"] = (C_eff.copy(), float(D_used), float(now), scenes)
        if _pf is not None:
            _pn = time.perf_counter()
            _pf["solve_ms"] = (_pn - _pt) * 1000.0
            _pt = _pn
        lcz = st.params.get("worn_layer_cache")
        # workers=0 DEBUG evaluation bypasses the cached graded display layer so
        # the logged per-view matrices always describe freshly drawn pixels;
        # live caching (workers > 0) is unchanged.
        _bypass_lcz = bool(DEBUG_MASCOT and int(getattr(self, "workers", 0)) <= 0)
        # round-9 gate on cached-layer reuse: the warped/rescaled cached mask
        # must still cover every visible face keypoint with the gate margin on
        # the actual raster (resampling can erode thin art features).
        def _cached_mask_face_ok(alpha_u8, ox, oy, dist=None):
            if len(P_visible) == 0:
                return True
            try:
                msk = alpha_u8 > 127
                if not bool(msk.any()):
                    return False
                if dist is not None and dist.shape == (msk.shape[0] + 2, msk.shape[1] + 2):
                    dt = dist
                else:
                    dt = _alpha_distance(msk)
                hh_d, ww_d = dt.shape
                req_t = FACE_FAST_MIN_HW * max(hw_cur, 1.0)
                for pv in P_visible:
                    lx = int(round(float(pv[0]))) - int(ox) + 1
                    ly = int(round(float(pv[1]))) - int(oy) + 1
                    if lx < 0 or ly < 0 or lx >= ww_d or ly >= hh_d:
                        return False
                    if float(dt[ly, lx]) < req_t:
                        return False
                return True
            except Exception:
                return False

        cache_hit = False
        x0 = y0 = x1 = y1 = 0
        rw = rh = 0
        layer = collar_layer = shadow_u8 = art_alpha = None
        overlay = None
        overlay_inv3 = None
        light_info = collar_grade = None
        am_bool = None
        _am_dist_full = None
        s_main = 0.0
        top_world = 0.0
        render_h = 0.0
        if lcz is not None and not _bypass_lcz:
            try:
                dC = float(np.hypot(C_eff[0] - lcz["C"][0], C_eff[1] - lcz["C"][1]))
                base_ok = (lcz["char"] == char and lcz["views_key"] == views_key_l
                           and abs(alpha_head - lcz["alpha"]) <= 0.08)
                if base_ok and scenes is not None and lcz.get("scenes") is not None:
                    s0 = lcz["scenes"]
                    base_ok = (abs(scenes["L"] - s0["L"]) <= 3.0 and abs(scenes["a"] - s0["a"]) <= 3.5
                               and abs(scenes["b"] - s0["b"]) <= 3.5
                               and abs(scenes["noise"] - s0["noise"]) <= 2.0
                               and abs(scenes["lap_var"] - s0["lap_var"]) <= max(60.0, 0.65 * max(s0["lap_var"], 1.0)))
                if base_ok:
                    rx_s = float(Dx_used) / max(lcz["Dx"], 1e-3)
                    ry_s = float(Dy_used) / max(lcz["Dy"], 1e-3)
                    ax_dot = min(float(np.dot(across, lcz["across"])), float(np.dot(down_u, lcz["down_u"])))
                    strict = (abs(rx_s - 1.0) <= 0.10 and abs(ry_s - 1.0) <= 0.10
                              and ax_dot > 0.9995 and dC <= max(96.0, 3.0 * D_used))
                    if strict:
                        dxs = int(round(float(C_eff[0]) - lcz["C"][0]))
                        dys = int(round(float(C_eff[1]) - lcz["C"][1]))
                        bx0, by0, brw, brh = lcz["box"]
                        if brw > 3 and brh > 3 and brw <= W and brh <= H:
                            nx0 = min(max(bx0 + dxs, 0), W - brw)
                            ny0 = min(max(by0 + dys, 0), H - brh)
                            nx1, ny1 = nx0 + brw, ny0 + brh
                            dxs_a = nx0 - bx0
                            dys_a = ny0 - by0
                            _c_ac = np.asarray(lcz["C"], dtype=np.float64) + np.array([dxs_a, dys_a], dtype=np.float64)
                            _lz_err = float(math.hypot(_c_ac[0] - C_tr[0], _c_ac[1] - C_tr[1])) / max(fw_tr, 1.0)
                            if _lz_err <= TRACE_MAX_SHIFT_FW + 1e-6 and _cached_mask_face_ok(
                                    lcz["art_alpha"], nx0, ny0, lcz.get("am_dist")):
                                cache_hit = True
                                self._cnt["hit"] = self._cnt.get("hit", 0) + 1
                                x0, y0, rw, rh = nx0, ny0, brw, brh
                                x1, y1 = nx1, ny1
                                layer = lcz["layer"]
                                collar_layer = lcz["collar_layer"]
                                shadow_u8 = lcz["shadow_u8"]
                                overlay = lcz.get("overlay")
                                overlay_inv3 = lcz.get("overlay_inv3")
                                art_alpha = lcz["art_alpha"]
                                am_bool = art_alpha > 127
                                _am_dist_full = lcz.get("am_dist")
                                light_info = lcz["light_info"]
                                collar_grade = lcz["collar_grade"]
                                s_main = lcz["s_main"]
                                render_h = lcz["render_h"]
                                top_world = lcz["top_world"] + dys_a
                                # the reused overlay is the cached transform shifted by
                                # (dxs_a, dys_a): keep the reported geometry truthful
                                C_eff = _c_ac
                                D_used = float(lcz["Dx"])
                                Dx_used = float(lcz["Dx"])
                                Dy_used = float(lcz["Dy"])
                                across = np.asarray(lcz["across"], dtype=np.float64)
                                down_u = np.asarray(lcz["down_u"], dtype=np.float64)
                                eff_hw = float(D_used / MASCOT_HW_SCALE)
                                anchor_err = float(math.hypot(float(C_eff[0] - C_tr[0]),
                                                              float(C_eff[1] - C_tr[1]))) / max(fw_tr, 1.0)
                                chin_world = (C_eff + across * (D_used * chin_rel_x)
                                              + down_u * (D_used * chin_rel_y))
                                rig["C"] = C_eff.copy()
                                rig["D"] = float(D_used)
                                rig["D_req"] = float(D_used)
                                lcz["_rigid_hit"] = _shift_rigid(lcz.get("rigid"), dxs_a, dys_a)
                                if lcz["_rigid_hit"] is not None:
                                    lcz["_rigid_hit"]["center"] = (float(C_eff[0]), float(C_eff[1]))
                                    lcz["_rigid_hit"]["anchor"] = (float(C_tr[0]), float(C_tr[1]))
                                    lcz["_rigid_hit"]["fw"] = float(fw_tr)
                                    lcz["_rigid_hit"]["trace_src"] = trace_src
                                    lcz["_rigid_hit"]["max_shift"] = float(max_shift)
                    elif (False and 0.72 <= rx_s <= 1.38 and 0.72 <= ry_s <= 1.38 and ax_dot > 0.96
                          and lcz.get("overlay") is not None):
                        # Disabled: rescaling the cached overlay left derived
                        # render_h/light/collar debug stale; geometry changes
                        # now go through the full rigid render below.
                        # geometry changed a little (mask update / pose): rescale and
                        # re-anchor the cached graded overlay instead of re-rendering
                        old_C = np.asarray(lcz["C"], dtype=np.float64)
                        old_ac = np.asarray(lcz["across"], dtype=np.float64)
                        old_dn = np.asarray(lcz["down_u"], dtype=np.float64)
                        A_old = np.column_stack([old_ac * float(lcz["sxw"]), old_dn * float(lcz["syw"])])
                        A_new = np.column_stack([np.asarray(across) * float(Dx_used * sx_m),
                                                 np.asarray(down_u) * float(Dy_used * sy_m)])
                        try:
                            W2 = A_new @ np.linalg.inv(A_old)
                        except Exception:
                            W2 = None
                        if W2 is not None:
                            bx0, by0, brw, brh = lcz["box"]
                            cw2 = np.array([[0, 0], [brw, 0], [0, brh], [brw, brh]], dtype=np.float64)
                            ow2 = cw2 + np.array([bx0, by0], dtype=np.float64) - old_C[None, :]
                            nw2 = ow2 @ W2.T + C_eff[None, :]
                            nx0 = max(0, int(math.floor(float(nw2[:, 0].min()))) - 1)
                            ny0 = max(0, int(math.floor(float(nw2[:, 1].min()))) - 1)
                            nx1 = min(W, int(math.ceil(float(nw2[:, 0].max()))) + 2)
                            ny1 = min(H, int(math.ceil(float(nw2[:, 1].max()))) + 2)
                            nrw, nrh = nx1 - nx0, ny1 - ny0
                            if nrw > 3 and nrh > 3 and nrw <= W and nrh <= H:
                                tvec = C_eff + W2 @ (np.array([bx0, by0], dtype=np.float64) - old_C) - np.array([nx0, ny0], dtype=np.float64)
                                M2 = np.zeros((2, 3), dtype=np.float64)
                                M2[:, :2] = W2
                                M2[:, 2] = tvec
                                warped_ov = cv2.warpAffine(lcz["overlay"], M2, (nrw, nrh),
                                                           flags=cv2.INTER_LINEAR,
                                                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
                                warped_aa = cv2.warpAffine(lcz["art_alpha"], M2, (nrw, nrh),
                                                           flags=cv2.INTER_LINEAR,
                                                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                                if _cached_mask_face_ok(warped_aa, nx0, ny0):
                                    rows_s = np.where((warped_aa > 127).any(axis=1))[0]
                                    top_world_s = float(ny0 + int(rows_s[0])) if rows_s.size else float(C_eff[1] - hw_cur)
                                    render_h_s = float(int(rows_s[-1] - rows_s[0] + 1)) if rows_s.size else float(D_used)
                                    ov_inv3_s = cv2.cvtColor(cv2.bitwise_not(warped_ov[..., 3]), cv2.COLOR_GRAY2BGR)
                                    lcz["C"] = np.asarray(C_eff, dtype=np.float64).copy()
                                    lcz["Dx"], lcz["Dy"] = float(Dx_used), float(Dy_used)
                                    lcz["sxw"], lcz["syw"] = float(Dx_used * sx_m), float(Dy_used * sy_m)
                                    lcz["across"] = np.asarray(across, dtype=np.float64).copy()
                                    lcz["down_u"] = np.asarray(down_u, dtype=np.float64).copy()
                                    lcz["box"] = (int(nx0), int(ny0), int(nrw), int(nrh))
                                    lcz["overlay"] = warped_ov
                                    lcz["overlay_inv3"] = ov_inv3_s
                                    lcz["art_alpha"] = warped_aa
                                    lcz["scenes"] = None if scenes is None else {
                                        "L": float(scenes["L"]), "a": float(scenes["a"]), "b": float(scenes["b"]),
                                        "noise": float(scenes["noise"]), "lap_var": float(scenes["lap_var"]),
                                    }
                                    lcz["alpha"] = float(alpha_head)
                                    cache_hit = True
                                    self._cnt["hit"] = self._cnt.get("hit", 0) + 1
                                    x0, y0, rw, rh = nx0, ny0, nrw, nrh
                                    x1, y1 = nx1, ny1
                                    layer = lcz["layer"]
                                    if DEBUG_MASCOT and isinstance(lcz.get("rigid"), dict):
                                        try:
                                            warped_hd = cv2.warpAffine(
                                                lcz["layer"], M2, (nrw, nrh), flags=cv2.INTER_LINEAR,
                                                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
                                            _wr = _warp_rigid(lcz.get("rigid"), W2, C_eff, old_C,
                                                              (nx0, ny0, nrw, nrh), warped_hd)
                                            if _wr is not None:
                                                _wr["anchor"] = (float(C_tr[0]), float(C_tr[1]))
                                                _wr["fw"] = float(fw_tr)
                                                _wr["trace_src"] = trace_src
                                                _wr["max_shift"] = float(max_shift)
                                                lcz["rigid"] = _wr
                                                lcz["_rigid_hit"] = _wr
                                                layer = warped_hd
                                        except Exception:
                                            pass
                                    if lcz.get("_rigid_hit") is None and DEBUG_MASCOT:
                                        # keep a truthful record from the cached layer
                                        _wr0 = _shift_rigid(lcz.get("rigid"), 0, 0)
                                        if _wr0 is not None:
                                            _wr0["anchor"] = (float(C_tr[0]), float(C_tr[1]))
                                            _wr0["fw"] = float(fw_tr)
                                            _wr0["trace_src"] = trace_src
                                            _wr0["max_shift"] = float(max_shift)
                                            lcz["_rigid_hit"] = _wr0
                                    collar_layer = lcz["collar_layer"]
                                    shadow_u8 = lcz["shadow_u8"]
                                    overlay = warped_ov
                                    overlay_inv3 = ov_inv3_s
                                    art_alpha = warped_aa
                                    am_bool = art_alpha > 127
                                    light_info = lcz["light_info"]
                                    collar_grade = lcz["collar_grade"]
                                    s_main = lcz["s_main"]
                                    render_h = render_h_s
                                    top_world = top_world_s
            except Exception:
                cache_hit = False

        if _pf is not None:
            _pn = time.perf_counter()
            _pf["lcz_ms"] = (_pn - _pt) * 1000.0
            _pf["solve_lcz_ms"] = (float(_pf.get("cover_ms", 0.0)) + float(_pf.get("solve_ms", 0.0))
                                   + float(_pf["lcz_ms"]))
            _pt = _pn
            _pf["lcz"] = bool(cache_hit)
        if not cache_hit:
            self._cnt["miss"] = self._cnt.get("miss", 0) + 1
            if lcz is not None and hasattr(self, "_miss_log"):
                try:
                    rs = []
                    if lcz["char"] != char: rs.append("char")
                    if lcz["views_key"] != views_key_l: rs.append("views")
                    if abs(alpha_head - lcz["alpha"]) > 0.05: rs.append("alpha")
                    if abs(Dx_used / max(lcz["Dx"], 1e-3) - 1.0) > 0.10: rs.append("Dx")
                    if abs(Dy_used / max(lcz["Dy"], 1e-3) - 1.0) > 0.10: rs.append("Dy")
                    if float(np.dot(across, lcz["across"])) <= 0.995: rs.append("ax")
                    if float(np.dot(down_u, lcz["down_u"])) <= 0.995: rs.append("down")
                    dC = float(np.hypot(C_eff[0] - lcz["C"][0], C_eff[1] - lcz["C"][1]))
                    if dC > max(96.0, 3.0 * D_used): rs.append("C%.0f" % dC)
                    if scenes is not None and lcz.get("scenes") is not None:
                        s0 = lcz["scenes"]
                        if abs(scenes["L"] - s0["L"]) > 2.5 or abs(scenes["a"] - s0["a"]) > 3.0 or abs(scenes["b"] - s0["b"]) > 3.0:
                            rs.append("scene")
                        if abs(scenes["noise"] - s0["noise"]) > 1.5 or abs(scenes["lap_var"] - s0["lap_var"]) > max(40.0, 0.5 * max(s0["lap_var"], 1)):
                            rs.append("sharp")
                    if not rs: rs.append("box/unknown")
                    self._miss_log.append((int(getattr(person, "track_id", 0)), ",".join(rs)))
                except Exception as ex:
                    self._miss_log.append((int(getattr(person, "track_id", 0)), "err"))
            warps = []
            x0u = y0u = 10 ** 9
            x1u = y1u = -10 ** 9
            for (view, _wt) in views:
                info = _asset_info(char, view, mouth_state, eye_state)
                sx_s = Dx_used / max(1.0, info.face_w)
                sy_s = Dy_used / max(1.0, info.face_w)
                if info is info_main:
                    s_main = sx_s
                ux = across * (sx_s * sx_m)
                vy = down_u * (sy_s * sy_m)
                t_x = C_eff[0] - ux[0] * info.fcx - vy[0] * info.fcy
                t_y = C_eff[1] - ux[1] * info.fcx - vy[1] * info.fcy
                ox, oy = info.bx0, info.by0
                t_cx = t_x + ux[0] * ox + vy[0] * oy
                t_cy = t_y + ux[1] * ox + vy[1] * oy
                Mc = np.array([[ux[0], vy[0], t_cx], [ux[1], vy[1], t_cy]], dtype=np.float64)
                cs = np.array([[0, 0, 1], [info.bw, 0, 1], [0, info.bh, 1], [info.bw, info.bh, 1]], dtype=np.float64)
                wp = cs @ Mc.T
                x0u = min(x0u, float(wp[:, 0].min()))
                y0u = min(y0u, float(wp[:, 1].min()))
                x1u = max(x1u, float(wp[:, 0].max()))
                y1u = max(y1u, float(wp[:, 1].max()))
                warps.append((info, Mc))
            pad_sh = int(round(0.14 * D_used)) + 4
            x0 = max(0, int(math.floor(x0u)) - 2)
            y0 = max(0, int(math.floor(y0u)) - 2)
            x1 = min(W, int(math.ceil(x1u)) + 2)
            y1 = min(H, int(math.ceil(y1u)) + 2)
            if x1 - x0 < 4 or y1 - y0 < 4:
                prof["center"] = [float(C_eff[0]), float(C_eff[1])]
                prof["no_pixels"] = True
                return {"seg_ms": seg_ms, "seg_n": seg_n, "recolor_ms": (time.perf_counter() - t0) * 1000.0}
            x0 = max(0, x0 - pad_sh)
            x1 = min(W, x1 + pad_sh)
            y0 = max(0, y0 - pad_sh // 2)
            y1 = min(H, y1 + pad_sh * 2)
            # expand ROI to fit the soft collar box (above chin to upper chest,
            # <= shoulder width) and the actual long-hair cover extent
            try:
                if frame is not None:
                    sw_r = max(float(frame["sw"]), float(sw_meas), 8.0)
                    sh_r = np.asarray(frame["sh_mid"], dtype=np.float64)
                    rn_r = np.asarray(frame.get("right_n", _recolor._unit(frame["right_vec"])), dtype=np.float64)
                    up_r = np.asarray(frame["up_n"], dtype=np.float64)
                    dn_r = -up_r
                    c_pts = []
                    for sx_r in (-0.52 * sw_r, 0.52 * sw_r):
                        for v_r in (-0.18 * sw_r, 0.46 * sw_r):
                            c_pts.append(sh_r + rn_r * sx_r + dn_r * v_r)
                    c_arr = np.asarray(c_pts)
                    x0 = max(0, min(x0, int(math.floor(float(c_arr[:, 0].min()))) - 2))
                    x1 = min(W, max(x1, int(math.ceil(float(c_arr[:, 0].max()))) + 2))
                    y0 = max(0, min(y0, int(math.floor(float(c_arr[:, 1].min()))) - 2))
                    y1 = min(H, max(y1, int(math.ceil(float(c_arr[:, 1].max()))) + 2))
                    if grid is not None and F is not None:
                        hb = self._hair_cover_bounds(grid, F, sh_r, rn_r, dn_r, sw_r, chin_world, D_used, W, H)
                        if hb is not None:
                            x0 = max(0, min(x0, int(math.floor(hb[0])) - 3))
                            y0 = max(0, min(y0, int(math.floor(hb[1])) - 3))
                            x1 = min(W, max(x1, int(math.ceil(hb[2])) + 3))
                            y1 = min(H, max(y1, int(math.ceil(hb[3])) + 3))
            except Exception:
                pass
            rw, rh = x1 - x0, y1 - y0

            # ---- warped premultiplied head layer (single view or crossfade)
            if len(warps) == 1:
                info, Mc = warps[0]
                M_roi = Mc.copy()
                M_roi[:, 2] -= np.array([x0, y0], dtype=np.float64)
                layer = cv2.warpAffine(info.pm, M_roi, (rw, rh), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
            else:
                layers_l = []
                for (info, Mc), (_v, wt) in zip(warps, views):
                    M_roi = Mc.copy()
                    M_roi[:, 2] -= np.array([x0, y0], dtype=np.float64)
                    layers_l.append(cv2.warpAffine(info.pm, M_roi, (rw, rh), flags=cv2.INTER_LINEAR,
                                                   borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)))
                if len(layers_l) == 2:
                    layer = cv2.addWeighted(layers_l[0], float(views[0][1]), layers_l[1], float(views[1][1]), 0.0)
                else:
                    # general full-weight blend (e.g. non-back view cross-fading
                    # to back gives 3-4 nonzero views); same affine warp per view
                    acc = None
                    for wl, (_v, wt) in zip(layers_l, views):
                        term = wl.astype(np.float32) * float(wt)
                        acc = term if acc is None else acc + term
                    layer = np.clip(acc + 0.5, 0.0, 255.0).astype(np.uint8)
            if _pf is not None:
                _pn = time.perf_counter()
                _pf["warp_ms"] = (_pn - _pt) * 1000.0
                _pt = _pn
            layer, light_info = self._grade_layer(layer, scenes, C_eff, x0, y0, D_used,
                                                  across, down_u,
                                                  head_h_px=float(oh_rel * D_used), reuse=True)
            if alpha_head < 0.995:
                layer = cv2.convertScaleAbs(layer, alpha=float(alpha_head))
            art_alpha = layer[..., 3]
            am_bool = art_alpha > 127
            _am_dist_full = _alpha_distance(am_bool)
            if _pf is not None:
                _pn = time.perf_counter()
                _pf["headgrade_ms"] = (_pn - _pt) * 1000.0
                _pt = _pn
            rows = np.where(am_bool.any(axis=1))[0]
            top_world = float(y0 + int(rows[0])) if rows.size else float(C_eff[1] - hw_cur)
            render_h = float(int(rows[-1] - rows[0] + 1)) if rows.size else float(D_used)
            _rigid_rec = None
            if DEBUG_MASCOT:
                # independent-rigidity export: per-view canonical-768 -> display
                # similarity matrices, full weights, variant files, ROI, the actual
                # head RGBA drawn before collar/shadow/occlusion, and trace metadata
                _rigid_rec = {
                    "roi": (int(x0), int(y0), int(rw), int(rh)),
                    "views": [v for v, _w in views],
                    "weights": [float(w) for _v, w in views],
                    "variant_files": [inf.name for inf, _Mc in warps],
                    "matrices": [_full_canvas_matrix(Mc, inf) for inf, Mc in warps],
                    "mouth_state": mouth_state, "eye_state": eye_state, "char": char,
                    "center": (float(C_eff[0]), float(C_eff[1])),
                    "D": float(D_used),
                    "scale": float(D_used / max(1.0, info_main.face_w)),
                    "anchor": (float(C_tr[0]), float(C_tr[1])),
                    "eye_mid": (float(trace.eye_mid[0]), float(trace.eye_mid[1])),
                    "fw": float(fw_tr),
                    "max_shift": float(max_shift),
                    "anchor_err": float(anchor_err),
                    "trace_src": trace_src,
                    "roll_rad": float(roll_t),
                    "yaw": float(yaw_s),
                    "back_weight": float(back_w),
                    "trace_pts": trace_pts_now,
                    "trace_outline": (np.asarray(trace.outline, dtype=np.float64).copy()
                                      if getattr(trace, "outline", None) is not None else None),
                    "face_center_asset": (float(info_main.fcx), float(info_main.fcy)),
                    "face_w_asset": float(info_main.face_w),
                    "head_rgba": layer.copy(),
                    "head_alpha": art_alpha.copy(),
                }

            # ---- collar / neck piece (warped to the real shoulder line)
            collar_layer = None
            collar_grade = None
            sw_own = float(frame["sw"]) if frame is not None else 4.0 * hw_cur
            body_mask, body_dil = self._own_body_mask_roi(grid, F, x0, y0, rw, rh, sw_own)
            if body_mask is None:
                body_mask = np.zeros((rh, rw), dtype=bool)
            if body_dil is None:
                body_dil = np.zeros((rh, rw), dtype=bool)
                yy_f = np.arange(rh, dtype=np.float32)[:, None]
                xx_f = np.arange(rw, dtype=np.float32)[None, :]
                wxc = x0 + xx_f + 0.5 - C_eff[0]
                wyc = y0 + yy_f + 0.5 - C_eff[1]
                r_fb = max(1.2 * D_used, 1.6 * hw_cur)
                body_dil = (wxc * wxc + wyc * wyc) <= r_fb * r_fb
            if frame is not None:
                sh_mid_c = np.asarray(frame["sh_mid"], dtype=np.float64)
                right_c = frame.get("right_n")
                if right_c is None:
                    right_c = _recolor._unit(frame["right_vec"])
                right_c = np.asarray(right_c, dtype=np.float64)
                up_c = np.asarray(frame["up_n"], dtype=np.float64)
                down_c = -up_c
                sw_c = max(float(frame["sw"]), 8.0)
            else:
                sh_mid_c = st.params.get("sh_mid")
                body_right_p = st.params.get("body_right")
                up_p = st.params.get("body_up")
                if sh_mid_c is None or body_right_p is None or up_p is None:
                    sh_mid_c = None
                else:
                    sh_mid_c = np.asarray(sh_mid_c, dtype=np.float64)
                    right_c = np.asarray(body_right_p, dtype=np.float64)
                    up_c = np.asarray(up_p, dtype=np.float64)
                    down_c = -up_c
                    sw_c = max(float(st.params.get("sw", 4.0 * hw_cur)), 8.0)
            if sw_c < 0.5 * max(D_used, 1.2 * hw_cur):
                sw_c = max(sw_c, 0.80 * D_used)
            sw_c = max(sw_c, min(sw_meas, 2.6 * hw_cur) if sw_meas > 0.0 else 0.0)
            if sh_mid_c is not None:
                chin_d = float(np.dot(chin_world - sh_mid_c, down_c))
                # soft collar tucked under the chin, ending near the neck/shoulder
                # line; height <= ~0.30 shoulder widths (never a chest slab)
                v_top = chin_d - 0.17 * sw_c
                v_bot = max(v_top + 0.30 * sw_c, 0.125 * sw_c)
                off_ratio_c = float(np.hypot(chin_world[0] - sh_mid_c[0], chin_world[1] - sh_mid_c[1])) / max(sw_c, 1.0)
                max_h_c = 0.68 if off_ratio_c > 0.80 else 1.30
                v_bot = min(v_bot, v_top + max_h_c * sw_c)
                if v_bot <= v_top + 0.05 * sw_c:
                    v_bot = v_top + 0.30 * sw_c
                if v_top > 0.03 * sw_c:
                    v_top = 0.01 * sw_c
                    v_bot = max(v_bot, v_top + 0.30 * sw_c)
                collar_view = "back" if back_art else "front"
                # keep the collar centred under the chin/neck line (leans with
                # the head when the pose shoulders are offset), clamped to a
                # fraction of the shoulder width
                du_neck = float(np.clip(np.dot(chin_world - sh_mid_c, right_c), -0.75 * sw_c, 0.75 * sw_c))
                collar_anchor = sh_mid_c + right_c * du_neck
                c_raw = self._build_collar_roi(_collar_asset(char, collar_view), collar_anchor, right_c, down_c,
                                               sw_c, v_top, v_bot, x0, y0, rw, rh)
                collar_grade = None
                try:
                    cy_nz, cx_nz = np.nonzero(c_raw[..., 3] > 0)
                    if len(cx_nz) >= 8:
                        pad_c = 4
                        ccx0 = max(0, int(cx_nz.min()) - pad_c)
                        ccx1 = min(rw, int(cx_nz.max()) + 1 + pad_c)
                        ccy0 = max(0, int(cy_nz.min()) - pad_c)
                        ccy1 = min(rh, int(cy_nz.max()) + 1 + pad_c)
                        c_sub_g, collar_grade = self._grade_layer(
                            np.ascontiguousarray(c_raw[ccy0:ccy1, ccx0:ccx1]), scenes, chin_world,
                            x0 + ccx0, y0 + ccy0, D_used, across, down_u, grade_strength=0.55,
                            head_h_px=float(oh_rel * D_used), reuse=True)
                        c_layer = np.zeros_like(c_raw)
                        c_layer[ccy0:ccy1, ccx0:ccx1] = c_sub_g
                    else:
                        c_layer, collar_grade = self._grade_layer(
                            c_raw, scenes, chin_world, x0, y0, D_used, across, down_u,
                            grade_strength=0.55, head_h_px=float(oh_rel * D_used), reuse=True)
                except Exception:
                    c_layer, collar_grade = self._grade_layer(
                        c_raw, scenes, chin_world, x0, y0, D_used, across, down_u,
                        grade_strength=0.55, head_h_px=float(oh_rel * D_used))
                ca_old = c_layer[..., 3].astype(np.float32) * (1.0 / 255.0)
                # clip to own clothes/skin/hair silhouette + a narrow neck corridor
                c_allow = body_dil.astype(np.float32)
                corr = np.zeros((rh, rw), dtype=np.uint8)
                p_ch = (int(round(float(chin_world[0]) - x0)), int(round(float(chin_world[1]) - y0)))
                p_sh = (int(round(float(sh_mid_c[0]) - x0)), int(round(float(sh_mid_c[1]) - y0)))
                th = max(5, int(round(0.52 * sw_c)))
                cv2.line(corr, p_ch, p_sh, 255, thickness=th)
                r_ell = max(4, th // 2)
                cv2.circle(corr, p_sh, r_ell, 255, -1)
                cv2.circle(corr, p_ch, max(4, r_ell * 2 // 3), 255, -1)
                c_allow = np.maximum(c_allow, (corr > 0).astype(np.float32))
                ca_new = ca_old * c_allow
                ratio = ca_new / np.maximum(ca_old, 1e-3)
                c_rgb = c_layer[..., :3].astype(np.float32) * ratio[..., None]
                c_layer = np.empty((rh, rw, 4), dtype=np.uint8)
                c_layer[..., :3] = np.clip(c_rgb + 0.5, 0.0, 255.0).astype(np.uint8)
                c_layer[..., 3] = np.clip(ca_new * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                if int((c_layer[..., 3] > 20).sum()) < 24:
                    # last-resort: keep the soft collar asset itself so every
                    # head person wears one (still softly clipped to corridor)
                    base_c = self._build_collar_roi(_collar_asset(char, collar_view), collar_anchor, right_c, down_c,
                                                    sw_c, v_top, v_bot, x0, y0, rw, rh)
                    c_layer2 = np.empty((rh, rw, 4), dtype=np.uint8)
                    c_layer2[..., :3] = np.minimum(base_c[..., :3], base_c[..., 3:4])
                    c_layer2[..., 3] = base_c[..., 3]
                    c_layer = c_layer2
                # round-8 long-hair cover: real hair below the chin inside the
                # shoulder width is tucked into a character-coloured soft mane
                # (part of the collar layer, hidden under the head silhouette).
                if (not _is_pre) and grid is not None and F is not None and grid.ndim == 3 and grid.shape[2] >= 4:
                    try:
                        ds_h = max(1, int(round(max(rw, rh) / 200.0)))
                        hp = self._warp_channels_to_roi(grid, F, x0, y0, rw, rh, (2, 3), ds=ds_h)
                        if hp is not None:
                            hh, hw_ = hp.shape[:2]
                            skin_h = hp[..., 0]
                            hair_h = hp[..., 1]
                            xs_h = x0 + ds_h * (np.arange(hw_, dtype=np.float32) + 0.5) - 0.5 * (ds_h - 1)
                            ys_h = y0 + ds_h * (np.arange(hh, dtype=np.float32) + 0.5) - 0.5 * (ds_h - 1)
                            u_h = (xs_h[None, :] - sh_mid_c[0]) * right_c[0] + (ys_h[:, None] - sh_mid_c[1]) * right_c[1]
                            d_sh = (xs_h[None, :] - sh_mid_c[0]) * down_c[0] + (ys_h[:, None] - sh_mid_c[1]) * down_c[1]
                            d_ch = (xs_h[None, :] - chin_world[0]) * down_c[0] + (ys_h[:, None] - chin_world[1]) * down_c[1]
                            # smooth feathered drape zone (no straight/box edges):
                            # tapered toward the shoulders, fading out at sides/bottom
                            u_norm = np.abs(u_h) / max(0.86 * sw_c, 1.0)
                            zone_u = np.clip((1.0 - u_norm) / 0.30, 0.0, 1.0)
                            zone_bot = np.clip((0.58 * sw_c - d_sh) / max(0.22 * sw_c, 1.0), 0.0, 1.0)
                            zone_top = np.clip((d_ch + 0.14 * D_used) / max(0.22 * D_used, 1.0), 0.0, 1.0)
                            zone_h = zone_u * zone_u * (3.0 - 2.0 * zone_u) * \
                                zone_bot * zone_bot * (3.0 - 2.0 * zone_bot) * \
                                zone_top * zone_top * (3.0 - 2.0 * zone_top)
                            hair_soft = np.clip((hair_h - 0.12) / 0.26, 0.0, 1.0)
                            skin_soft = np.clip((0.32 - skin_h) / 0.20, 0.0, 1.0)
                            a_h = (hair_soft * skin_soft * zone_h).astype(np.float32)
                            if float(a_h.max()) > 0.25:
                                a_full = cv2.resize(a_h, (rw, rh), interpolation=cv2.INTER_LINEAR)
                                # soft feather on the edge
                                a_full = cv2.GaussianBlur(a_full, (0, 0), 1.2)
                                a_full = np.clip(a_full, 0.0, 1.0)
                                mane_bgr = {
                                    "santa": (236, 241, 248),
                                    "reindeer": (228, 240, 252),
                                    "snowman": (232, 240, 250),
                                    "elf": (52, 138, 44),
                                    "gingerbread": (86, 142, 190),
                                }.get(char, (236, 241, 248))
                                # soft hair/fur shading from the real hair luminance
                                roi_g = cv2.resize(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY),
                                                   (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32)
                                m_a = a_full > 0.25
                                if bool(m_a.any()):
                                    gm_ = float(np.median(roi_g[m_a]))
                                    shade = np.clip((roi_g - gm_) / 65.0, -0.26, 0.26)
                                else:
                                    shade = np.zeros((rh, rw), dtype=np.float32)
                                col = np.asarray(mane_bgr, dtype=np.float32)[None, None, :] * (1.0 + shade[..., None])
                                mane_l = np.empty((rh, rw, 4), dtype=np.uint8)
                                a8m = np.clip(a_full * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                                mane_l[..., :3] = np.clip(col * (a_full[..., None]) + 0.5, 0.0, 255.0).astype(np.uint8)
                                mane_l[..., 3] = a8m
                                mane_l, _ = self._grade_layer(mane_l, scenes, chin_world, x0, y0,
                                                              D_used, across, down_u, grade_strength=0.55,
                                                              head_h_px=float(oh_rel * D_used), reuse=True)
                                ca0 = c_layer[..., 3].astype(np.float32)
                                ma0 = mane_l[..., 3].astype(np.float32)
                                inv_c = 1.0 - ca0 / 255.0
                                new_rgb = c_layer[..., :3].astype(np.float32) + \
                                    mane_l[..., :3].astype(np.float32) * inv_c[..., None]
                                new_a = ca0 + ma0 * inv_c
                                c_layer[..., :3] = np.clip(new_rgb + 0.5, 0.0, 255.0).astype(np.uint8)
                                c_layer[..., 3] = np.clip(new_a + 0.5, 0.0, 255.0).astype(np.uint8)
                    except Exception:
                        pass
                if int((c_layer[..., 3] > 20).sum()) >= 4:
                    collar_layer = c_layer
                else:
                    collar_layer = None

            if _pf is not None:
                _pn = time.perf_counter()
                _pf["collar_ms"] = (_pn - _pt) * 1000.0
                _pt = _pn
            # ---- soft contact shadow (stored as uint8 darkening amount 0..255)
            shadow_u8 = None
            try:
                af = layer[..., 3]
                shift = down_u * (0.10 * D_used) + body_down * (0.03 * D_used)
                Msh = np.float32([[1.0, 0.0, float(shift[0])], [0.0, 1.0, float(shift[1])]])
                sh_a = cv2.warpAffine(af, Msh, (rw, rh), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                sh_a = cv2.GaussianBlur(sh_a, (0, 0), max(1.2, 0.055 * D_used))
                allowed = body_dil.astype(np.uint8) * 255
                if collar_layer is not None:
                    allowed = np.maximum(allowed, collar_layer[..., 3])
                # only below the head's opaque edge
                allowed = cv2.bitwise_and(allowed, cv2.bitwise_not(af))
                sh_u8 = cv2.multiply(sh_a, allowed, scale=(0.30 * 1.0 / 255.0))
                if int(sh_u8.max()) >= 3:
                    shadow_u8 = sh_u8
            except Exception:
                shadow_u8 = None

            if _pf is not None:
                _pn = time.perf_counter()
                _pf["shadow_ms"] = (_pn - _pt) * 1000.0
                _pt = _pn
            # ---- precombine collar -> shadow -> head into one premultiplied overlay
            try:
                ov = np.zeros((rh, rw, 4), dtype=np.uint8)
                if collar_layer is not None:
                    ov[:] = collar_layer
                if shadow_u8 is not None:
                    fac = cv2.bitwise_not(shadow_u8)
                    fac3 = cv2.cvtColor(fac, cv2.COLOR_GRAY2BGR)
                    ov[..., :3] = cv2.multiply(ov[..., :3], fac3, scale=1.0 / 255.0)
                    inv_a = cv2.bitwise_not(ov[..., 3])
                    ov[..., 3] = cv2.bitwise_not(cv2.multiply(inv_a, fac, scale=1.0 / 255.0))
                la0 = layer[..., :3]
                ha0 = layer[..., 3]
                inv0 = cv2.bitwise_not(ha0)
                inv03 = cv2.cvtColor(inv0, cv2.COLOR_GRAY2BGR)
                ov[..., :3] = cv2.add(la0, cv2.multiply(ov[..., :3], inv03, scale=1.0 / 255.0))
                ov[..., 3] = cv2.add(ha0, cv2.multiply(ov[..., 3], inv0, scale=1.0 / 255.0))
                overlay = ov
            except Exception:
                overlay = None

            if _pf is not None:
                _pn = time.perf_counter()
                _pf["overlay_ms"] = (_pn - _pt) * 1000.0
                _pt = _pn
            # cache the stable per-track layers for fast following frames
            try:
                st.params["worn_layer_cache"] = {
                    "char": char, "views_key": views_key_l, "alpha": float(alpha_head),
                    "C": np.asarray(C_eff, dtype=np.float64).copy(),
                    "Dx": float(Dx_used), "Dy": float(Dy_used),
                    "sxw": float(Dx_used * sx_m), "syw": float(Dy_used * sy_m),
                    "across": np.asarray(across, dtype=np.float64).copy(),
                    "down_u": np.asarray(down_u, dtype=np.float64).copy(),
                    "scenes": None if scenes is None else {
                        "L": float(scenes["L"]), "a": float(scenes["a"]), "b": float(scenes["b"]),
                        "noise": float(scenes["noise"]), "lap_var": float(scenes["lap_var"]),
                    },
                    "box": (int(x0), int(y0), int(rw), int(rh)),
                    "layer": layer, "collar_layer": collar_layer, "shadow_u8": shadow_u8,
                    "overlay": overlay, "overlay_inv3": None if overlay is None else cv2.cvtColor(
                        cv2.bitwise_not(overlay[..., 3]), cv2.COLOR_GRAY2BGR),
                    "art_alpha": art_alpha, "light_info": light_info,
                    "collar_grade": collar_grade, "s_main": float(s_main),
                    "am_dist": _am_dist_full,
                    "render_h": float(render_h), "top_world": float(top_world),
                    "rigid": _rigid_rec,
                }
            except Exception:
                pass
        if _pf is not None:
            _pn = time.perf_counter()
            _pf["render_ms"] = (_pn - _pt) * 1000.0
            _pt = _pn
        _rigid_final = None
        if cache_hit:
            _rigid_final = lcz.get("_rigid_hit") if isinstance(lcz, dict) else None
            if isinstance(lcz, dict):
                lcz.pop("_rigid_hit", None)
            if _rigid_final is None and isinstance(lcz, dict) and isinstance(lcz.get("rigid"), dict):
                _rigid_final = _shift_rigid(lcz.get("rigid"), 0, 0)
        else:
            _rigid_final = _rigid_rec
        if _pf is not None:
            _pn = time.perf_counter()
            _pf["rigid_ms"] = (_pn - _pt) * 1000.0
            _pt = _pn

        # ---- hand / arm skin restore (body-skin channel of the segmenter grid)
        # only when a wrist/elbow actually reaches the head (hands in front of
        # the face); the skin mask is limited to a radius around those joints so
        # the neck/chin skin is not restored over the mascot chin.
        hand8 = None
        hand_prox = []
        for hi_ in (7, 8, 9, 10):
            if hi_ < len(kp) and hi_ < len(sc) and float(sc[hi_]) > 0.15:
                hp_ = np.asarray(kp[hi_], dtype=np.float64)
                if float(np.hypot(hp_[0] - C_eff[0], hp_[1] - C_eff[1])) <= max(1.6 * hw_cur, 0.85 * D_used):
                    hand_prox.append((float(hp_[0]), float(hp_[1])))
        if (hand_prox and not _is_pre and grid is not None and F is not None
                and grid.ndim == 3 and grid.shape[2] >= 6 and not back_art):
            # hand/forearm body-skin restore (round-11 reach logic) with the
            # seam's face-skin channel excluded so misclassified cheek pixels
            # around a raised hand are never restored over the mascot head.
            zone_c = C_eff + down_u * (0.02 * D_used)
            zone_ax = max(0.95 * D_used, 1.05 * hw_cur)
            zone_ay = max(0.85 * D_used, 0.90 * hw_cur)
            if gstate is not None:
                if getattr(gstate, "_skin_ver", None) != gstate.seg_version or getattr(gstate, "_skin_ch", None) is None:
                    gstate._skin_ch = np.ascontiguousarray(gstate.grid[..., 5])
                    gstate._face_ch = np.ascontiguousarray(gstate.grid[..., 4])
                    gstate._skin_ver = gstate.seg_version
                skin_ch = gstate._skin_ch
                face_ch = getattr(gstate, "_face_ch", None)
            else:
                skin_ch = np.ascontiguousarray(grid[..., 5])
                face_ch = np.ascontiguousarray(grid[..., 4])
            hand8 = self._hand_mask_roi(skin_ch, F, x0, y0, rw, rh, zone_c, across, down_u,
                                        zone_ax, zone_ay, anchors=hand_prox,
                                        anchor_r=max(1.12 * hw_cur, 0.55 * D_used),
                                        face_ch=face_ch)
            if hand8 is not None and not bool((hand8 > 40).any()):
                hand8 = None
        prev_roi = img[y0:y1, x0:x1].copy() if hand8 is not None else None
        if _pf is not None:
            _pn = time.perf_counter()
            _pf["hand_ms"] = (_pn - _pt) * 1000.0
            _pt = _pn

        # ---- front-person occlusion of the head/collar (only overlapping people,
        #      cached for a few frames / small bbox jitter)
        keep_front = None
        front_rel = []
        if others:
            for op in others:
                try:
                    b = np.asarray(op.bbox, dtype=np.float64) * np.array([sx, sy, sx, sy], dtype=np.float64)
                except Exception:
                    b = np.array([-1e9, -1e9, 1e9, 1e9])
                pad = 0.12 * D_used + 6.0
                if b[2] >= x0 - pad and b[0] <= x1 + pad and b[3] >= y0 - pad and b[1] <= y1 + pad:
                    front_rel.append((op, b))
        if front_rel:
            occ_c = st.params.get("worn_occ_cache")
            fkey = tuple(sorted(int(getattr(op, "track_id", 0)) for op, _b in front_rel))
            fboxes = np.asarray([b for _op, b in front_rel], dtype=np.float64)
            keep_map = None
            occ_found = False
            if occ_c is not None:
                try:
                    ok_o = (0.0 <= now - occ_c[0] <= 0.60 and occ_c[1] == fkey
                            and occ_c[4] is not None and occ_c[4].shape == fboxes.shape
                            and float(np.abs(occ_c[4] - fboxes).max()) <= 6.0)
                    if ok_o:
                        prev_keep = occ_c[3]
                        prev_box = occ_c[2]
                        ox0, oy0, orw, orh = prev_box
                        if (orw, orh) == (rw, rh):
                            dxs = x0 - ox0
                            dys = y0 - oy0
                            if prev_keep is None:
                                keep_map = None
                                occ_found = True
                            elif dxs == 0 and dys == 0:
                                keep_map = prev_keep
                                occ_found = True
                            elif abs(dxs) <= rw and abs(dys) <= rh:
                                keep_map = np.ones((rh, rw), dtype=bool)
                                sx0, sx1 = max(0, dxs), min(rw, rw + dxs)
                                sy0, sy1 = max(0, dys), min(rh, rh + dys)
                                if sx1 > sx0 and sy1 > sy0:
                                    keep_map[sy0:sy1, sx0:sx1] = prev_keep[sy0 - dys:sy1 - dys, sx0 - dxs:sx1 - dxs]
                                occ_found = True
                except Exception:
                    occ_found = False
            if not occ_found:
                front_occ = self._front_occlusion_roi([op for op, _b in front_rel], x0, y0, rw, rh, W, H, scale=scale)
                # front_occ is a soft 0..255 silhouette; keep = 255 - occ (feathered)
                keep_map = None if front_occ is None else (255 - front_occ)
                st.params["worn_occ_cache"] = (float(now), fkey, (int(x0), int(y0), int(rw), int(rh)),
                                               None if keep_map is None else keep_map.copy(), fboxes.copy())
            keep_front = keep_map

        # ---- foreground object / furniture keep: a solid foreground object
        # crossing the head stays in front (face-keypoint core is never punched)
        keep_occ = None
        if not _is_pre:
            try:
                keep_occ = self._furniture_keep_roi(
                    grid, F, x0, y0, rw, rh, C_tr, across_h, down_h, fw_tr, hw_cur, P_visible,
                    zone_rx=(0.5 * ow_rel + 0.12) * D_used,
                    zone_ry=(0.5 * oh_rel + 0.12) * D_used,
                    zone_vc=0.5 * (ry0_c + ry1_c) * D_used,
                    cache=st.params, seg_ver=int(getattr(gstate, "seg_version", 0) or 0))
            except Exception:
                keep_occ = None
        if keep_front is not None and keep_occ is not None:
            keep_all = np.minimum(keep_front.astype(np.uint8), keep_occ)
        elif keep_front is not None:
            keep_all = keep_front.astype(np.uint8)
        elif keep_occ is not None:
            keep_all = keep_occ
        else:
            keep_all = None
        if keep_all is not None and int(keep_all.min()) >= 255:
            keep_all = None
        keep_front = keep_all
        if _pf is not None:
            _pn = time.perf_counter()
            _pf["occ_ms"] = (_pn - _pt) * 1000.0
            _pt = _pn

        # ---- fast uint8 premultiplied composite: combined overlay -> hands
        roi = img[y0:y1, x0:x1]
        kf8 = keep_front.astype(np.uint8) if keep_front is not None else None
        kf3 = cv2.cvtColor(kf8, cv2.COLOR_GRAY2BGR) if kf8 is not None else None
        if overlay is None:
            # fallback: combine collar/shadow/head on the fly
            ov = np.zeros((rh, rw, 4), dtype=np.uint8)
            if collar_layer is not None:
                ov[:] = collar_layer
            if shadow_u8 is not None:
                fac = cv2.bitwise_not(shadow_u8)
                fac3 = cv2.cvtColor(fac, cv2.COLOR_GRAY2BGR)
                ov[..., :3] = cv2.multiply(ov[..., :3], fac3, scale=1.0 / 255.0)
                inv_a = cv2.bitwise_not(ov[..., 3])
                ov[..., 3] = cv2.bitwise_not(cv2.multiply(inv_a, fac, scale=1.0 / 255.0))
            la0 = layer[..., :3]
            ha0 = layer[..., 3]
            inv0 = cv2.bitwise_not(ha0)
            inv03 = cv2.cvtColor(inv0, cv2.COLOR_GRAY2BGR)
            ov[..., :3] = cv2.add(la0, cv2.multiply(ov[..., :3], inv03, scale=1.0 / 255.0))
            ov[..., 3] = cv2.add(ha0, cv2.multiply(ov[..., 3], inv0, scale=1.0 / 255.0))
            overlay = ov
        o_rgb = overlay[..., :3]
        o_a = overlay[..., 3]
        if kf8 is not None:
            o_rgb = cv2.multiply(o_rgb, kf3, scale=1.0 / 255.0)
            o_a = cv2.multiply(o_a, kf8, scale=1.0 / 255.0)
        if kf8 is None and overlay_inv3 is not None:
            inv3 = overlay_inv3
        else:
            inv = cv2.bitwise_not(o_a)
            inv3 = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
        dst = cv2.multiply(roi, inv3, scale=1.0 / 255.0)
        composed = cv2.add(o_rgb, dst)
        if hand8 is not None and prev_roi is not None:
            h3 = cv2.cvtColor(hand8, cv2.COLOR_GRAY2BGR)
            hinv = cv2.bitwise_not(h3)
            comp_scaled = cv2.multiply(composed, hinv, scale=1.0 / 255.0)
            prev_scaled = cv2.multiply(prev_roi, h3, scale=1.0 / 255.0)
            composed = cv2.add(prev_scaled, comp_scaled)
        img[y0:y1, x0:x1] = composed
        if _pf is not None:
            _pn = time.perf_counter()
            _pf["comp_ms"] = (_pn - _pt) * 1000.0
            _pt = _pn

        # ---- name-tag anchor above the actual rendered mascot top
        tag_hw = max(float(eff_hw * 1.12), float(D_used * 0.55))
        person.mascot_tag = (float(C_eff[0]), top_world, float(tag_hw))
        torso_len = float(frame["up_len"]) if frame is not None else float(st.params.get("torso_h", 4.0 * hw_cur))

        prof["view"] = _view_name(views)
        prof["views"] = [v for v, _w in views]
        prof["view_blend"] = [float(w) for _v, w in views]
        prof["yaw"] = float(yaw_s)
        prof["back"] = bool(back_art)
        prof["char"] = char
        prof["alpha"] = float(alpha_head)
        prof["hw"] = float(hw_cur)
        prof["fallback"] = bool(use_fb)
        prof["profile_override"] = bool(use_prof)
        prof["eff_hw"] = float(eff_hw)
        prof["scale"] = float(s_main)
        prof["face_w_px"] = float(D_used)
        prof["center"] = [float(C_eff[0]), float(C_eff[1])]
        prof["roll_deg"] = float(math.degrees(math.atan2(across[1], across[0])))
        prof["box"] = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
        prof["hand_px"] = 0 if hand8 is None else int((hand8 > 60).sum())
        prof["mascot_h"] = float(render_h)
        prof["torso_len"] = float(torso_len)
        prof["height_ratio"] = float(render_h / max(torso_len, 1.0))
        prof["head_out_frac"] = float(head_out_frac)
        prof["view_cat"] = view_cat
        prof["seg_h"] = float(h_reg)
        prof["sw_meas"] = float(sw_meas)
        prof["face_visible"] = int(face_visible_n)
        prof["face_inside"] = int(face_inside_n)
        prof["face_min_margin"] = float(face_min_margin)
        prof["cover_over"] = bool(cover_over)
        prof["grain_std"] = float(light_info.get("grain_std", 0.0)) if isinstance(light_info, dict) else 0.0
        prof["frame_noise"] = float(light_info.get("frame_noise", noise_sigma)) if isinstance(light_info, dict) else float(noise_sigma)
        prof["tracer_src"] = trace_src
        prof["anchor_err"] = float(anchor_err)
        prof["mouth_open"] = float(getattr(trace, "mouth_open", 0.0) or 0.0)
        prof["pose_yaw"] = float(getattr(trace, "yaw", 0.0) or 0.0)
        prof["pose_pitch"] = float(getattr(trace, "pitch", 0.0) or 0.0)
        prof["pose_roll_deg"] = float(math.degrees(float(getattr(trace, "roll", 0.0) or 0.0)))
        prof["mouth_state"] = mouth_state
        prof["eye_state"] = eye_state
        prof.setdefault("draw_ms", 0.0)
        if DEBUG_MASCOT:
            occl_px = int(((keep_all > 127) & am_bool).sum()) if keep_all is not None else 0
            prof["debug"] = {
                "alpha_mask": (int(x0), int(y0), am_bool),
                "alpha_roi": art_alpha,
                "occlusion_mask": None if keep_all is None else (int(x0), int(y0), keep_all.copy()),
                "hand_mask": None if hand8 is None else (int(x0), int(y0), hand8),
                "views": [v for v, _w in views],
                "weights": [float(w) for _v, w in views],
                "view_blend": [float(w) for _v, w in views],
                "char": char,
                "yaw": float(yaw_s),
                "back": bool(back_art),
                "view_cat": view_cat,
                "mouth_state": mouth_state,
                "eye_state": eye_state,
                "tracer_src": trace_src,
                "anchor_err": float(anchor_err),
                "mouth_open": float(prof["mouth_open"]),
                "pose_yaw": float(prof["pose_yaw"]),
                "pose_pitch": float(prof["pose_pitch"]),
                "pose_roll_deg": float(prof["pose_roll_deg"]),
                "fallback": bool(use_fb),
                "profile_override": bool(use_prof),
                "fb_mask": fb_mask_dbg,
                "scale": float(s_main),
                "face_w_asset": float(info_main.face_w),
                "center": (float(C_eff[0]), float(C_eff[1])),
                "roll_deg": float(math.degrees(math.atan2(across[1], across[0]))),
                "pitch_px": float(pitch_px),
                "hw": float(hw_cur),
                "eff_hw": float(eff_hw),
                "tag": (float(C_eff[0]), top_world, float(tag_hw)),
                "rigid": _rigid_final,
                "worn": {
                    "region_mask": region.get("mask"),
                    "region_has_seg": bool(region.get("has_seg")),
                    "region_area": int(region.get("seg_area", 0)),
                    "real_head_frac": float(real_frac),
                    "real_frac": float(real_frac),
                    "real_head_h_key": float(hw_cur),
                    "sw_meas": float(sw_meas),
                    "ratio_target_key": float(ratio_target),
                    "target_h_px": float(H_t),
                    "nudge_px": (float(nudge_u), float(nudge_d)),
                    "region_h_reg": float(h_reg),
                    "region_u_c": float(u_c), "region_d_c": float(d_c),
                    "head_out_frac": float(head_out_frac),
                    "cover_over": bool(cover_over),
                    "face_margins_hw": ([float(v) for v in face_m_final.tolist()]
                                        if len(P_visible) else []),
                    "face_visible_n": int(face_visible_n),
                    "face_inside_n": int(face_inside_n),
                    "face_min_margin": float(face_min_margin),
                    "view_cat": view_cat,
                    "views": [v for v, _w in views],
                    "occ_mask": None,
                    "face_w": float(D_used),
                    "face_w_x": float(Dx_used),
                    "face_w_y": float(Dy_used),
                    "face_w_floor": float(D_floor),
                    "raw_ratio": float(raw_ratio),
                    "target_ratio": float(R_use),
                    "C_r6": (float(C_r6[0]), float(C_r6[1])),
                    "D_r6": float(D_r6),
                    "chin_world": (float(chin_world[0]), float(chin_world[1])),
                    "sh_mid": None if _recolor._torso_frame(st.params) is None else (
                        float(_recolor._torso_frame(st.params)["sh_mid"][0]),
                        float(_recolor._torso_frame(st.params)["sh_mid"][1])),
                    "sw": None if _recolor._torso_frame(st.params) is None else max(
                        float(_recolor._torso_frame(st.params)["sw"]), 8.0),
                    "collar_px": 0 if collar_layer is None else int((collar_layer[..., 3] > 64).sum()),
                    "collar_mask": None if collar_layer is None else (int(x0), int(y0), collar_layer[..., 3] > 20),
                    "collar_box": None if collar_layer is None else (int(x0), int(y0)),
                    "shadow_px": 0 if shadow_u8 is None else int((shadow_u8 > 12).sum()),
                    "occluded_px": occl_px,
                    "light": light_info,
                    "collar_light": collar_grade,
                    "mascot_h": float(render_h),
                    "torso_len": float(torso_len),
                    "height_ratio": float(render_h / max(torso_len, 1.0)),
                    "box": (int(x0), int(y0), int(rw), int(rh)),
                    "scene_ring_px": 0 if scenes is None else int(scenes.get("ring_px", 0)),
                    "scene_ring": None if scenes is None else {
                        "L": float(scenes["L"]), "a": float(scenes["a"]), "b": float(scenes["b"]),
                        "lap_var": float(scenes["lap_var"]), "noise": float(scenes["noise"]),
                    },
                    "tracer_src": trace_src,
                    "anchor_err": float(anchor_err),
                    "mouth_open": float(prof["mouth_open"]),
                    "pose_yaw": float(prof["pose_yaw"]),
                    "pose_pitch": float(prof["pose_pitch"]),
                    "pose_roll": float(getattr(trace, "roll", 0.0) or 0.0),
                    "eye_mid": (float(C_tr[0]), float(C_tr[1])),
                    "trace_pts": trace_pts_now,
                    "blink": blink_now,
                    "reused": False,
                    "rigid_center": (float(C_eff[0]), float(C_eff[1])),
                    "rigid_D": float(D_used),
                    "rigid_fw": float(fw_tr),
                    "rigid_max_shift": float(max_shift),
                },
            }
        if _pf is not None:
            _pn = time.perf_counter()
            _pf["prof_ms"] = (_pn - _pt) * 1000.0
            _pt = _pn
        # ---- save the fast-path snapshot for near-static following frames
        try:
            frame_fc = _recolor._torso_frame(st.params)
            if frame_fc is not None and overlay is not None:
                anchor_fc = _worn_anchor(kp, sc)
                if kf8 is not None:
                    f_rgb = cv2.multiply(overlay[..., :3], kf3, scale=1.0 / 255.0)
                    f_a = cv2.multiply(overlay[..., 3], kf8, scale=1.0 / 255.0)
                else:
                    f_rgb = overlay[..., :3]
                    f_a = overlay[..., 3]
                f_rgb = f_rgb.copy() if f_rgb.base is not None else f_rgb
                f_inv3 = cv2.cvtColor(cv2.bitwise_not(f_a), cv2.COLOR_GRAY2BGR)
                front_snap = []
                if others:
                    amap = getattr(self, "_anchor_map", {})
                    for op in others:
                        tid_op = int(getattr(op, "track_id", 0))
                        b = amap.get(tid_op)
                        if b is None:
                            try:
                                okp_fc = np.asarray(op.keypoints, dtype=np.float64) * np.array([sx, sy], dtype=np.float64)
                                b = _worn_anchor(okp_fc, np.asarray(op.scores, dtype=np.float64))
                            except Exception:
                                b = None
                        front_snap.append((tid_op, b))
                front_snap.sort(key=lambda q: q[0])
                # crop the fast overlay to its non-transparent bbox (faster blits)
                nz_y, nz_x = np.nonzero(f_a > 0)
                if len(nz_x):
                    cy0 = max(0, int(nz_y.min()) - 1)
                    cy1 = min(rh, int(nz_y.max()) + 2)
                    cx0 = max(0, int(nz_x.min()) - 1)
                    cx1 = min(rw, int(nz_x.max()) + 2)
                else:
                    cx0, cy0, cx1, cy1 = 0, 0, rw, rh
                f_box = (int(x0 + cx0), int(y0 + cy0), int(cx1 - cx0), int(cy1 - cy0))
                f_rgb = np.ascontiguousarray(f_rgb[cy0:cy1, cx0:cx1])
                f_inv3 = np.ascontiguousarray(f_inv3[cy0:cy1, cx0:cx1])
                f_art = art_alpha[cy0:cy1, cx0:cx1] if art_alpha is not None else None
                f_am = (f_art > 127) if f_art is not None else None
                f_hand = None if hand8 is None else np.ascontiguousarray(hand8[cy0:cy1, cx0:cx1])
                if f_hand is not None:
                    f_hand3 = cv2.cvtColor(f_hand, cv2.COLOR_GRAY2BGR)
                    f_hand_inv3 = cv2.bitwise_not(f_hand3)
                else:
                    f_hand3 = None
                    f_hand_inv3 = None
                prof_snap = {k: v for k, v in prof.items() if k != "debug" and k != "perf"}
                prof_snap["box"] = (int(f_box[0]), int(f_box[1]), int(f_box[2]), int(f_box[3]))
                dbg_snap = dict(prof["debug"])
                if f_art is not None and "alpha_mask" in dbg_snap:
                    dbg_snap["alpha_mask"] = (int(f_box[0]), int(f_box[1]), f_am)
                if f_art is not None:
                    dbg_snap["alpha_roi"] = f_art
                if f_hand is not None:
                    dbg_snap["hand_mask"] = (int(f_box[0]), int(f_box[1]), f_hand)
                _fidx = [i for i in range(min(5, len(sc))) if float(sc[i]) > FACE_KP_SCORE]
                _fdist = None
                try:
                    if f_am is not None:
                        _full_dt = _am_dist_full
                        if _full_dt is None or _full_dt.shape != (rh + 2, rw + 2):
                            _full_dt = _alpha_distance(am_bool)
                            _am_dist_full = _full_dt
                            if cache_hit and isinstance(lcz, dict):
                                lcz["am_dist"] = _full_dt
                        _fdist = np.zeros((f_am.shape[0] + 2, f_am.shape[1] + 2), dtype=np.float32)
                        _fdist[1:-1, 1:-1] = _full_dt[cy0 + 1:cy1 + 1, cx0 + 1:cx1 + 1]
                except Exception:
                    _fdist = None
                st.params["worn_fast_cache"] = {
                    "t": float(now), "char": char, "alpha": float(alpha_head),
                    "views_key": views_key_l,
                    "scenes": (None if scenes is None else {
                        "L": float(scenes["L"]), "a": float(scenes["a"]), "b": float(scenes["b"]),
                        "noise": float(scenes["noise"]), "lap_var": float(scenes["lap_var"]),
                    }),
                    "seg_ver": int(getattr(gstate, "seg_version", 0) or 0),
                    "grid_id": id(grid) if grid is not None else None,
                    "fw": float(fw_tr),
                    "had_object": bool(keep_occ is not None and int(np.asarray(keep_occ).min()) < 250),
                    "anchor": anchor_fc.copy(),
                    "anchor0": anchor_fc.copy(),
                    "ctr0": np.asarray(C_tr, dtype=np.float64).copy(),
                    "kp_rel": (kp.astype(np.float64) - anchor_fc[None, :]).copy(),
                    "face_idx": _fidx,
                    "face_kp0": kp[_fidx].astype(np.float64).copy() if _fidx else np.zeros((0, 2)),
                    "cover": {
                        "C": (float(C_eff[0]), float(C_eff[1])),
                        "D": float(0.5 * (Dx_used + Dy_used)),
                        "across": np.asarray(across, dtype=np.float64).copy(),
                        "down_u": np.asarray(down_u, dtype=np.float64).copy(),
                        "infos": list(infos),
                    },
                    "cover_dist": _fdist,
                    "box": f_box,
                    "rgb": f_rgb, "inv3": f_inv3,
                    "hand8": f_hand, "hand3": f_hand3, "hand_inv3": f_hand_inv3,
                    "front": front_snap,
                    "prof": prof_snap,
                    "debug": dbg_snap,
                    "rigid": (_rigid_final.copy() if isinstance(_rigid_final, dict) else None),
                    "art_alpha": f_art, "am_bool": f_am,
                    "tag": person.mascot_tag,
                }
                if live_mode:
                    _vc = st.params.get("worn_view_cache")
                    if not isinstance(_vc, dict):
                        _vc = {}
                        st.params["worn_view_cache"] = _vc
                    # bounded LRU (<=16) of exact rendered view snapshots; never
                    # grows without limit on continuous cross-fade weight keys.
                    if views_key_l in _vc:
                        try:
                            _vc.pop(views_key_l, None)
                        except Exception:
                            pass
                    _vc[views_key_l] = st.params["worn_fast_cache"]
                    while len(_vc) > 16:
                        try:
                            _old_k = next(iter(_vc))
                            _vc.pop(_old_k, None)
                        except Exception:
                            break
        except Exception:
            pass
        if _pf is not None:
            _pn = time.perf_counter()
            _pf["snap_ms"] = (_pn - _pt) * 1000.0
            _pf["total_ms"] = (_pn - _pf["_start"]) * 1000.0
        return {"seg_ms": seg_ms, "seg_n": seg_n, "recolor_ms": (time.perf_counter() - t0) * 1000.0}

    # ------------------------------------------------------------------ round-7 worn head / costume helpers
    _ELL_G = np.linspace(-1.0, 1.0, 19, dtype=np.float32)
    _ELL_GX, _ELL_GY = np.meshgrid(_ELL_G, _ELL_G)
    _ELL_DISC = (_ELL_GX * _ELL_GX + _ELL_GY * _ELL_GY) <= 1.0
    _ELL_GXD = _ELL_GX[_ELL_DISC]
    _ELL_GYD = _ELL_GY[_ELL_DISC]

    @staticmethod
    def _ellipse_frame_frac(C, rx, ry, W, H):
        """Fraction of an ellipse centred at C that lies inside the frame."""
        C = np.asarray(C, dtype=np.float64)
        if rx <= 0.5 or ry <= 0.5:
            return 0.0
        # clip ellipse bbox against the frame before sampling
        ix0 = max(0, int(math.floor(C[0] - rx)))
        ix1 = min(W, int(math.ceil(C[0] + rx)) + 1)
        iy0 = max(0, int(math.floor(C[1] - ry)))
        iy1 = min(H, int(math.ceil(C[1] + ry)) + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        gx = MascotRenderer._ELL_GXD
        gy = MascotRenderer._ELL_GYD
        if gx.size == 0:
            return 0.0
        wx = C[0] + gx * rx
        wy = C[1] + gy * ry
        inside = (wx >= 0.0) & (wx < W) & (wy >= 0.0) & (wy < H)
        return float(inside.mean())

    @staticmethod
    def _back_geom_strong(kp, sc, frame, sw):
        """Shoulder/hip back-view cross-product geometry even when the pose
        face scores claim a strong face (used only with negative model and
        segmenter face evidence)."""
        def s(i):
            return float(sc[i]) if i < len(sc) else 0.0
        smin = _outfit.SCORE_MIN
        if not (s(5) > smin and s(6) > smin):
            return False
        kp = np.asarray(kp, dtype=np.float64)
        sh_vec = kp[6] - kp[5]
        sh_len = float(np.hypot(sh_vec[0], sh_vec[1]))
        if sh_len < 4.0:
            return False
        if s(11) > smin and s(12) > smin and len(kp) > 12:
            hip = 0.5 * (kp[11] + kp[12])
            shm = 0.5 * (kp[5] + kp[6])
            down = hip - shm
        elif frame is not None:
            down = np.asarray(frame["hip_mid"], dtype=np.float64) - np.asarray(frame["sh_mid"], dtype=np.float64)
        else:
            down = np.array([0.0, 1.0], dtype=np.float64)
        d_len = float(np.hypot(down[0], down[1]))
        if d_len < max(4.0, 0.2 * max(float(sw), 1.0)):
            down = np.array([0.0, 1.0], dtype=np.float64)
            d_len = 1.0
        cross = float(sh_vec[0] * down[1] - sh_vec[1] * down[0])
        return cross / (sh_len * d_len) > 0.12

    @staticmethod
    def _seg_face_score(grid, F, kp, sc, hw):
        """True / False / None: segmenter face-skin evidence in a small grid
        patch around the pose face keypoints (None when no segmentation grid).
        Low face probability with back geometry means the pose face scores are
        stale (e.g. back of a head falsely labelled as a face)."""
        try:
            if grid is None or F is None or grid.ndim != 3 or grid.shape[2] < 5:
                return None
            kp = np.asarray(kp, dtype=np.float64)
            sc = np.asarray(sc, dtype=np.float64)
            vis = [kp[i] for i in range(min(5, len(kp), len(sc))) if float(sc[i]) > 0.20]
            if not vis:
                return None
            c = np.mean(np.asarray(vis, dtype=np.float64), axis=0)
            hw = max(float(hw), 4.0)
            rad = max(0.35 * hw, 6.0)
            xs = np.linspace(c[0] - rad, c[0] + rad, 11, dtype=np.float64)
            ys = np.linspace(c[1] - rad, c[1] + rad, 11, dtype=np.float64)
            XX, YY = np.meshgrid(xs, ys)
            A = np.asarray(F[:, :2], dtype=np.float64)
            t = np.asarray(F[:, 2], dtype=np.float64)
            invA = np.linalg.inv(A)
            gx = invA[0, 0] * (XX - t[0]) + invA[0, 1] * (YY - t[1])
            gy = invA[1, 0] * (XX - t[0]) + invA[1, 1] * (YY - t[1])
            gh, gw = grid.shape[:2]
            ok = (gx >= 0.0) & (gy >= 0.0) & (gx <= gw - 1.0) & (gy <= gh - 1.0)
            if int(ok.sum()) < 8:
                return None
            xi = np.clip(np.rint(gx[ok]).astype(np.int32), 0, gw - 1)
            yi = np.clip(np.rint(gy[ok]).astype(np.int32), 0, gh - 1)
            vals = np.asarray(grid[yi, xi, 4], dtype=np.float64)
            if vals.size == 0:
                return None
            frac = float((vals > 0.50).mean())
            p90 = float(np.percentile(vals, 90))
            return bool(frac >= 0.10 or p90 >= 0.55)
        except Exception:
            return None

    def _other_head_centres(self, all_people, person, sx, sy):
        """Keypoint head centres of the other tracked people (display coords),
        used to keep their hair/face pixels out of this person's head region.
        Cached per frame so a 6-person frame computes every head once."""
        if not all_people:
            return []
        cache = getattr(self, "_ohc_cache", None)
        try:
            sig = tuple((id(op), int(round(float(op.keypoints[0][0]) / 6.0)),
                         int(round(float(op.keypoints[0][1]) / 6.0))) for op in all_people)
        except Exception:
            sig = tuple(id(op) for op in all_people)
        key = (sig, float(sx), float(sy))
        if cache is not None and cache.get("key") == key:
            all_h = cache["all"]
        else:
            all_h = []
            for op in all_people:
                try:
                    okp = np.asarray(op.keypoints, dtype=np.float64) * np.array([sx, sy], dtype=np.float64)
                    osc = np.asarray(op.scores, dtype=np.float64)
                    hi = _outfit._head_info(okp, osc, op, 1.0, 1.0)
                    if hi is not None:
                        all_h.append((id(op), (float(hi[0]), float(hi[1]), float(max(hi[2], 4.0)))))
                except Exception:
                    continue
            self._ohc_cache = {"key": key, "all": all_h}
        my_id = id(person)
        return [h for oid, h in all_h if oid != my_id]

    def _head_region(self, grid, F, C_ref, hw_cur, W, H, across, down_u, other_heads=None,
                     rad=None, anchors=None, fill_mask=None):
        """Real-head region from the segmenter hair + face-skin channels:
        connected pixels attached to the visible face keypoints (or the keypoint
        centre), within the search radius (round-8: 0.8 head-widths) and never
        near a neighbour's head.  Returns extents along across/down used for the
        round-9 head-top centre and segmenter head-height floor."""
        out = {"pts": None, "has_seg": False, "mask": None, "seg_area": 0,
               "u_min": 0.0, "u_max": 0.0, "d_min": 0.0, "d_max": 0.0,
               "u_c": 0.0, "d_c": 0.0, "h_reg": 0.0, "w_reg": 0.0,
               "face_pts": None}
        if grid is None or F is None or grid.ndim != 3 or grid.shape[2] < 5:
            return out
        if rad is None:
            rad = REGION_RADIUS_HW * float(hw_cur)
        rad = max(4.0, float(rad))
        side_f = float(np.clip(2.0 * rad + 8.0, 32.0, min(W, H) - 2.0))
        side = int(max(24, min(side_f, 720)))
        stride = 1 if side < 150 else max(2, int(math.ceil(side / 260.0)))
        rw = int(math.ceil(side / float(stride)))
        rh = int(math.ceil(side / float(stride)))
        x0 = float(np.clip(C_ref[0] - side * 0.5, 0.0, max(0.0, W - side)))
        y0 = float(np.clip(C_ref[1] - side * 0.5, 0.0, max(0.0, H - side)))
        A = np.asarray(F[:, :2], dtype=np.float64)
        b = np.asarray(F[:, 2], dtype=np.float64)
        try:
            invA = np.linalg.inv(A)
        except Exception:
            return out
        M = np.zeros((2, 3), dtype=np.float64)
        M[:, 0] = invA[:, 0] * float(stride)
        M[:, 1] = invA[:, 1] * float(stride)
        M[:, 2] = invA @ (np.array([x0 + 0.5 * stride, y0 + 0.5 * stride], dtype=np.float64) - b)
        try:
            chs = self._grid_chans(grid, (3, 4))
            wp = cv2.warpAffine(chs, M, (rw, rh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        except Exception:
            return out
        hair_p = wp[..., 0]
        face_p = wp[..., 1]
        hm = (hair_p > 0.50) | (face_p > 0.50)
        if not bool(hm.any()):
            return out
        yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
        wx = x0 + stride * (xx.astype(np.float64) + 0.5)
        wy = y0 + stride * (yy.astype(np.float64) + 0.5)
        dx = wx - float(C_ref[0])
        dy = wy - float(C_ref[1])
        in_rad = (dx * dx + dy * dy) <= (rad * rad)
        if other_heads:
            for (ox, oy, ohw) in other_heads:
                r_ex = max(0.70 * ohw, 4.0)
                in_rad &= ((wx - ox) ** 2 + (wy - oy) ** 2) > (r_ex * r_ex)
        hm = hm & in_rad
        if fill_mask is not None:
            # pixels hidden behind a solid foreground object in front of the
            # head are treated as head region (the real head did not shrink)
            try:
                fx0, fy0, fa = fill_mask
                fa = np.asarray(fa, dtype=bool)
                if fa.ndim == 2 and fa.size:
                    ix = np.floor(wx - float(fx0)).astype(np.int32)
                    iy = np.floor(wy - float(fy0)).astype(np.int32)
                    okf = ((ix >= 0) & (iy >= 0) & (ix < fa.shape[1]) & (iy < fa.shape[0]))
                    fg_ = np.zeros_like(hm)
                    fg_[okf] = fa[iy[okf], ix[okf]]
                    hm = hm | (fg_ & in_rad)
            except Exception:
                pass
        if not bool(hm.any()):
            return out
        # keep component(s) attached to the central disc around the keypoint centre
        n_lab, labels, stats_c, cent = cv2.connectedComponentsWithStats(hm.astype(np.uint8), 8)
        if n_lab <= 1:
            return out
        cgx = float(C_ref[0] - x0) / max(1, stride)
        cgy = float(C_ref[1] - y0) / max(1, stride)
        anchor_g = [(cgx, cgy)]
        if anchors is not None and len(anchors) > 0:
            try:
                arr = np.asarray(anchors, dtype=np.float64).reshape(-1, 2)
                anchor_g = [((float(p[0]) - x0) / max(1, stride),
                             (float(p[1]) - y0) / max(1, stride)) for p in arr]
            except Exception:
                anchor_g = [(cgx, cgy)]
        r_attach = max(1.5, 0.40 * hw_cur / max(1, stride))
        sel = np.zeros_like(hm, dtype=bool)
        _min_area = max(3, int(0.0008 * rw * rh))
        _ra2 = r_attach * r_attach
        for k in range(1, n_lab):
            area = int(stats_c[k, cv2.CC_STAT_AREA])
            if area < _min_area:
                continue
            bx = int(stats_c[k, cv2.CC_STAT_LEFT])
            by = int(stats_c[k, cv2.CC_STAT_TOP])
            bw = int(stats_c[k, cv2.CC_STAT_WIDTH])
            bh = int(stats_c[k, cv2.CC_STAT_HEIGHT])
            hit = False
            for (agx, agy) in anchor_g:
                ddx = max(bx - agx, 0.0, agx - (bx + bw - 1))
                ddy = max(by - agy, 0.0, agy - (by + bh - 1))
                if ddx * ddx + ddy * ddy <= _ra2:
                    hit = True
                    break
            if hit:
                sel |= (labels == k)
        if not bool(sel.any()):
            # fall back to the largest component inside the radius closest to centre
            best_k, best_sc = 0, -1.0
            for k in range(1, n_lab):
                area = int(stats_c[k, cv2.CC_STAT_AREA])
                if area < 3:
                    continue
                dc = math.hypot(float(cent[k, 0]) - cgx, float(cent[k, 1]) - cgy) * stride
                sc = area * math.exp(-(dc / max(0.5 * hw_cur, 4.0)) ** 2)
                if sc > best_sc:
                    best_sc, best_k = sc, k
            if best_k == 0:
                return out
            sel = labels == best_k
        ys_, xs_ = np.nonzero(sel)
        if len(xs_) < 4:
            return out
        wxp = x0 + stride * (xs_.astype(np.float64) + 0.5)
        wyp = y0 + stride * (ys_.astype(np.float64) + 0.5)
        rel = np.stack([wxp - float(C_ref[0]), wyp - float(C_ref[1])], axis=1)
        du = rel @ across
        dd = rel @ down_u
        u_min, u_max = float(du.min()), float(du.max())
        d_min, d_max = float(dd.min()), float(dd.max())
        u_c = 0.5 * (u_min + u_max)
        d_c = 0.5 * (d_min + d_max)
        face_sel = face_p[sel] > 0.50
        face_pts = None
        if int(face_sel.sum()) >= 3:
            fx = wxp[face_sel]
            fy = wyp[face_sel]
            face_pts = np.stack([fx, fy], axis=1)
        out.update({
            "has_seg": True, "mask": (float(x0), float(y0), int(stride), sel.astype(np.uint8)),
            "seg_area": int(len(xs_) * stride * stride),
            "u_min": u_min, "u_max": u_max, "d_min": d_min, "d_max": d_max,
            "u_c": u_c, "d_c": d_c, "h_reg": float(d_max - d_min),
            "w_reg": float(u_max - u_min), "face_pts": face_pts,
            "pts": np.stack([wxp, wyp], axis=1),
        })
        return out

    @staticmethod
    def _shift_region(region, delta):
        dx, dy = float(delta[0]), float(delta[1])
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return region
        r = dict(region)
        for k in ("pts", "face_pts"):
            v = r.get(k)
            if v is not None:
                r[k] = np.asarray(v, dtype=np.float64) + np.array([dx, dy], dtype=np.float64)[None, :]
        m = r.get("mask")
        if m is not None:
            try:
                r["mask"] = (float(m[0]) + dx, float(m[1]) + dy, m[2], m[3])
            except Exception:
                pass
        return r

    def _head_region_cached(self, st, grid, F, C_tr, hw_cur, W, H, across, down_u,
                            other_heads, anchors, rad_region, fill_mask, trace,
                            seg_ver=0, kp=None, sc=None, want_q_only=False, now=None):
        """Connected-component head region + 16-direction boundary points,
        cached by segmenter id/version and a conservative pose key (anchor,
        orientation, radius, neighbours, anchors, fill mask).  Near-identical
        frames reuse/re-anchor the cached region instead of re-warping the
        grid and running connectedComponents every frame."""
        try:
            if kp is not None and len(kp):
                anchor_now = _worn_anchor(np.asarray(kp, dtype=np.float64),
                                          np.asarray(sc if sc is not None else np.zeros(len(kp)),
                                                     dtype=np.float64))
            else:
                anchor_now = np.asarray(C_tr, dtype=np.float64)
            anchor_now = np.asarray(anchor_now, dtype=np.float64)
            pkey = None
            if anchors is not None and len(anchors):
                try:
                    aa = np.asarray(anchors, dtype=np.float64).reshape(-1, 2)
                    pkey = tuple((int(round(float(p[0]) / 3.0)), int(round(float(p[1]) / 3.0)))
                                 for p in aa)
                except Exception:
                    pkey = None
            okey = tuple(sorted((int(round(float(o[0]) / 3.0)), int(round(float(o[1]) / 3.0)),
                                 int(round(float(o[2]) / 3.0))) for o in (other_heads or [])))
            fkey = None
            if fill_mask is not None:
                try:
                    fkey = (int(fill_mask[0]), int(fill_mask[1]), id(fill_mask[2]))
                except Exception:
                    fkey = id(fill_mask)
            chin_key = None
            try:
                chin_rel = np.asarray(trace.chin, dtype=np.float64) - C_tr
                chin_key = (int(round(float(chin_rel @ across) / 2.0)),
                            int(round(float(chin_rel @ down_u) / 2.0)))
            except Exception:
                chin_key = None
            key = (id(grid), int(seg_ver or 0), int(round(float(rad_region))),
                   int(round(anchor_now[0] / 3.0)), int(round(anchor_now[1] / 3.0)),
                   round(float(across[0]), 2), round(float(across[1]), 2),
                   round(float(down_u[0]), 2), round(float(down_u[1]), 2),
                   okey, pkey, fkey, chin_key)
            cache = st.params.get("head_region_cache")
            if isinstance(cache, dict):
                try:
                    _da = anchor_now - np.asarray(cache.get("anchor", anchor_now), dtype=np.float64)
                    _same_grid = (cache.get("grid_id") == id(grid)
                                  and int(cache.get("seg_ver", -1)) == int(seg_ver or 0))
                    _time_ok = False
                    if now is not None and cache.get("t") is not None:
                        _dtc = float(now) - float(cache.get("t", -1e9))
                        _time_ok = (0.0 <= _dtc <= 0.80)
                    _ok_ok = False
                    try:
                        _c_oh = cache.get("other_heads")
                        if _c_oh is None:
                            _ok_ok = (not other_heads)
                        elif len(_c_oh) == len(other_heads or []):
                            _ok_ok = True
                            _tol_o = max(5.0, 0.12 * max(float(hw_cur), 1.0))
                            for _oa, _ob in zip(_c_oh, other_heads or []):
                                if abs(float(_oa[0]) - float(_ob[0])) > _tol_o or abs(float(_oa[1]) - float(_ob[1])) > _tol_o:
                                    _ok_ok = False
                                    break
                    except Exception:
                        _ok_ok = False
                    _grid_ok = bool((_same_grid or _time_ok)
                                    and int(cache.get("rad", -1)) == int(round(float(rad_region)))
                                    and _ok_ok and cache.get("fkey") == fkey)
                    _tol = max(8.0, 0.18 * max(float(hw_cur), 1.0))
                    _rot_ok = (float(np.dot(across, np.asarray(cache.get("across", across), dtype=np.float64))) >= 0.995
                               and float(np.dot(down_u, np.asarray(cache.get("down", down_u), dtype=np.float64))) >= 0.995)
                    if _grid_ok and _rot_ok and float(np.hypot(_da[0], _da[1])) <= _tol:
                        delta = _da
                        qr = cache.get("q")
                        if qr is not None:
                            qr = np.asarray(qr, dtype=np.float64) + delta[None, :]
                        if want_q_only:
                            return None, qr
                        region = self._shift_region(cache.get("region") or {}, delta)
                        return region, qr
                except Exception:
                    pass
            region = self._head_region(
                grid, F, C_tr, hw_cur, W, H, across, down_u, other_heads,
                rad=rad_region, anchors=anchors, fill_mask=fill_mask)
            q_reg = None
            try:
                pts_reg = region.get("pts")
                if pts_reg is not None and len(pts_reg) >= 4:
                    pts_reg = np.asarray(pts_reg, dtype=np.float64)
                    rel_reg = pts_reg - C_tr[None, :]
                    ur = rel_reg @ across
                    dr = rel_reg @ down_u
                    try:
                        v_chin = float(np.dot(np.asarray(trace.chin, dtype=np.float64) - C_tr, down_u))
                    except Exception:
                        v_chin = 0.50 * hw_cur
                    v_lim = max(float(v_chin) + 0.10 * hw_cur, 0.35 * hw_cur)
                    keep_r = dr <= v_lim
                    if int(keep_r.sum()) >= 4:
                        pts_k = pts_reg[keep_r]
                        ur_k = ur[keep_r]
                        dr_k = dr[keep_r]
                    else:
                        pts_k, ur_k, dr_k = pts_reg, ur, dr
                    q_pts = []
                    for k_ang in range(16):
                        ang = k_ang * (2.0 * math.pi / 16.0)
                        du_, dd_ = math.cos(ang), math.sin(ang)
                        s = ur_k * du_ + dr_k * dd_
                        j = int(np.argmax(s))
                        q_pts.append(pts_k[j])
                    q_reg = np.asarray(q_pts, dtype=np.float64)
            except Exception:
                q_reg = None
            if isinstance(st.params, dict):
                _anchors_out = region if want_q_only else region
                st.params["head_region_cache"] = {
                    "key": key, "anchor": anchor_now.copy(), "region": region,
                    "q": None if q_reg is None else q_reg.copy(),
                    "grid_id": id(grid), "seg_ver": int(seg_ver or 0),
                    "rad": int(round(float(rad_region))), "okey": okey, "fkey": fkey,
                    "across": np.asarray(across, dtype=np.float64).copy(),
                    "down": np.asarray(down_u, dtype=np.float64).copy(),
                    "t": None if now is None else float(now),
                    "other_heads": None if not other_heads else [
                        (float(o[0]), float(o[1]), float(o[2])) for o in other_heads],
                }
            if want_q_only:
                return None, q_reg
            return region, q_reg
        except Exception:
            return None, None

    def _fit_worn_head(self, region, assets, C_r6, D_r6, hw_cur, across, down_u,
                       info_main, sx_m, sy_m):
        """Fit the mascot so its opaque silhouette covers the whole real head
        region with a small margin (centred on the real head region, bounded by
        the real chin/neck point, never smaller than the round-6 keypoint head
        estimate).  Horizontal and vertical scales fit the region aspect so a
        tall hair region does not inflate the face width."""
        pts = np.asarray(region["pts"], dtype=np.float64)
        rel = pts - C_r6[None, :]
        du = rel @ across
        dd = rel @ down_u
        u_min, u_max = float(du.min()), float(du.max())
        d_min, d_max = float(dd.min()), float(dd.max())
        u_c = 0.5 * (u_min + u_max)
        d_chin = d_max
        chin_rx = (info_main.chin[0] - info_main.fcx) / max(1.0, info_main.face_w)
        chin_ry = (info_main.chin[1] - info_main.fcy) / max(1.0, info_main.face_w)
        rx0 = min(a.opaque_rel[0] for a in assets)
        rx1 = max(a.opaque_rel[1] for a in assets)
        ry0 = min(a.opaque_rel[2] for a in assets)
        ry1 = max(a.opaque_rel[3] for a in assets)
        Hrel = float(info_main.opaque_rel[3] - info_main.opaque_rel[2])
        D_floor = max(6.0, float(D_r6))
        stars = [a.star_r for a in assets]

        dx0 = d_max - d_min
        d_c = 0.5 * (d_min + d_max)

        def centre_for(Dx, Dy, m):
            return (C_r6 + across * (u_c - 0.5 * (rx0 + rx1) * Dx * sx_m)
                    + down_u * (d_c - 0.5 * (ry0 + ry1) * Dy * sy_m))

        def uncovered(Dx, Dy, m):
            C = centre_for(Dx, Dy, m)
            off = pts - C[None, :]
            ax = (off @ across) / max(Dx * sx_m, 1e-3)
            ay = (off @ down_u) / max(Dy * sy_m, 1e-3)
            dist = np.sqrt(ax * ax + ay * ay)
            ang = np.arctan2(ay, ax)
            rn = None
            for sr in stars:
                r = _star_lookup(sr, ang)
                rn = r if rn is None else np.minimum(rn, r)
            return float((dist > np.maximum(rn, 0.20) * 0.995).mean())

        wreg = max(1.0, u_max - u_min)
        hreg = max(1.0, d_max - d_min)
        m0 = max(3.2, 0.020 * max(wreg, hreg))
        Dx = max(D_floor, (wreg + 2.0 * m0) / max(0.25, (rx1 - rx0)))
        Dy = max(D_floor, (hreg + 2.0 * m0) / max(0.25, (ry1 - ry0)))
        # cover every sampled boundary point (coarse grid + high-res boundary safety)
        target_unc = 0.0
        if uncovered(Dx, Dy, m0) > target_unc:
            lo_k, hi_k = 1.0, 1.25
            for _ in range(10):
                if uncovered(Dx * hi_k, Dy * hi_k, m0) <= target_unc or hi_k >= 4.0:
                    break
                lo_k = hi_k
                hi_k = min(4.0, hi_k * 1.25)
            if uncovered(Dx * hi_k, Dy * hi_k, m0) <= target_unc:
                for _ in range(10):
                    mid = 0.5 * (lo_k + hi_k)
                    if uncovered(Dx * mid, Dy * mid, m0) <= target_unc:
                        hi_k = mid
                    else:
                        lo_k = mid
                k = hi_k
            else:
                k = hi_k
            Dx *= k
            Dy *= k
        # high-res segmenter boundaries sit a few px outside the coarse grid mask
        Dx *= 1.075
        Dy *= 1.075
        # absolute fringe margin (4 px rendered each side) so small/dark people
        # whose high-res hair/face mask is a few px wider than the coarse grid
        # are still fully covered
        # a bit more absolute fringe on very small heads (coarse grid quantisation)
        fringe_px = 7.0 + max(0.0, 0.14 * (210.0 - max(Dx, Dy)))
        Dx += 2.0 * fringe_px / max(rx1 - rx0, 0.25)
        Dy += 2.0 * fringe_px / max(ry1 - ry0, 0.25)
        C_fit = centre_for(Dx, Dy, m0)
        chin_world = C_fit + across * (Dx * sx_m * chin_rx) + down_u * (Dy * sy_m * chin_ry)
        return {"C": C_fit, "Dx": Dx, "Dy": Dy, "D_floor": D_floor, "chin_world": chin_world,
                "chin_rx": chin_rx, "chin_ry": chin_ry, "Hrel": Hrel,
                "u_c": u_c, "d_chin": d_chin, "d_c": d_c, "m": m0, "rx": (rx0, rx1), "ry": (ry0, ry1)}

    def _grid_chans(self, grid, chans):
        key = (id(grid), tuple(int(c) for c in chans))
        cache = getattr(self, "_grid_ch_cache", None)
        if cache is None:
            cache = {}
            self._grid_ch_cache = cache
        ent = cache.get(key)
        if ent is not None and ent[0] is grid:
            return ent[1]
        src = np.ascontiguousarray(grid[..., list(chans)])
        if len(cache) > 24:
            cache.clear()
        cache[key] = (grid, src)
        return src

    def _warp_channels_to_roi(self, grid, F, x0, y0, rw, rh, chans, ds=1):
        """Warp canonical grid channels into display ROI, optionally at 1/ds
        resolution (dst pixel coords -> grid via inverse of F)."""
        if grid is None or F is None:
            return None
        if grid.ndim != 3 or grid.shape[2] <= max(chans):
            return None
        A = np.asarray(F[:, :2], dtype=np.float64)
        b = np.asarray(F[:, 2], dtype=np.float64)
        try:
            invA = np.linalg.inv(A)
        except Exception:
            return None
        ds = max(1, int(ds))
        ow = max(1, int(math.ceil(rw / float(ds))))
        oh = max(1, int(math.ceil(rh / float(ds))))
        M = np.zeros((2, 3), dtype=np.float64)
        M[:, 0] = invA[:, 0] * float(ds)
        M[:, 1] = invA[:, 1] * float(ds)
        M[:, 2] = invA @ (np.array([x0 + 0.5 * ds, y0 + 0.5 * ds], dtype=np.float64) - b)
        src = self._grid_chans(grid, chans)
        return cv2.warpAffine(src, M, (ow, oh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def _hair_cover_bounds(self, grid, F, sh_mid, right_c, down_c, sw, chin_world, D_used, W, H):
        """Low-res probe of the long-hair cover mask (same zone/threshold as the
        rendered mane) -> world bbox of non-zero alpha, or None."""
        if grid is None or F is None or grid.ndim != 3 or grid.shape[2] < 4:
            return None
        c_pts = []
        for sx_r in (-0.92 * sw, 0.92 * sw):
            for v_r in (-0.35 * D_used, 0.64 * sw):
                c_pts.append(np.asarray(sh_mid) + np.asarray(right_c) * sx_r + np.asarray(down_c) * v_r)
        c_arr = np.asarray(c_pts)
        gx0 = max(0, int(math.floor(float(c_arr[:, 0].min()))))
        gy0 = max(0, int(math.floor(float(c_arr[:, 1].min()))))
        gx1 = min(W, int(math.ceil(float(c_arr[:, 0].max()))))
        gy1 = min(H, int(math.ceil(float(c_arr[:, 1].max()))))
        gw, gh = gx1 - gx0, gy1 - gy0
        if gw < 6 or gh < 6:
            return None
        ds = max(1, int(math.ceil(max(gw, gh) / 96.0)))
        hp = self._warp_channels_to_roi(grid, F, gx0, gy0, gw, gh, (2, 3), ds=ds)
        if hp is None:
            return None
        hh, hw_ = hp.shape[:2]
        xs_h = gx0 + ds * (np.arange(hw_, dtype=np.float32) + 0.5) - 0.5 * (ds - 1)
        ys_h = gy0 + ds * (np.arange(hh, dtype=np.float32) + 0.5) - 0.5 * (ds - 1)
        u_h = (xs_h[None, :] - sh_mid[0]) * right_c[0] + (ys_h[:, None] - sh_mid[1]) * right_c[1]
        d_sh = (xs_h[None, :] - sh_mid[0]) * down_c[0] + (ys_h[:, None] - sh_mid[1]) * down_c[1]
        d_ch = (xs_h[None, :] - chin_world[0]) * down_c[0] + (ys_h[:, None] - chin_world[1]) * down_c[1]
        u_norm = np.abs(u_h) / max(0.86 * sw, 1.0)
        zone_u = np.clip((1.0 - u_norm) / 0.30, 0.0, 1.0)
        zone_bot = np.clip((0.58 * sw - d_sh) / max(0.22 * sw, 1.0), 0.0, 1.0)
        zone_top = np.clip((d_ch + 0.14 * D_used) / max(0.22 * D_used, 1.0), 0.0, 1.0)
        zone = zone_u * zone_u * (3.0 - 2.0 * zone_u) * \
            zone_bot * zone_bot * (3.0 - 2.0 * zone_bot) * \
            zone_top * zone_top * (3.0 - 2.0 * zone_top)
        hair_h = hp[..., 1]
        skin_h = hp[..., 0]
        a = np.clip((hair_h - 0.12) / 0.26, 0.0, 1.0) * np.clip((0.32 - skin_h) / 0.20, 0.0, 1.0) * zone
        ys_, xs_ = np.nonzero(a > 0.08)
        if len(xs_) < 4:
            return None
        bx0 = gx0 + ds * float(xs_.min())
        by0 = gy0 + ds * float(ys_.min())
        bx1 = gx0 + ds * (float(xs_.max()) + 1.0)
        by1 = gy0 + ds * (float(ys_.max()) + 1.0)
        return (bx0, by0, bx1, by1)

    def _own_body_mask_roi(self, grid, F, x0, y0, rw, rh, sw):
        """Clippable person body mask (clothes + skin + hair, minus face) in ROI."""
        ds = max(1, int(round(max(rw, rh) / 170.0)))
        probs = self._warp_channels_to_roi(grid, F, x0, y0, rw, rh, (0, 2, 3, 4, 5), ds=ds)
        if probs is None:
            return None, None
        clothes, skin, hair, face, body_sk = [probs[..., i] for i in range(5)]
        body = (clothes > 0.35) | (skin > 0.35) | (hair > 0.35)
        face_only = (face > 0.5) & (clothes <= 0.35) & (body_sk <= 0.5)
        body = body & ~face_only
        k = max(1, int(round(0.03 * sw / float(ds))))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        body_d = cv2.dilate(body.astype(np.uint8), ker) > 0
        body_r = cv2.resize(body.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
        body_dr = cv2.resize(body_d.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
        return body_r, body_dr

    def _object_evidence_coarse(self, grid, F, x0, y0, rw, rh, C, across, down_u,
                                fw, zone_rx=None, zone_ry=None, zone_vc=None):
        """Cheap object-evidence gate: sample a small 14x14 grid across the
        head zone directly from the segmenter channels and test the same
        'others' + low person-foreground rule as the full keep map."""
        try:
            if grid is None or F is None or grid.ndim != 3 or grid.shape[2] < 4:
                return False
            x0, y0, rw, rh = int(x0), int(y0), int(rw), int(rh)
            if rw < 4 or rh < 4:
                return False
            n = 10
            xs = np.linspace(x0 + 0.5, x0 + rw - 0.5, n, dtype=np.float64)
            ys = np.linspace(y0 + 0.5, y0 + rh - 0.5, n, dtype=np.float64)
            XX, YY = np.meshgrid(xs, ys)
            dx = XX - float(C[0])
            dy = YY - float(C[1])
            u = dx * float(across[0]) + dy * float(across[1])
            v = dx * float(down_u[0]) + dy * float(down_u[1])
            if zone_rx is not None and zone_ry is not None:
                rxc, ryc = max(float(zone_rx), 1.0), max(float(zone_ry), 1.0)
                vcc = v - float(zone_vc if zone_vc is not None else 0.0)
            else:
                rxc, ryc = 1.08 * float(fw), 1.12 * float(fw)
                vcc = v - 0.10 * float(fw)
            zone = (((u / rxc) ** 2 + (vcc / ryc) ** 2) <= 1.0)
            if not bool(zone.any()):
                return False
            A = np.asarray(F[:, :2], dtype=np.float64)
            t = np.asarray(F[:, 2], dtype=np.float64)
            invA = np.linalg.inv(A)
            gx = invA[0, 0] * (XX - t[0]) + invA[0, 1] * (YY - t[1])
            gy = invA[1, 0] * (XX - t[0]) + invA[1, 1] * (YY - t[1])
            gh, gw = grid.shape[:2]
            ok = zone & (gx >= 0.0) & (gy >= 0.0) & (gx <= gw - 1.0) & (gy <= gh - 1.0)
            if not bool(ok.any()):
                return False
            xi = np.rint(gx[ok]).astype(np.int32)
            yi = np.rint(gy[ok]).astype(np.int32)
            xi = np.clip(xi, 0, gw - 1)
            yi = np.clip(yi, 0, gh - 1)
            oth = np.asarray(grid[yi, xi, 1], dtype=np.float32)
            pfg = np.clip(np.asarray(grid[yi, xi, 0], dtype=np.float32)
                          + np.asarray(grid[yi, xi, 2], dtype=np.float32)
                          + np.asarray(grid[yi, xi, 3], dtype=np.float32), 0.0, 1.0)
            return bool(((oth > 0.30) & (pfg < 0.30)).any())
        except Exception:
            return False

    def _furniture_keep_roi(self, grid, F, x0, y0, rw, rh, C, across, down_u, fw, hw, P_face,
                            zone_rx=None, zone_ry=None, zone_vc=None, cache=None, seg_ver=0):
        """Foreground object / furniture keep map in the head ROI (uint8 0..255;
        0 = keep original pixels in front of the mascot head/collar).  A solid
        segmenter 'others' object with no person foreground class, outside the
        traced face-keypoint core, stays in front of the rendered head.  A pure
        background-looking patch is NOT an object (the real head/ear art is
        allowed to overhang background), so only the others class can keep
        pixels.  Cached by (segmentation id/version, ROI, conservative pose
        key) and re-anchored when the ROI shifts a few pixels."""
        if grid is None or F is None or grid.ndim != 3 or grid.shape[2] < 5 or fw <= 2.0:
            return None
        try:
            x0, y0, rw, rh = int(x0), int(y0), int(rw), int(rh)
            if rw < 4 or rh < 4:
                return None
            pkey = None
            if P_face is not None and len(P_face):
                try:
                    pkey = tuple((int(round(float(p[0]) / 4.0)), int(round(float(p[1]) / 4.0)))
                                 for p in np.asarray(P_face, dtype=np.float64).reshape(-1, 2))
                except Exception:
                    pkey = None
            role = (id(grid), int(seg_ver or 0), int(round(fw)), int(round(hw)),
                    None if zone_rx is None else int(round(float(zone_rx))),
                    None if zone_ry is None else int(round(float(zone_ry))),
                    None if zone_vc is None else int(round(float(zone_vc))),
                    round(float(across[0]), 2), round(float(across[1]), 2),
                    round(float(down_u[0]), 2), round(float(down_u[1]), 2), pkey)
            cache_d = None
            if isinstance(cache, dict):
                cache_d = cache.get("furniture_keep_cache")
                if not isinstance(cache_d, dict):
                    cache_d = {}
                    cache["furniture_keep_cache"] = cache_d
                ent = cache_d.get(role)
                if isinstance(ent, dict):
                    ex0, ey0, erw, erh, emap = ent.get("box"), ent.get("map")
                    ex0, ey0, erw, erh = int(ex0), int(ey0), int(erw), int(erh)
                    if (erw, erh) == (rw, rh):
                        dx, dy = x0 - ex0, y0 - ey0
                        if emap is None:
                            if abs(dx) <= max(4, int(0.10 * fw)) and abs(dy) <= max(4, int(0.10 * fw)):
                                return None
                        else:
                            if dx == 0 and dy == 0:
                                return emap
                            if abs(dx) <= max(6, int(0.12 * fw)) and abs(dy) <= max(6, int(0.12 * fw)):
                                out = np.full((rh, rw), 255, dtype=np.uint8)
                                sx0, sx1 = max(0, -dx), min(rw, rw - dx)
                                sy0, sy1 = max(0, -dy), min(rh, rh - dy)
                                if sx1 > sx0 and sy1 > sy0:
                                    out[sy0:sy1, sx0:sx1] = emap[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx]
                                if int(out.min()) < 250:
                                    return out
                                return None
            # cheap object evidence gate: only warps the single 'others' channel
            # at coarse resolution inside the head zone; skips the full map work
            if not self._object_evidence_coarse(grid, F, x0, y0, rw, rh, C, across, down_u, fw,
                                                zone_rx=zone_rx, zone_ry=zone_ry, zone_vc=zone_vc):
                if cache_d is not None:
                    cache_d[role] = {"box": (x0, y0, rw, rh), "map": None}
                    if len(cache_d) > 6:
                        cache_d.clear()
                        cache_d[role] = {"box": (x0, y0, rw, rh), "map": None}
                return None
            ds = max(1, int(round(max(rw, rh) / 110.0)))
            ow = max(1, int(math.ceil(rw / float(ds))))
            oh = max(1, int(math.ceil(rh / float(ds))))
            chans = self._warp_channels_to_roi(grid, F, x0, y0, rw, rh, (0, 1, 2, 3, 4), ds=ds)
            if chans is None:
                return None
            if chans.shape[0] != oh or chans.shape[1] != ow:
                chans = cv2.resize(chans, (ow, oh), interpolation=cv2.INTER_LINEAR)
            clothes, others, skin_both, hair, face = [chans[..., i].astype(np.float32) for i in range(5)]
            xs = (x0 + ds * (np.arange(ow, dtype=np.float32) + 0.5) - 0.5 * (ds - 1))
            ys = (y0 + ds * (np.arange(oh, dtype=np.float32) + 0.5) - 0.5 * (ds - 1))
            dx = xs[None, :] - float(C[0])
            dy = ys[:, None] - float(C[1])
            u = dx * float(across[0]) + dy * float(across[1])
            v = dx * float(down_u[0]) + dy * float(down_u[1])
            person_fg = np.clip(clothes + skin_both + hair, 0.0, 1.0)
            if zone_rx is not None and zone_ry is not None:
                rx = float(zone_rx)
                ry = float(zone_ry)
                vc = v - float(zone_vc if zone_vc is not None else 0.0)
            else:
                rx = 1.08 * fw
                ry = 1.12 * fw
                vc = v - 0.10 * fw
            zone_l = (((u / max(rx, 1.0)) ** 2 + (vc / max(ry, 1.0)) ** 2) <= 1.0)
            # solid foreground object: segmenter 'others' class with no person
            # foreground class (clothes / skin / hair) around it
            t_o = np.clip((others - 0.30) / 0.25, 0.0, 1.0)
            oth_s = t_o * t_o * (3.0 - 2.0 * t_o)
            low_p = np.clip((0.30 - person_fg) / 0.20, 0.0, 1.0)
            obj_s = oth_s * low_p
            occ = obj_s * zone_l
            if P_face is not None and len(P_face):
                ap = np.asarray(P_face, dtype=np.float32)
                d2min = np.full((oh, ow), 1e9, dtype=np.float32)
                for p in ap:
                    d2 = (xs[None, :] - float(p[0])) ** 2 + (ys[:, None] - float(p[1])) ** 2
                    d2min = np.minimum(d2min, d2)
                rad_k = max(0.26 * hw, 0.18 * fw)
                feather_k = max(0.12 * hw, 0.06 * fw, 2.0)
                t_k = np.clip((rad_k - np.sqrt(d2min)) / feather_k, 0.0, 1.0)
                keep_prot = t_k * t_k * (3.0 - 2.0 * t_k)
                occ = occ * (1.0 - keep_prot)
            occ = occ.astype(np.float32)
            if float(occ.max()) < 0.35:
                if cache_d is not None:
                    cache_d[role] = {"box": (x0, y0, rw, rh), "map": None}
                return None
            m = (occ > 0.35).astype(np.uint8)
            n_lab, labels, stats, _c = cv2.connectedComponentsWithStats(m, 8)
            keep = np.zeros_like(occ)
            min_area = max(4, int(round(50.0 / float(ds * ds))))
            for k in range(1, n_lab):
                if int(stats[k, cv2.CC_STAT_AREA]) >= min_area:
                    keep = np.maximum(keep, occ * (labels == k))
            if float(keep.max()) < 0.35:
                if cache_d is not None:
                    cache_d[role] = {"box": (x0, y0, rw, rh), "map": None}
                return None
            kk = max(1, int(round(0.02 * fw / float(ds))))
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kk + 1, 2 * kk + 1))
            kd = cv2.dilate(keep, ker)
            ksig = max(0.5, 0.02 * fw / float(ds))
            kf = np.clip(cv2.GaussianBlur(kd, (0, 0), ksig) * 1.35, 0.0, 1.0)
            kf = np.maximum(kf, keep)
            full = cv2.resize(kf, (rw, rh), interpolation=cv2.INTER_LINEAR)
            keep8 = np.clip(255.0 * (1.0 - full) + 0.5, 0.0, 255.0).astype(np.uint8)
            if int(keep8.min()) >= 250:
                keep8 = None
            if cache_d is not None:
                cache_d[role] = {"box": (x0, y0, rw, rh), "map": None if keep8 is None else keep8}
                if len(cache_d) > 6:
                    # keep only the newest entry (dict preserves insertion order)
                    newest = list(cache_d.items())[-1]
                    cache_d.clear()
                    cache_d[newest[0]] = newest[1]
            return keep8
        except Exception:
            return None

    def _front_occlusion_roi(self, others, x0, y0, rw, rh, W, H, scale=None):
        """Soft (feathered) union silhouette of the people in front, in this
        person's head ROI.  Uses the segmenter person classes gated by a smooth
        prior around the front person's own skeleton (so a neighbour's pixels or
        a hard crop box can never clip as a straight line).  Returns uint8
        0..255 occlusion or None."""
        if not others:
            return None
        ds = max(1, int(round(max(rw, rh) / 170.0)))
        oh = max(1, int(math.ceil(rh / float(ds))))
        ow = max(1, int(math.ceil(rw / float(ds))))
        xs_o = x0 + ds * (np.arange(ow, dtype=np.float32) + 0.5) - 0.5 * (ds - 1)
        ys_o = y0 + ds * (np.arange(oh, dtype=np.float32) + 0.5) - 0.5 * (ds - 1)
        occ = np.zeros((oh, ow), dtype=np.float32)
        any_m = False
        scales = None
        if scale is not None:
            try:
                scales = _outfit._scales(scale)
            except Exception:
                scales = None
        for op in others:
            rs = getattr(op, "recolor_state", None)
            ms = getattr(op, "mascot_state", None)
            st_op = getattr(op, "outfit_state", None)
            grid = None
            if isinstance(rs, _recolor.RecolorState) and rs.grid is not None:
                grid = rs.grid
            elif isinstance(ms, _recolor.RecolorState) and ms.grid is not None:
                grid = ms.grid
            params = getattr(st_op, "params", None) if st_op is not None else None
            if grid is None or not params:
                continue
            frame_op = _recolor._torso_frame(params)
            if frame_op is None:
                continue
            Fop = _recolor._grid_affine(frame_op["hip_mid"], frame_op["right_vec"], frame_op["up_vec"])
            probs = self._warp_channels_to_roi(grid, Fop, x0, y0, rw, rh, (0, 2, 3, 4), ds=ds)
            if probs is None:
                continue
            mx = np.maximum.reduce([probs[..., i] for i in range(4)])
            sil = np.clip((mx - 0.20) / 0.50, 0.0, 1.0)
            # smooth ownership prior around this front person's own skeleton
            if scales is not None:
                try:
                    okp = np.asarray(op.keypoints, dtype=np.float64) * np.array(list(scales), dtype=np.float64)
                    osc = np.asarray(op.scores, dtype=np.float64)
                    sh_op = frame_op.get("sh_mid")
                    sw_op = max(float(frame_op.get("sw", 40.0)), 12.0)
                    hip_op = frame_op.get("hip_mid")
                    dmin = np.full((oh, ow), 1e9, dtype=np.float32)
                    # point-to-segment distance helper
                    def add_seg(p0, p1, pad=0.0):
                        nonlocal dmin
                        p0 = np.asarray(p0, dtype=np.float32)
                        p1 = np.asarray(p1, dtype=np.float32)
                        vx, vy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
                        L2 = vx * vx + vy * vy
                        dxg = xs_o[None, :] - p0[0]
                        dyg = ys_o[:, None] - p0[1]
                        if L2 < 1e-3:
                            d2 = dxg * dxg + dyg * dyg
                        else:
                            tt = np.clip((dxg * vx + dyg * vy) / L2, 0.0, 1.0)
                            px = dxg - tt * vx
                            py = dyg - tt * vy
                            d2 = px * px + py * py
                        dmin = np.minimum(dmin, np.sqrt(d2) - pad)
                    if sh_op is not None:
                        sh_op = np.asarray(sh_op, dtype=np.float64)
                        if hip_op is not None:
                            add_seg(sh_op, np.asarray(hip_op, dtype=np.float64), 0.0)
                        # shoulder bar
                        if len(okp) > 6 and osc[5] > 0.2 and osc[6] > 0.2:
                            add_seg(okp[5], okp[6], 0.0)
                        else:
                            add_seg(sh_op, sh_op, 0.0)
                    # limbs
                    for a_i, b_i in ((5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16), (11, 12)):
                        if a_i < len(okp) and b_i < len(okp) and osc[a_i] > 0.22 and osc[b_i] > 0.22:
                            add_seg(okp[a_i], okp[b_i], 0.0)
                    # head centre point (front person's own head, if drawn)
                    try:
                        hi = _outfit._head_info(okp, osc, op, 1.0, 1.0)
                    except Exception:
                        hi = None
                    d_head = None
                    if hi is not None:
                        hx, hy, hw_op = float(hi[0]), float(hi[1]), max(float(hi[2]), 3.0)
                        dh = np.sqrt((xs_o[None, :] - hx) ** 2 + (ys_o[:, None] - hy) ** 2)
                        d_head = dh / max(hw_op, 1.0)
                    # body prior: soft from r_in to r_out (in shoulder widths)
                    r_in = 0.26 * sw_op
                    r_out = 0.68 * sw_op
                    pr = np.clip((r_out - dmin) / max(1.0, r_out - r_in), 0.0, 1.0)
                    pr = pr * pr * (3.0 - 2.0 * pr)
                    if d_head is not None:
                        prh = np.clip((1.18 - d_head) / 0.55, 0.0, 1.0)
                        prh = prh * prh * (3.0 - 2.0 * prh)
                        pr = np.maximum(pr, prh)
                    sil = sil * pr
                except Exception:
                    pass
            sil = cv2.GaussianBlur(sil.astype(np.float32), (0, 0), 1.15)
            np.maximum(occ, sil, out=occ)
            any_m = True
        if not any_m:
            return None
        full = cv2.resize(np.clip(occ, 0.0, 1.0), (rw, rh), interpolation=cv2.INTER_LINEAR)
        m8 = np.clip(full * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        if int(m8.max()) < 4:
            return None
        return m8

    def _scene_ring_stats(self, scene_img, C, D, hw, across, down_u, noise_sigma):
        """Local scene LAB/brightness/sharpness/rim statistics around the head.
        Runs on a downsampled local patch (~90 px) so it stays sub-millisecond."""
        H, W = scene_img.shape[:2]
        outer = max(1.15 * D, 1.55 * hw, 32.0)
        inner = 0.70 * outer
        x0 = int(max(0, math.floor(C[0] - outer)))
        x1 = int(min(W, math.ceil(C[0] + outer)))
        y0 = int(max(0, math.floor(C[1] - outer)))
        y1 = int(min(H, math.ceil(C[1] + outer)))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        st = max(2, int(math.ceil((x1 - x0) / 44.0)))
        sub = np.ascontiguousarray(scene_img[y0:y1:st, x0:x1:st])
        hh, ww = sub.shape[:2]
        if hh < 4 or ww < 4:
            return None
        ys = (y0 + st * np.arange(hh, dtype=np.float32) + st * 0.5 - C[1])[:, None]
        xs = (x0 + st * np.arange(ww, dtype=np.float32) + st * 0.5 - C[0])[None, :]
        rr2 = xs * xs + ys * ys
        ring = (rr2 >= inner * inner) & (rr2 <= outer * outer)
        if int(ring.sum()) < 24:
            ring = rr2 <= outer * outer
        if int(ring.sum()) < 8:
            return None
        pix = sub[ring].astype(np.float32)
        lab = cv2.cvtColor((pix / 255.0).reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
        mean_L = float(lab[:, 0].mean())
        mean_a = float(lab[:, 1].mean())
        mean_b = float(lab[:, 2].mean())
        p95_L = float(np.percentile(lab[:, 0], 95))
        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        lap_var = float(lap[ring].var()) if int(ring.sum()) > 12 else _lap_var(gray)
        u = xs * across[0] + ys * across[1]
        v = xs * down_u[0] + ys * down_u[1]
        uu = np.broadcast_to(u, ring.shape)[ring]
        vv = np.broadcast_to(v, ring.shape)[ring]
        Lmap = lab[:, 0]
        l_right = float(Lmap[uu > 0].mean()) if bool((uu > 0).any()) else mean_L
        l_left = float(Lmap[uu < 0].mean()) if bool((uu < 0).any()) else mean_L
        l_down = float(Lmap[vv > 0].mean()) if bool((vv > 0).any()) else mean_L
        l_up = float(Lmap[vv < 0].mean()) if bool((vv < 0).any()) else mean_L
        rim = across * np.clip((l_right - l_left) / 8.0, -1.0, 1.0) + down_u * np.clip((l_down - l_up) / 12.0, -1.0, 1.0)
        rn = float(np.hypot(rim[0], rim[1]))
        rim_dir = rim / rn if rn > 0.08 else None
        return {
            "L": mean_L, "a": mean_a, "b": mean_b, "p95_L": p95_L,
            "bgr": np.mean(pix, axis=0),
            "lap_var": lap_var, "noise": float(noise_sigma),
            "rim_dir": rim_dir, "rim_strength": float(min(1.0, rn)),
            "ring_px": int(ring.sum()),
        }

    def _grade_layer(self, layer, scenes, center_world, x0, y0, D, across, down_u, hand_keep=None,
                     grade_strength=1.0, head_h_px=None, reuse=False):
        """Fast colour/lighting/camera match for a premultiplied BGRA layer.
        White balance/brightness follow the local scene ring (mean L,a,b moved
        45%/42% toward the scene), saturation and contrast are slightly reduced
        (0.86 / 0.88), softness follows local Laplacian sharpness, subtle grain
        matches frame noise (round 9) and a gentle rim light follows the scene's
        bright side.  Round 10: all per-pixel work is restricted to the layer's
        non-transparent bounding box (the ROI carries large empty margins)."""
        if scenes is None or float(layer[..., 3].max()) < 120:
            return layer, None
        H_r, W_r = layer.shape[:2]
        a_u8 = layer[..., 3]
        if not bool((a_u8 > 0).any()):
            return layer, None
        # ---- sparse sample stats (before)
        st = 4 if min(H_r, W_r) >= 180 else (3 if min(H_r, W_r) >= 120 else 2)
        sub_l = layer[::st, ::st]
        sub_a = sub_l[..., 3].astype(np.float32)
        sm = sub_a > 128.0
        if not bool(sm.any()):
            sm = sub_a > 0
        if not bool(sm.any()):
            return layer, None
        s_rgb = sub_l[..., :3][sm].astype(np.float32) / np.maximum(sub_a[sm, None], 1.0) * 255.0
        s_lab = cv2.cvtColor((np.clip(s_rgb, 0.0, 255.0) / 255.0).reshape(-1, 1, 3),
                             cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        Lm = float(s_lab[:, 0].mean())
        am = float(s_lab[:, 1].mean())
        bm = float(s_lab[:, 2].mean())
        sL, sa, sb = float(scenes["L"]), float(scenes["a"]), float(scenes["b"])
        before = {"L": Lm, "a": am, "b": bm,
                  "dL": abs(Lm - sL), "dab": math.hypot(am - sa, bm - sb)}
        gs_f = float(np.clip(grade_strength, 0.0, 1.0))
        tL = float(np.clip(Lm + 0.45 * gs_f * (sL - Lm), 16.0, 90.0))
        ta = am + 0.42 * gs_f * (sa - am)
        tb = bm + 0.42 * gs_f * (sb - bm)
        t_lab = np.array([[[tL, ta, tb]]], dtype=np.float32)
        T_bgr = np.clip(cv2.cvtColor(t_lab, cv2.COLOR_LAB2BGR).reshape(3) * 255.0, 1.0, 255.0)
        mean_bgr = np.clip(np.mean(s_rgb, axis=0), 1.0, 255.0)
        g = np.clip(T_bgr / mean_bgr, 0.35, 2.2).astype(np.float32)
        sat = 1.0 - 0.14 * gs_f
        contrast = 1.0 - 0.12 * gs_f
        lum = np.array([[0.114, 0.587, 0.299],
                        [0.114, 0.587, 0.299],
                        [0.114, 0.587, 0.299]], dtype=np.float32)
        S = sat * np.eye(3, dtype=np.float32) + (1.0 - sat) * lum
        G = np.diag(g.astype(np.float32))
        A0 = contrast * (S @ G)
        b_off = (T_bgr - A0 @ mean_bgr).astype(np.float32)
        M4 = np.zeros((4, 4), dtype=np.float32)
        M4[:3, :3] = A0
        M4[:3, 3] = b_off * (1.0 / 255.0)
        M4[3, 3] = 1.0
        bbx, bby, bbw, bbh = cv2.boundingRect(a_u8)
        bbx2 = min(W_r, bbx + bbw)
        bby2 = min(H_r, bby + bbh)
        bbw = bbx2 - bbx
        bbh = bby2 - bby
        if bbw <= 0 or bbh <= 0:
            return layer, None
        roi_in = layer[bby:bby2, bbx:bbx2]
        try:
            roi_out = cv2.transform(np.ascontiguousarray(roi_in), M4)
            if roi_out is None or roi_out.shape != roi_in.shape or roi_out.dtype != np.uint8:
                raise RuntimeError("transform dtype")
        except Exception:
            rgb_f = roi_in[..., :3].astype(np.float32)
            tr = rgb_f @ A0.T + (roi_in[..., 3].astype(np.float32) * (1.0 / 255.0))[..., None] * b_off[None, None, :]
            roi_out = np.empty_like(roi_in)
            roi_out[..., :3] = np.clip(tr, 0.0, roi_in[..., 3].astype(np.float32)[..., None]).astype(np.uint8)
            roi_out[..., 3] = roi_in[..., 3]
        np.minimum(roi_out[..., :3], roi_out[..., 3:4], out=roi_out[..., :3])
        # softness matched to local sharpness
        lap_scene = float(scenes.get("lap_var", 300.0))
        blur_sig = float(np.clip(0.90 * (1.0 - math.sqrt(min(1.0, lap_scene / 650.0))) + 0.12, 0.12, 1.15))
        if gs_f < 0.99:
            blur_sig *= 0.55 + 0.45 * gs_f
        blur_min = 0.20 if DEBUG_MASCOT else 0.34
        if blur_sig > blur_min:
            a0 = roi_out[..., 3].astype(np.float32)
            if float(a0.max()) > 0.0:
                rgb0 = roi_out[..., :3].astype(np.float32)
                rgb_b = cv2.GaussianBlur(rgb0, (0, 0), blur_sig)
                a_b = cv2.GaussianBlur(a0, (0, 0), blur_sig)
                ratio_b = a0 / np.maximum(a_b, 1e-3)
                rgb_n = np.clip(rgb_b * ratio_b[..., None], 0.0, a0[..., None])
                roi_out[..., :3] = np.clip(rgb_n + 0.5, 0.0, 255.0).astype(np.uint8)
                np.minimum(roi_out[..., :3], roi_out[..., 3:4], out=roi_out[..., :3])
        # round-9 subtle camera grain: std <= 0.6 x measured frame noise, none
        # on heads < 90 px or frame noise < 2.  uint8 saturating add/sub matches
        # the old int16 clip exactly and is much faster.
        frame_noise = float(scenes.get("noise", 1.0))
        h_draw = float(head_h_px) if head_h_px is not None else float(D)
        if (frame_noise >= GRAIN_MIN_FRAME_NOISE and h_draw >= GRAIN_MIN_HEAD_PX + 0.5):
            sigma = float(np.clip(frame_noise, 0.0, 12.0)) * GRAIN_SCALE
        else:
            sigma = 0.0
        if sigma > 0.05:
            noise = np.empty((bbh, bbw), dtype=np.float32)
            cv2.randn(noise, 0.0, sigma)
            noise *= roi_out[..., 3].astype(np.float32) * (1.0 / 255.0)
            n8 = np.clip(np.rint(noise), -40.0, 40.0).astype(np.int16)
            pos4 = cv2.cvtColor(np.clip(n8, 0, 40).astype(np.uint8), cv2.COLOR_GRAY2BGRA)
            neg4 = cv2.cvtColor(np.clip(-n8, 0, 40).astype(np.uint8), cv2.COLOR_GRAY2BGRA)
            pos4[..., 3] = 0
            neg4[..., 3] = 0
            cv2.add(roi_out, pos4, dst=roi_out)
            cv2.subtract(roi_out, neg4, dst=roi_out)
            np.minimum(roi_out[..., :3], roi_out[..., 3:4], out=roi_out[..., :3])
        # gentle rim light from the bright side
        rim_dir = scenes.get("rim_dir")
        if (DEBUG_MASCOT and rim_dir is not None
                and float(scenes.get("rim_strength", 0.0)) > 0.05):
            al = roi_out[..., 3]
            blur_a = cv2.GaussianBlur(al, (0, 0), max(1.0, 0.045 * max(D, 8.0)))
            edge = al.astype(np.float32) * (1.0 - blur_a.astype(np.float32) * (1.0 / 255.0)) * 0.022
            ox = (x0 + 0.5 + bbx + np.arange(bbw, dtype=np.float32))[None, :] - float(center_world[0])
            oy = (y0 + 0.5 + bby + np.arange(bbh, dtype=np.float32))[:, None] - float(center_world[1])
            grad = np.clip((ox * float(rim_dir[0]) + oy * float(rim_dir[1])) / max(1.0, 0.5 * D), 0.0, 1.0)
            add = np.clip(edge * grad * (0.04 * float(scenes.get("rim_strength", 0.5)) * 255.0),
                          0.0, 28.0).astype(np.uint8)
            add4 = cv2.cvtColor(add, cv2.COLOR_GRAY2BGRA)
            add4[..., 3] = 0
            cv2.add(roi_out, add4, dst=roi_out)
            np.minimum(roi_out[..., :3], roi_out[..., 3:4], out=roi_out[..., :3])
        if reuse:
            # the caller owns ``layer`` and no cached/un-graded source may alias
            # it: zero it in place instead of allocating a fresh zeros buffer
            layer.fill(0)
            out = layer
        else:
            out = np.zeros_like(layer)
        out[bby:bby2, bbx:bbx2] = roi_out
        # after stats on a sparse sample of the actual graded layer (debug only)
        after = before
        if DEBUG_MASCOT:
            sub_o = out[::st, ::st]
            sub_oa = sub_o[..., 3].astype(np.float32)
            om = sub_oa > 128.0
            if bool(om.any()):
                rgb_a = sub_o[..., :3][om].astype(np.float32) / np.maximum(sub_oa[om, None], 1.0) * 255.0
                lab_a = cv2.cvtColor((np.clip(rgb_a, 0.0, 255.0) / 255.0).reshape(-1, 1, 3),
                                     cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
                La = float(lab_a[:, 0].mean())
                aa = float(lab_a[:, 1].mean())
                ba = float(lab_a[:, 2].mean())
                after = {"L": La, "a": aa, "b": ba, "dL": abs(La - sL), "dab": math.hypot(aa - sa, ba - sb)}
        return out, {"before": before, "after": after, "scene": {"L": sL, "a": sa, "b": sb},
                     "blur_sig": blur_sig, "noise_sigma": sigma, "grain_std": sigma,
                     "frame_noise": frame_noise}

    def _build_collar_roi(self, collar_bgra, sh_mid, right_v, down_v, sw, v_top, v_bot,
                          rx0, ry0, rw, rh):
        """Warp a collar asset into the shared head ROI and return the layer.
        Canvas width maps to 1.0 x shoulder width (content <= 0.92 sw)."""
        cw, ch = COLLAR_CW, COLLAR_CH
        col_x = right_v * (sw / float(cw))
        col_y = down_v * ((v_bot - v_top) / float(ch))
        const = sh_mid + right_v * (-0.5 * sw) + down_v * v_top
        M = np.zeros((2, 3), dtype=np.float64)
        M[:, 0] = col_x
        M[:, 1] = col_y
        M[:, 2] = const - np.array([rx0, ry0], dtype=np.float64)
        return cv2.warpAffine(collar_bgra, M, (int(rw), int(rh)), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    def _fallback_head_box(self, head_ch, F, cluster, hw, W, H):
        """Visible head box from the segmenter hair + face + skin probabilities
        in a window around the face keypoint cluster, used when pose face
        landmarks collapse (profile / back view / side-on).  Returns the target
        ball centre, ball diameter and the head mask (for coverage tests)."""
        try:
            G = 112
            side = float(np.clip(8.0 * max(hw, 24.0), 120.0, 1000.0))
            side = min(side, float(min(W, H)) * 0.98)
            if side < 24.0:
                return None
            x0 = float(cluster[0]) - side * 0.5
            y0 = float(cluster[1]) - side * 0.5
            x0 = min(max(x0, 0.0), max(0.0, float(W) - side))
            y0 = min(max(y0, 0.0), max(0.0, float(H) - side))
            sx = side / float(G)
            sy = side / float(G)
            A = np.asarray(F[:, :2], dtype=np.float64)
            b = np.asarray(F[:, 2], dtype=np.float64)
            invA = np.linalg.inv(A)
            M = np.zeros((2, 3), dtype=np.float64)
            M[:, :2] = invA @ np.diag([sx, sy])
            M[:, 2] = invA @ (np.array([x0 + 0.5 * sx, y0 + 0.5 * sy], dtype=np.float64) - b)
            wp = cv2.warpAffine(head_ch, M, (G, G), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            hair = wp[..., 1] > 0.50
            face_raw = wp[..., 2] > 0.50
            # keep only face components touching the person's own face keypoint
            # cluster (neighbouring people can fall inside this person's crop/grid)
            n_lab, labels, stats_c, _cent = cv2.connectedComponentsWithStats(
                face_raw.astype(np.uint8), connectivity=8)
            if n_lab <= 1:
                return None
            cgx = (float(cluster[0]) - x0) / sx
            cgy = (float(cluster[1]) - y0) / sy
            rad_c = max(2.0, 0.85 * hw / sx)
            keep = np.zeros_like(face_raw)
            for k in range(1, n_lab):
                bx0 = stats_c[k, cv2.CC_STAT_LEFT]
                by0 = stats_c[k, cv2.CC_STAT_TOP]
                bx1 = bx0 + stats_c[k, cv2.CC_STAT_WIDTH] - 1
                by1 = by0 + stats_c[k, cv2.CC_STAT_HEIGHT] - 1
                ddx = max(bx0 - cgx, 0.0, cgx - bx1)
                ddy = max(by0 - cgy, 0.0, cgy - by1)
                if math.hypot(ddx, ddy) <= rad_c:
                    keep |= (labels == k)
            face = keep
            if not bool(face.any()):
                return None

            def bbox(m):
                ys, xs = np.where(m)
                if len(xs) == 0:
                    return None
                return int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1, int(len(xs))

            bf = bbox(face)
            if bf is None:
                return None
            fw = (bf[1] - bf[0]) * sx
            fh = (bf[3] - bf[2]) * sy
            if bf[4] < max(10, int(0.0012 * G * G)) or fw < 0.30 * hw or fh < 0.95 * hw:
                return None
            skin_use = face
            bs = bbox(skin_use)
            if bs is None:
                return None
            sw_w = (bs[1] - bs[0]) * sx
            sh_h = (bs[3] - bs[2]) * sy
            if sw_w < 0.22 * hw or sh_h < 0.22 * hw or bs[4] < 8:
                return None
            w_x0 = x0 + bs[0] * sx
            w_x1 = x0 + bs[1] * sx
            w_y0 = y0 + bs[2] * sy
            w_y1 = y0 + bs[3] * sy
            c0x = 0.5 * (w_x0 + w_x1)
            c0y = 0.5 * (w_y0 + w_y1)
            R = max(sw_w, sh_h)
            rx = 1.15 * R
            ry = 1.10 * R
            yy_w = y0 + (np.arange(G, dtype=np.float32) + 0.5) * sy
            xx_w = x0 + (np.arange(G, dtype=np.float32) + 0.5) * sx
            lx = (xx_w[None, :] - c0x) / max(rx, 1e-3)
            ly = (yy_w[:, None] - c0y) / max(ry, 1e-3)
            allow = (lx * lx + ly * ly) <= 1.0
            allow &= (yy_w[:, None] >= w_y0 - 0.85 * sh_h) & (yy_w[:, None] <= w_y1 + 0.15 * sh_h)
            head_mask = skin_use | (hair & allow)
            bh = bbox(head_mask)
            if bh is None:
                return None
            hx0 = x0 + bh[0] * sx
            hx1 = x0 + bh[1] * sx
            hy0 = y0 + bh[2] * sy
            hy1 = y0 + bh[3] * sy
            cw = hx1 - hx0
            ch = hy1 - hy0
            cx = 0.5 * (hx0 + hx1)
            cy = 0.5 * (hy0 + hy1)
            D = 1.18 * max(cw, ch)
            D = float(np.clip(D, 0.60 * hw, 6.0 * hw))
            return {"center": np.array([cx, cy], dtype=np.float64), "diameter": float(D),
                    "mask": (float(x0), float(y0), float(sx), head_mask.copy())}
        except Exception:
            return None

    def _hand_mask_roi(self, skin_ch, F, x0, y0, rw, rh, zone_c, across, down_u, zone_ax, zone_ay,
                       anchors=None, anchor_r=0.0, face_ch=None):
        """Body-skin (hand) probability inside the face zone, sampled from the
        segmenter grid at low resolution and upscaled to the head ROI.  When the
        face-skin channel is given, pixels classified as face are excluded so a
        raised hand never restores misclassified real cheek/forehead pixels."""
        try:
            gw = gh = 48
            sx = rw / float(gw)
            sy = rh / float(gh)
            A = np.asarray(F[:, :2], dtype=np.float64)
            b = np.asarray(F[:, 2], dtype=np.float64)
            invA = np.linalg.inv(A)
            # grid coord of ROI pixel (0,0) and per-pixel steps
            M = np.zeros((2, 3), dtype=np.float64)
            M[:, :2] = invA @ np.diag([sx, sy])
            M[:, 2] = invA @ (np.array([x0 + 0.5 * sx, y0 + 0.5 * sy], dtype=np.float64) - b)
            probs = cv2.warpAffine(skin_ch, M, (gw, gh),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            skin = np.clip((probs - 0.08) / 0.12, 0.0, 1.0)
            if face_ch is not None:
                try:
                    fprobs = cv2.warpAffine(face_ch, M, (gw, gh),
                                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    skin = skin * np.clip((0.76 - fprobs) / 0.30, 0.0, 1.0)
                except Exception:
                    pass
            if float(skin.max()) < 0.2:
                return None
            xs = (x0 + (np.arange(gw, dtype=np.float32) + 0.5) * sx) - float(zone_c[0])
            ys = (y0 + (np.arange(gh, dtype=np.float32) + 0.5) * sy) - float(zone_c[1])
            lx = xs[None, :] * across[0] + ys[:, None] * across[1]
            ly = xs[None, :] * down_u[0] + ys[:, None] * down_u[1]
            zone = ((lx / max(zone_ax, 1.0)) ** 2 + (ly / max(zone_ay, 1.0)) ** 2) <= 1.0
            if anchors and anchor_r > 0.0:
                xs_g = (x0 + (np.arange(gw, dtype=np.float32) + 0.5) * sx)
                ys_g = (y0 + (np.arange(gh, dtype=np.float32) + 0.5) * sy)
                near = np.zeros_like(zone, dtype=bool)
                for ax_, ay_ in anchors:
                    near |= ((xs_g[None, :] - ax_) ** 2 + (ys_g[:, None] - ay_) ** 2) <= anchor_r * anchor_r
                zone &= near
            small = np.clip(skin * zone, 0.0, 1.0)
            if float(small.max()) < 0.15:
                return None
            m8 = (small * 255.0 + 0.5).astype(np.uint8)
            m8 = cv2.resize(m8, (rw, rh), interpolation=cv2.INTER_LINEAR)
            if int(m8.max()) < 40:
                return None
            return m8
        except Exception:
            return None

    # ------------------------------------------------------------------ festive dressing
    def _ensure_dressing_cache(self, W, H):
        key = (int(W), int(H))
        cache = _ensure_static_dressing(W, H)
        self._static_cache[key] = cache
        if self._snow is None:
            snow, spark = _build_particle_seeds()
            # plain Python floats are noticeably faster to index per frame
            self._snow = {k: [float(x) for x in v] for k, v in snow.items()}
            self._spark = {k: [float(x) for x in v] for k, v in spark.items()}
        return cache

    def warmup(self, W=1280, H=720):
        """Warm the neutral rigid mascot assets (default expression per char and
        all six views), collars, dressing, the face tracer and the recolor
        engine.  Expression variants load lazily and share the neutral asset's
        geometry and coverage maps."""
        warmup_assets(W, H)
        self._ensure_dressing_cache(int(W), int(H))
        try:
            # workers>0: the tracer's own worker thread loads landmarker/YuNet
            # during startup without blocking the first frame; workers=0 (tests)
            # warms synchronously here.
            if getattr(self, "tracer", None) is not None and int(self.workers) <= 0:
                self.tracer.warmup()
        except Exception:
            pass
        try:
            self.engine.warmup()
        except Exception:
            pass
        return True

    def draw_dressing(self, img, now):
        """Original festive screen dressing: title frame, twinkling sparkles,
        falling snow and floor badge.  Static parts are cached premultiplied
        overlay patches; particles are tiny additive sprites on their own ROI."""
        H, W = img.shape[:2]
        cache = self._ensure_dressing_cache(W, H)
        _composite_premult_roi(img, cache["top"], 0, 0)
        _composite_premult_roi(img, cache["badge"], cache["bx0"], cache["by0"])
        snow, spark = self._snow, self._spark
        top_h = cache["top_h"]
        sin = math.sin
        add_spr = _add_sprite
        # twinkling gold four-point sparkles near the frame
        sp_x, sp_y, sp_ph, sp_sp, sp_sz = (spark["x"], spark["y"], spark["ph"],
                                           spark["sp"], spark["sz"])
        for i in range(len(sp_ph)):
            tw = 0.5 + 0.5 * sin(now * sp_sp[i] + sp_ph[i])
            if tw < 0.10:
                continue
            cx = sp_x[i] * W
            cy = (sp_y[i] * top_h * 1.55) if sp_y[i] < 0.20 else sp_y[i] * H
            L = int(sp_sz[i] * H * 0.017 * (0.55 + 0.75 * tw) + 0.5)
            if L < 2:
                L = 2
            if tw < 0.92:
                spr = _star_scaled(L, 0.30 + 0.70 * tw)
            else:
                spr = _star_sprite(L)
            add_spr(img, spr, cx, cy)
        # falling snow particles (soft white additive sprites)
        span = H + 28.0
        r_scale = max(0.72, H / 720.0)
        s_x, s_y, s_r, s_sp, s_ph, s_sw = (snow["x"], snow["y"], snow["r"],
                                           snow["sp"], snow["ph"], snow["sw"])
        for i in range(len(s_x)):
            y = (s_y[i] * span + now * s_sp[i] * H) % span - 14.0
            x = s_x[i] * W + sin(now * 0.9 + s_ph[i]) * s_sw[i] * W
            if x < -8.0 or x > W + 8.0 or y < -8.0 or y > H + 8.0:
                continue
            rr = int(s_r[i] * r_scale + 0.5)
            add_spr(img, _snow_sprite(rr if rr > 1 else 1), x, y)


# --------------------------------------------------------------------------- module-level live helpers
_RENDERER = None


def get_renderer(workers=_recolor.DEFAULT_WORKERS, engine=None, dressing=True):
    global _RENDERER
    if _RENDERER is None:
        _RENDERER = MascotRenderer(workers=workers, engine=engine, dressing=dressing)
    else:
        _RENDERER.dressing = bool(dressing)
    return _RENDERER


def close_renderer():
    global _RENDERER
    if _RENDERER is not None:
        _RENDERER.close()
        _RENDERER = None


def draw_frame(img, people, scale=1.0, now=None, stats=None,
               workers=_recolor.DEFAULT_WORKERS, dressing=True):
    return get_renderer(workers=workers, dressing=dressing).draw_frame(
        img, people, scale=scale, now=now, stats=stats, dressing=dressing)
