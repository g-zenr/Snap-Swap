"""Silhouette-fitted sticker renderer (round 4).

Same segmentation pipeline as recolor.py (per-person crop, MediaPipe
selfie_multiclass, guided-filter edges, canonical torso-grid temporal EMA,
background workers, mask reuse warped by keypoint motion).  Instead of fixed
keypoint ratios, every garment is measured from the person's own segmented
silhouette (classes hair + body-skin + face-skin + clothes + others, cleaned to
the single component attached to the torso keypoints):

  * torso region: silhouette inside the shoulder-hip band minus the arm
    corridors; width profile (8 samples), centre line that bends with the back;
  * each upper arm / forearm and each thigh / shin: silhouette extents
    perpendicular to the limb axis at 8 samples, with measured centre offsets.

Art pieces are warped onto those measurements with cv2.remap:
  jacket  - curved grid along the torso centre line, width = measured * 1.06
  sleeves - along the arm centre line, width = measured * 1.08
  pants   - along the leg centre lines, width = measured * 1.06
Every piece is clipped to the silhouette dilated by 3% of torso width, away
from skin/hair/face-protect; uncovered clothes pixels inside the garment
regions are filled with the base red shaded by the original luminance.  Arms
are drawn after the jacket (in front), scarf is dropped, hat unchanged.
When segmentation is unavailable for a frame the last mask/measurements are
reused (warped by keypoint motion); fixed ratios are never used once a mask
has been seen for the track.
"""
import math
import time

import cv2
import numpy as np

import outfit as _outfit
import recolor as _recolor

# ---- tuning constants
FIT_TORSO_W = 1.06
FIT_SLEEVE_W = 1.08
FIT_LEG_W = 1.06
CLIP_DILATE_FRAC = 0.03     # silhouette dilation for piece clipping, in sw
# A detection needs enough real person silhouette pixels before any clothes
# pieces are painted: sil_px >= max(MIN_SIL_PX, SIL_MIN_RATIO * sw * up_len).
# Partial detections (e.g. a small seated person hidden behind a monitor whose
# torso keypoints land on the desk partition) fall far below this.
SIL_MIN_RATIO = 0.40
MIN_SIL_PX = 64
N_SAMPLES = 8
LEG_KP_CONF = 0.5           # hip, knee and ankle must all be confident to draw a leg piece
EMA_HALF_S = 2.20
EMA_MIN, EMA_MAX = 0.012, 0.035
SIZE_STEP = 0.015           # max per-frame relative width change
BASE_BGR = (16, 8, 208)     # base Santa red for fallback fill (jacket median-ish)

_ASSET_CACHE = {}


def _fast_extent(arr, lo_frac=0.02, hi_frac=0.98):
    n = len(arr)
    if n < 12:
        return float(arr.min()), float(arr.max())
    b = np.sort(np.asarray(arr, dtype=np.float32))
    return float(b[int(lo_frac * (n - 1))]), float(b[int(hi_frac * (n - 1))])


DEBUG_FIT = False   # tests enable per-piece masks/width stats; live path skips them


def _padded_rgba(name):
    """Cached RGBA uint8 asset with transparent RGB filled from nearby opaque
    colours (avoids dark fringes when remapping across the alpha edge)."""
    if name in _ASSET_CACHE:
        return _ASSET_CACHE[name]
    asset = _outfit._asset(name)
    if asset is None:
        _ASSET_CACHE[name] = None
        return None
    a = asset[..., 3]
    rgb = asset[..., :3].astype(np.float32)
    op = (a > 16).astype(np.float32)
    num = cv2.GaussianBlur(rgb * op[..., None], (0, 0), 4.0)
    den = cv2.GaussianBlur(op, (0, 0), 4.0)[..., None]
    fill = num / np.maximum(den, 1e-3)
    out = asset.copy()
    sel = a <= 16
    out[..., :3][sel] = np.clip(fill[sel], 0, 255).astype(np.uint8)
    _ASSET_CACHE[name] = out
    return out


def _restrict_asset(name, rows, mirror=False):
    """Crop an RGBA asset to [rows[0], rows[1]) rows, optionally mirrored;
    returns (asset, row_cx, row_w) where row_cx/row_w are per-row alpha
    extents of the cropped asset (cached)."""
    key = ("restrict", name, int(rows[0]), int(rows[1]), bool(mirror))
    if key in _ASSET_CACHE:
        return _ASSET_CACHE[key]
    r0, r1 = int(rows[0]), int(rows[1])
    a = _padded_rgba(name)
    if a is None:
        _ASSET_CACHE[key] = None
        return None
    r1 = min(r1, a.shape[0])
    sub = a[r0:r1]
    if mirror:
        sub = np.ascontiguousarray(sub[:, ::-1])
    h, w = sub.shape[:2]
    alpha = sub[..., 3] > 32
    cx = np.full(h, (w - 1) * 0.5, dtype=np.float32)
    ww = np.full(h, float(w), dtype=np.float32)
    xs_first = np.argmax(alpha, axis=1)
    xs_last = w - 1 - np.argmax(alpha[:, ::-1], axis=1)
    ok_idx = np.nonzero(alpha.sum(axis=1) >= 2)[0]
    if len(ok_idx) >= 2:
        cx[ok_idx] = 0.5 * (xs_first[ok_idx] + xs_last[ok_idx]).astype(np.float32)
        ww[ok_idx] = (xs_last[ok_idx] - xs_first[ok_idx] + 1).astype(np.float32)
        ys = np.arange(h, dtype=np.float32)
        okf = ok_idx.astype(np.float32)
        cx = np.interp(ys, okf, cx[ok_idx]).astype(np.float32)
        ww = np.interp(ys, okf, ww[ok_idx]).astype(np.float32)
    res = (sub, cx, ww)
    _ASSET_CACHE[key] = res
    return res


def _composite_piece(roi, drawn, bbox, rgb, alpha, clip_crop):
    """Alpha-composite an RGB piece onto the ROI crop; update drawn coverage."""
    x0, y0, x1, y1 = bbox
    a = cv2.multiply(alpha, clip_crop, scale=1.0 / 255.0)
    if int(a.max()) < 2:
        return None
    a3 = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    inv = cv2.bitwise_not(a3)
    dst = roi[y0:y1, x0:x1]
    new = cv2.add(cv2.multiply(rgb, a3, scale=1.0 / 255.0),
                  cv2.multiply(dst, inv, scale=1.0 / 255.0))
    roi[y0:y1, x0:x1] = new
    dv = drawn[y0:y1, x0:x1]
    np.maximum(dv, a, out=dv)
    return a


def _line_extent(mask, px, py, nx, ny, r_max, step=1.0):
    """Contiguous silhouette extent along a perpendicular line through (px,py).
    Returns (q_lo, q_hi, q_center, width) or None."""
    rh, rw = mask.shape
    n = int(2.0 * r_max / step) + 1
    qs = np.arange(n, dtype=np.float32) * np.float32(step) - np.float32(r_max)
    xs = np.rint(px + qs * nx).astype(np.int32)
    ys = np.rint(py + qs * ny).astype(np.int32)
    inside = np.zeros(n, dtype=bool)
    valid = (xs >= 0) & (xs < rw) & (ys >= 0) & (ys < rh)
    if not valid.any():
        return None
    inside[valid] = mask[ys[valid], xs[valid]]
    if not inside.any():
        return None
    idx = np.flatnonzero(inside)
    gaps = np.flatnonzero(np.diff(idx) > 1)
    starts = np.empty(len(gaps) + 1, dtype=np.int32)
    ends = np.empty(len(gaps) + 1, dtype=np.int32)
    starts[0] = idx[0]
    starts[1:] = idx[gaps + 1]
    ends[:-1] = idx[gaps]
    ends[-1] = idx[-1]
    q0s = qs[starts]
    q1s = qs[ends]
    # prefer the run containing q=0, else the nearest run to the line centre
    cont = (q0s <= 0.0) & (q1s >= 0.0)
    if cont.any():
        j = int(np.argmax(np.where(cont, q1s - q0s, -1.0)))
    else:
        dist = np.minimum(np.abs(q0s), np.abs(q1s))
        j = int(np.argmin(dist))
    q0, q1 = float(q0s[j]), float(q1s[j])
    return q0, q1, 0.5 * (q0 + q1), max(1.0, q1 - q0)


def _smooth_profile(vals, n, fill=True):
    """Fill missing samples (NaN) by interpolation; light 3-tap smoothing."""
    a = np.asarray(vals, dtype=np.float32).copy()
    ok = np.isfinite(a)
    if not ok.any():
        return None
    if fill and not ok.all():
        k = np.arange(n, dtype=np.float32)
        a = np.interp(k, k[ok], a[ok]).astype(np.float32)
    if n >= 3:
        sm = a.copy()
        sm[1:-1] = 0.25 * a[:-2] + 0.5 * a[1:-1] + 0.25 * a[2:]
        a = sm
    return a


def _chain_info(pts_segs):
    """pts_segs: list of (A, B) ROI points. Returns total length, segments."""
    segs = []
    cum = 0.0
    for (a, b) in pts_segs:
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        v = b - a
        L = float(np.hypot(v[0], v[1]))
        if L < 2.0:
            continue
        segs.append((a, v / L, L, cum))
        cum += L
    return cum, segs


def _chain_point(segs, Ltot, s):
    for i, (a, u, L, s0) in enumerate(segs):
        if s <= s0 + L or i == len(segs) - 1:
            sc = min(max(s - s0, 0.0), L)
            return a + u * sc, u
    a, u, L, s0 = segs[-1]
    return a + u * L, u


def _measure_chain(sil, segs, Ltot, r_max, n=N_SAMPLES, symmetric=False):
    """Sample silhouette widths/centre offsets along a polyline chain (n samples,
    perpendicular line extents looked up for all samples in one numpy pass)."""
    rh, rw = sil.shape
    step = 1.0
    nstep = int(2.0 * r_max / step) + 1
    qs = np.arange(nstep, dtype=np.float32) * np.float32(step) - np.float32(r_max)
    px = np.empty(n, dtype=np.float32)
    py = np.empty(n, dtype=np.float32)
    nx = np.empty(n, dtype=np.float32)
    ny = np.empty(n, dtype=np.float32)
    for k in range(n):
        sv = Ltot * (k + 1.0) / (n + 1.0)
        p_, u_ = _chain_point(segs, Ltot, sv)
        px[k] = p_[0]
        py[k] = p_[1]
        nx[k] = -u_[1]
        ny[k] = u_[0]
    xs = np.rint(px[:, None] + qs[None, :] * nx[:, None]).astype(np.int32)
    ys = np.rint(py[:, None] + qs[None, :] * ny[:, None]).astype(np.int32)
    valid = (xs >= 0) & (xs < rw) & (ys >= 0) & (ys < rh)
    m = np.zeros((n, nstep), dtype=bool)
    m[valid] = sil[ys[valid], xs[valid]]
    qsl = qs.tolist()
    qcs = np.full(n, np.nan, dtype=np.float32)
    ws = np.full(n, np.nan, dtype=np.float32)
    for k in range(n):
        row = m[k].tolist()
        runs = []
        i = 0
        while i < nstep:
            if row[i]:
                j = i
                while j + 1 < nstep and row[j + 1]:
                    j += 1
                runs.append((i, j))
                i = j + 1
            else:
                i += 1
        if not runs:
            continue
        best = None
        best_score = 1e18
        for (i0, i1) in runs:
            q0 = qsl[i0]
            q1 = qsl[i1]
            if q0 <= 0.0 <= q1:
                score = -(q1 - q0) * 1e-3
            else:
                score = min(abs(q0), abs(q1))
            if score < best_score:
                best_score = score
                best = (q0, q1)
        q0, q1 = best
        if symmetric:
            # limbs sit near the keypoint axis; if one side of the run merged
            # into the torso/loose garment, use the smaller half-width mirrored
            h0 = -q0 if q0 < 0.0 else 0.0
            h1 = q1 if q1 > 0.0 else 0.0
            if h0 > 0.5 and h1 > 0.5 and max(h0, h1) > 1.55 * min(h0, h1):
                h = min(h0, h1)
                if h0 < h1:
                    q0, q1 = q1 - 2.0 * h, q1
                else:
                    q0, q1 = q0, q0 + 2.0 * h
        qcs[k] = 0.5 * (q0 + q1)
        ws[k] = max(1.0, q1 - q0)
    if int(np.isfinite(ws).sum()) < 4:
        return None, None
    return _smooth_profile(qcs, n), _smooth_profile(ws, n)


def _ema_profile(prev, cur, alpha, width_limit=True):
    if prev is None or prev.shape != cur.shape:
        return cur.copy()
    out = prev + (cur - prev) * alpha
    if width_limit:
        lo = prev * (1.0 - SIZE_STEP)
        hi = prev * (1.0 + SIZE_STEP)
        out = np.clip(out, lo, hi)
    return out.astype(np.float32)


def _prof_interp(x, vals):
    """Linear interpolation of an evenly spaced profile (N knots at 0.5/N..)
    with clamped ends; faster than np.interp on large arrays."""
    n = len(vals)
    if n == 1:
        return np.full(x.shape, vals[0], dtype=np.float32)
    u = x * np.float32(n) - np.float32(0.5)
    np.clip(u, 0.0, float(n - 1), out=u)
    i0 = u.astype(np.int32)
    np.minimum(i0, n - 2, out=i0)
    fr = (u - i0).astype(np.float32)
    return vals[i0] * (1.0 - fr) + vals[i0 + 1] * fr


def _remap_maps(asset, map_x, map_y):
    """cv2.remap an RGBA asset into RGB + alpha uint8."""
    warped = cv2.remap(asset, map_x, map_y, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    return np.ascontiguousarray(warped[..., :3]), np.ascontiguousarray(warped[..., 3])


def _sample_piece_width(alpha, cx, cy, nx, ny, r_max):
    """Contiguous width of a piece alpha mask along a line (same convention as
    _line_extent) for proportion stats."""
    res = _line_extent(alpha, cx, cy, nx, ny, r_max, step=1.0)
    return 0.0 if res is None else res[3]


def _draw_hat_fit(img, fs, head, seed, protect=None, alpha=1.0):
    """Old sticker hat (same art, placement, contact shadow and face protect)
    with the warped/composited layer cached by rounded head geometry, so the
    warp/blur/shadow rasterisation is skipped while the head barely moves."""
    if head is None or alpha <= 0.004:
        return
    cx, cy, hw, ang = head
    pkey = None
    if protect is not None:
        mask_p, mx0, my0 = protect
        # coarse protect-origin key: face jitter no longer invalidates the
        # warped/blurred hat layer every frame
        pkey = (int(mx0) // 4, int(my0) // 4, mask_p.shape)
    key = (int(round(cx / 2.0)), int(round(cy / 2.0)), int(round(hw / 2.0)),
           int(round(ang / 0.03)), int(round(alpha * 20.0)), pkey, int(seed))
    hc = getattr(fs, "hat_cache", None)
    if hc is not None and hc[0] == key:
        data = hc[1]
    else:
        data = _build_hat_layer(img.shape, head, seed, protect, alpha)
        if data is None:
            return
        fs.hat_cache = (key, data)
    sh_mask, sh_x, sh_y, x1, y1, x2, y2, rgb8, a_base = data
    a = a_base
    ls = getattr(fs, "last_skin_roi", None)
    if ls is not None:
        rx0_, ry0_, sk_ = ls
        sh_, sw_ = sk_.shape
        def _block(xq, yq, wq, hq):
            ax1 = max(xq, rx0_)
            ay1 = max(yq, ry0_)
            ax2 = min(xq + wq, rx0_ + sw_)
            ay2 = min(yq + hq, ry0_ + sh_)
            if ax2 <= ax1 or ay2 <= ay1:
                return None
            sub = sk_[ay1 - ry0_:ay2 - ry0_, ax1 - rx0_:ax2 - rx0_]
            if not sub.any():
                return None
            m = np.ones((hq, wq), dtype=bool)
            m[ay1 - yq:ay2 - yq, ax1 - xq:ax2 - xq] = sub <= 127
            return m
        bm = _block(x1, y1, x2 - x1, y2 - y1)
        if bm is not None:
            a = a_base.copy()
            a[~bm] = 0
            if int(a.max()) < 2:
                return
        if sh_mask is not None:
            sm = _block(sh_x, sh_y, sh_mask.shape[1], sh_mask.shape[0])
            if sm is not None:
                sh_mask = sh_mask.copy()
                sh_mask[~sm] = 0
    if sh_mask is not None:
        _outfit._darken_mask(img, sh_mask, _outfit.SHADOW_STRENGTH * float(alpha), sh_x, sh_y)
    a3 = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    inv = cv2.bitwise_not(a3)
    allowed = a > 0
    dst = img[y1:y2, x1:x2]
    new = cv2.add(cv2.multiply(rgb8, a3, scale=1.0 / 255.0),
                  cv2.multiply(dst, inv, scale=1.0 / 255.0))
    ch = np.any(new != dst, axis=2)
    if bool((ch & (~allowed)).any()):
        new = np.where(allowed[..., None], new, dst)
    img[y1:y2, x1:x2] = new


def _build_hat_layer(shape, head, seed, protect, alpha):
    cx, cy, hw, ang = [float(v) for v in head]
    r = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
    up = np.array([math.sin(ang), -math.cos(ang)], dtype=np.float64)
    down = -up
    brim_center = np.array([cx, cy], dtype=np.float64) + up * (_outfit.HAT_BRIM_UP * hw)
    brim_w = _outfit.HAT_BRIM_WIDTH * hw
    asset = _outfit._asset("hat.png")
    an = _outfit._anchors("hat.png")
    if asset is None or an is None:
        return None
    bl = np.array(an["brim_left"], dtype=np.float64)
    br = np.array(an["brim_right"], dtype=np.float64)
    sv = br - bl
    ls = float(np.linalg.norm(sv))
    if ls < 1e-3 or brim_w <= 1.0:
        return None
    span = max(1e-3, float(an.get("brim_span", ls)))
    sc = brim_w / span
    dtheta = math.atan2(r[1], r[0]) - math.atan2(sv[1], sv[0])
    c, sn = math.cos(dtheta) * sc, math.sin(dtheta) * sc
    Rm = np.array([[c, -sn], [sn, c]], dtype=np.float64)
    t = brim_center - Rm @ (0.5 * (bl + br))
    M = np.eye(3, dtype=np.float64)
    M[:2, :2] = Rm
    M[:2, 2] = t
    H, W = shape[:2]
    ah, aw = asset.shape[:2]
    corners = np.array([[0, 0, 1], [aw, 0, 1], [aw, ah, 1], [0, ah, 1]], dtype=np.float64) @ M.T
    pts = corners[:, :2] / corners[:, 2:3]
    pad = int(math.ceil(max(2.0, 2.5 * _outfit.FEATHER_SIGMA))) + 1
    x1 = max(0, int(math.floor(float(pts[:, 0].min()))) - pad)
    y1 = max(0, int(math.floor(float(pts[:, 1].min()))) - pad)
    x2 = min(W, int(math.ceil(float(pts[:, 0].max()))) + pad)
    y2 = min(H, int(math.ceil(float(pts[:, 1].max()))) + pad)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    T = np.array([[1.0, 0.0, -float(x1)], [0.0, 1.0, -float(y1)], [0.0, 0.0, 1.0]], dtype=np.float64)
    M2 = T @ M
    warped = cv2.warpPerspective(asset, M2, (x2 - x1, y2 - y1), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    a = np.ascontiguousarray(warped[..., 3])
    a = cv2.GaussianBlur(a, (0, 0), float(_outfit.FEATHER_SIGMA))
    a = _outfit._apply_protect(a, x1, y1, protect, None, fade=alpha)
    if protect is not None:
        pmask_, pmx0_, pmy0_ = protect
        ax1p, ay1p = max(x1, pmx0_), max(y1, pmy0_)
        ax2p, ay2p = min(x2, pmx0_ + pmask_.shape[1]), min(y2, pmy0_ + pmask_.shape[0])
        if ax2p > ax1p and ay2p > ay1p:
            pm_sub = pmask_[ay1p - pmy0_:ay2p - pmy0_, ax1p - pmx0_:ax2p - pmx0_]
            a[ay1p - y1:ay2p - y1, ax1p - x1:ax2p - x1][pm_sub < 128] = 0
    if int(a.max()) < 2:
        return None
    rgb8 = np.ascontiguousarray(warped[..., :3])
    a_base = np.ascontiguousarray(a)
    # contact shadow (same geometry as outfit._contact_shadow)
    ctr = brim_center + down * (0.045 * hw)
    half_w = 0.42 * hw
    half_t = 0.075 * hw
    pc = np.array([ctr - r * half_w - down * half_t,
                   ctr + r * half_w - down * half_t,
                   ctr + r * half_w + down * half_t,
                   ctr - r * half_w + down * half_t], dtype=np.float64)
    sx1 = max(0, int(math.floor(float(pc[:, 0].min()))) - 3)
    sy1 = max(0, int(math.floor(float(pc[:, 1].min()))) - 3)
    sx2 = min(W, int(math.ceil(float(pc[:, 0].max()))) + 3)
    sy2 = min(H, int(math.ceil(float(pc[:, 1].max()))) + 3)
    sh_mask = None
    if sx2 - sx1 >= 2 and sy2 - sy1 >= 2:
        S = 2
        sm = np.zeros(((sy2 - sy1) * S, (sx2 - sx1) * S), dtype=np.uint8)
        poly = np.round((pc - np.array([sx1, sy1], dtype=np.float64)) * S).astype(np.int32)
        cv2.fillPoly(sm, [poly], 255, cv2.LINE_AA)
        sm = cv2.resize(sm, (sx2 - sx1, sy2 - sy1), interpolation=cv2.INTER_AREA)
        sm = cv2.GaussianBlur(sm, (0, 0), max(1.2, 0.038 * hw))
        sm = _outfit._apply_protect(sm, sx1, sy1, protect)
        if protect is not None:
            pmask_, pmx0_, pmy0_ = protect
            ax1p, ay1p = max(sx1, pmx0_), max(sy1, pmy0_)
            ax2p, ay2p = min(sx2, pmx0_ + pmask_.shape[1]), min(sy2, pmy0_ + pmask_.shape[0])
            if ax2p > ax1p and ay2p > ay1p:
                pm_sub = pmask_[ay1p - pmy0_:ay2p - pmy0_, ax1p - pmx0_:ax2p - pmx0_]
                sm[ay1p - sy1:ay2p - sy1, ax1p - sx1:ax2p - sx1][pm_sub < 128] = 0
        sh_mask = sm
    return (sh_mask, sx1, sy1, x1, y1, x2, y2, rgb8, a_base)


class FittedRenderer:
    def __init__(self, workers=2):
        self.workers = int(workers)
        self.engine = _recolor.RecolorRenderer(workers=self.workers)
        self._noise_cache = None
        self._noise_t = None
        self._noise_shape = None

    def close(self):
        self.engine.close()

    def draw_frame(self, img, people, scale=1.0, now=None, stats=None, src_img=None, src_scale=None):
        now = time.perf_counter() if now is None else float(now)
        if (self._noise_cache is None or self._noise_shape != img.shape
                or self._noise_t is None or now - self._noise_t > _recolor.NOISE_CACHE_S
                or now < self._noise_t):
            self._noise_cache = _recolor._frame_noise(img)
            self._noise_t = now
            self._noise_shape = img.shape
        noise = self._noise_cache
        out = {"seg_ms": 0.0, "seg_n": 0, "recolor_ms": 0.0}
        self.engine._people_hint = max(1, len(people))
        for person in people:
            r = self.draw_person(img, person, scale=scale, now=now, noise=noise,
                                 src_img=src_img, src_scale=src_scale)
            if r:
                out["seg_ms"] += r["seg_ms"]
                out["seg_n"] += r["seg_n"]
                out["recolor_ms"] += r["recolor_ms"]
        if stats is not None:
            stats.append(out)
        return out

    # ------------------------------------------------------------------ person
    def draw_person(self, img, person, scale=1.0, now=None, noise=None, src_img=None, src_scale=None):
        if now is None:
            now = time.perf_counter()
        now = float(now)
        sx, sy = _outfit._scales(scale)
        kp = np.asarray(person.keypoints, dtype=np.float32) * np.array([sx, sy], dtype=np.float32)
        sc = np.asarray(person.scores, dtype=np.float32)
        st = getattr(person, "outfit_state", None)
        if not isinstance(st, _outfit._OutfitState):
            st = _outfit._OutfitState()
            person.outfit_state = st
        dt = _outfit.FIRST_DT if st.t_last is None else min(max(now - st.t_last, 0.0), 0.5)
        st.t_last = now
        obs = _outfit._extract_and_smooth(kp, sc, person, st, sx, sy, dt)
        raw_head = _outfit._head_info(kp, sc, person, sx, sy,
                                      body_up=st.params.get("body_up"),
                                      body_right=st.params.get("body_right"))
        face = _outfit._face_ellipse(kp, sc, raw_head,
                                     body_up=st.params.get("body_up"),
                                     body_right=st.params.get("body_right"))
        protect = _outfit._face_protect(img.shape, face)
        pose_gate = bool(st.params.get("pose_gate", False))
        non_upright = bool(st.params.get("non_upright", False))
        conf_thr = _outfit.GATE_CONF if pose_gate else _outfit.SCORE_MIN
        face_conf = any(float(sc[i]) > conf_thr for i in range(min(5, len(sc))))
        head_sh_conf = (len(sc) > 6 and float(sc[5]) > conf_thr and float(sc[6]) > conf_thr)
        head_present = obs["head_present"] and (not pose_gate or face_conf or (st.head_fallback and head_sh_conf))
        alpha_head = _outfit._touch_part_gated(st.part("head"), head_present, now, dt, quick_fade=pose_gate)
        st.last_head_alpha = alpha_head
        torso_conf = ((float(sc[5]) > conf_thr and float(sc[6]) > conf_thr
                       and float(sc[11]) > conf_thr and float(sc[12]) > conf_thr)
                      if pose_gate else True)
        torso_present = obs["torso_present"] and torso_conf
        alpha_torso = _outfit._touch_part_gated(st.part("torso"), torso_present, now, dt, quick_fade=pose_gate)

        fs = getattr(person, "fit_state", None)
        if not isinstance(fs, _recolor.RecolorState):
            fs = _recolor.RecolorState()
            fs.seed = 1009 * int(getattr(person, "track_id", 0)) + 17
            fs.seg_phase = int(getattr(person, "track_id", 0)) % _recolor.SEG_FRAME_STRIDE
            fs.track_id = int(getattr(person, "track_id", 0))
            fs.debug = {}
            ps = getattr(person, "fit_prof", None)
            if ps is None:
                ps = {}
                person.fit_prof = ps
            fs.fit_prof = ps
            fs.fit_cache = None
            fs.render_cache = None
            fs.hat_cache = None
            fs.sil_gate_ver = None
            fs.kp_smooth = None
            fs.kp_rel_smooth = None
            fs.kp_prev = None
            fs.last_skin_roi = None
            fs.limb_hold = {}
            person.fit_state = fs
        fs.frame_idx += 1
        fs.debug = {}
        fs.gated_silhouette = False
        fs.hat_head = None
        fs.now = float(now)
        self.engine._accept_pending(fs, now)
        # temporal smoothing of keypoint geometry: the absolute motion follows
        # the raw torso anchor (so masks and limb axes translate together), only
        # the keypoints relative to that anchor are smoothed against jitter.
        tpts = [kp[i] for i in (5, 6, 11, 12) if i < len(kp) and float(sc[i]) > _outfit.SCORE_MIN]
        if tpts:
            ac = np.mean(np.asarray(tpts, dtype=np.float32), axis=0)
        else:
            ac = 0.5 * (np.asarray(st.params.get("sh_mid", [0, 0]), dtype=np.float32)
                        + np.asarray(st.params.get("hip_mid", [0, 0]), dtype=np.float32))
        fs.anchor_now = (float(ac[0]), float(ac[1]))
        rel_kp = kp - ac[None, :]
        if getattr(fs, "kp_rel_smooth", None) is None or fs.kp_rel_smooth.shape != kp.shape:
            fs.kp_rel_smooth = rel_kp.copy()
        else:
            a_rel = float(np.clip(1.0 - 0.5 ** (max(dt, 1e-4) / 0.45), 0.03, 0.35))
            fs.kp_rel_smooth = fs.kp_rel_smooth + (rel_kp - fs.kp_rel_smooth) * a_rel
        fs.kp_prev = kp.copy()
        kp_s = ac[None, :] + fs.kp_rel_smooth
        fs.kp_smooth = kp_s
        frame = _recolor._torso_frame(st.params)
        seg_ms = seg_n = 0.0
        if frame is None:
            if alpha_head > 0.004:
                _outfit._draw_hat(img, _outfit._head_from_state(st), fs.seed + 3,
                                  protect=protect, alpha=alpha_head)
            return {"seg_ms": 0.0, "seg_n": 0, "recolor_ms": 0.0}
        # Back-view classification with the same hysteresis as recolor.py.
        raw_back = 1.0 if _recolor._is_back_view(kp, sc, frame, float(frame["sw"])) else 0.0
        if fs.back_ema is None:
            fs.back_ema = raw_back
        else:
            fs.back_ema += 0.15 * (raw_back - fs.back_ema)
        back_view = bool(fs.back_ema >= 0.5)
        fs.back_view = back_view
        F = _recolor._grid_affine(frame["hip_mid"], frame["right_vec"], frame["up_vec"])
        seg_ms, seg_n = self.engine.segment_person(
            fs, person, frame, F, img, kp, sc, sx, sy, now,
            src_img=src_img, src_scale=src_scale)
        bbox_kp = _recolor._keypoint_bbox(kp_s, sc, person, sx, sy)
        if max(bbox_kp[2] - bbox_kp[0], bbox_kp[3] - bbox_kp[1]) < _recolor.MIN_PERSON_SIZE:
            return {"seg_ms": seg_ms, "seg_n": seg_n, "recolor_ms": 0.0}
        t0 = time.perf_counter()
        if fs.grid is None:
            # No mask has ever been seen for this track: old fixed-ratio
            # sticker rendering is the only allowed fallback (no scarf, no
            # guessed leg/boot sticks, back-view jacket when facing away).
            if alpha_torso > 0.004 or alpha_head > 0.004:
                _outfit.draw_outfit(img, person, scale=scale, now=now,
                                    draw_scarf=False, draw_legs=False,
                                    back_view=back_view)
            return {"seg_ms": seg_ms, "seg_n": seg_n,
                    "recolor_ms": (time.perf_counter() - t0) * 1000.0}
        if alpha_torso > 0.004:
            conf_limb = _outfit.GATE_CONF if pose_gate else 0.30
            rmeta = None
            if (not DEBUG_FIT) and alpha_torso > 0.98:
                if self._cache_ok(fs.render_cache, fs, frame, kp_s, sc, pose_gate, non_upright, conf_limb, back_view):
                    rmeta = fs.render_cache["meta"]
                if rmeta is not None and self._try_cached_render(img, person, fs, frame, F, kp_s, sc, sx, sy, protect):
                    head = fs.hat_head
                    if head is None and alpha_head > 0.0:
                        head = _outfit._head_from_state(st)
                    if head is not None and alpha_head > 0.004:
                        _draw_hat_fit(img, fs, head, fs.seed + 3, protect, alpha_head)
                    return {"seg_ms": seg_ms, "seg_n": seg_n,
                            "recolor_ms": (time.perf_counter() - t0) * 1000.0}
            if rmeta is None and (not DEBUG_FIT) and alpha_torso > 0.98:
                rmeta = self._cache_meta(fs, frame, kp_s, sc, pose_gate, non_upright, conf_limb, back_view)
            self._render_fitted(img, person, fs, frame, F, st, kp_s, sc, sx, sy, protect, face,
                                src_img, dt, noise, pose_gate, non_upright, alpha_torso,
                                render_key=rmeta, back_view=back_view)
        # hat unchanged (old sticker hat with the same body-frame protection)
        head = fs.hat_head
        if head is None and alpha_head > 0.0:
            head = _outfit._head_from_state(st)
        if head is not None and alpha_head > 0.004:
            _draw_hat_fit(img, fs, head, fs.seed + 3, protect, alpha_head)
        return {"seg_ms": seg_ms, "seg_n": seg_n,
                "recolor_ms": (time.perf_counter() - t0) * 1000.0}

    def _clip_from_masks(self, sil8, pack, prot_roi, sw):
        sil_clean = (sil8 > 127)
        return sil_clean

    def _build_clip(self, sil_clean, pack, prot_roi, sw, dil8_cached, fs):
        """Safety clip mask (silhouette dilated 3% sw, minus skin/hair/face-protect)."""
        r_clip = max(2, int(round(CLIP_DILATE_FRAC * sw)))
        if dil8_cached is not None:
            sil_dil = dil8_cached
        else:
            ker_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_clip + 1, 2 * r_clip + 1))
            sil_dil = cv2.dilate(sil_clean.astype(np.uint8), ker_c) * 255
            fcc = fs.fit_cache
            if fcc is not None and fcc.get("ver") == fs.seg_version:
                fcc["dil"] = sil_dil
        skin_b = pack[..., 1] > 127
        hair_b = pack[..., 2] > 127
        clip_u8 = sil_dil.copy()
        clip_u8[skin_b | hair_b] = 0
        clip_u8 = cv2.multiply(clip_u8, prot_roi, scale=1.0 / 255.0)
        clip_u8[prot_roi < 128] = 0
        if skin_b.any():
            skin_d = cv2.dilate(skin_b.astype(np.uint8), np.ones((3, 3), np.uint8))
            clip_u8[skin_d > 0] = 0
        return clip_u8, (sil_dil > 0)

    @staticmethod
    def _cache_meta(fs, frame, kp, sc, pose_gate, non_upright, conf_limb, back_view=False):
        hip_mid = np.asarray(frame["hip_mid"], dtype=np.float32)
        sh_mid = np.asarray(frame["sh_mid"], dtype=np.float32)
        return {
            "ver": fs.seg_version,
            "kp_rel": (np.asarray(kp, dtype=np.float32) - hip_mid[None, :]),
            "active": (np.asarray(sc, dtype=np.float32) > conf_limb),
            "hi": (np.asarray(sc, dtype=np.float32) > 0.55),
            "hd": (sh_mid - hip_mid).astype(np.float32),
            "up": np.asarray(frame["up_n"], dtype=np.float32),
            "right": np.asarray(frame["right_n"], dtype=np.float32),
            "sw": float(frame["sw"]),
            "up_len": float(frame.get("up_len", 0.0)),
            "hip_w": float(frame.get("hip_w", 0.0)),
            "pose_gate": bool(pose_gate),
            "non_upright": bool(non_upright),
            "back_view": bool(back_view),
        }

    @staticmethod
    def _cache_ok(rc, fs, frame, kp, sc, pose_gate, non_upright, conf_limb, back_view=False):
        if rc is None or rc.get("meta") is None:
            return False
        m = rc["meta"]
        if m["ver"] != fs.seg_version:
            return False
        if (m["pose_gate"] != bool(pose_gate) or m["non_upright"] != bool(non_upright)
                or m.get("back_view") != bool(back_view)):
            return False
        sc_a = np.asarray(sc, dtype=np.float32)
        if sc_a.shape != m["active"].shape:
            return False
        both = (sc_a > 0.55) & m.get("hi", (sc_a > 0.55))
        hip_mid = np.asarray(frame["hip_mid"], dtype=np.float32)
        sh_mid = np.asarray(frame["sh_mid"], dtype=np.float32)
        kp_rel = np.asarray(kp, dtype=np.float32) - hip_mid[None, :]
        if both.any() and float(np.abs(kp_rel[both] - m["kp_rel"][both]).max()) > 3.5:
            return False
        if float(np.abs((sh_mid - hip_mid) - m["hd"]).max()) > 3.0:
            return False
        up = np.asarray(frame["up_n"], dtype=np.float32)
        right = np.asarray(frame["right_n"], dtype=np.float32)
        if float(np.dot(up, m["up"])) < 0.9995 or float(np.dot(right, m["right"])) < 0.9995:
            return False
        if abs(float(frame["sw"]) - m["sw"]) > 0.04 * max(m["sw"], 1.0):
            return False
        if abs(float(frame.get("up_len", 0.0)) - m["up_len"]) > 0.04 * max(m["up_len"], 1.0):
            return False
        if abs(float(frame.get("hip_w", 0.0)) - m["hip_w"]) > 0.05 * max(m["hip_w"], 1.0):
            return False
        return True

    def _try_cached_render(self, img, person, fs, frame, F, kp, sc, sx, sy, protect, key=None):
        """Fast cached render: the last fully clipped ROI layer (final RGB +
        drawn mask, stored in frame coordinates) is copied at the anchor shift.
        No guided filter, clip rebuild or per-piece compositing on these frames."""
        rc = fs.render_cache
        if rc is None or "layer_mask" not in rc:
            return False
        anc = getattr(fs, "anchor_now", None)
        if anc is None:
            anc = (float(frame["hip_mid"][0]), float(frame["hip_mid"][1]))
        dx = int(round(float(anc[0]) - float(rc["anchor"][0])))
        dy = int(round(float(anc[1]) - float(rc["anchor"][1])))
        sw = float(frame["sw"])
        lim = max(3, int(round(0.04 * max(sw, 1.0))))
        if abs(dx) > lim or abs(dy) > lim:
            return False
        H, W = img.shape[:2]
        x0 = int(rc["x0"]) + dx
        y0 = int(rc["y0"]) + dy
        work = rc["work"]
        mask = rc["layer_mask"]
        h, w = mask.shape
        sx0 = max(0, -x0)
        sy0 = max(0, -y0)
        sx1 = min(w, W - x0)
        sy1 = min(h, H - y0)
        if sx1 <= sx0 or sy1 <= sy0:
            return False
        dst = img[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1]
        cv2.copyTo(work[sy0:sy1, sx0:sx1], mask[sy0:sy1, sx0:sx1], dst)
        sr = rc.get("skin_roi")
        if sr is not None:
            fs.last_skin_roi = (sr[0] + dx, sr[1] + dy, sr[2])
        return True

    # ------------------------------------------------------------------ masks
    def _roi_masks(self, img, person, fs, frame, F, kp, sc, sx, sy, protect, src_img):
        """Silhouette/clothes/skin/face/hair masks in the padded keypoint ROI.
        Guided-filtered on new segmentation, shifted/reused in between."""
        H, W = img.shape[:2]
        sw = float(frame["sw"])
        # robust bbox from all sufficiently-scored keypoints (low threshold so
        # intermittent low-confidence limbs/head do not make the ROI jump);
        # bounds grow immediately and shrink slowly so jitter cannot pump them.
        good = sc > 0.12
        if int(good.sum()) >= 2:
            pts = np.asarray(kp, dtype=np.float32)[good]
            kx1, ky1 = float(pts[:, 0].min()), float(pts[:, 1].min())
            kx2, ky2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        else:
            kx1, ky1, kx2, ky2 = _recolor._keypoint_bbox(kp, sc, person, sx, sy)
        pad = 0.18 * max(kx2 - kx1, ky2 - ky1) + 14.0
        raw = (max(0.0, kx1 - pad), max(0.0, ky1 - pad),
               min(float(W), kx2 + pad), min(float(H), ky2 + pad))
        rb = getattr(fs, "fit_roi", None)
        if rb is None:
            ext = 10.0
            rb = [max(0.0, raw[0] - ext), max(0.0, raw[1] - ext),
                  min(float(W), raw[2] + ext), min(float(H), raw[3] + ext)]
        else:
            if raw[0] < rb[0]:
                rb[0] = max(0.0, raw[0] - 10.0)
            if raw[1] < rb[1]:
                rb[1] = max(0.0, raw[1] - 10.0)
            if raw[2] > rb[2]:
                rb[2] = min(float(W), raw[2] + 10.0)
            if raw[3] > rb[3]:
                rb[3] = min(float(H), raw[3] + 10.0)
            slack = 26.0
            coll = 0.6
            if raw[0] > rb[0] + slack:
                rb[0] += coll
            if raw[1] > rb[1] + slack:
                rb[1] += coll
            if raw[2] < rb[2] - slack:
                rb[2] -= coll
            if raw[3] < rb[3] - slack:
                rb[3] -= coll
        fs.fit_roi = rb
        rx0 = int(math.floor(rb[0]))
        ry0 = int(math.floor(rb[1]))
        rx1 = int(math.ceil(rb[2]))
        ry1 = int(math.ceil(rb[3]))
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw < 8 or rh < 8:
            return None
        fc = fs.fit_cache
        if (fc is not None and fc["ver"] == fs.seg_version
                and abs(fc["sw"] - sw) <= 0.10 * max(sw, 1.0)):
            anc = getattr(fs, "anchor_now", None)
            if anc is None:
                anc = (float(frame["hip_mid"][0]), float(frame["hip_mid"][1]))
            anchor = (anc[0] - rx0, anc[1] - ry0)
            if fc.get("anchor") is None:
                fc["anchor"] = anchor
            d_ax = anchor[0] - fc["anchor"][0]
            d_ay = anchor[1] - fc["anchor"][1]
            lim = max(12, int(round(0.20 * sw)))
            if abs(d_ax) <= lim and abs(d_ay) <= lim:
                if abs(d_ax) < 0.25 and abs(d_ay) < 0.25 and fc.get("rw") == rw and fc.get("rh") == rh:
                    clean8 = fc.get("clean")
                    dil8 = fc.get("dil")
                    sil8 = fc["sil"] if clean8 is None else None
                    return rx0, ry0, rw, rh, sil8, fc["pack"], clean8, dil8
                M = np.float32([[1.0, 0.0, d_ax], [0.0, 1.0, d_ay]])
                pack = cv2.warpAffine(fc["pack"], M, (rw, rh), flags=cv2.INTER_NEAREST,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                clean8 = None
                dil8 = None
                sil8 = None
                if fc.get("clean") is not None:
                    clean8 = cv2.warpAffine(fc["clean"], M, (rw, rh), flags=cv2.INTER_NEAREST,
                                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    if fc.get("dil") is not None:
                        dil8 = cv2.warpAffine(fc["dil"], M, (rw, rh), flags=cv2.INTER_NEAREST,
                                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                else:
                    sil8 = cv2.warpAffine(fc["sil"], M, (rw, rh), flags=cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                return rx0, ry0, rw, rh, sil8, pack, clean8, dil8
        # ---- fresh warp + guided filter
        F_roi = F.copy()
        F_roi[:, 2] -= np.array([rx0, ry0], dtype=np.float64)
        probs = cv2.warpAffine(fs.grid, F_roi, (rw, rh), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        # Person silhouette = hair + body-skin + face-skin + clothes.  Class 1
        # ("others": chairs, couches, desks, jars) is excluded so silhouette
        # measurements clip to the real person, never the furniture.
        sil_p = np.clip(probs[..., 0] + probs[..., 2] + probs[..., 3] + probs[..., 4],
                        0.0, 1.0).astype(np.float32)
        cl_p = np.clip(probs[..., 0], 0.0, 1.0).astype(np.float32)
        skin_p = probs[..., 2]
        hair_p = probs[..., 3]
        face_p = probs[..., 4]
        try:
            if src_img is not None and src_img is not img:
                sh_, sw_ = src_img.shape[:2]
                rxs = sw_ / max(1.0, float(W))
                rys = sh_ / max(1.0, float(H))
                sx0 = max(0, int(math.floor(rx0 * rxs)))
                sy0 = max(0, int(math.floor(ry0 * rys)))
                sx1 = min(sw_, int(math.ceil((rx0 + rw) * rxs)))
                sy1 = min(sh_, int(math.ceil((ry0 + rh) * rys)))
                if sx1 - sx0 >= 2 and sy1 - sy0 >= 2:
                    g = src_img[sy0:sy1, sx0:sx1]
                    if g.shape[1] != rw or g.shape[0] != rh:
                        interp = cv2.INTER_AREA if (sx1 - sx0) > rw else cv2.INTER_LINEAR
                        g = cv2.resize(g, (rw, rh), interpolation=interp)
                    guide = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
                else:
                    guide = cv2.cvtColor(img[ry0:ry0 + rh, rx0:rx0 + rw], cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
            else:
                guide = cv2.cvtColor(img[ry0:ry0 + rh, rx0:rx0 + rw], cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
            sil_p = _recolor._guided_filter_prob(guide, sil_p,
                                                 _recolor.MASK_GUIDE_RADIUS, _recolor.MASK_GUIDE_EPS)
            cl_p = _recolor._guided_filter_prob(guide, cl_p,
                                                _recolor.MASK_GUIDE_RADIUS, _recolor.MASK_GUIDE_EPS)
        except Exception:
            pass
        sil8 = np.clip(sil_p * 255.0 + 0.5, 0, 255).astype(np.uint8)
        pack = np.zeros((rh, rw, 4), dtype=np.uint8)
        pack[..., 0] = (cl_p > _recolor.CLOTHES_THR).astype(np.uint8) * 255
        pack[..., 1] = ((skin_p > 0.45) | (face_p > 0.45)).astype(np.uint8) * 255
        pack[..., 2] = (hair_p > 0.45).astype(np.uint8) * 255
        pack[..., 3] = (face_p > 0.45).astype(np.uint8) * 255
        anc = getattr(fs, "anchor_now", None)
        if anc is None:
            anc = (float(frame["hip_mid"][0]), float(frame["hip_mid"][1]))
        fs.fit_cache = {"ver": fs.seg_version, "rx0": rx0, "ry0": ry0, "rw": rw, "rh": rh,
                        "sw": sw, "sil": sil8, "pack": pack,
                        "clean": None, "dil": None,
                        "anchor": (anc[0] - rx0, anc[1] - ry0)}
        return rx0, ry0, rw, rh, sil8, pack, None, None

    # ------------------------------------------------------------------ render
    def _render_fitted(self, img, person, fs, frame, F, st, kp, sc, sx, sy, protect, face,
                       src_img, dt, noise, pose_gate, non_upright, alpha_torso, render_key=None,
                       back_view=False):
        H_img, W_img = img.shape[:2]
        if (not DEBUG_FIT) and getattr(fs, "sil_gate_ver", None) == fs.seg_version:
            fs.gated_silhouette = True
            fs.debug = {"gated_silhouette": True}
            return
        res = self._roi_masks(img, person, fs, frame, F, kp, sc, sx, sy, protect, src_img)
        if res is None:
            fs.gated_silhouette = True
            fs.sil_gate_ver = fs.seg_version
            fs.debug = {"gated_silhouette": True}
            return
        rx0, ry0, rw, rh, sil8, pack, clean8_cached, dil8_cached = res
        fs.last_skin_roi = (rx0, ry0, pack[..., 1])
        sw = float(frame["sw"])
        hip_mid = np.asarray(frame["hip_mid"], dtype=np.float32)
        sh_mid = np.asarray(frame["sh_mid"], dtype=np.float32)
        right_n = np.asarray(frame["right_n"], dtype=np.float32)
        up_n = np.asarray(frame["up_n"], dtype=np.float32)
        up_vec = np.asarray(frame["up_vec"], dtype=np.float32)
        up_len = float(frame.get("up_len", float(np.hypot(up_vec[0], up_vec[1]))))
        if up_len < 2.0:
            up_len = max(1.3 * sw, 4.0)
        kp_roi = np.asarray(kp, dtype=np.float32) - np.array([rx0, ry0], dtype=np.float32)
        conf_limb = _outfit.GATE_CONF if pose_gate else 0.30

        # ---- basic masks
        clothes_b = pack[..., 0] > 127
        skin_b = pack[..., 1] > 127
        hair_b = pack[..., 2] > 127
        face_b = pack[..., 3] > 127
        _ = None
        prot_roi = np.full((rh, rw), 255, dtype=np.uint8)
        protect_on = False
        if protect is not None:
            pmask, mx0, my0 = protect
            pmh, pmw = pmask.shape
            ax1, ay1 = max(rx0, mx0), max(ry0, my0)
            ax2, ay2 = min(rx0 + rw, mx0 + pmw), min(ry0 + rh, my0 + pmh)
            if ax2 > ax1 and ay2 > ay1:
                prot_roi[ay1 - ry0:ay2 - ry0, ax1 - rx0:ax2 - rx0] = (
                    pmask[ay1 - my0:ay2 - my0, ax1 - mx0:ax2 - mx0])
                protect_on = True
        if not protect_on:
            prot_roi[:] = 255

        # ---- clean silhouette: body skeleton capsules + single component attached to torso
        sil_min_px = max(MIN_SIL_PX, int(round(SIL_MIN_RATIO * sw * max(up_len, 1.0))))
        if clean8_cached is not None:
            sil_clean = clean8_cached > 127
            sil_px = int(sil_clean.sum())
            if sil_px < sil_min_px:
                fs.gated_silhouette = True
                fs.sil_gate_ver = fs.seg_version
                fs.debug = {"gated_silhouette": True, "sil_px": sil_px, "sil_min": sil_min_px}
                return
            fs.gated_silhouette = False
        else:
            sil_mask = sil8 > 127
            good_idx = [i for i in range(min(17, len(sc))) if float(sc[i]) > conf_limb]
            body_u8 = np.zeros((rh, rw), dtype=np.uint8)
            if len(good_idx) >= 3:
                def _roi_pt(pt):
                    return int(round(float(pt[0]) - rx0)), int(round(float(pt[1]) - ry0))
                cv2.line(body_u8, _roi_pt(hip_mid), _roi_pt(sh_mid), 255,
                         max(5, int(round(1.15 * sw))), cv2.LINE_8)
                if len(kp) > 6 and float(sc[5]) > conf_limb and float(sc[6]) > conf_limb:
                    cv2.line(body_u8, _roi_pt(kp[5]), _roi_pt(kp[6]), 255,
                             max(5, int(round(0.60 * sw))), cv2.LINE_8)
                face_pts = [kp[i] for i in range(5) if float(sc[i]) > conf_limb]
                if face_pts:
                    fc_ = np.mean(np.asarray(face_pts, dtype=np.float32), axis=0)
                    cv2.circle(body_u8, _roi_pt(fc_), max(6, int(round(0.62 * sw))), 255, -1)
                elif float(sc[5]) > conf_limb or float(sc[6]) > conf_limb:
                    up_r = np.asarray(frame["up_n"], dtype=np.float32)
                    hc = sh_mid + up_r * (0.75 * sw)
                    cv2.circle(body_u8, _roi_pt(hc), max(6, int(round(0.55 * sw))), 255, -1)
                for si, ei, wi in ((5, 7, 9), (6, 8, 10)):
                    if float(sc[si]) > conf_limb:
                        p0 = _roi_pt(kp[si])
                        if float(sc[ei]) > conf_limb:
                            cv2.line(body_u8, p0, _roi_pt(kp[ei]), 255,
                                     max(5, int(round(0.52 * sw))), cv2.LINE_8)
                            p0 = _roi_pt(kp[ei])
                            if float(sc[wi]) > conf_limb:
                                cv2.line(body_u8, p0, _roi_pt(kp[wi]), 255,
                                         max(5, int(round(0.46 * sw))), cv2.LINE_8)
                        elif float(sc[wi]) > conf_limb:
                            cv2.line(body_u8, p0, _roi_pt(kp[wi]), 255,
                                     max(5, int(round(0.48 * sw))), cv2.LINE_8)
                down_n0 = -np.asarray(frame["up_n"], dtype=np.float32)
                for hi, ki, ai in ((11, 13, 15), (12, 14, 16)):
                    if float(sc[hi]) > conf_limb:
                        p0 = np.asarray(kp[hi], dtype=np.float32)
                        p1 = (np.asarray(kp[ki], dtype=np.float32) if float(sc[ki]) > conf_limb
                              else p0 + down_n0 * (0.44 * up_len))
                        cv2.line(body_u8, _roi_pt(p0), _roi_pt(p1), 255,
                                 max(5, int(round(0.56 * sw))), cv2.LINE_8)
                        p2 = (np.asarray(kp[ai], dtype=np.float32) if float(sc[ai]) > conf_limb
                              else p1 + down_n0 * (0.42 * up_len))
                        cv2.line(body_u8, _roi_pt(p1), _roi_pt(p2), 255,
                                 max(5, int(round(0.50 * sw))), cv2.LINE_8)
            else:
                body_u8[:] = 255
            s8 = (sil_mask & (body_u8 > 0)).astype(np.uint8)
            k_sz = max(3, min(7, int(round(0.010 * sw)) | 1))
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
            s8 = cv2.morphologyEx(s8, cv2.MORPH_CLOSE, ker)
            n_lab, labels = cv2.connectedComponents(s8, connectivity=8)
            if n_lab <= 1:
                fs.gated_silhouette = True
                fs.sil_gate_ver = fs.seg_version
                fs.debug = {"gated_silhouette": True}
                return
            counts = np.bincount(labels.ravel())
            counts[0] = 0
            r_att = max(2, int(round(0.06 * sw)))
            hits = np.zeros(n_lab, dtype=bool)
            for pt in (sh_mid, hip_mid, 0.5 * (sh_mid + hip_mid), kp[5], kp[6], kp[11], kp[12]):
                ix = int(round(float(pt[0]) - rx0))
                iy = int(round(float(pt[1]) - ry0))
                x0w, x1w = max(0, ix - r_att), min(rw, ix + r_att + 1)
                y0w, y1w = max(0, iy - r_att), min(rh, iy + r_att + 1)
                if x1w > x0w and y1w > y0w:
                    lb = labels[y0w:y1w, x0w:x1w]
                    lb = lb[lb > 0]
                    if lb.size:
                        hits[np.unique(lb)] = True
            cand = np.nonzero(hits)[0]
            best_lab = int(cand[int(np.argmax(counts[cand]))]) if cand.size else int(np.argmax(counts))
            sil_clean = labels == best_lab
            sil_px = int(sil_clean.sum())
            if sil_px < sil_min_px:
                fs.gated_silhouette = True
                fs.sil_gate_ver = fs.seg_version
                fs.debug = {"gated_silhouette": True, "sil_px": sil_px, "sil_min": sil_min_px}
                return
            fs.gated_silhouette = False
            fs.sil_gate_ver = None
            fc_cur = fs.fit_cache
            if fc_cur is not None and fc_cur.get("ver") == fs.seg_version:
                fc_cur["clean"] = sil_clean.astype(np.uint8) * 255

        # ---- clip mask: silhouette dilated by 3% sw, minus skin/hair, face-protect
        r_clip = max(2, int(round(CLIP_DILATE_FRAC * sw)))
        if dil8_cached is not None:
            sil_dil = dil8_cached
        else:
            ker_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_clip + 1, 2 * r_clip + 1))
            sil_dil = cv2.dilate(sil_clean.astype(np.uint8), ker_c) * 255
            fcc = fs.fit_cache
            if fcc is not None and fcc.get("ver") == fs.seg_version:
                fcc["dil"] = sil_dil
        clip_u8 = sil_dil.copy()
        block = skin_b | hair_b
        clip_u8[block] = 0
        clip_u8 = cv2.multiply(clip_u8, prot_roi, scale=1.0 / 255.0)
        clip_u8[prot_roi < 128] = 0
        # skin blocking slightly dilated (1px) so piece anti-alias never touches skin
        if skin_b.any():
            skin_d = cv2.dilate(skin_b.astype(np.uint8), np.ones((3, 3), np.uint8))
            clip_u8[skin_d > 0] = 0
        if DEBUG_FIT:
            sil_dil_b = sil_dil > 0

        # ---- body-frame coordinates
        xs_abs = np.arange(rx0, rx0 + rw, dtype=np.float32) + 0.5
        ys_abs = np.arange(ry0, ry0 + rh, dtype=np.float32) + 0.5
        dxh = xs_abs - float(hip_mid[0])
        dyh = ys_abs - float(hip_mid[1])
        u_grid = ((dxh * float(right_n[0]))[None, :] + (dyh * float(right_n[1]))[:, None]).astype(np.float32)
        v_grid = ((dxh * float(up_n[0]))[None, :] + (dyh * float(up_n[1]))[:, None]).astype(np.float32)

        elig = sil_clean & ~skin_b & ~hair_b & (prot_roi > 127)
        v_split = 0.03 * up_len

        # ---- arm chains
        arm_defs = (("armL", 5, 7, 9, True), ("armR", 6, 8, 10, False))
        arm_masks = {}
        arm_profiles = {}
        arm_masks_assign = np.zeros((rh, rw), dtype=bool)
        now_t = float(getattr(fs, "now", 0.0))
        def _hold_ok(key, present):
            if present:
                fs.limb_hold[key] = now_t
                return True
            ts_last = fs.limb_hold.get(key)
            return ts_last is not None and (now_t - ts_last) <= 0.9
        for name, si, ei, wi, mirror in arm_defs:
            S = kp_roi[si]
            E = kp_roi[ei]
            Wp = kp_roi[wi]
            s_ok = _hold_ok(name + "_up", float(sc[si]) > conf_limb and float(sc[ei]) > conf_limb)
            e_ok = _hold_ok(name + "_fore", float(sc[ei]) > conf_limb and float(sc[wi]) > conf_limb)
            if not (s_ok or e_ok):
                continue
            if s_ok and e_ok:
                seg_pts = [(S, E), (E, Wp)]
                seg_names = ("upper", "fore")
            elif s_ok:
                seg_pts = [(S, E)]
                seg_names = ("upper",)
            else:
                seg_pts = [(E, Wp)]
                seg_names = ("fore",)
            Ltot, segs = _chain_info(seg_pts)
            if Ltot < 4.0:
                continue
            r_max = max(8.0, 0.20 * sw)
            qc, ww = _measure_chain(sil_clean, segs, Ltot, r_max, symmetric=True)
            if ww is None:
                continue
            wmax = 0.28 * sw
            ww = np.clip(ww, max(2.0, 0.05 * sw), wmax)
            qc = np.clip(qc, -0.16 * sw, 0.16 * sw)
            # corridor mask for region assignment
            corr = np.zeros((rh, rw), dtype=np.uint8)
            r_seg = float(np.clip(0.55 * float(np.median(ww)) + 2.0, 0.08 * sw, 0.21 * sw))
            for k_seg, ((a, b), sname) in enumerate(zip(seg_pts, seg_names)):
                pa = np.asarray(a, dtype=np.float32)
                pb = np.asarray(b, dtype=np.float32)
                if sname == "upper" and k_seg == 0:
                    pa = pa + (pb - pa) * 0.08
                cv2.line(corr, (int(round(pa[0])), int(round(pa[1]))),
                         (int(round(pb[0])), int(round(pb[1]))), 255,
                         max(3, int(round(2.0 * r_seg))), cv2.LINE_8)
                cv2.circle(corr, (int(round(pb[0])), int(round(pb[1]))), max(1, int(round(r_seg))), 255, -1)
            arm_sil = sil_clean & (corr > 0)
            arm_elig = elig & (corr > 0)
            if int(arm_sil.sum()) < 20:
                continue
            arm_masks_assign |= arm_elig
            arm_masks[name] = {"mask": arm_elig, "sil": arm_sil, "mirror": mirror,
                               "seg_pts": seg_pts, "seg_names": seg_names,
                               "Ltot": Ltot, "segs": segs, "qc": qc, "ww": ww}

        # ---- leg chains
        leg_defs = (("legR", 12, 14, 16, False), ("legL", 11, 13, 15, True))
        leg_chains = []
        down_n = -up_n
        hip_w = float(frame.get("hip_w", 0.85 * sw))
        leg_probe_region = elig & ~arm_masks_assign & (v_grid < v_split)
        have_legs = int(leg_probe_region.sum()) >= max(40, int(0.0015 * rw * rh))
        leg_present = {}
        for name, hi, ki, ai, mirror in leg_defs:
            # A leg piece needs confident hip AND knee AND ankle keypoints; no
            # extrapolated/hold-over joints, so hidden legs never get sticks.
            leg_present[name] = (
                float(sc[hi]) > LEG_KP_CONF
                and float(sc[ki]) > LEG_KP_CONF
                and float(sc[ai]) > LEG_KP_CONF
            )
        for name, hi, ki, ai, mirror in (leg_defs if have_legs else ()):
            if not leg_present.get(name, False):
                continue
            Hp = kp_roi[hi]
            Kp = kp_roi[ki]
            Ap = kp_roi[ai]
            # sanity: if keypoint leg direction is wildly inconsistent fall back to body down
            d_k = Kp - Hp
            if float(np.dot(d_k, down_n)) < 0.05 * up_len:
                Kp = Hp + down_n * max(0.35 * up_len, float(np.hypot(d_k[0], d_k[1])))
            if float(np.dot(Ap - Kp, down_n)) < 0.05 * up_len:
                Ap = Kp + down_n * max(0.32 * up_len, float(np.hypot(*(Ap - Kp))))
            leg_chains.append((name, mirror, Hp, Kp, Ap))

        leg_region = leg_probe_region if have_legs else np.zeros((rh, rw), dtype=bool)
        leg_assign = {}
        if leg_region.any() and leg_chains:
            ly, lx = np.nonzero(leg_region)
            px = lx.astype(np.float32) + (rx0 + 0.5)
            py = ly.astype(np.float32) + (ry0 + 0.5)
            scores = []
            for (name, mirror, Hp, Kp, Ap) in leg_chains:
                d2min = np.full(px.shape, 1e12, dtype=np.float32)
                for A, B in ((Hp, Kp), (Kp, Ap)):
                    ax, ay = float(A[0] + rx0), float(A[1] + ry0)
                    vx, vy = float(B[0] - A[0]), float(B[1] - A[1])
                    L2 = max(vx * vx + vy * vy, 1e-3)
                    t = np.clip(((px - ax) * vx + (py - ay) * vy) / L2, 0.0, 1.0)
                    dx_ = px - (ax + t * vx)
                    dy_ = py - (ay + t * vy)
                    d2min = np.minimum(d2min, dx_ * dx_ + dy_ * dy_)
                scores.append(d2min)
            own = np.argmin(np.stack(scores, axis=0), axis=0)
            for li, (name, mirror, Hp, Kp, Ap) in enumerate(leg_chains):
                m = np.zeros((rh, rw), dtype=bool)
                sel = own == li
                m[ly[sel], lx[sel]] = True
                leg_assign[name] = m

        # ---- torso region + measurement
        v_torso_ok = (v_grid >= v_split) & (v_grid <= up_len + 0.34 * sw)
        torso_region = elig & ~arm_masks_assign & v_torso_ok & (v_grid >= v_split - 0.02 * up_len)
        # top of torso clothes near the centre (neck/collar)
        if torso_region.any():
            vv = v_grid[torso_region]
            if vv.size > 200:
                vv = vv[:: max(1, vv.size // 3000)]
            _, v_top = _fast_extent(vv, 0.0, 0.99)
            v_top = float(np.clip(v_top, up_len * 1.02, up_len * 1.10))
        else:
            v_top = up_len * 1.05
        v_bot = 0.02 * up_len
        if v_top - v_bot < 0.3 * up_len:
            v_top = v_bot + 0.8 * up_len
        t_k = (np.arange(N_SAMPLES, dtype=np.float32) + 1.0) / (N_SAMPLES + 1.0)
        v_samples = v_bot + t_k * (v_top - v_bot)
        uc = np.full(N_SAMPLES, np.nan, dtype=np.float32)
        tw = np.full(N_SAMPLES, np.nan, dtype=np.float32)
        half_band = 0.36 * (v_top - v_bot) / N_SAMPLES
        if torso_region.any():
            # exact perpendicular silhouette extents across the torso region at
            # each body-frame height (8 samples): start from the band midpoint
            # then refine with the contiguous run through that point.
            hip_roi = (float(hip_mid[0]) - rx0, float(hip_mid[1]) - ry0)
            rn_x, rn_y = float(right_n[0]), float(right_n[1])
            up_x, up_y = float(up_n[0]), float(up_n[1])
            r_max_t = max(4.0, 1.15 * sw)
            tu = u_grid[torso_region]
            tv = v_grid[torso_region]
            for k in range(N_SAMPLES):
                band = np.abs(tv - v_samples[k]) <= half_band
                if int(band.sum()) < 4:
                    continue
                us = tu[band]
                u0, u1 = _fast_extent(us, 0.02, 0.98)
                uc_guess = 0.5 * (u0 + u1)
                px = hip_roi[0] + uc_guess * rn_x + v_samples[k] * up_x
                py = hip_roi[1] + uc_guess * rn_y + v_samples[k] * up_y
                res_l = _line_extent(torso_region, px, py, rn_x, rn_y, r_max_t, 1.0)
                if res_l is not None:
                    q0, q1, qc_, w_ = res_l
                    if w_ >= 2.0:
                        uc[k] = uc_guess + qc_
                        tw[k] = w_
        prof = fs.fit_prof
        alpha = float(np.clip(1.0 - 0.5 ** (max(dt, 1e-4) / EMA_HALF_S), EMA_MIN, EMA_MAX))
        if np.isfinite(tw).sum() >= 3:
            tw_f = _smooth_profile(tw, N_SAMPLES).clip(max(1.0, 0.08 * sw), 2.2 * sw)
            uc_f = _smooth_profile(uc, N_SAMPLES)
            prev = prof.get("torso")
            if prev is None or prev["tb"].shape != tw_f.shape:
                tb, tcc, twm = tw_f.copy(), uc_f.copy(), tw_f.copy()
            else:
                tb = _ema_profile(prev["tb"], tw_f, alpha, width_limit=True)
                tcc = _ema_profile(prev["tcc"], uc_f, alpha, width_limit=False)
                twm = tb
            prof["torso"] = {"tb": tb, "tcc": tcc, "tk": t_k, "v_bot": v_bot, "v_top": v_top,
                             "sw": sw, "up_len": up_len}
            torso_w = tb
        elif "torso" in prof:
            p0 = prof["torso"]
            t_k = p0["tk"]
            torso_w = p0["tb"]
            uc_f = p0["tcc"]
            v_bot, v_top = p0["v_bot"], p0["v_top"]
        else:
            torso_w = None
            uc_f = None

        arm_prof = {}
        for name, info in arm_masks.items():
            Ltot = info["Ltot"]
            ww = info["ww"]
            qc = info["qc"]
            key = "arm_" + name
            prev = prof.get(key)
            if prev is not None and prev["ww"].shape == ww.shape:
                ww = _ema_profile(prev["ww"], ww, alpha, width_limit=True)
                qc = _ema_profile(prev["qc"], qc, alpha, width_limit=False)
            else:
                ww = ww.copy()
                qc = qc.copy()
            prof[key] = {"ww": ww, "qc": qc, "Ltot": Ltot, "nseg": len(info["seg_pts"])}
            arm_prof[name] = (ww, qc)

        leg_prof = {}
        for (name, mirror, Hp, Kp, Ap) in leg_chains:
            if name in leg_assign and int(leg_assign[name].sum()) < 25:
                continue
            Ltot, segs = _chain_info([(Hp, Kp), (Kp, Ap)])
            if Ltot < 4.0:
                continue
            r_max = max(12.0, 0.34 * sw)
            qc, ww = _measure_chain(sil_clean, segs, Ltot, r_max, symmetric=False)
            if ww is None:
                continue
            ww = np.clip(ww, max(2.0, 0.06 * sw), 0.55 * sw)
            qc = np.clip(qc, -0.22 * sw, 0.22 * sw)
            key = "leg_" + name
            prev = prof.get(key)
            if prev is not None and prev["ww"].shape == ww.shape:
                ww = _ema_profile(prev["ww"], ww, alpha, width_limit=True)
                qc = _ema_profile(prev["qc"], qc, alpha, width_limit=False)
            else:
                ww = ww.copy()
                qc = qc.copy()
            prof[key] = {"ww": ww, "qc": qc, "Ltot": Ltot}
            leg_prof[name] = (Ltot, segs, ww, qc)

        # ---- working crop
        roi = np.ascontiguousarray(img[ry0:ry0 + rh, rx0:rx0 + rw])
        work = roi.copy()
        drawn = np.zeros((rh, rw), dtype=np.uint8)
        if DEBUG_FIT:
            dbg = {"roi": (rx0, ry0, rw, rh), "regions": {}, "widths": {}, "drawn_widths": {},
                   "clothes_region": np.zeros((rh, rw), dtype=bool),
                   "face_mask": prot_roi < 128, "skin_mask": skin_b, "lines": {}}
        else:
            dbg = {}
        drawn_widths = dbg.get("drawn_widths")
        dbg_lines = dbg.get("lines") if DEBUG_FIT else None

        r_pc = max(2, int(round(0.03 * sw)))
        ker_pc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_pc + 1, 2 * r_pc + 1))
        if leg_region.any():
            leg_clip = cv2.dilate(leg_region.astype(np.uint8), ker_pc) * 255
            leg_clip = cv2.multiply(leg_clip, clip_u8, scale=1.0 / 255.0)
        else:
            leg_clip = None

        # ---- 1) pants (legs) behind the jacket.  A leg is drawn only when all
        # three leg keypoints are confident AND the segmenter actually sees
        # that leg's clothes pixels (leg_assign has enough pixels); otherwise
        # nothing is drawn for that limb (no sticks, no guessed boots).
        legs_drawn = []
        leg_assign_px = {}
        for name, mirror, Hp, Kp, Ap in leg_chains:
            if name not in leg_prof:
                continue
            if leg_clip is None:
                continue
            Ltot, segs, ww, qc = leg_prof[name]
            reg = leg_assign.get(name)
            n_reg = int(reg.sum()) if reg is not None else 0
            leg_assign_px[name] = n_reg
            if reg is None or n_reg < 25:
                continue
            pclip = leg_clip
            self._draw_limb(work, drawn, pclip, rx0, ry0, "leg.png", segs, Ltot, ww, qc,
                            mirror, factor=FIT_LEG_W, y_art=(26.0, 620.0),
                            n_samples=N_SAMPLES, dbg_widths=drawn_widths, dbg_name=name,
                            dbg_lines=dbg_lines)
            legs_drawn.append(name)
            if DEBUG_FIT:
                aw = leg_assign.get(name)
                if aw is not None:
                    dbg["regions"][name] = aw
                    dbg["widths"][name] = ww

        # ---- 2) jacket along the bent torso centre line
        if torso_w is not None and torso_region.any():
            self._draw_jacket(work, drawn, clip_u8, rx0, ry0, hip_mid, right_n, up_n, up_len,
                              v_bot, v_top, t_k, uc_f, torso_w, factor=FIT_TORSO_W,
                              torso_region=torso_region, dbg_widths=drawn_widths, sw=sw,
                              dbg_lines=dbg_lines, back_view=back_view)
            if DEBUG_FIT:
                dbg["regions"]["torso"] = torso_region
                dbg["widths"]["torso"] = torso_w
                dbg["torso_v"] = (v_bot, v_top)
                dbg["torso_uc"] = uc_f
                dbg["torso_tk"] = t_k

        # ---- 3) sleeves after jacket (arms in front)
        for name, info in arm_masks.items():
            if name not in arm_prof:
                continue
            ww, qc = arm_prof[name]
            segs = info["segs"]
            Ltot = info["Ltot"]
            y_end = 451.0 if "fore" in info["seg_names"] else 240.0
            reg = info["mask"]
            if not reg.any():
                continue
            pclip = cv2.dilate(reg.astype(np.uint8), ker_pc) * 255
            pclip = cv2.multiply(pclip, clip_u8, scale=1.0 / 255.0)
            self._draw_limb(work, drawn, pclip, rx0, ry0, "sleeve.png", segs, Ltot, ww, qc,
                            info["mirror"], factor=FIT_SLEEVE_W, y_art=(38.0, y_end),
                            n_samples=N_SAMPLES, dbg_widths=drawn_widths, dbg_name=name,
                            dbg_lines=dbg_lines)
            if DEBUG_FIT:
                dbg["regions"][name] = info["mask"]
                dbg["widths"][name] = ww
                if name not in drawn_widths:
                    drawn_widths[name] = []

        # ---- 4) garment regions + fallback fill of uncovered clothes pixels.
        # The fill region is the whole eligible person-clothes silhouette (not
        # just torso/arm/leg probe regions), so shoulders and garment sides
        # between pieces cannot keep original clothes showing.
        garment_region = elig
        clothes_region = clothes_b & garment_region
        fill_ok = (~skin_b) & (~hair_b) & (prot_roi >= 128)
        uncovered = clothes_region & (drawn < 96) & fill_ok
        n_uncovered = int(uncovered.sum())
        if n_uncovered > 0:
            uy, ux = np.nonzero(uncovered)
            px = work[uy, ux].astype(np.float32)  # BGR
            gray = px[:, 2] * 0.299 + px[:, 1] * 0.587 + px[:, 0] * 0.114
            med = float(np.median(gray)) if gray.size else 128.0
            med = max(med, 12.0)
            shade = np.clip(gray / med, 0.45, 1.35)
            base = np.array(BASE_BGR, dtype=np.float32)[None, :] * shade[:, None]
            work[uy, ux] = np.clip(base + 0.5, 0, 255).astype(np.uint8)
            drawn[uy, ux] = 255
        # every piece is already multiplied by clip_u8 (silhouette dilated by 3%
        # torso width, minus skin/hair/face-protect) and the fallback fill is
        # restricted to clip_u8 > 0, so nothing outside the clip mask is drawn.
        if DEBUG_FIT:
            outside = (drawn > 0) & (~sil_dil_b)
            if bool(outside.any()):
                work[outside] = roi[outside]
                drawn[outside] = 0
        img[ry0:ry0 + rh, rx0:rx0 + rw] = work
        if render_key is not None and not DEBUG_FIT:
            anc = getattr(fs, "anchor_now", None)
            if anc is None:
                anc = (float(hip_mid[0]), float(hip_mid[1]))
            fs.render_cache = {"meta": render_key, "rx0": rx0, "ry0": ry0, "rw": rw, "rh": rh,
                               "anchor": (float(anc[0]), float(anc[1])),
                               "x0": rx0, "y0": ry0,
                               "work": work.copy(),
                               "layer_mask": (drawn > 0).astype(np.uint8) * 255,
                               "skin_roi": fs.last_skin_roi}
        if DEBUG_FIT:
            dbg["clothes_region"] = clothes_region
            dbg["drawn"] = drawn > 0
            dbg["drawn_u8"] = drawn
            dbg["sil_clean"] = sil_clean
            dbg["sil_dil"] = sil_dil_b
            dbg["uncovered"] = n_uncovered
            dbg["back_view"] = bool(back_view)
            dbg["jacket_asset"] = "jacket_back.png" if back_view else "jacket.png"
            dbg["legs_drawn"] = list(legs_drawn)
            dbg["leg_assign_px"] = dict(leg_assign_px)
            dbg["leg_region_px"] = int(leg_region.sum()) if leg_region is not None else 0
            dbg["sw"] = sw
            dbg["sil_px"] = int(sil_clean.sum())
            dbg["sil_min"] = int(sil_min_px)
            dbg["hip_mid"] = [float(hip_mid[0]), float(hip_mid[1])]
            dbg["right_n"] = [float(right_n[0]), float(right_n[1])]
            dbg["up_n"] = [float(up_n[0]), float(up_n[1])]
            dbg["up_len"] = float(up_len)
            if clothes_region.any():
                changed = np.any(work != roi, axis=2)
                dbg["coverage_uncovered"] = int((clothes_region & ~changed).sum())
            else:
                dbg["coverage_uncovered"] = 0
            fs.debug = dbg
        else:
            fs.debug = {}

    # ------------------------------------------------------------------ pieces
    def _draw_jacket(self, work, drawn, clip_u8, rx0, ry0, hip_mid, right_n, up_n, up_len,
                     v_bot, v_top, t_k, uc, tw, factor, torso_region, dbg_widths, sw,
                     dbg_lines=None, back_view=False):
        asset = _padded_rgba("jacket_back.png" if back_view else "jacket.png")
        if asset is None or not torso_region.any():
            return
        ah, aw = asset.shape[:2]
        ys_r, xs_r = np.nonzero(torso_region)
        pad_b = int(round(0.06 * sw)) + 3
        pad_t = int(round(0.16 * sw)) + 3
        cy0 = max(0, int(ys_r.min()) - pad_t)
        cy1 = min(work.shape[0], int(ys_r.max()) + pad_b)
        cx0 = max(0, int(xs_r.min()) - pad_b)
        cx1 = min(work.shape[1], int(xs_r.max()) + pad_b)
        if cy1 - cy0 < 3 or cx1 - cx0 < 3:
            return
        clip_crop = clip_u8[cy0:cy1, cx0:cx1]
        vy_i, vx_i = np.nonzero(clip_crop)
        if len(vx_i) == 0:
            return
        xs_abs = vx_i.astype(np.float32) + np.float32(rx0 + cx0) + 0.5
        ys_abs = vy_i.astype(np.float32) + np.float32(ry0 + cy0) + 0.5
        u = (xs_abs - float(hip_mid[0])) * float(right_n[0]) + (ys_abs - float(hip_mid[1])) * float(right_n[1])
        v = (xs_abs - float(hip_mid[0])) * float(up_n[0]) + (ys_abs - float(hip_mid[1])) * float(up_n[1])
        t = np.clip((v - v_bot) / max(v_top - v_bot, 1.0), 0.0, 1.0)
        ucv = _prof_interp(t, uc)
        wv = _prof_interp(t, tw) * factor
        # anchor: shoulder line v = up_len -> asset y = 60 ; hip anchor y=587 -> v=0
        y_scale = 527.0 / max(up_len, 4.0)
        y_src_all = 60.0 + (up_len - v) * y_scale
        # only pixels inside the measured torso band (plus 1px) can hit the art
        sel = (np.abs(u - ucv) <= 0.5 * np.maximum(wv, 2.0) + 1.0) & (y_src_all >= -1.0) & (y_src_all < ah)
        if int(sel.sum()) < 6:
            return
        vx_s = vx_i[sel]
        vy_s = vy_i[sel]
        bx0, bx1 = int(vx_s.min()), int(vx_s.max()) + 1
        by0, by1 = int(vy_s.min()), int(vy_s.max()) + 1
        if bx1 - bx0 < 3 or by1 - by0 < 3:
            return
        u = u[sel]
        ucv = ucv[sel]
        wv = wv[sel]
        y_src = y_src_all[sel].astype(np.float32)
        x_src = (((u - ucv) / np.maximum(wv, 2.0) + 0.5) * (aw - 1)).astype(np.float32)
        map_x = np.zeros((by1 - by0, bx1 - bx0), dtype=np.float32)
        map_y = np.zeros((by1 - by0, bx1 - bx0), dtype=np.float32)
        map_x[vy_s - by0, vx_s - bx0] = x_src
        map_y[vy_s - by0, vx_s - bx0] = y_src
        warped = cv2.remap(asset, map_x, map_y, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        rgb = np.ascontiguousarray(warped[..., :3])
        alpha = np.ascontiguousarray(warped[..., 3])
        x0 = cx0 + bx0
        y0 = cy0 + by0
        x1 = cx0 + bx1
        y1 = cy0 + by1
        piece = _composite_piece(work, drawn, (x0, y0, x1, y1), rgb, alpha,
                                 clip_u8[y0:y1, x0:x1])
        # proportion: drawn width / measured silhouette width at the 8 torso samples
        ratios = []
        if DEBUG_FIT:
            nx, ny = -float(up_n[1]), float(up_n[0])
            lines = []
            for k in range(len(t_k)):
                vv = v_bot + t_k[k] * (v_top - v_bot)
                cx_w = float(hip_mid[0]) + float(uc[k]) * float(right_n[0]) + vv * float(up_n[0])
                cy_w = float(hip_mid[1]) + float(uc[k]) * float(right_n[1]) + vv * float(up_n[1])
                r_max = max(4.0, float(tw[k]) * 0.75)
                lines.append((cx_w - rx0, cy_w - ry0, nx, ny, r_max))
                if piece is not None:
                    dw = _sample_piece_width(piece, cx_w - rx0 - x0, cy_w - ry0 - y0, nx, ny, r_max)
                    ratios.append(dw / max(1.0, float(tw[k])))
                else:
                    ratios.append(0.0)
            if dbg_lines is not None:
                dbg_lines["torso"] = lines
        if dbg_widths is not None:
            dbg_widths["torso"] = ratios

    def _draw_limb(self, work, drawn, clip_u8, rx0, ry0, asset_name, segs, Ltot, ww, qc,
                   mirror, factor, y_art, n_samples, dbg_widths, dbg_name, dbg_lines=None):
        asset_info = _restrict_asset(asset_name, (0, 9999), mirror=False)
        if asset_info is None:
            return
        asset, row_cx, row_w = asset_info
        ah, aw = asset.shape[:2]
        # measured centreline: 2 segments joined at the elbow/knee (or 1 segment)
        f_k = (np.arange(n_samples, dtype=np.float32) + 1.0) / (n_samples + 1.0)
        if len(segs) >= 2:
            s_dense = np.asarray([0.0, segs[0][2], Ltot], dtype=np.float32)
        else:
            s_dense = np.asarray([0.0, Ltot], dtype=np.float32)
        f_dense = s_dense / max(Ltot, 1e-3)
        q_dense = np.interp(f_dense, f_k, qc)
        w_dense = np.interp(s_dense, f_k * Ltot, ww)
        pts = []
        for sv, qv in zip(s_dense, q_dense):
            p_, u_ = _chain_point(segs, Ltot, float(sv))
            n_ = np.array([-u_[1], u_[0]], dtype=np.float32)
            pts.append(p_ + n_ * float(qv))
        pts = np.asarray(pts, dtype=np.float32)
        max_w = float(np.max(w_dense))
        pad = int(math.ceil(max_w * 0.56)) + 3
        x0 = max(0, int(math.floor(float(pts[:, 0].min()))) - pad)
        x1 = min(work.shape[1], int(math.ceil(float(pts[:, 0].max()))) + pad)
        y0 = max(0, int(math.floor(float(pts[:, 1].min()))) - pad)
        y1 = min(work.shape[0], int(math.ceil(float(pts[:, 1].max()))) + pad)
        if x1 - x0 < 3 or y1 - y0 < 3:
            return
        clip_crop = clip_u8[y0:y1, x0:x1]
        rows_c = np.flatnonzero(clip_crop.any(axis=1))
        cols_c = np.flatnonzero(clip_crop.any(axis=0))
        if rows_c.size == 0 or cols_c.size == 0:
            return
        y0 += int(rows_c[0])
        y1 = y0 + int(rows_c[-1] - rows_c[0] + 1)
        x0 += int(cols_c[0])
        x1 = x0 + int(cols_c[-1] - cols_c[0] + 1)
        hb, wb = y1 - y0, x1 - x0
        if hb < 3 or wb < 3:
            return
        clip_crop = clip_u8[y0:y1, x0:x1]
        vy_i, vx_i = np.nonzero(clip_crop)
        if len(vx_i) == 0:
            return
        X = vx_i.astype(np.float32) + np.float32(x0)
        Y = vy_i.astype(np.float32) + np.float32(y0)
        nPix = X.shape[0]
        best_d2 = np.full(nPix, 1e12, dtype=np.float32)
        best_s = np.zeros(nPix, dtype=np.float32)
        best_q = np.zeros(nPix, dtype=np.float32)
        seg_len = []
        cum = [0.0]
        for i in range(len(pts) - 1):
            d = float(np.hypot(*(pts[i + 1] - pts[i])))
            seg_len.append(max(d, 1e-3))
            cum.append(cum[-1] + seg_len[-1])
        cum = np.asarray(cum, dtype=np.float32)
        tot_dense = max(float(cum[-1]), 1e-3)
        for i in range(len(pts) - 1):
            ax, ay = float(pts[i][0]), float(pts[i][1])
            vx, vy = float(pts[i + 1][0] - ax), float(pts[i + 1][1] - ay)
            L2 = vx * vx + vy * vy
            if L2 < 1e-6:
                continue
            L = math.sqrt(L2)
            dx_ = X - ax
            dy_ = Y - ay
            t = (dx_ * vx + dy_ * vy) * (1.0 / L2)
            np.clip(t, 0.0, 1.0, out=t)
            qx = dx_ - t * vx
            qy = dy_ - t * vy
            d2 = qx * qx + qy * qy
            upd = d2 < best_d2
            if upd.any():
                nx, ny = -vy / L, vx / L
                q = qx * nx + qy * ny
                best_d2[upd] = d2[upd]
                best_s[upd] = cum[i] + t[upd] * L
                best_q[upd] = q[upd]
        u_norm = np.clip(best_s / tot_dense, 0.0, 1.0)
        nm1 = len(w_dense) - 1
        wf = u_norm * nm1
        wi = np.minimum(wf.astype(np.int32), nm1 - 1)
        wt = (wf - wi).astype(np.float32)
        w_px = w_dense[wi] * (1.0 - wt) + w_dense[wi + 1] * wt
        y_src = (y_art[0] + u_norm * (y_art[1] - y_art[0])).astype(np.float32)
        y_src = np.clip(y_src, 0.0, ah - 1.001)
        yi = y_src.astype(np.int32)
        cx_row = row_cx[yi]
        w_row = row_w[yi]
        q_norm = best_q / np.maximum(w_px * factor, 2.0)
        x_src = cx_row + q_norm * w_row
        if mirror:
            x_src = (aw - 1) - x_src
        x_src = x_src.astype(np.float32)
        map_x = np.zeros((hb, wb), dtype=np.float32)
        map_y = np.zeros((hb, wb), dtype=np.float32)
        map_x[vy_i, vx_i] = x_src
        map_y[vy_i, vx_i] = y_src
        warped = cv2.remap(asset, map_x, map_y, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        rgb = np.ascontiguousarray(warped[..., :3])
        alpha = np.ascontiguousarray(warped[..., 3])
        piece = _composite_piece(work, drawn, (x0, y0, x1, y1), rgb, alpha, clip_crop)
        if DEBUG_FIT:
            ratios = []
            lines = []
            for k in range(n_samples):
                sv = Ltot * (k + 1.0) / (n_samples + 1.0)
                p_, u_ = _chain_point(segs, Ltot, sv)
                n_ = np.array([-u_[1], u_[0]], dtype=np.float32)
                pk = p_ + n_ * float(qc[k])
                r_max = max(4.0, float(ww[k]) * 0.75)
                lines.append((float(pk[0]), float(pk[1]), float(n_[0]), float(n_[1]), r_max))
                if piece is not None:
                    dw = _sample_piece_width(piece, float(pk[0]) - x0, float(pk[1]) - y0,
                                             float(n_[0]), float(n_[1]), r_max)
                    ratios.append(dw / max(1.0, float(ww[k])))
                else:
                    ratios.append(0.0)
            if dbg_lines is not None:
                dbg_lines[dbg_name] = lines
            if dbg_widths is not None:
                dbg_widths[dbg_name] = ratios


_RENDERER = None


def get_renderer(workers=2):
    global _RENDERER
    if _RENDERER is None or _RENDERER.workers != int(workers):
        if _RENDERER is not None:
            _RENDERER.close()
        _RENDERER = FittedRenderer(workers=int(workers))
    return _RENDERER


def close_renderer():
    global _RENDERER
    if _RENDERER is not None:
        _RENDERER.close()
        _RENDERER = None


def draw_frame(img, people, scale=1.0, now=None, stats=None, workers=2,
               src_img=None, src_scale=None):
    r = get_renderer(workers)
    return r.draw_frame(img, people, scale=scale, now=now, stats=stats,
                        src_img=src_img, src_scale=src_scale)
