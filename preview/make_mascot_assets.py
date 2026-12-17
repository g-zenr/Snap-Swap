"""Procedural kiosk mascot head artwork (original, CC0, no third-party art).

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/make_mascot_assets.py

Writes 5 characters x 6 views (front, left-3/4, right-3/4, left profile,
right profile, back) at 768x768 RGBA, each with a baked soft drop shadow.
Front, 3/4 and profile views carry discrete expression sprites for mouth
closed/half/open x eye open/half/closed at fixed sockets: the default
combination (eye=open; mouth=half, or closed for gingerbread) is
assets/mascot_<char>_<view>.png, every other combination is
assets/mascot_<char>_<view>__<mouth>_<eye>.png.  Back views have no expression
and only the default file.  Also adds default-sprite handles (eye_line,
chin_point, neck_width, crown, face_width) to assets/anchors.json, writes
assets/mascot_rigid.json (state lists, defaults, '<char>/<view>/<mouth>/<eye>'
-> filename mapping, canonical eye/mouth sockets) and
preview/r12_art_contact.png.  Set MASCOT_JOBS=1 to render in one process.

All shapes are layered procedural vector-like primitives drawn at 2x
supersampling: radial-gradient body balls, thick warm outlines, soft rim
highlights, blush, glossy eyes and shading.  Original designs, no brand
mascots copied.
"""
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = ROOT / "assets"
W = 768
SS = 2
WS = W * SS

# warm dark outline instead of pure black
OUT = (58, 34, 32)
OUT_DARK = (40, 24, 26)

# view -> horizontal turn; profiles turn a little further than 3/4 but keep the
# near eye / nose / mouth close to their l34 / r34 positions for clean cross-fades
TURN = {"l34": -1, "r34": 1, "lprofile": -1, "rprofile": 1}
PROFILE_VIEWS = ("lprofile", "rprofile")
PROFILE_FX = 66.0

_yy, _xx = np.mgrid[0:WS, 0:WS].astype(np.float32)
_GX = _xx * (1.0 / SS)
_GY = _yy * (1.0 / SS)
del _yy, _xx


def new_canvas():
    return np.zeros((WS, WS, 4), dtype=np.float32)  # premultiplied RGB + alpha


def _c(col):
    return np.asarray(col, dtype=np.float32)


def m_ellipse(cx, cy, rx, ry, rot=0.0):
    m = np.zeros((WS, WS), dtype=np.uint8)
    cv2.ellipse(m, (int(round(cx * SS)), int(round(cy * SS))),
                (max(1, int(round(rx * SS))), max(1, int(round(ry * SS)))),
                float(rot), 0, 360, 255, -1, cv2.LINE_AA)
    return m.astype(np.float32) * (1.0 / 255.0)


def m_poly(pts, smooth=False):
    p = np.asarray(pts, dtype=np.float32)
    if smooth and len(p) > 2:
        # Catmull-Rom-ish smooth closed/open outline via quadratic smoothing
        out = []
        n = len(p)
        for i in range(n):
            a = p[(i - 1) % n]
            b = p[i]
            c = p[(i + 1) % n]
            d = p[(i + 2) % n]
            for k in range(8):
                t = k / 8.0
                t2, t3 = t * t, t * t * t
                q = 0.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t2
                           + (-a + 3 * b - 3 * c + d) * t3)
                out.append(q)
        p = np.asarray(out, dtype=np.float32)
    m = np.zeros((WS, WS), dtype=np.uint8)
    cv2.fillPoly(m, [np.round(p * SS).astype(np.int32)], 255, cv2.LINE_AA)
    return m.astype(np.float32) * (1.0 / 255.0)


def m_round_rect(x0, y0, x1, y1, r):
    m = np.zeros((WS, WS), dtype=np.uint8)
    x0i, y0i, x1i, y1i = [int(round(v * SS)) for v in (x0, y0, x1, y1)]
    ri = int(round(r * SS))
    ri = max(0, min(ri, (x1i - x0i) // 2, (y1i - y0i) // 2))
    cv2.rectangle(m, (x0i + ri, y0i), (x1i - ri, y1i), 255, -1)
    cv2.rectangle(m, (x0i, y0i + ri), (x1i, y1i - ri), 255, -1)
    for cx, cy in ((x0i + ri, y0i + ri), (x1i - ri, y0i + ri),
                   (x0i + ri, y1i - ri), (x1i - ri, y1i - ri)):
        cv2.circle(m, (cx, cy), ri, 255, -1)
    return m.astype(np.float32) * (1.0 / 255.0)


def m_stroke(pts, width, closed=False):
    p = np.round(np.asarray(pts, dtype=np.float32) * SS).astype(np.int32)
    m = np.zeros((WS, WS), dtype=np.uint8)
    th = max(1, int(round(width * SS)))
    cv2.polylines(m, [p], closed, 255, th, cv2.LINE_AA)
    r = max(1, th // 2)
    for q in p:
        cv2.circle(m, (int(q[0]), int(q[1])), r, 255, -1)
    return m.astype(np.float32) * (1.0 / 255.0)


def bez(p0, p1, p2, p3, n=24):
    pts = []
    for i in range(n + 1):
        t = i / float(n)
        u = 1.0 - t
        pts.append((u ** 3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t ** 3 * p3[0],
                    u ** 3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t ** 3 * p3[1]))
    return pts


def arc_pts(cx, cy, rx, ry, a0, a1, n=24):
    return [(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def _bbox(mask):
    """Tight (y0, y1, x0, x1) bounding box of a mask's non-zero pixels, or None."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def paint(dst, mask, color, alpha=1.0, bbox=None):
    # Composite only inside the mask's non-zero bounding box (same elementwise
    # arithmetic as a full-canvas composite, so output pixels are identical).
    if bbox is None:
        bbox = _bbox(mask)
        if bbox is None:
            return
    y0, y1, x0, x1 = bbox
    a = mask[y0:y1, x0:x1] * alpha
    sub = dst[y0:y1, x0:x1]
    if isinstance(color, np.ndarray) and color.ndim == 3:
        c = color[y0:y1, x0:x1] if color.shape[:2] == (WS, WS) else color
    else:
        c = _c(color)[None, None, :]
    sub[..., :3] = sub[..., :3] * (1.0 - a[..., None]) + c * a[..., None]
    sub[..., 3] = sub[..., 3] * (1.0 - a) + a


def soft_mask(mask, sigma):
    return cv2.GaussianBlur(mask, (0, 0), max(0.5, sigma * SS))


def _gradient(cx, cy, rx, ry, light, base, shade, bbox=None):
    if bbox is None:
        gx, gy = _GX, _GY
    else:
        y0, y1, x0, x1 = bbox
        gx, gy = _GX[y0:y1, x0:x1], _GY[y0:y1, x0:x1]
    t = 1.0 - np.sqrt((( gx - (cx - 0.30 * rx)) / (1.22 * rx)) ** 2
                      + ((gy - (cy - 0.34 * ry)) / (1.22 * ry)) ** 2)
    t = np.clip(t, 0.0, 1.0)
    col = _c(light)[None, None, :] * t[..., None] + _c(base)[None, None, :] * (1.0 - t[..., None])
    ts = np.clip(((gx - (cx + 0.36 * rx)) / (0.95 * rx)) ** 2
                 + ((gy - (cy + 0.40 * ry)) / (0.95 * ry)) ** 2, 0.0, 1.0)
    col = col * (1.0 - 0.42 * ts[..., None]) + _c(shade)[None, None, :] * (0.42 * ts[..., None])
    return col


def paint_grad(dst, mask, cx, cy, rx, ry, light, base, shade, alpha=1.0):
    bb = _bbox(mask)
    if bb is None:
        return
    paint(dst, mask, _gradient(cx, cy, rx, ry, light, base, shade, bbox=bb), alpha, bbox=bb)


def ball(dst, cx, cy, rx, ry, light, base, shade, ow=7, rot=0.0, hl=True, hl_a=0.36,
         outline=OUT, shade_a=1.0, no_outline=False):
    if not no_outline:
        paint(dst, m_ellipse(cx, cy, rx + ow, ry + ow, rot), outline)
    m = m_ellipse(cx, cy, rx, ry, rot)
    bb = _bbox(m)
    if bb is not None:
        paint(dst, m, _gradient(cx, cy, rx, ry, light, base, shade, bbox=bb), bbox=bb)
    if hl:
        hm = m_ellipse(cx - 0.36 * rx, cy - 0.47 * ry, rx * 0.34, ry * 0.15, -24) * m
        hm = soft_mask(hm, 2.0)
        paint(dst, hm, (255, 255, 255), hl_a)
    return m


def shape(dst, mask, outline_mask, fill_color, ow=6, outline=OUT):
    paint(dst, outline_mask, outline)
    paint(dst, mask, fill_color)


def soft_blush(dst, cx, cy, rx, ry, col=(255, 120, 120), alpha=0.40, sigma=7.0):
    m = soft_mask(m_ellipse(cx, cy, rx, ry), sigma)
    paint(dst, m, col, alpha)


def glossy_eye(dst, ex, ey, rx=42, ry=48, tilt=0.0, iris=(96, 56, 40), dark=(34, 20, 18),
               sclera=False, outline=OUT_DARK, kind="glossy"):
    if kind == "coal":
        # snowman coal button eye: dark oval with strong highlight
        paint(dst, m_ellipse(ex, ey, rx * 1.12, ry * 1.12, tilt), (20, 22, 28))
        m = m_ellipse(ex, ey, rx, ry, tilt)
        paint(dst, m, (34, 36, 44))
        paint(dst, soft_mask(m_ellipse(ex - rx * 0.32, ey - ry * 0.38, rx * 0.30, ry * 0.24, -20) * m, 1.6),
              (235, 240, 250), 0.85)
        paint(dst, soft_mask(m_ellipse(ex + rx * 0.30, ey + ry * 0.34, rx * 0.13, ry * 0.11) * m, 1.2),
              (170, 185, 205), 0.55)
        return
    if kind == "icing":
        # gingerbread white icing eye with dark chocolate pupil
        paint(dst, m_ellipse(ex, ey, rx * 1.16, ry * 1.16, tilt), outline)
        paint(dst, m_ellipse(ex, ey, rx * 1.04, ry * 1.04, tilt), (252, 248, 242))
        paint(dst, m_ellipse(ex + rx * 0.05, ey + ry * 0.05, rx * 0.58, ry * 0.60, tilt), dark)
        paint(dst, soft_mask(m_ellipse(ex - rx * 0.16, ey - ry * 0.20, rx * 0.20, ry * 0.18, tilt) * m_ellipse(ex, ey, rx, ry, tilt), 1.2),
              (255, 255, 255), 0.95)
        return
    if sclera:
        paint(dst, m_ellipse(ex, ey, rx * 1.22, ry * 1.22, tilt), outline)
        paint(dst, m_ellipse(ex, ey, rx * 1.10, ry * 1.10, tilt), (252, 252, 255))
    else:
        paint(dst, m_ellipse(ex, ey, rx * 1.13, ry * 1.13, tilt), outline)
    # iris / dark eye
    ir = m_ellipse(ex + rx * 0.04, ey + ry * 0.03, rx * 0.94, ry * 0.96, tilt)
    paint_grad(dst, ir, ex + rx * 0.04, ey + ry * 0.03, rx, ry, iris, dark, tuple(int(v * 0.55) for v in dark))
    # lower sheen crescent
    low = m_ellipse(ex + rx * 0.08, ey + ry * 0.36, rx * 0.52, ry * 0.32, tilt) * ir
    paint(dst, soft_mask(low, 2.2), (255, 220, 190), 0.20)
    # big upper-left catchlight + small lower-right catchlight
    hi = m_ellipse(ex - rx * 0.28 + rx * 0.0, ey - ry * 0.34, rx * 0.34, ry * 0.30, -18) * ir
    paint(dst, hi, (255, 255, 255), 0.96)
    hi2 = m_ellipse(ex + rx * 0.34, ey + ry * 0.34, rx * 0.16, ry * 0.14) * ir
    paint(dst, hi2, (255, 255, 255), 0.85)


def brow(dst, pts, width=15, col=(240, 236, 230), outline=OUT):
    paint(dst, m_stroke(pts, width + 7), outline)
    paint(dst, m_stroke(pts, width), col)


def smile(dst, cx, cy, w=95, h=62, open_mouth=True, tongue=True, outline=OUT,
          lip=(92, 28, 34), tongue_col=(255, 126, 140), teeth=False, skew=0.0):
    if not open_mouth:
        pts = bez((cx - w, cy), (cx - 0.35 * w, cy + h * 1.2), (cx + 0.35 * w, cy + h * 1.2), (cx + w, cy))
        paint(dst, m_stroke(pts, 13), outline)
        paint(dst, m_stroke(pts, 6), (255, 232, 220))
        return
    top = bez((cx - w, cy), (cx - 0.45 * w, cy + 0.12 * h), (cx + 0.45 * w, cy + 0.12 * h), (cx + w, cy))
    bot = bez((cx + w, cy), (cx + 0.62 * w, cy + h * 1.05), (cx - 0.62 * w, cy + h * 1.05), (cx - w, cy))
    poly = top + bot
    # outline by thickening polygon stroke + fill
    mask = m_poly(poly)
    paint(dst, m_stroke(poly + [poly[0]], 16, closed=True), outline)
    paint(dst, mask, lip)
    if teeth:
        tm = m_poly([(cx - w * 0.62, cy + 1), (cx - w * 0.30, cy + 4), (cx, cy + 5), (cx + w * 0.30, cy + 4),
                     (cx + w * 0.62, cy + 1), (cx + w * 0.44, cy + h * 0.30), (cx, cy + h * 0.34),
                     (cx - w * 0.44, cy + h * 0.30)])
        paint(dst, tm * mask, (252, 250, 246))
    if tongue:
        tm = m_ellipse(cx + 0.06 * w, cy + h * 0.72, w * 0.46, h * 0.42) * mask
        paint(dst, tm, tongue_col)
        paint(dst, soft_mask(m_ellipse(cx + 0.06 * w, cy + h * 0.66, w * 0.22, h * 0.14) * tm, 2.0),
              (255, 195, 200), 0.6)


def _socket(ex, ey, rx, ry, tilt=0.0, pad=1.16):
    """Canonical feature socket: ellipse (centre, radii, tilt) and its bounding rect."""
    a = math.radians(tilt)
    hw, hh = rx * pad, ry * pad
    bx = math.hypot(hw * math.cos(a), hh * math.sin(a))
    by = math.hypot(hw * math.sin(a), hh * math.cos(a))
    return {"shape": "ellipse",
            "center": [round(ex, 1), round(ey, 1)],
            "rx": round(hw, 1), "ry": round(hh, 1), "tilt": round(tilt, 1),
            "rect": [round(ex - bx, 1), round(ey - by, 1), round(ex + bx, 1), round(ey + by, 1)]}


def sleepy_eye(dst, ex, ey, rx, ry, tilt=0.0, kind="glossy", iris=(96, 56, 40), dark=(34, 20, 18),
               outline=OUT_DARK, ink=OUT_DARK):
    """Half-open sleepy eye at the open-eye socket: a smaller fixed-position eye
    with an upper lid and a bold sagging lid edge.  The lid restores the exact
    face pixels underneath (from a snapshot), so it blends with no seams."""
    erx, ery = rx * 0.80, ry * 0.62
    ecy = ey + ry * 0.10
    # snapshot of what is underneath so the lid restores the exact face pixels
    pad = int(16 * SS)
    x0 = max(0, int(math.floor((ex - rx * 1.35) * SS)) - pad)
    x1 = min(WS, int(math.ceil((ex + rx * 1.35) * SS)) + pad)
    y0 = max(0, int(math.floor((ey - ry * 1.05) * SS)) - pad)
    y1 = min(WS, int(math.ceil((ey + ry * 1.05) * SS)) + pad)
    snap = dst[y0:y1, x0:x1].copy()
    if kind == "coal":
        paint(dst, m_ellipse(ex, ecy, erx * 1.12, ery * 1.16, tilt), (20, 22, 28))
        m = m_ellipse(ex, ecy, erx, ery, tilt)
        paint(dst, m, (34, 36, 44))
        paint(dst, soft_mask(m_ellipse(ex - erx * 0.30, ecy - ery * 0.30, erx * 0.28, ery * 0.25, -20) * m, 1.4),
              (235, 240, 250), 0.85)
    elif kind == "icing":
        paint(dst, m_ellipse(ex, ecy, erx * 1.16, ery * 1.18, tilt), outline)
        paint(dst, m_ellipse(ex, ecy, erx * 1.04, ery * 1.06, tilt), (252, 248, 242))
        paint(dst, m_ellipse(ex + erx * 0.05, ecy + ery * 0.10, erx * 0.54, ery * 0.60, tilt), dark)
        paint(dst, soft_mask(m_ellipse(ex - erx * 0.16, ecy - ery * 0.05, erx * 0.20, ery * 0.20, tilt)
                             * m_ellipse(ex, ecy, erx, ery, tilt), 1.2), (255, 255, 255), 0.90)
    else:
        paint(dst, m_ellipse(ex, ecy, erx * 1.13, ery * 1.24, tilt), outline)
        ir = m_ellipse(ex + erx * 0.04, ecy + ery * 0.05, erx * 0.94, ery * 1.04, tilt)
        paint_grad(dst, ir, ex + erx * 0.04, ecy + ery * 0.05, erx, ery * 1.1, iris, dark,
                   tuple(int(v * 0.55) for v in dark))
        low = m_ellipse(ex + erx * 0.08, ecy + ery * 0.36, erx * 0.52, ery * 0.34, tilt) * ir
        paint(dst, soft_mask(low, 2.0), (255, 220, 190), 0.20)
        hi = m_ellipse(ex - erx * 0.28, ecy - ery * 0.10, erx * 0.34, ery * 0.36, -18) * ir
        paint(dst, hi, (255, 255, 255), 0.96)
    # upper lid: face-coloured dome covering the top of the small eye + bold lid edge
    lx = erx * 1.36
    pts = bez((ex - lx, ecy - ery * 0.50), (ex - erx * 0.50, ecy + ery * 0.10),
              (ex + erx * 0.50, ecy + ery * 0.10), (ex + lx, ecy - ery * 0.50), n=20)
    top_y = ecy - ery * 1.40
    lm = m_poly(pts + [(ex + lx, top_y), (ex - lx, top_y)])
    a = lm[y0:y1, x0:x1][..., None]
    sub = dst[y0:y1, x0:x1]
    dst[y0:y1, x0:x1] = sub * (1.0 - a) + snap * a
    paint(dst, m_stroke(pts, 14), ink)


def closed_eye(dst, ex, ey, rx, ry, ink=OUT_DARK, width=15):
    """Closed eye: one simple cute curved lid line (sagging closed-lid arc)."""
    pts = arc_pts(ex, ey - ry * 0.08, rx * 0.90, ry * 0.62, 24, 156, n=28)
    paint(dst, m_stroke(pts, width), ink)


def drop_shadow_and_save(dst, name, out_dir=None):
    """Add a soft lower-right drop shadow under the art and save 768 RGBA."""
    alpha = dst[..., 3]
    sh = np.roll(alpha, (int(24 * SS), int(16 * SS)), axis=(0, 1))
    sh[int(24 * SS):, :] = 0  # no wrap-around
    sh[:, :int(16 * SS)] = 0
    sh = cv2.GaussianBlur(sh, (0, 0), 20.0 * SS) * 0.42
    sh = np.clip(sh, 0.0, 1.0)
    sh_col = _c((26, 16, 22))
    rgb = dst[..., :3] + sh_col[None, None, :] * (sh * (1.0 - alpha))[..., None]
    a = np.clip(alpha + sh * (1.0 - alpha), 0.0, 1.0)
    pm = np.dstack([rgb, a])
    small = cv2.resize(pm, (W, W), interpolation=cv2.INTER_AREA)
    aa = np.clip(small[..., 3], 1e-4, 1.0)
    rgb_s = np.clip(small[..., :3] / aa[..., None], 0.0, 255.0)
    bgra = np.dstack([rgb_s[..., ::-1], np.clip(small[..., 3] * 255.0 + 0.5, 0, 255)]).astype(np.uint8)
    out_path = (out_dir or ASSETS) / f"mascot_{name}.png"
    cv2.imwrite(str(out_path), bgra)
    return out_path


# ===========================================================================
# Character drawing (all coordinates in 768-space)
# ===========================================================================
def _add_glow_inner(dst, m, cx, cy, rx, ry, col=(255, 255, 255), a=0.22):
    hm = soft_mask(m_ellipse(cx, cy, rx, ry), 6.0) * m
    paint(dst, hm, col, a)


# ---------------------------------------------------------------- Santa
SANTA = dict(
    ball=(384, 352, 236, 218),
    light=(255, 196, 150), base=(248, 156, 116), shade=(214, 108, 86),
)


def draw_santa(view, mouth="half", eye="open"):
    dst = new_canvas()
    prof = view in PROFILE_VIEWS
    turn = TURN.get(view, 0)
    fx = turn * (PROFILE_FX if prof else 52.0)
    is_back = view == "back"

    # ---- back of head (no face): white hair dome, red hat, fur brim, pompom
    if is_back:
        cx, cy, rx, ry = 384, 350, 232, 222
        ball(dst, cx, cy, rx, ry, (252, 252, 255), (226, 232, 242), (188, 200, 220), ow=7)
        # hair strands / scallops around lower edge
        for i in range(9):
            ang = math.radians(150 + i * 30)
            hx = cx + math.cos(ang) * rx * 0.82
            hy = cy + math.sin(ang) * ry * 0.82
            ball(dst, hx, hy, 56, 46, (255, 255, 255), (236, 240, 248), (200, 210, 226), ow=6)
        # red hat back
        hat_pts = [(158, 205), (170, 96), (280, 30), (440, 18), (560, 56), (632, 132), (648, 230),
                   (520, 206), (384, 196), (246, 208)]
        hatch = m_poly(hat_pts, smooth=True)
        # outline by dilation ring
        ring = cv2.dilate(hatch, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        paint(dst, ring, OUT)
        paint_grad(dst, hatch, 384, 130, 300, 160, (245, 70, 74), (214, 28, 38), (156, 14, 26))
        _add_glow_inner(dst, hatch, 300, 72, 120, 46, (255, 220, 210), 0.35)
        # fur brim band
        brim = m_round_rect(144, 186, 634, 268, 41)
        ring = cv2.dilate(brim, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        paint(dst, ring, OUT)
        paint(dst, brim, (250, 250, 253))
        for i in range(12):
            bx = 170 + i * 41
            paint(dst, soft_mask(m_ellipse(bx, 224 + (i % 2) * 8, 26, 20), 2.0) * brim, (206, 214, 228), 0.45)
        # pompom hanging right
        ball(dst, 628, 208, 62, 58, (255, 255, 255), (238, 242, 250), (196, 206, 224), ow=7)
        for a in range(6):
            ang = a * 60 + 20
            paint(dst, soft_mask(m_ellipse(628 + 26 * math.cos(math.radians(ang)), 208 + 24 * math.sin(math.radians(ang)), 18, 14), 2.0), (205, 214, 228), 0.35)
        return dst, dict(eye_line=[384, 320], chin_point=[384, 588], neck_width=300,
                         crown=[384, 30], face_width=472, face_center=[384, 352]), {"eyes": [], "mouth": None}

    # ---- front / 3-4 / profile
    cx, cy, rx, ry = 384, 352, 236, 222
    # ears
    ear_l = (-1 if turn <= 0 else 0)
    # back hair puffs behind face
    for i, (hx, hy, hr) in enumerate([(176, 420, 58), (592, 420, 58), (206, 508, 54), (562, 508, 54)]):
        ball(dst, hx, hy, hr, hr * 0.92, (255, 255, 255), (238, 242, 250), (202, 212, 228), ow=6)
    # face ball
    ball(dst, cx, cy, rx, ry, SANTA["light"], SANTA["base"], SANTA["shade"], ow=7)
    _add_glow_inner(dst, m_ellipse(cx, cy, rx, ry), cx - 100 + fx * 0.3, cy - 110, 90, 54, (255, 236, 215), 0.35)

    # cheeks (behind beard edges, above)
    soft_blush(dst, cx - 138 + fx * 0.55, cy + 70, 54, 38, (255, 110, 105), 0.42, 7)
    soft_blush(dst, cx + 138 + fx * 0.55, cy + 70, 54, 38, (255, 110, 105), 0.42, 7)

    # eyes: friendly dark eyes with highlights, slightly curved brows
    ey = cy - 22
    # canonical feature sockets: eye / nose / mouth centres never shift with
    # the view so cross-fades overlay concentric features instead of duplicating
    # them; shell cues (far-eye scale/omission, ears, hat) carry the turn.
    ey_shift = 0.0
    ex_l = cx - 88
    ex_r = cx + 88
    far_l = 1.0 if turn >= 0 else 0.88
    far_r = 1.0 if turn <= 0 else 0.88
    santa_ink = (42, 24, 20)
    santa_iris, santa_dark = (120, 72, 48), (42, 24, 20)
    eye_feats = []
    if prof:
        # profile: only the near eye and its brow; far eye fades away from l34/r34
        ex_n = ex_r if turn > 0 else ex_l
        tilt_n = 4 * turn
        if eye == "open":
            glossy_eye(dst, ex_n, ey, 40, 46, tilt=tilt_n, iris=santa_iris, dark=santa_dark)
        elif eye == "half":
            sleepy_eye(dst, ex_n, ey, 40, 46, tilt=tilt_n, iris=santa_iris, dark=santa_dark,
                       ink=santa_ink)
        else:
            closed_eye(dst, ex_n, ey, 40, 46, ink=santa_ink)
        brow(dst, arc_pts(ex_n, cy - 80, 46, 20, 200 if turn < 0 else 205, 335 if turn < 0 else 340), 17, (250, 250, 252))
        eye_feats.append(dict(id="near", side="left" if turn < 0 else "right", **_socket(ex_n, ey, 40, 46, tilt_n)))
    else:
        if eye == "open":
            glossy_eye(dst, ex_l, ey, 40 * far_l, 46, tilt=-4, iris=santa_iris, dark=santa_dark)
            glossy_eye(dst, ex_r, ey, 40 * far_r, 46, tilt=4, iris=santa_iris, dark=santa_dark)
        elif eye == "half":
            sleepy_eye(dst, ex_l, ey, 40 * far_l, 46, tilt=-4, iris=santa_iris, dark=santa_dark,
                       ink=santa_ink)
            sleepy_eye(dst, ex_r, ey, 40 * far_r, 46, tilt=4, iris=santa_iris, dark=santa_dark,
                       ink=santa_ink)
        else:
            closed_eye(dst, ex_l, ey, 40 * far_l, 46, ink=santa_ink)
            closed_eye(dst, ex_r, ey, 40 * far_r, 46, ink=santa_ink)
        # white bushy eyebrows
        brow(dst, arc_pts(ex_l, cy - 80, 46, 20, 200, 335), 17, (250, 250, 252))
        brow(dst, arc_pts(ex_r, cy - 80, 46, 20, 205, 340), 17, (250, 250, 252))
        eye_feats.append(dict(id="left", side="left", **_socket(ex_l, ey, 40 * far_l, 46, -4)))
        eye_feats.append(dict(id="right", side="right", **_socket(ex_r, ey, 40 * far_r, 46, 4)))

    # big round rosy nose
    nx, ny = cx, cy + 48
    ball(dst, nx, ny, 46, 42, (255, 172, 158), (232, 84, 82), (168, 44, 56), ow=6)
    paint(dst, soft_mask(m_ellipse(nx - 16, ny - 15, 15, 10, -20), 1.5), (255, 240, 236), 0.75)

    # big fluffy white beard covering chin and neck base (drawn first)
    beard_pts = [(cx - 196 + fx * 0.4, cy + 62), (cx - 236 + fx * 0.4, cy + 150), (cx - 202, cy + 244),
                 (cx - 112, cy + 292), (cx, cy + 306), (cx + 112, cy + 292), (cx + 202, cy + 244),
                 (cx + 236 + fx * 0.4, cy + 150), (cx + 196 + fx * 0.4, cy + 62),
                 (cx + 130 + fx * 0.6, cy + 108), (cx + 60 + fx * 0.8, cy + 100), (cx + fx * 0.8, cy + 104),
                 (cx - 60 + fx * 0.8, cy + 100), (cx - 130 + fx * 0.6, cy + 108)]
    bm = m_poly(beard_pts, smooth=True)
    ring = cv2.dilate(bm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    paint(dst, ring, OUT)
    paint_grad(dst, bm, cx, cy + 190, 250, 200, (255, 255, 255), (244, 246, 252), (196, 207, 224))
    # beard clumps / shading swirls
    for i, (bx, by, br) in enumerate([(cx - 152, cy + 190, 64), (cx + 152, cy + 190, 64),
                                      (cx - 76, cy + 244, 62), (cx + 76, cy + 244, 62), (cx, cy + 236, 68)]):
        cm = m_ellipse(bx, by, br, br * 0.72) * bm
        paint(dst, soft_mask(cm, 5.0), (222, 230, 244), 0.32)
        hlm = m_ellipse(bx - 14, by - 22, br * 0.5, br * 0.24, -15) * bm
        paint(dst, soft_mask(hlm, 2.5), (255, 255, 255), 0.55)

    # big white moustache: two swooping lobes over the beard, framing the smile
    for s in (-1, 1):
        pts = [(nx + s * 6, ny + 26)]
        pts += bez((nx + s * 6, ny + 26), (nx + s * 64, ny + 18), (nx + s * 150, ny + 32), (nx + s * 176, ny + 76))
        pts += bez((nx + s * 176, ny + 76), (nx + s * 152, ny + 108), (nx + s * 84, ny + 104), (nx + s * 46, ny + 76))
        pts += [(nx + s * 6, ny + 60)]
        m = m_poly(pts, smooth=True)
        ring = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        paint(dst, ring, OUT)
        paint_grad(dst, m, nx + s * 80, ny + 60, 120, 70, (255, 255, 255), (243, 246, 252), (200, 214, 232))
        paint(dst, soft_mask(m_ellipse(nx + s * 92, ny + 48, 46, 18, s * 12) * m, 2.0), (255, 255, 255), 0.6)

    # mouth in the gap under the moustache (over the beard): half = existing smile,
    # open = bigger laugh, closed = drawn smile line
    if mouth == "half":
        smile(dst, nx, ny + 66, w=76, h=58, open_mouth=True, tongue=True, teeth=False, lip=(104, 30, 36))
    elif mouth == "open":
        smile(dst, nx, ny + 64, w=90, h=76, open_mouth=True, tongue=True, teeth=True, lip=(104, 30, 36))
    else:
        smile(dst, nx, ny + 62, w=74, h=42, open_mouth=False, outline=OUT)

    # ---- red hat, floppy to one side (ordered contour, mirrored for the other side)
    side = -turn if turn != 0 else 1  # tip flops away from gaze in 3/4
    hat_pts = [(164, 214), (178, 126), (246, 46), (356, 12), (462, 26), (540, 78),
               (596, 128), (642, 112), (662, 148), (616, 172), (530, 168),
               (452, 190), (384, 204), (300, 200), (210, 206)]
    pom_x, pom_y = 642, 146
    if side < 0:
        hat_pts = [(2 * 384 - px_, py_) for px_, py_ in hat_pts]
        pom_x = 2 * 384 - pom_x
    hm = m_poly(hat_pts, smooth=True)
    ring = cv2.dilate(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    paint(dst, ring, OUT)
    paint_grad(dst, hm, 384, 120, 330, 160, (250, 84, 82), (218, 32, 42), (158, 16, 28))
    sgn = 1 if side > 0 else -1
    fold = m_poly([(384 + 120 * sgn, 96), (384 + 212 * sgn, 150),
                   (384 + 170 * sgn, 164), (384 + 96 * sgn, 132)], smooth=True) * hm
    paint(dst, soft_mask(fold, 4.0), (140, 14, 26), 0.28)
    _add_glow_inner(dst, hm, 290, 96, 110, 48, (255, 225, 215), 0.32)
    # hat cuff / white fur brim around forehead
    brim_pts = [(152, 204), (188, 172), (280, 160), (384, 156), (488, 160), (580, 172), (616, 204),
                (592, 248), (500, 230), (384, 224), (268, 230), (176, 248)]
    brm = m_poly(brim_pts, smooth=True)
    ring = cv2.dilate(brm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    paint(dst, ring, OUT)
    paint_grad(dst, brm, 384, 200, 280, 70, (255, 255, 255), (244, 246, 252), (196, 208, 226))
    for i in range(10):
        bx = 190 + i * 42
        paint(dst, soft_mask(m_ellipse(bx, 214 + (i % 2) * 8, 25, 19) * brm, 2.2), (206, 216, 232), 0.42)
    # fluffy white pompom at the hat tip
    ball(dst, pom_x, pom_y, 62, 58, (255, 255, 255), (240, 244, 250), (194, 206, 224), ow=7)
    for a in range(5):
        ang = math.radians(a * 72 + 15)
        paint(dst, soft_mask(m_ellipse(pom_x + 27 * math.cos(ang), pom_y + 25 * math.sin(ang), 17, 13), 2.0),
              (204, 214, 230), 0.35)

    # anchor: eye midpoint, chin (bottom of beard), crown top
    eye_l = [round(cx + ey_shift, 1), ey]
    feat = {"eyes": eye_feats,
            "mouth": {"shape": "ellipse", "center": [round(nx, 1), round(ny + 84, 1)],
                      "rx": 90.0, "ry": 54.0,
                      "rect": [round(nx - 90, 1), round(ny + 30, 1), round(nx + 90, 1), round(ny + 138, 1)]}}
    return dst, dict(eye_line=eye_l, chin_point=[cx + fx * 0.6, 650], neck_width=300,
                     crown=[384, 18], face_width=472, face_center=[384, 352]), feat


# ---------------------------------------------------------------- Reindeer
REIN = dict(light=(232, 178, 128), base=(196, 132, 86), shade=(140, 84, 52))


def _antler(dst, x, y, s, flip=1, outline=OUT, turn_shift=0.0):
    """Branching antler rooted at (x,y); s = scale, flip = +1/-1 side."""
    pts_main = [(x, y), (x + flip * 22 * s, y - 58 * s), (x + flip * 48 * s, y - 112 * s),
                (x + flip * 70 * s, y - 168 * s)]
    branches = [
        ([(x + flip * 28 * s, y - 78 * s), (x + flip * 8 * s, y - 128 * s), (x + flip * 2 * s, y - 172 * s)], 25 * s),
        ([(x + flip * 50 * s, y - 120 * s), (x + flip * 92 * s, y - 134 * s), (x + flip * 124 * s, y - 162 * s)], 24 * s),
        ([(x + flip * 64 * s, y - 154 * s), (x + flip * 46 * s, y - 198 * s), (x + flip * 40 * s, y - 232 * s)], 21 * s),
    ]
    width = 27 * s
    # outline pass then amber pass
    for pts, w in [(pts_main, width)] + [(b[0], b[1]) for b in branches]:
        paint(dst, m_stroke(pts, w + 15, closed=False), outline)
    for pts, w in [(pts_main, width)] + [(b[0], b[1]) for b in branches]:
        paint(dst, m_stroke(pts, w), (206, 154, 98))
    for pts, w in [(pts_main, width * 0.42)]:
        paint(dst, m_stroke([(px - 3 * s, py - 2 * s) for px, py in pts], w), (238, 200, 150), 0.55)


def draw_reindeer(view, mouth="half", eye="open"):
    dst = new_canvas()
    prof = view in PROFILE_VIEWS
    turn = TURN.get(view, 0)
    fx = turn * (PROFILE_FX if prof else 52.0)
    is_back = view == "back"
    cx, cy, rx, ry = 384, 372, 228, 214

    if is_back:
        # ears from behind
        for s in (-1, 1):
            ear = [(cx + s * 156, cy - 104), (cx + s * 250, cy - 226), (cx + s * 306, cy - 150),
                   (cx + s * 276, cy - 62), (cx + s * 200, cy - 44)]
            em = m_poly(ear, smooth=True)
            ring = cv2.dilate(em, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
            paint(dst, ring, OUT)
            paint_grad(dst, em, cx + s * 240, cy - 150, 100, 100, (216, 164, 120), (176, 118, 76), (130, 78, 48))
            paint(dst, m_ellipse(cx + s * 246, cy - 150, 36, 52, -s * 28) * em, (236, 200, 172), 0.5)
        _antler(dst, cx - 142, cy - 150, 1.22, -1)
        _antler(dst, cx + 142, cy - 150, 1.22, 1)
        ball(dst, cx, cy, rx, ry, (222, 172, 124), (184, 122, 78), (128, 76, 48), ow=7)
        # darker back-of-head fur patches
        for i in range(7):
            ang = i * 0.9 + 0.3
            bx = cx + math.cos(ang) * 120
            by = cy + math.sin(ang) * 105 + 12
            paint(dst, soft_mask(m_ellipse(bx, by, 46, 34, math.degrees(ang)), 4.0) * m_ellipse(cx, cy, rx, ry),
                  (128, 76, 46), 0.20)
        # neck ruff cream edge
        ball(dst, cx, cy + 170, 150, 70, (250, 238, 218), (232, 210, 178), (190, 160, 126), ow=6)
        return dst, dict(eye_line=[384, 344], chin_point=[384, 620], neck_width=310,
                         crown=[384, 88], face_width=456, face_center=[384, 372]), {"eyes": [], "mouth": None}

    # ears behind head (profile: back ear full, far ear omitted)
    ear_near = -turn if turn != 0 else 0
    if prof:
        ear_set = ((-turn, 1.05),)
    else:
        ear_set = ((-1, 1.0 if ear_near != 1 else 0.78), (1, 1.0 if ear_near != -1 else 0.78))
    for s, sc_ in ear_set:
        ex = cx + s * 176 + (fx * 0.25 if s * turn > 0 else 0)
        ey = cy - 100
        # far ear slightly tucked
        ang = s * (28 if turn == 0 else 22)
        ear = [(ex, ey), (ex + s * 78 * sc_ + s * 22, ey - 96 * sc_), (ex + s * 130 * sc_ + s * 24, ey - 62 * sc_),
               (ex + s * 112 * sc_ + s * 18, ey + 12), (ex + s * 56 * sc_, ey + 18)]
        em = m_poly(ear, smooth=True)
        ring = cv2.dilate(em, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        paint(dst, ring, OUT)
        paint_grad(dst, em, ex + s * 60, ey - 40, 85, 80, (224, 172, 126), (182, 122, 80), (130, 80, 50))
        inner = [(ex + s * 30, ey - 6), (ex + s * 76 * sc_, ey - 68 * sc_), (ex + s * 104 * sc_, ey - 44 * sc_),
                 (ex + s * 84 * sc_, ey - 6)]
        paint(dst, m_poly(inner, smooth=True) * em, (246, 206, 190), 0.85)
        paint(dst, soft_mask(m_ellipse(ex + s * 62, ey - 36, 22, 14, s * 30) * em, 2.5), (255, 230, 220), 0.5)

    # antlers behind top of head (profile: back antler as in 3/4, far antler smaller and tucked)
    if prof:
        _antler(dst, cx - turn * 128 + fx * 0.25, cy - 140, 1.20, -turn)
        _antler(dst, cx + turn * 52 + fx * 0.25, cy - 148, 0.98, turn)
    else:
        _antler(dst, cx - 128 + fx * 0.25, cy - 140, 1.20 + (0.0 if turn >= 0 else -0.04), -1)
        _antler(dst, cx + 128 + fx * 0.25, cy - 140, 1.20 + (0.0 if turn <= 0 else -0.04), 1)

    # head ball
    ball(dst, cx, cy, rx, ry, REIN["light"], REIN["base"], REIN["shade"], ow=7)
    _add_glow_inner(dst, m_ellipse(cx, cy, rx, ry), cx - 96 + fx * 0.3, cy - 104, 84, 46, (255, 232, 200), 0.30)

    # cream muzzle pad
    mx, my = cx + fx * 1.25, cy + 78
    muzzle = m_ellipse(mx, my, 132, 96)
    paint(dst, cv2.dilate(muzzle, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))), OUT)
    paint_grad(dst, muzzle, mx, my, 132, 96, (255, 248, 236), (246, 230, 208), (214, 190, 158))
    # fur tuft on forehead
    for i, (tx, ty, tr) in enumerate([(cx - 34 + fx * 0.5, cy - 146, 34), (cx + 6 + fx * 0.5, cy - 158, 40),
                                      (cx + 42 + fx * 0.5, cy - 142, 32)]):
        ball(dst, tx, ty, tr, tr * 0.9, (250, 224, 190), (222, 172, 124), (170, 112, 70), ow=5)

    # eyes
    ey = cy - 40
    ex_l = cx - 98
    ex_r = cx + 98
    far_l = 1.0 if turn >= 0 else 0.88
    far_r = 1.0 if turn <= 0 else 0.88
    rein_iris, rein_dark = (126, 78, 46), (38, 22, 18)
    rein_ink = (58, 32, 20)
    eye_feats = []
    if prof:
        # profile: near eye + brow only; far eye fades away from l34/r34
        ex_n = ex_r if turn > 0 else ex_l
        eys = ey
        if eye == "open":
            glossy_eye(dst, ex_n, eys, 44, 50, tilt=5 * turn, iris=rein_iris, dark=rein_dark)
            paint(dst, m_stroke(arc_pts(ex_n, eys + 24, 46, 30, 25, 155), 8), (112, 64, 40), 0.55)
        elif eye == "half":
            sleepy_eye(dst, ex_n, eys, 44, 50, tilt=5 * turn, iris=rein_iris, dark=rein_dark,
                       ink=rein_ink)
        else:
            closed_eye(dst, ex_n, eys, 44, 50, ink=rein_ink)
        brow(dst, arc_pts(ex_n, eys - 72, 42, 18, 200 if turn < 0 else 208, 332 if turn < 0 else 340), 13, (150, 94, 58))
        eye_feats.append(dict(id="near", side="left" if turn < 0 else "right", **_socket(ex_n, eys, 44, 50, 5 * turn)))
    else:
        if eye == "open":
            glossy_eye(dst, ex_l, ey, 44 * far_l, 50, tilt=-5, iris=rein_iris, dark=rein_dark)
            glossy_eye(dst, ex_r, ey, 44 * far_r, 50, tilt=5, iris=rein_iris, dark=rein_dark)
            # happy lower lids/cheeks lift
            paint(dst, m_stroke(arc_pts(ex_l, ey + 24, 46 * far_l, 30, 25, 155), 8), (112, 64, 40), 0.55)
            paint(dst, m_stroke(arc_pts(ex_r, ey + 24, 46 * far_r, 30, 25, 155), 8), (112, 64, 40), 0.55)
        elif eye == "half":
            sleepy_eye(dst, ex_l, ey, 44 * far_l, 50, tilt=-5, iris=rein_iris, dark=rein_dark,
                       ink=rein_ink)
            sleepy_eye(dst, ex_r, ey, 44 * far_r, 50, tilt=5, iris=rein_iris, dark=rein_dark,
                       ink=rein_ink)
        else:
            closed_eye(dst, ex_l, ey, 44 * far_l, 50, ink=rein_ink)
            closed_eye(dst, ex_r, ey, 44 * far_r, 50, ink=rein_ink)
        # eyebrows
        brow(dst, arc_pts(ex_l, ey - 72, 42, 18, 200, 332), 13, (150, 94, 58))
        brow(dst, arc_pts(ex_r, ey - 72, 42, 18, 208, 340), 13, (150, 94, 58))
        eye_feats.append(dict(id="left", side="left", **_socket(ex_l, ey, 44 * far_l, 50, -5)))
        eye_feats.append(dict(id="right", side="right", **_socket(ex_r, ey, 44 * far_r, 50, 5)))

    # rosy glossy red nose
    nx, ny = cx, cy + 58
    ball(dst, nx, ny, 50, 46, (255, 150, 140), (224, 56, 62), (140, 26, 40), ow=6)
    paint(dst, soft_mask(m_ellipse(nx - 17, ny - 16, 18, 11, -22), 1.5), (255, 244, 240), 0.85)
    paint(dst, soft_mask(m_ellipse(nx + 14, ny + 17, 10, 6, -22), 1.2), (255, 190, 185), 0.5)

    # smile: half = existing smile, open = bigger laugh, closed = drawn smile line
    if mouth == "half":
        smile(dst, nx, ny + 44, w=66, h=44, open_mouth=True, tongue=True, lip=(96, 42, 36), tongue_col=(255, 140, 144))
    elif mouth == "open":
        smile(dst, nx, ny + 42, w=82, h=60, open_mouth=True, tongue=True, teeth=True, lip=(96, 42, 36),
              tongue_col=(255, 140, 144))
    else:
        smile(dst, nx, ny + 44, w=62, h=40, open_mouth=False, outline=OUT)
    # cheek blush (profile: visible back cheek only, clear of the muzzle pad)
    if prof:
        soft_blush(dst, cx - turn * 150 + fx * 0.35, cy + 42, 46, 32, (255, 120, 110), 0.35, 7)
    else:
        soft_blush(dst, cx - 156 + fx * 0.5, cy + 42, 46, 32, (255, 120, 110), 0.35, 7)
        soft_blush(dst, cx + 156 + fx * 0.5, cy + 42, 46, 32, (255, 120, 110), 0.35, 7)

    # cream neck ruff at base
    ruff = m_poly([(cx - 150, cy + 196), (cx - 96, cy + 236), (cx, cy + 250), (cx + 96, cy + 236),
                   (cx + 150, cy + 196), (cx + 70, cy + 200), (cx, cy + 190), (cx - 70, cy + 200)], smooth=True)
    ring = cv2.dilate(ruff, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    paint(dst, ring, OUT)
    paint_grad(dst, ruff, cx, cy + 220, 150, 60, (255, 248, 236), (242, 228, 206), (206, 184, 152))

    feat = {"eyes": eye_feats,
            "mouth": {"shape": "ellipse", "center": [round(nx, 1), round(ny + 72, 1)],
                      "rx": 82.0, "ry": 52.0,
                      "rect": [round(nx - 82, 1), round(ny + 20, 1), round(nx + 82, 1), round(ny + 124, 1)]}}
    return dst, dict(eye_line=[cx, ey], chin_point=[cx + fx * 1.2, cy + 250],
                     neck_width=310, crown=[384, 96], face_width=456, face_center=[384, 372]), feat


# ---------------------------------------------------------------- Snowman
def draw_snowman(view, mouth="half", eye="open"):
    dst = new_canvas()
    prof = view in PROFILE_VIEWS
    turn = TURN.get(view, 0)
    fx = turn * (PROFILE_FX if prof else 52.0)
    is_back = view == "back"
    cx, cy, rx, ry = 384, 392, 236, 220
    WH_L, WH_B, WH_S = (255, 255, 255), (236, 244, 252), (184, 204, 228)

    if is_back:
        ball(dst, cx, cy, rx, ry, WH_L, WH_B, WH_S, ow=7)
        # top hat from behind
        brim = m_round_rect(cx - 214, cy - 250, cx + 214, cy - 190, 28)
        ring = cv2.dilate(brim, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        paint(dst, ring, OUT)
        paint_grad(dst, brim, cx, cy - 220, 220, 36, (86, 84, 96), (52, 50, 62), (28, 28, 38))
        top = m_round_rect(cx - 132, cy - 428, cx + 132, cy - 214, 22)
        ring = cv2.dilate(top, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        paint(dst, ring, OUT)
        paint_grad(dst, top, cx - 40, cy - 330, 160, 140, (96, 92, 108), (54, 52, 66), (26, 26, 36))
        band = m_round_rect(cx - 132, cy - 262, cx + 132, cy - 216, 8) * top
        paint_grad(dst, band, cx, cy - 240, 150, 26, (255, 110, 100), (214, 30, 42), (150, 14, 28))
        _add_glow_inner(dst, top, cx - 60, cy - 380, 46, 26, (255, 255, 255), 0.18)
        # sparkle snow crystals on back
        for sx_, sy_, r_ in [(cx - 110, cy - 20, 22), (cx + 90, cy + 60, 18), (cx + 130, cy - 80, 14)]:
            for a in range(3):
                ang = math.radians(a * 60)
                paint(dst, m_stroke([(sx_ - math.cos(ang) * r_, sy_ - math.sin(ang) * r_),
                                     (sx_ + math.cos(ang) * r_, sy_ + math.sin(ang) * r_)], 5), (170, 200, 232), 0.55)
        return dst, dict(eye_line=[384, 372], chin_point=[384, 612], neck_width=320,
                         crown=[384, -36 + 430], face_width=472, face_center=[384, 392]), {"eyes": [], "mouth": None}

    # carrot nose drawn after eyes? draw head, face, carrot on top
    ball(dst, cx, cy, rx, ry, WH_L, WH_B, WH_S, ow=7)
    _add_glow_inner(dst, m_ellipse(cx, cy, rx, ry), cx - 96, cy - 116, 92, 46, (255, 255, 255), 0.85)
    if prof:
        soft_blush(dst, cx - turn * 140 + fx * 0.42, cy + 44, 52, 36, (255, 126, 140), 0.50, 7)
    else:
        soft_blush(dst, cx - 142 + fx * 0.5, cy + 44, 52, 36, (255, 126, 140), 0.50, 7)
        soft_blush(dst, cx + 142 + fx * 0.5, cy + 44, 52, 36, (255, 126, 140), 0.50, 7)

    ey = cy - 28
    ex_l, ex_r = cx - 92, cx + 92
    far_l = 1.0 if turn >= 0 else 0.86
    far_r = 1.0 if turn <= 0 else 0.86
    snow_ink = (22, 24, 30)
    eye_feats = []
    if prof:
        # profile: near coal eye + twig brow only
        ex_n = ex_r if turn > 0 else ex_l
        if eye == "open":
            glossy_eye(dst, ex_n, ey, 40, 46, tilt=3 * turn, kind="coal")
        elif eye == "half":
            sleepy_eye(dst, ex_n, ey, 40, 46, tilt=3 * turn, kind="coal", ink=snow_ink)
        else:
            closed_eye(dst, ex_n, ey, 40, 46, ink=snow_ink)
        brow(dst, arc_pts(ex_n, ey - 74, 42, 16, 200 if turn < 0 else 205, 335 if turn < 0 else 340), 11, (112, 74, 48))
        eye_feats.append(dict(id="near", side="left" if turn < 0 else "right", **_socket(ex_n, ey, 40, 46, 3 * turn)))
    else:
        if eye == "open":
            glossy_eye(dst, ex_l, ey, 40 * far_l, 46, tilt=-3, kind="coal")
            glossy_eye(dst, ex_r, ey, 40 * far_r, 46, tilt=3, kind="coal")
        elif eye == "half":
            sleepy_eye(dst, ex_l, ey, 40 * far_l, 46, tilt=-3, kind="coal", ink=snow_ink)
            sleepy_eye(dst, ex_r, ey, 40 * far_r, 46, tilt=3, kind="coal", ink=snow_ink)
        else:
            closed_eye(dst, ex_l, ey, 40 * far_l, 46, ink=snow_ink)
            closed_eye(dst, ex_r, ey, 40 * far_r, 46, ink=snow_ink)
        # twig eyebrows
        brow(dst, arc_pts(ex_l, ey - 74, 42, 16, 200, 335), 11, (112, 74, 48))
        brow(dst, arc_pts(ex_r, ey - 74, 42, 16, 205, 340), 11, (112, 74, 48))
        eye_feats.append(dict(id="left", side="left", **_socket(ex_l, ey, 40 * far_l, 46, -3)))
        eye_feats.append(dict(id="right", side="right", **_socket(ex_r, ey, 40 * far_r, 46, 3)))

    # coal smile: half = existing open smile, open = bigger laugh, closed = drawn smile line
    mxs = cx
    if mouth == "half":
        smile(dst, mxs, cy + 104, w=88, h=46, open_mouth=True, tongue=False, lip=(70, 40, 44), teeth=False)
    elif mouth == "open":
        smile(dst, mxs, cy + 104, w=102, h=62, open_mouth=True, tongue=True, lip=(70, 40, 44),
              tongue_col=(140, 200, 240), teeth=False)
    else:
        smile(dst, mxs, cy + 104, w=82, h=42, open_mouth=False, outline=OUT)
    # carrot nose: base between the eyes, tapering toward a tip that points
    # slightly toward the gaze side in 3/4 views and further sideways in profile
    nx, ny = cx, cy + 38
    tx_ = nx + turn * (70 if prof else 44) + (10 if turn == 0 else 0)
    ty_ = ny + (64 if prof else 78 - abs(turn) * 8)
    nm = m_poly([(nx - 42, ny - 6), (nx - 26, ny - 30), (nx + 26, ny - 30), (nx + 42, ny - 6),
                 (nx + 30, ny + 38), (tx_ + 10, ty_ - 6), (tx_, ty_ + 16),
                 (tx_ - 8, ty_ - 10), (nx - 30, ny + 40)], smooth=True)
    ring = cv2.dilate(nm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    paint(dst, ring, OUT)
    paint_grad(dst, nm, nx - 6, ny + 24, 70, 100, (255, 198, 110), (247, 134, 44), (186, 78, 24))
    for k in range(3):
        t_ = (k + 1) / 4.0
        mx_ = nx + (tx_ - nx) * t_ * 0.55 - 4
        my_ = ny + (ty_ - ny) * t_ * 0.62
        ww_ = 27 - k * 6
        paint(dst, soft_mask(m_ellipse(mx_, my_, ww_, 4.2, 14), 1.0) * nm, (255, 216, 142), 0.45)
        paint(dst, soft_mask(m_ellipse(mx_ + 2, my_ + 6, ww_ * 0.9, 3.6, 14), 1.0) * nm, (170, 70, 22), 0.32)
    paint(dst, soft_mask(m_ellipse(nx - 12, ny - 20, 12, 6, -15) * nm, 1.2), (255, 246, 224), 0.7)

    # top hat
    brim = m_round_rect(cx - 214, cy - 252, cx + 214, cy - 192, 28)
    ring = cv2.dilate(brim, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    paint(dst, ring, OUT)
    paint_grad(dst, brim, cx, cy - 222, 220, 36, (90, 88, 100), (52, 50, 62), (28, 28, 38))
    top = m_round_rect(cx - 132, cy - 430, cx + 132, cy - 216, 22)
    ring = cv2.dilate(top, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    paint(dst, ring, OUT)
    paint_grad(dst, top, cx - 40, cy - 332, 160, 140, (98, 94, 110), (54, 52, 66), (26, 26, 36))
    band = m_round_rect(cx - 132, cy - 264, cx + 132, cy - 218, 8) * top
    paint_grad(dst, band, cx, cy - 242, 150, 26, (255, 112, 102), (214, 30, 42), (150, 14, 28))
    _add_glow_inner(dst, top, cx - 62, cy - 382, 46, 26, (255, 255, 255), 0.20)
    # holly sprig on the band (front / near side)
    hx = cx - 70 + fx * 0.5
    hy = cy - 240
    for s, ang_ in ((-1, -32), (1, 30)):
        leaf = m_ellipse(hx + s * 28, hy - 4 + s * 1, 30, 15, ang_)
        paint(dst, cv2.dilate(leaf, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))), (22, 66, 34))
        paint(dst, leaf, (64, 166, 78))
        paint(dst, soft_mask(m_ellipse(hx + s * 22, hy - 8, 16, 5, ang_), 1.2) * leaf, (170, 235, 160), 0.55)
    for dx_, dy_ in ((-6, 4), (7, 2), (0, 12)):
        ball(dst, hx + dx_, hy + dy_, 10, 10, (255, 110, 100), (220, 36, 46), (150, 16, 28), ow=3)

    # snow sparkle dots
    for sx_, sy_, r_ in [(cx - 168, cy - 86, 13), (cx + 182, cy - 120, 10), (cx + 150, cy + 132, 9)]:
        paint(dst, m_ellipse(sx_, sy_, r_, r_ * 1.1), (255, 255, 255), 0.8)

    feat = {"eyes": eye_feats,
            "mouth": {"shape": "ellipse", "center": [round(mxs, 1), round(cy + 132, 1)],
                      "rx": 104.0, "ry": 54.0,
                      "rect": [round(mxs - 104, 1), round(cy + 78, 1), round(mxs + 104, 1), round(cy + 186, 1)]}}
    return dst, dict(eye_line=[cx, ey], chin_point=[cx, cy + ry],
                     neck_width=330, crown=[384, cy - 430], face_width=472, face_center=[384, 392]), feat


# ---------------------------------------------------------------- Elf
ELF = dict(light=(255, 224, 196), base=(255, 198, 164), shade=(224, 148, 118))


def draw_elf(view, mouth="half", eye="open"):
    dst = new_canvas()
    prof = view in PROFILE_VIEWS
    turn = TURN.get(view, 0)
    fx = turn * (PROFILE_FX if prof else 52.0)
    is_back = view == "back"
    cx, cy, rx, ry = 384, 372, 224, 214

    if is_back:
        # back of head: hair, ears, hat back
        ball(dst, cx, cy, rx, ry, (240, 198, 150), (212, 140, 96), (150, 88, 58), ow=7)
        # hair swirls
        for i, (hx, hy, hr) in enumerate([(cx - 120, cy + 40, 80), (cx + 120, cy + 40, 80), (cx, cy + 110, 92)]):
            ball(dst, hx, hy, hr, hr * 0.8, (248, 208, 158), (220, 148, 100), (152, 90, 58), ow=6)
        for s in (-1, 1):
            ear = [(cx + s * 180, cy - 24), (cx + s * 292, cy - 86), (cx + s * 316, cy - 28),
                   (cx + s * 258, cy + 34), (cx + s * 186, cy + 36)]
            em = m_poly(ear, smooth=True)
            paint(dst, cv2.dilate(em, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))), OUT)
            paint_grad(dst, em, cx + s * 250, cy, 80, 66, (255, 224, 196), (244, 184, 150), (206, 132, 108))
        # hat back (green cone flopping to side)
        side = 1
        hat_pts = [(cx - 190, cy - 128), (cx - 110, cy - 250), (cx + 30, cy - 330), (cx + 170, cy - 318),
                   (cx + 250, cy - 250), (cx + 268, cy - 196), (cx + 150, cy - 168), (cx + 10, cy - 148),
                   (cx - 110, cy - 132)]
        hm = m_poly(hat_pts, smooth=True)
        paint(dst, cv2.dilate(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))), OUT)
        paint_grad(dst, hm, cx, cy - 240, 230, 120, (110, 220, 110), (42, 162, 72), (22, 102, 50))
        _add_glow_inner(dst, hm, cx - 40, cy - 300, 80, 34, (220, 255, 200), 0.35)
        band = m_poly([(cx - 176, cy - 160), (cx - 136, cy - 200), (cx + 170, cy - 196), (cx + 172, cy - 148),
                       (cx + 10, cy - 154)], smooth=True)
        paint(dst, cv2.dilate(band, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))), OUT)
        paint_grad(dst, band, cx, cy - 174, 180, 26, (255, 132, 110), (214, 38, 46), (152, 18, 30))
        ball(dst, cx + 262, cy - 210, 46, 46, (255, 236, 160), (250, 196, 66), (196, 130, 30), ow=6)
        paint(dst, soft_mask(m_ellipse(cx + 248, cy - 224, 14, 10, -20), 1.4), (255, 252, 230), 0.8)
        return dst, dict(eye_line=[384, 350], chin_point=[384, 596], neck_width=280,
                         crown=[384, 40], face_width=470, face_center=[384, 372]), {"eyes": [], "mouth": None}

    # ---- ears (pointed, swept up and out so the eye-line silhouette stays the face;
    #      profile: back ear full, far ear omitted)
    for s in ((-turn,) if prof else (-1, 1)):
        far = turn != 0 and s * turn > 0
        es = 1.06 if prof else (0.86 if far else 1.0)
        ex = cx + s * 152 + fx * 0.2
        ey = cy - 62
        ear = [(ex, ey + 24), (cx + s * 232 * es, cy - 128), (cx + s * 310 * es, cy - 196),
               (cx + s * 292 * es, cy - 118), (cx + s * 256 * es, cy - 56), (cx + s * 186 * es, cy - 22)]
        em = m_poly(ear, smooth=True)
        paint(dst, cv2.dilate(em, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))), OUT)
        paint_grad(dst, em, ex + s * 60, ey - 50, 100, 90, ELF["light"], ELF["base"], ELF["shade"])
        inner = [(ex + s * 12, ey + 6), (cx + s * 220 * es, cy - 112), (cx + s * 282 * es, cy - 166),
                 (cx + s * 262 * es, cy - 106), (cx + s * 232 * es, cy - 66), (cx + s * 176 * es, cy - 34)]
        paint(dst, m_poly(inner, smooth=True) * em, (255, 176, 168), 0.62)
        paint(dst, soft_mask(m_ellipse(cx + s * 232 * es, cy - 116, 34, 12, -s * 38) * em, 2.2), (255, 232, 222), 0.55)

    # ---- face ball
    ball(dst, cx, cy, rx, ry, ELF["light"], ELF["base"], ELF["shade"], ow=7)
    _add_glow_inner(dst, m_ellipse(cx, cy, rx, ry), cx - 96 + fx * 0.3, cy - 102, 82, 44, (255, 246, 234), 0.45)

    # auburn hair fringe under hat (profile: fringe slides a little with the gaze)
    hfx = fx * 0.45 if prof else 0.0
    hair_pts = [(cx - 206 + hfx, cy - 96), (cx - 150 + hfx, cy - 150), (cx - 60 + hfx, cy - 150), (cx + 20 + hfx, cy - 156),
                (cx + 110 + hfx, cy - 146), (cx + 190 + hfx, cy - 100), (cx + 214 + hfx, cy - 54), (cx + 160 + hfx, cy - 84),
                (cx + 100 + hfx, cy - 66), (cx + 36 + hfx, cy - 88), (cx - 30 + hfx, cy - 60), (cx - 96 + hfx, cy - 88),
                (cx - 160 + hfx, cy - 62)]
    hm = m_poly(hair_pts, smooth=True)
    paint(dst, cv2.dilate(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))), OUT)
    paint_grad(dst, hm, cx + hfx, cy - 110, 200, 80, (252, 196, 128), (216, 132, 76), (150, 82, 48))
    for i in range(5):
        sx = cx - 140 + i * 70 + hfx
        paint(dst, soft_mask(m_ellipse(sx, cy - 106, 32, 18, -14), 2.5) * hm, (255, 226, 168), 0.35)

    # cheeks blush (profile: visible back cheek only)
    if prof:
        soft_blush(dst, cx - turn * 120 + fx * 0.3, cy + 56, 50, 34, (255, 112, 118), 0.42, 7)
    else:
        soft_blush(dst, cx - 140 + fx * 0.55, cy + 56, 50, 34, (255, 112, 118), 0.42, 7)
        soft_blush(dst, cx + 140 + fx * 0.55, cy + 56, 50, 34, (255, 112, 118), 0.42, 7)

    # eyes: bright green iris with big highlights
    ey = cy - 6
    ex_l, ex_r = cx - 90, cx + 90
    far_l = 1.0 if turn >= 0 else 0.87
    far_r = 1.0 if turn <= 0 else 0.87
    elf_iris, elf_dark = (104, 176, 74), (30, 60, 34)
    elf_ink = (52, 34, 24)
    eye_feats = []
    if prof:
        # profile: near eye + brow only
        ex_n = ex_r if turn > 0 else ex_l
        if eye == "open":
            glossy_eye(dst, ex_n, ey, 42, 48, tilt=4 * turn, iris=elf_iris, dark=elf_dark)
        elif eye == "half":
            sleepy_eye(dst, ex_n, ey, 42, 48, tilt=4 * turn, iris=elf_iris, dark=elf_dark,
                       ink=elf_ink)
        else:
            closed_eye(dst, ex_n, ey, 42, 48, ink=elf_ink)
        brow(dst, arc_pts(ex_n, ey - 76, 42, 17, 205, 335), 12, (176, 104, 62))
        eye_feats.append(dict(id="near", side="left" if turn < 0 else "right", **_socket(ex_n, ey, 42, 48, 4 * turn)))
    else:
        if eye == "open":
            glossy_eye(dst, ex_l, ey, 42 * far_l, 48, tilt=-4, iris=elf_iris, dark=elf_dark)
            glossy_eye(dst, ex_r, ey, 42 * far_r, 48, tilt=4, iris=elf_iris, dark=elf_dark)
        elif eye == "half":
            sleepy_eye(dst, ex_l, ey, 42 * far_l, 48, tilt=-4, iris=elf_iris, dark=elf_dark,
                       ink=elf_ink)
            sleepy_eye(dst, ex_r, ey, 42 * far_r, 48, tilt=4, iris=elf_iris, dark=elf_dark,
                       ink=elf_ink)
        else:
            closed_eye(dst, ex_l, ey, 42 * far_l, 48, ink=elf_ink)
            closed_eye(dst, ex_r, ey, 42 * far_r, 48, ink=elf_ink)
        brow(dst, arc_pts(ex_l, ey - 76, 42, 17, 205, 335), 12, (176, 104, 62))
        brow(dst, arc_pts(ex_r, ey - 76, 42, 17, 205, 335), 12, (176, 104, 62))
        eye_feats.append(dict(id="left", side="left", **_socket(ex_l, ey, 42 * far_l, 48, -4)))
        eye_feats.append(dict(id="right", side="right", **_socket(ex_r, ey, 42 * far_r, 48, 4)))

    # small button nose
    nx, ny = cx, cy + 48
    ball(dst, nx, ny, 30, 26, (255, 224, 202), (244, 164, 138), (186, 104, 92), ow=5)
    paint(dst, soft_mask(m_ellipse(nx - 9, ny - 8, 10, 6, -18), 1.2), (255, 246, 240), 0.7)

    # cheeky smile: half = existing open smile with a tiny tooth, open = bigger laugh,
    # closed = drawn smile line
    if mouth == "half":
        smile(dst, nx, ny + 40, w=82, h=54, open_mouth=True, tongue=True, teeth=True)
    elif mouth == "open":
        smile(dst, nx, ny + 38, w=98, h=70, open_mouth=True, tongue=True, teeth=True)
    else:
        smile(dst, nx, ny + 40, w=76, h=42, open_mouth=False, outline=OUT)
    # dimples (profile: visible back dimple only)
    for s in ((-turn,) if prof else (-1, 1)):
        paint(dst, m_stroke(arc_pts(nx + s * 100, ny + 54, 18, 22, 20 if s < 0 else 160, 150 if s < 0 else 290), 6),
              (168, 94, 74), 0.6)

    # ---- green pointed hat, tip flopping to side (ordered contour, mirrored)
    side = -turn if turn != 0 else 1
    hat_rel = [(-214, -104), (-170, -208), (-70, -290), (70, -326), (180, -300), (236, -270),
               (276, -212), (232, -196), (196, -244), (220, -170), (210, -104), (90, -126),
               (-30, -140), (-136, -124)]
    bell_rx, bell_ry = 262, -220
    if side > 0:
        hat_pts = [(cx + px_, cy + py_) for px_, py_ in hat_rel]
        bell_x, bell_y = cx + bell_rx, cy + bell_ry
    else:
        hat_pts = [(cx - px_, cy + py_) for px_, py_ in hat_rel]
        bell_x, bell_y = cx - bell_rx, cy + bell_ry
    hatm = m_poly(hat_pts, smooth=True)
    paint(dst, cv2.dilate(hatm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))), OUT)
    paint_grad(dst, hatm, cx - 20, cy - 220, 260, 150, (124, 228, 116), (42, 166, 74), (20, 100, 50))
    fold = m_poly([(cx + side * 60, cy - 280), (cx + side * 150, cy - 236), (cx + side * 210, cy - 190),
                   (cx + side * 170, cy - 216)], smooth=True) * hatm
    paint(dst, soft_mask(fold, 4.0), (18, 92, 46), 0.30)
    _add_glow_inner(dst, hatm, cx - 60, cy - 250, 90, 34, (232, 255, 214), 0.38)
    # red hat band with gold buckle
    band_pts = [(cx - 210, cy - 132), (cx - 178, cy - 178), (cx + 190, cy - 180), (cx + 212, cy - 136),
                (cx + 92, cy - 120), (cx - 30, cy - 116), (cx - 132, cy - 114)]
    bm = m_poly(band_pts, smooth=True)
    paint(dst, cv2.dilate(bm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))), OUT)
    paint_grad(dst, bm, cx, cy - 150, 200, 30, (255, 128, 104), (214, 36, 46), (150, 16, 28))
    bx, by = cx - 46 + fx * 0.4, cy - 148
    buckle = m_round_rect(bx - 34, by - 26, bx + 34, by + 26, 9)
    paint(dst, cv2.dilate(buckle, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))), (52, 32, 16))
    paint_grad(dst, buckle, bx, by, 38, 30, (255, 232, 122), (244, 188, 54), (178, 116, 24))
    innerb = m_round_rect(bx - 18, by - 13, bx + 18, by + 13, 4)
    paint(dst, innerb, (120, 72, 20))
    paint(dst, m_round_rect(bx - 10, by - 6, bx + 10, by + 6, 2), (248, 196, 64))
    # gold bell on hat tip
    ball(dst, bell_x, bell_y, 48, 48, (255, 240, 170), (250, 196, 66), (190, 126, 28), ow=6)
    paint(dst, soft_mask(m_ellipse(bell_x - 14, bell_y - 18, 15, 10, -20), 1.4), (255, 253, 232), 0.85)
    paint(dst, soft_mask(m_ellipse(bell_x, bell_y + 22, 26, 8), 1.2), (160, 100, 20), 0.55)

    feat = {"eyes": eye_feats,
            "mouth": {"shape": "ellipse", "center": [round(nx, 1), round(ny + 74, 1)],
                      "rx": 98.0, "ry": 52.0,
                      "rect": [round(nx - 98, 1), round(ny + 22, 1), round(nx + 98, 1), round(ny + 126, 1)]}}
    return dst, dict(eye_line=[cx, ey], chin_point=[cx, cy + ry],
                     neck_width=270, crown=[384, cy - 326], face_width=448, face_center=[384, 372]), feat


# ---------------------------------------------------------------- Gingerbread
GING = dict(light=(230, 170, 108), base=(196, 128, 72), shade=(140, 82, 42))


def draw_gingerbread(view, mouth="closed", eye="open"):
    dst = new_canvas()
    prof = view in PROFILE_VIEWS
    turn = TURN.get(view, 0)
    fx = turn * (PROFILE_FX if prof else 52.0)
    is_back = view == "back"
    cx, cy, rx, ry = 384, 380, 232, 226

    def head_shape():
        # round cookie head with soft scalloped cheeks
        m = m_ellipse(cx, cy, rx, ry)
        for s in (-1, 1):
            lob = m_ellipse(cx + s * 78, cy + 118, 132, 118)
            m = np.maximum(m, np.clip(lob + m, 0, 1))
        return m

    if is_back:
        hm = head_shape()
        paint(dst, cv2.dilate(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))), OUT)
        paint_grad(dst, hm, cx, cy, rx, ry, GING["light"], GING["base"], GING["shade"])
        # baked edge ring
        edge = np.clip(cv2.dilate(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) - cv2.erode(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))), 0, 1) * hm
        paint(dst, edge, (122, 70, 36), 0.45)
        # peppy candy bow + icing swirl at back top
        for s in (-1, 1):
            leaf = m_poly(bez((cx, cy - 152), (cx + s * 36, cy - 226), (cx + s * 108, cy - 220), (cx + s * 122, cy - 156))
                          + bez((cx + s * 122, cy - 156), (cx + s * 96, cy - 116), (cx + s * 34, cy - 118), (cx, cy - 152)), smooth=True)
            paint(dst, cv2.dilate(leaf, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))), OUT)
            paint_grad(dst, leaf, cx + s * 60, cy - 170, 70, 56, (255, 120, 108), (214, 34, 46), (152, 16, 30))
            paint(dst, soft_mask(m_ellipse(cx + s * 64, cy - 188, 26, 10, s * -18) * leaf, 2.0), (255, 222, 214), 0.45)
        ball(dst, cx, cy - 152, 32, 32, (255, 238, 170), (250, 198, 70), (188, 124, 28), ow=5)
        # plain cookie back: simple round icing swirl near the lower centre
        ring_pts = arc_pts(cx, cy + 54, 92, 66, 20, 330, n=30)
        paint(dst, m_stroke(ring_pts, 20), (150, 100, 60))
        paint(dst, m_stroke(ring_pts, 11), (255, 250, 242))
        return dst, dict(eye_line=[384, 348], chin_point=[384, 624], neck_width=310,
                         crown=[384, cy - 230], face_width=464, face_center=[384, 380]), {"eyes": [], "mouth": None}

    # ---- head ball (gingerbread cookie)
    hm = head_shape()
    paint(dst, cv2.dilate(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))), OUT)
    paint_grad(dst, hm, cx, cy, rx, ry, GING["light"], GING["base"], GING["shade"])
    # baked darker edge + crumb speckles + highlight
    er = cv2.erode(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
    rim = np.clip(hm - er, 0, 1)
    paint(dst, rim, (110, 60, 30), 0.38)
    _add_glow_inner(dst, hm, cx - 104, cy - 132, 86, 40, (255, 236, 204), 0.40)
    rng = np.random.default_rng(7)
    for _ in range(16):
        sx = cx + rng.uniform(-150, 150)
        sy = cy + rng.uniform(-150, 150)
        sm = m_ellipse(sx, sy, rng.uniform(2.5, 4.5), rng.uniform(2.0, 3.5), rng.uniform(0, 180)) * hm
        paint(dst, soft_mask(sm, 0.6), (120, 66, 34), 0.35)

    # white icing border wavy line near the edge
    pts = []
    for i in range(40):
        ang = 2 * math.pi * i / 40.0
        rr = 1.0 + 0.035 * math.sin(ang * 16 + 0.4)
        pts.append((cx + math.cos(ang) * rx * 0.90 * rr, cy - 4 + math.sin(ang) * ry * 0.90 * rr))
    paint(dst, m_stroke(pts, 24, closed=True), (150, 96, 54))
    paint(dst, m_stroke(pts, 14, closed=True), (255, 251, 244))
    paint(dst, soft_mask(m_stroke(pts, 6, closed=True), 1.0), (255, 255, 255), 0.5)

    # cheeks (pink icing; profile keeps both near their 3/4 positions and on the cookie)
    if prof:
        soft_blush(dst, cx - 144 + fx * (0.43 if turn > 0 else 0.40), cy + 62, 48, 34, (255, 118, 138), 0.52, 6)
        soft_blush(dst, cx + 144 + fx * (0.40 if turn > 0 else 0.43), cy + 62, 48, 34, (255, 118, 138), 0.52, 6)
    else:
        soft_blush(dst, cx - 144 + fx * 0.55, cy + 62, 48, 34, (255, 118, 138), 0.52, 6)
        soft_blush(dst, cx + 144 + fx * 0.55, cy + 62, 48, 34, (255, 118, 138), 0.52, 6)

    # eyes: white icing ovals with chocolate pupils
    ey = cy - 18
    ex_l, ex_r = cx - 92, cx + 92
    far_l = 1.0 if turn >= 0 else 0.88
    far_r = 1.0 if turn <= 0 else 0.88
    ging_outline = (112, 64, 34)
    ging_choc = (34, 20, 18)
    ging_ink = (96, 50, 26)
    eye_feats = []

    def icing_brow(ex, a0, a1):
        paint(dst, m_stroke(arc_pts(ex, ey - 70, 40, 16, a0, a1), 17), (146, 92, 52))
        paint(dst, m_stroke(arc_pts(ex, ey - 70, 40, 16, a0, a1), 10), (255, 252, 246))

    if prof:
        # profile: near icing eye + brow only
        ex_n = ex_r if turn > 0 else ex_l
        a0, a1 = (200, 336) if turn < 0 else (204, 340)
        if eye == "open":
            glossy_eye(dst, ex_n, ey, 36, 42, tilt=4 * turn, kind="icing", outline=ging_outline)
        elif eye == "half":
            sleepy_eye(dst, ex_n, ey, 36, 42, tilt=4 * turn, kind="icing", dark=ging_choc,
                       outline=ging_outline, ink=ging_ink)
        else:
            closed_eye(dst, ex_n, ey, 36, 42, ink=ging_ink)
        eye_feats.append(dict(id="near", side="left" if turn < 0 else "right", **_socket(ex_n, ey, 36, 42, 4 * turn)))
    else:
        if eye == "open":
            glossy_eye(dst, ex_l, ey, 36 * far_l, 42, tilt=-4, kind="icing", outline=ging_outline)
            glossy_eye(dst, ex_r, ey, 36 * far_r, 42, tilt=4, kind="icing", outline=ging_outline)
        elif eye == "half":
            sleepy_eye(dst, ex_l, ey, 36 * far_l, 42, tilt=-4, kind="icing", dark=ging_choc,
                       outline=ging_outline, ink=ging_ink)
            sleepy_eye(dst, ex_r, ey, 36 * far_r, 42, tilt=4, kind="icing", dark=ging_choc,
                       outline=ging_outline, ink=ging_ink)
        else:
            closed_eye(dst, ex_l, ey, 36 * far_l, 42, ink=ging_ink)
            closed_eye(dst, ex_r, ey, 36 * far_r, 42, ink=ging_ink)
        eye_feats.append(dict(id="left", side="left", **_socket(ex_l, ey, 36 * far_l, 42, -4)))
        eye_feats.append(dict(id="right", side="right", **_socket(ex_r, ey, 36 * far_r, 42, 4)))

    # red candy nose + mouth
    nx, ny = cx, cy + 48
    ball(dst, nx, ny, 36, 32, (255, 150, 136), (228, 62, 68), (146, 28, 42), ow=5)
    paint(dst, soft_mask(m_ellipse(nx - 11, ny - 10, 12, 7, -20), 1.3), (255, 244, 238), 0.85)

    # mouth: closed = existing smile line, half = small drawn open mouth, open = big drawn open mouth
    if mouth == "closed":
        smile(dst, nx, ny + 46, w=88, h=50, open_mouth=False, outline=(120, 68, 36))
    elif mouth == "half":
        smile(dst, nx, ny + 46, w=52, h=34, open_mouth=True, tongue=True, lip=(96, 42, 36),
              tongue_col=(255, 140, 144), outline=ging_outline)
    else:
        smile(dst, nx, ny + 46, w=84, h=58, open_mouth=True, tongue=True, lip=(96, 42, 36),
              tongue_col=(255, 140, 144), outline=ging_outline)
    # icing eyebrow arcs
    if prof:
        icing_brow(ex_n, a0, a1)
    else:
        icing_brow(ex_l, 200, 336)
        icing_brow(ex_r, 204, 340)

    # holly + peppermint candy on top
    for s, ang_ in ((-1, -34), (1, 32)):
        leaf = m_ellipse(cx + fx * 0.4 + s * 34, cy - 224 + s * 2, 38, 19, ang_)
        paint(dst, cv2.dilate(leaf, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))), (22, 66, 34))
        paint(dst, leaf, (64, 166, 78))
        paint(dst, soft_mask(m_ellipse(cx + fx * 0.4 + s * 26, cy - 232, 20, 6, ang_) * leaf, 1.4), (176, 238, 164), 0.55)
    for dx_, dy_ in ((-8, 6), (8, 2), (0, 16)):
        ball(dst, cx + dx_, cy - 218 + dy_, 13, 13, (255, 110, 100), (220, 36, 46), (150, 16, 28), ow=3)
    # little peppermint candy on near upper side
    px_, py_ = cx - 150 + fx * 0.3, cy - 150
    ball(dst, px_, py_, 32, 32, (255, 255, 255), (252, 238, 238), (220, 198, 200), ow=5)
    for k in range(6):
        ang = math.radians(k * 30)
        paint(dst, m_stroke([(px_ + math.cos(ang) * 6, py_ + math.sin(ang) * 6),
                             (px_ + math.cos(ang) * 28, py_ + math.sin(ang) * 28)], 7), (230, 52, 62), 0.9)
    paint(dst, m_ellipse(px_, py_, 10, 10), (255, 255, 255), 0.9)

    feat = {"eyes": eye_feats,
            "mouth": {"shape": "ellipse", "center": [round(nx, 1), round(ny + 74, 1)],
                      "rx": 88.0, "ry": 50.0,
                      "rect": [round(nx - 88, 1), round(ny + 24, 1), round(nx + 88, 1), round(ny + 124, 1)]}}
    return dst, dict(eye_line=[cx, ey], chin_point=[cx, cy + ry + 12],
                     neck_width=310, crown=[384, cy - 244], face_width=464, face_center=[384, 380]), feat


DRAW = {
    "santa": draw_santa,
    "reindeer": draw_reindeer,
    "snowman": draw_snowman,
    "elf": draw_elf,
    "gingerbread": draw_gingerbread,
}
CHARACTERS = ["santa", "reindeer", "snowman", "elf", "gingerbread"]
VIEWS = ["front", "l34", "r34", "lprofile", "rprofile", "back"]
EXPR_VIEWS = ["front", "l34", "r34", "lprofile", "rprofile"]
MOUTH_STATES = ["closed", "half", "open"]
EYE_STATES = ["open", "half", "closed"]
DEFAULT_MOUTH = {"santa": "half", "reindeer": "half", "snowman": "half", "elf": "half",
                 "gingerbread": "closed"}
DEFAULT_EYE = {ch: "open" for ch in CHARACTERS}


def asset_filename(ch, view, mouth, eye):
    """Canonical filename for one character/view/expression combination.

    The default combination keeps mascot_<char>_<view>.png (so round-10 default
    art is unchanged); every other combination is
    mascot_<char>_<view>__<mouth>_<eye>.png.  Back views carry no expression and
    always resolve to mascot_<char>_back.png."""
    if view == "back":
        return f"mascot_{ch}_back.png"
    if mouth == DEFAULT_MOUTH[ch] and eye == DEFAULT_EYE[ch]:
        return f"mascot_{ch}_{view}.png"
    return f"mascot_{ch}_{view}__{mouth}_{eye}.png"


def _paste_rgba(sheet, im_path, x0, y0, cell):
    im = cv2.imread(str(im_path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(im_path)
    a = im[..., 3:4].astype(np.float32) / 255.0
    rgb = im[..., :3].astype(np.float32)
    small = cv2.resize(np.dstack([rgb * a, a * 255.0]), (cell, cell), interpolation=cv2.INTER_AREA)
    sa = small[..., 3:4].astype(np.float32) / 255.0
    bg = sheet[y0:y0 + cell, x0:x0 + cell].astype(np.float32)
    out = small[..., :3] + bg * (1.0 - sa)
    sheet[y0:y0 + cell, x0:x0 + cell] = np.clip(out, 0, 255).astype(np.uint8)


def _label(img, text, org, scale=0.55, col=(245, 240, 225), thick=1, center=False):
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    if center:
        x = x - tw // 2
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


def _contact_sheet(out_path, cell=224, assets_dir=None):
    """Contact sheet: all 5 characters x front / left profile / right profile x
    the 9 mouth x eye combinations, at a readable size, default combo outlined."""
    adir = assets_dir or ASSETS
    views = ["front", "lprofile", "rprofile"]
    ncol = len(MOUTH_STATES) * len(EYE_STATES)
    lab_w, gap, top_h, char_h = 150, 6, 98, 30
    row_h = cell + gap
    block_h = char_h + len(views) * row_h + 14
    width = lab_w + ncol * (cell + gap) + gap + 10
    height = top_h + len(CHARACTERS) * block_h + 8
    sheet = np.full((height, width, 3), (20, 28, 44), dtype=np.uint8)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    g = np.clip(1.0 - np.sqrt(((xx - width / 2) / (width * 0.62)) ** 2
                             + ((yy - height / 2) / (height * 0.62)) ** 2), 0, 1)
    for c in range(3):
        sheet[..., c] = np.clip(sheet[..., c].astype(np.float32) + g * (28, 44, 66)[c] * 0.8, 0, 255).astype(np.uint8)
    _label(sheet, "Round 12 rigid mascot heads: original CC0 procedural sprites (preview/make_mascot_assets.py)",
           (gap + 6, 24), 0.62)
    _label(sheet, "columns: mouth closed / half / open  x  eye open / half / closed    rows: front, left profile, right profile",
           (gap + 6, 46), 0.5, (200, 210, 226))
    for mi, m in enumerate(MOUTH_STATES):
        for ei, e_state in enumerate(EYE_STATES):
            ci = mi * len(EYE_STATES) + ei
            x0 = lab_w + ci * (cell + gap)
            _label(sheet, f"mouth {m}", (x0 + cell // 2, 70), 0.5, (255, 214, 150), center=True)
            _label(sheet, f"eye {e_state}", (x0 + cell // 2, 88), 0.45, (180, 220, 255), center=True)
    y = top_h
    for ch in CHARACTERS:
        _label(sheet, f"{ch}   (default mouth {DEFAULT_MOUTH[ch]}, default eye {DEFAULT_EYE[ch]})",
               (lab_w + 4, y + 20), 0.62, (255, 236, 170))
        y += char_h
        for view in views:
            _label(sheet, f"{ch}", (12, y + cell // 2 - 8), 0.62)
            _label(sheet, f"{view}", (12, y + cell // 2 + 14), 0.55, (190, 220, 255))
            for mi, m in enumerate(MOUTH_STATES):
                for ei, e_state in enumerate(EYE_STATES):
                    ci = mi * len(EYE_STATES) + ei
                    x0 = lab_w + ci * (cell + gap)
                    _paste_rgba(sheet, adir / asset_filename(ch, view, m, e_state), x0, y, cell)
                    tag = f"{m}/{e_state}"
                    (tw, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                    sub = sheet[y + 3:y + 22, x0 + 3:x0 + 14 + tw].astype(np.float32)
                    sheet[y + 3:y + 22, x0 + 3:x0 + 14 + tw] = (sub * 0.35 + np.array((12, 16, 26), np.float32) * 0.65).astype(np.uint8)
                    _label(sheet, tag, (x0 + 7, y + 17), 0.42, (240, 240, 240))
                    if (m, e_state) == (DEFAULT_MOUTH[ch], DEFAULT_EYE[ch]):
                        cv2.rectangle(sheet, (x0 + 1, y + 1), (x0 + cell - 2, y + cell - 2), (255, 220, 110), 2)
            y += row_h
        y += 14
    cv2.imwrite(str(out_path), sheet)
    return sheet


def _render_task(task):
    """Render and save one sprite (top-level so multiprocessing can pickle it)."""
    ch, view, m, e = task
    dst, anc, feat = DRAW[ch](view, m, e)
    fname = asset_filename(ch, view, m, e)
    drop_shadow_and_save(dst, fname[len("mascot_"):-len(".png")])
    return ch, view, m, e, anc, feat


def main():
    anchors_path = ASSETS / "anchors.json"
    anchors = json.loads(anchors_path.read_text(encoding="utf-8"))
    assets_map = {}
    features = {}
    tasks = []
    for ch in CHARACTERS:
        for view in VIEWS:
            combos = [(DEFAULT_MOUTH[ch], DEFAULT_EYE[ch])] if view == "back" else \
                [(m, e) for m in MOUTH_STATES for e in EYE_STATES]
            tasks.extend((ch, view, m, e) for (m, e) in combos)
    jobs = int(os.environ.get("MASCOT_JOBS", min(5, os.cpu_count() or 1)))
    if jobs > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(jobs) as pool:
            results = pool.map(_render_task, tasks)
    else:
        results = [_render_task(t) for t in tasks]
    anchor_new = {}
    for ch, view, m, e, anc, feat in results:
        fname = asset_filename(ch, view, m, e)
        if fname == f"mascot_{ch}_{view}.png":
            # default sprite: anchors entry (existing schema, unchanged)
            anchor_new[fname] = {
                "size": [W, W],
                "anchors": {
                    "eye_line": [round(float(anc["eye_line"][0]), 1), round(float(anc["eye_line"][1]), 1)],
                    "chin_point": [round(float(anc["chin_point"][0]), 1), round(float(anc["chin_point"][1]), 1)],
                    "neck_width": round(float(anc["neck_width"]), 1),
                    "crown": [round(float(anc["crown"][0]), 1), round(float(anc["crown"][1]), 1)],
                    "face_width": round(float(anc["face_width"]), 1),
                    "face_center": [round(float(anc.get("face_center", [384.0, 384.0])[0]), 1),
                                    round(float(anc.get("face_center", [384.0, 384.0])[1]), 1)],
                },
            }
        if view != "back" and f"{ch}/{view}" not in features:
            features[f"{ch}/{view}"] = feat
        print("wrote", fname, flush=True)
    # keep the round-10 anchor entries in place, then append the profile views
    for ch in CHARACTERS:
        for view in ("front", "l34", "r34", "back", "lprofile", "rprofile"):
            k = f"mascot_{ch}_{view}.png"
            anchors[k] = anchor_new[k]
    for ch in CHARACTERS:
        for view in VIEWS:
            features.setdefault(f"{ch}/{view}", {"eyes": [], "mouth": None})
            for m in MOUTH_STATES:
                for e in EYE_STATES:
                    assets_map[f"{ch}/{view}/{m}/{e}"] = asset_filename(ch, view, m, e)
    anchors_path.write_text(json.dumps(anchors, indent=2) + "\n", encoding="utf-8")
    rigged = {
        "version": 1,
        "characters": CHARACTERS,
        "views": VIEWS,
        "expression_views": EXPR_VIEWS,
        "expressionless_views": ["back"],
        "mouth_states": MOUTH_STATES,
        "eye_states": EYE_STATES,
        "default_mouth": DEFAULT_MOUTH,
        "default_eye": DEFAULT_EYE,
        "size": [W, W],
        "filename_default": "mascot_<char>_<view>.png",
        "filename_variant": "mascot_<char>_<view>__<mouth>_<eye>.png",
        "assets": assets_map,
        "features": features,
    }
    (ASSETS / "mascot_rigid.json").write_text(json.dumps(rigged, indent=2) + "\n", encoding="utf-8")
    print("wrote", ASSETS / "mascot_rigid.json", len(assets_map), "entries")
    sheet = _contact_sheet(HERE / "r12_art_contact.png")
    print("wrote", HERE / "r12_art_contact.png", sheet.shape)


if __name__ == "__main__":
    main()
