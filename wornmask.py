"""Round 11: deformable worn mascot mask + full head hood renderer.

The mask art is locked to the traced face landmarks (``facetrace.Trace``) by a
weighted affine + Gaussian RBF warp in face-frame coordinates.  Art anchor
points (eyes, nose, mouth corners, chin, cheeks, temples, forehead) map onto
the traced points, so the mask follows the real face every frame, turns /
tilts / nods with it and opens its mouth / blinks with the real eyes.  The
outer outline anchors are scaled outward by ``s`` (sized from the traced face
outline and the head-size floor), so the character face is a plush mask worn
over the face with inner features locked on the real eyes / nose / mouth.

A back-of-head hood layer (from ``mascot_<char>_back.png``) is warped behind
the face mask to cover the rest of the real head (hair, ears, sides at 3/4 and
profile), restricted to the segmenter hair/face component attached to the
traced head (never neighbours) and the neck capsule, then the collar piece is
drawn underneath so the hood flows into the neck/collar.  A soft scene grade
matches the character to the scene light; no per-pixel grain is added.

Speed: a per-track display layer cache re-projects the last rendered mask with
a face-frame affine (translation, rotation, scale, small yaw squeeze) when the
trace / pose changes stay small, so steady live frames only cost an affine warp
and a composite.  Fresh renders use coarse RBF grids, uint8 compositing and a
cached scene gain (no full LAB grade / grain pass).
"""
import math
import os
import threading
import time
import types
from collections import OrderedDict

import cv2
import numpy as np

DEBUG_WORN = bool(os.environ.get("R11D"))
TIMING_WORN = bool(os.environ.get("R11T"))
_CACHE_LOCK = threading.Lock()

# --------------------------------------------------------------------------- art anchors
# Per-character art anchor table in canonical 768x768 asset pixels.
# Coordinates are taken from preview/make_mascot_assets.py (the generator of the
# art): face ball cx/cy/rx/ry, eye line, nose centre, smile centre/size, chin.
ART = {
    "santa":       dict(cy=352.0, rx=236.0, ry=222.0, ex=88.0, ey=330.0, eye_turn=0.85,
                        nx=1.15, ny=400.0, mw=76.0, mh=58.0, my=466.0, mx_turn=1.15,
                        chin_y=650.0, chin_turn=0.60),
    "reindeer":    dict(cy=372.0, rx=228.0, ry=214.0, ex=98.0, ey=332.0, eye_turn=0.85,
                        nx=1.60, ny=430.0, mw=66.0, mh=44.0, my=474.0, mx_turn=1.60,
                        chin_y=622.0, chin_turn=1.20),
    "snowman":     dict(cy=392.0, rx=236.0, ry=220.0, ex=92.0, ey=364.0, eye_turn=0.85,
                        nx=1.40, ny=444.0, mw=88.0, mh=46.0, my=496.0, mx_turn=1.00,
                        chin_y=612.0, chin_turn=0.00),
    "elf":         dict(cy=372.0, rx=224.0, ry=214.0, ex=90.0, ey=366.0, eye_turn=0.85,
                        nx=1.15, ny=420.0, mw=82.0, mh=54.0, my=460.0, mx_turn=1.15,
                        chin_y=586.0, chin_turn=0.00),
    "gingerbread": dict(cy=380.0, rx=232.0, ry=226.0, ex=92.0, ey=362.0, eye_turn=0.85,
                        nx=1.15, ny=428.0, mw=88.0, mh=50.0, my=474.0, mx_turn=1.15,
                        chin_y=618.0, chin_turn=0.00),
}
ART_CX = 384.0
ART_FX = 52.0


def _art_turn(view):
    return -1.0 if view == "l34" else (1.0 if view == "r34" else 0.0)

_KEY_NAMES = ("eye_R", "eye_L", "nose", "mouth_R", "mouth_L", "mouth_top", "mouth_bot",
              "lip_low", "chin", "forehead", "face_R", "face_L", "jaw_R", "jaw_L")
_INNER_KEYS = ("eye_R", "eye_L", "nose", "mouth_R", "mouth_L")
_OUTER_KEYS = ("lip_low", "chin", "forehead", "face_R", "face_L", "jaw_R", "jaw_L")
# RBF nodes: well-spaced facial anchors (the mouth interior is deformed by a
# local vertical bulge after the base warp, so the clustered lip anchors do
# not make the RBF ill-conditioned).
_RBF_KEYS = ("eye_R", "eye_L", "nose", "mouth_R", "mouth_L", "chin", "forehead",
             "face_R", "face_L", "jaw_R", "jaw_L")
_KEY_WEIGHTS = {
    "eye_R": 1.0, "eye_L": 1.0, "nose": 1.0, "mouth_R": 1.0, "mouth_L": 1.0,
    "mouth_top": 0.60, "mouth_bot": 0.60, "lip_low": 0.50, "chin": 0.55,
    "forehead": 0.50, "face_R": 0.90, "face_L": 0.90, "jaw_R": 0.55, "jaw_L": 0.55,
}
RBF_SIGMA = 0.46
RBF_LAMBDA = 5e-5


def art_anchors(char, view, mouth_open=0.0):
    """Art anchor positions (pixels in 768x768 canvas) for ``char``/``view``."""
    p = ART.get(str(char), ART["gingerbread"])
    cx = ART_CX
    cy = float(p["cy"])
    rx, ry = float(p["rx"]), float(p["ry"])
    ex, ey = float(p["ex"]), float(p["ey"])
    nx_t, ny = float(p["nx"]), float(p["ny"])
    mw, mh, my = float(p["mw"]), float(p["mh"]), float(p["my"])
    turn = _art_turn(view)
    fx = ART_FX * turn
    et = float(p.get("eye_turn", 0.85))
    e = float(np.clip(mouth_open, 0.0, 1.0))
    mxc = cx + fx * float(p["mx_turn"])
    # anchors on the actual drawn shapes (smile spans my..my+1.05*mh)
    return {
        "eye_R": np.array([cx - ex + fx * et, ey], dtype=np.float64),
        "eye_L": np.array([cx + ex + fx * et, ey], dtype=np.float64),
        "nose": np.array([cx + fx * nx_t, ny], dtype=np.float64),
        "mouth_R": np.array([mxc - mw - 0.03 * mw * e, my + 0.02 * mh], dtype=np.float64),
        "mouth_L": np.array([mxc + mw + 0.03 * mw * e, my + 0.02 * mh], dtype=np.float64),
        "mouth_top": np.array([mxc, my + 0.08 * mh - 0.32 * mh * e], dtype=np.float64),
        "mouth_bot": np.array([mxc, my + 0.94 * mh + 0.42 * mh * e], dtype=np.float64),
        "lip_low": np.array([mxc, my + 1.10 * mh + 0.30 * mh * e], dtype=np.float64),
        "chin": np.array([cx + fx * float(p["chin_turn"]), float(p["chin_y"])], dtype=np.float64),
        "forehead": np.array([cx + fx * 0.45, max(cy - 0.85 * ry, 8.0)], dtype=np.float64),
        "face_R": np.array([cx - rx, cy + 0.04 * ry], dtype=np.float64),
        "face_L": np.array([cx + rx, cy + 0.04 * ry], dtype=np.float64),
        "jaw_R": np.array([cx - 0.60 * rx, cy + 0.58 * ry], dtype=np.float64),
        "jaw_L": np.array([cx + 0.60 * rx, cy + 0.58 * ry], dtype=np.float64),
    }


def _base_art_frame(char, view="front"):
    p = ART.get(str(char), ART["gingerbread"])
    fx = ART_FX * _art_turn(view)
    et = float(p.get("eye_turn", 0.85))
    ey_mid = np.array([ART_CX + fx * et, float(p["ey"])], dtype=np.float64)
    return ey_mid, 2.0 * float(p["rx"])


_ART_CACHE = {}
_ART_HALF = {}
_VM_CACHE = OrderedDict()


def _recolor_torso_frame(st):
    try:
        import recolor as _rc
        return _rc._torso_frame(st.params)
    except Exception:
        return None


def art_canvas(char, view):
    """Full-canvas premultiplied BGRA uint8 art (cached)."""
    key = (str(char), str(view))
    with _CACHE_LOCK:
        c = _ART_CACHE.get(key)
    if c is not None:
        return c
    import mascot as _m
    info = _m._asset_info(key[0], key[1])
    im = cv2.imread(str(_m.ASSETS / f"mascot_{key[0]}_{key[1]}.png"), cv2.IMREAD_UNCHANGED)
    if im is None:
        full = np.zeros((768, 768, 4), dtype=np.uint8)
        pm = info.pm
        full[info.by0:info.by0 + pm.shape[0], info.bx0:info.bx0 + pm.shape[1]] = pm
        with _CACHE_LOCK:
            _ART_CACHE[key] = full
        return full
    if im.shape[2] == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
    im = np.ascontiguousarray(im)
    a3 = cv2.cvtColor(im[..., 3], cv2.COLOR_GRAY2BGR)
    rgb = cv2.multiply(im[..., :3], a3, scale=1.0 / 255.0)
    full = np.ascontiguousarray(np.dstack([rgb, im[..., 3]]))
    with _CACHE_LOCK:
        _ART_CACHE[key] = full
    return full


def art_canvas_half(char, view):
    """Half-resolution (384x384) premultiplied BGRA art for fast remap/affine."""
    key = (str(char), str(view))
    with _CACHE_LOCK:
        h = _ART_HALF.get(key)
    if h is not None:
        return h
    full = art_canvas(key[0], key[1])
    h = np.ascontiguousarray(cv2.resize(full, (384, 384), interpolation=cv2.INTER_AREA))
    with _CACHE_LOCK:
        _ART_HALF[key] = h
    return h


def warmup_worn():
    """Prefetch every character/view art canvas (full + half) so no live frame
    pays the PNG decode / premultiply / resize."""
    for ch in ("santa", "reindeer", "snowman", "elf", "gingerbread"):
        for v in ("front", "l34", "r34", "back"):
            try:
                art_canvas_half(ch, v)
            except Exception:
                pass


# --------------------------------------------------------------------------- RBF least squares
def _rbf_phi(X, Q):
    Q = np.asarray(Q, dtype=np.float64).reshape(-1, 2)
    X = np.asarray(X, dtype=np.float64).reshape(-1, 2)
    d2 = ((Q[:, 0:1] - X[None, :, 0]) ** 2 + (Q[:, 1:2] - X[None, :, 1]) ** 2)
    return np.exp(-d2 * (1.0 / (RBF_SIGMA * RBF_SIGMA)))


def rbf_fit(X, Y, weights=None):
    """Exact thin-plate-style RBF interpolant with an affine term.

    Solves the standard symmetric system [Phi + lam I, P; P^T, 0] [c; a] =
    [Y; 0] so every anchor is reproduced exactly (lambda is only a tiny ridge
    for numerical stability)."""
    X = np.asarray(X, dtype=np.float64).reshape(-1, 2)
    Y = np.asarray(Y, dtype=np.float64).reshape(-1, 2)
    n = len(X)
    Phi = _rbf_phi(X, X)
    P = np.hstack([X, np.ones((n, 1), dtype=np.float64)])
    A = np.zeros((n + 3, n + 3), dtype=np.float64)
    A[:n, :n] = Phi + RBF_LAMBDA * np.eye(n)
    A[:n, n:] = P
    A[n:, :n] = P.T
    B = np.zeros((n + 3, 2), dtype=np.float64)
    B[:n] = Y
    try:
        sol = np.linalg.solve(A, B)
    except Exception:
        try:
            sol = np.linalg.solve(A + 1e-10 * np.eye(n + 3), B)
        except Exception:
            sol = np.linalg.lstsq(A, B, rcond=None)[0]
    return (np.ascontiguousarray(X), np.ascontiguousarray(sol[:n]),
            np.ascontiguousarray(sol[n:]))


def rbf_eval(model, Q):
    Q = np.asarray(Q, dtype=np.float64).reshape(-1, 2)
    X, coef, aff = model
    Phi = _rbf_phi(X, Q)
    P = np.hstack([Q, np.ones((len(Q), 1), dtype=np.float64)])
    return Phi @ coef + P @ aff


def vm_dom_view(vms, dom_i):
    try:
        return vms[dom_i]["view"]
    except Exception:
        return "front"


def _views_turn(views):
    """Effective horizontal art turn of a (view, weight) list: front=0,
    l34=-1, r34=+1, blended linearly."""
    t = 0.0
    for v, w in views:
        if v == "r34":
            t += float(w)
        elif v == "l34":
            t -= float(w)
    return t


def _view_model(char, view, trace, mouth_open, fw, s, E, across, down_u):
    """Fit art<->face-frame mappings for one view.

    Face-frame coordinates are normalised by the traced face width ``fw``;
    inner anchors stay exactly on the traced points, outer outline anchors are
    scaled outward by ``s`` so the character face is a mask worn over the face.
    """
    info = _m_asset_info(char, view)
    A_art = art_anchors(char, view, 0.0)
    em_art, fw_art = _base_art_frame(char, view)
    q = np.empty((len(_RBF_KEYS), 2), dtype=np.float64)
    a = np.empty((len(_RBF_KEYS), 2), dtype=np.float64)
    ws = np.empty(len(_RBF_KEYS), dtype=np.float64)
    for i, k in enumerate(_RBF_KEYS):
        # (filled below; the cache key is built after both arrays are ready)
        pt = np.asarray(getattr(trace, k), dtype=np.float64)
        rel = pt - E
        u = float(rel[0] * across[0] + rel[1] * across[1]) / max(fw, 1e-6)
        v = float(rel[0] * down_u[0] + rel[1] * down_u[1]) / max(fw, 1e-6)
        if k in _OUTER_KEYS:
            u *= s
            v *= s
        q[i, 0] = u
        q[i, 1] = v
        a[i] = (A_art[k] - em_art) / fw_art
        ws[i] = _KEY_WEIGHTS[k]
    key = (str(char), str(view), round(float(s), 2),
           tuple(np.round(q.ravel(), 3).tolist()), tuple(np.round(a.ravel(), 3).tolist()))
    with _CACHE_LOCK:
        hit = _VM_CACHE.get(key)
        if hit is not None:
            _VM_CACHE.move_to_end(key)
    if hit is not None:
        fwd, inv, A_art_c, q_c, a_c, ws_c, em_c, fw_c, info_c = hit
    else:
        fwd = rbf_fit(q, a, ws)
        inv = rbf_fit(a, q, ws)
        A_art_c, q_c, a_c, ws_c, em_c, fw_c, info_c = A_art, q, a, ws, em_art, float(fw_art), info
        with _CACHE_LOCK:
            _VM_CACHE[key] = (fwd, inv, A_art_c, q_c, a_c, ws_c, em_c, fw_c, info_c)
            if len(_VM_CACHE) > 384:
                _VM_CACHE.popitem(last=False)
    return {"char": char, "view": view, "info": info,
            "A_art": A_art_c,
            "em_art": em_c, "fw_art": float(fw_c), "fwd": fwd, "inv": inv,
            "q": q_c, "a": a_c, "weights": ws_c, "s": float(s),
            "base": None}


def _m_asset_info(char, view):
    import mascot as _m
    return _m._asset_info(char, view)


def _art_to_display(vm, art_pts, E, across, down_u, fw):
    em, fwa = vm["em_art"], vm["fw_art"]
    a = (np.asarray(art_pts, dtype=np.float64) - em[None, :]) / fwa
    q = rbf_eval(vm["inv"], a)
    return E[None, :] + (q[:, 0] * fw)[:, None] * across[None, :] + (q[:, 1] * fw)[:, None] * down_u[None, :]


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _warp_art_layer(vm, x0, y0, rw, rh, E, across, down_u, fw):
    """Warp one art view into the ROI (premultiplied BGRA uint8)."""
    maxside = min(52, max(rw, rh))
    if max(rw, rh) > maxside:
        gw = max(4, int(round(rw * maxside / float(max(rw, rh)))))
        gh = max(4, int(round(rh * maxside / float(max(rw, rh)))))
    else:
        gw, gh = rw, rh
    xs = np.linspace(float(x0), float(x0 + rw - 1), gw, dtype=np.float64)
    ys = np.linspace(float(y0), float(y0 + rh - 1), gh, dtype=np.float64)
    dx = xs[None, :] - float(E[0])
    dy = ys[:, None] - float(E[1])
    qu = (dx * across[0] + dy * across[1]) / max(fw, 1e-6)
    qv = (dx * down_u[0] + dy * down_u[1]) / max(fw, 1e-6)
    q = np.stack([qu.ravel(), qv.ravel()], axis=1)
    a = rbf_eval(vm["fwd"], q)
    em, fwa = vm["em_art"], vm["fw_art"]
    mx = ((em[0] + a[:, 0] * fwa) * 0.5).reshape(gh, gw).astype(np.float32)
    my = ((em[1] + a[:, 1] * fwa) * 0.5).reshape(gh, gw).astype(np.float32)
    if gw != rw or gh != rh:
        mx = cv2.resize(mx, (rw, rh), interpolation=cv2.INTER_LINEAR)
        my = cv2.resize(my, (rw, rh), interpolation=cv2.INTER_LINEAR)
    base_h = art_canvas_half(vm["char"], vm["view"])
    return cv2.remap(base_h, np.ascontiguousarray(mx, dtype=np.float32),
                     np.ascontiguousarray(my, dtype=np.float32),
                     interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=(0, 0, 0, 0))


def _art_mouth_points(char, view):
    p = ART.get(str(char), ART["gingerbread"])
    fx = ART_FX * _art_turn(view)
    mxc = ART_CX + fx * float(p["mx_turn"])
    mw, mh, my = float(p["mw"]), float(p["mh"]), float(p["my"])
    top = np.array([mxc, my + 0.06 * mh], dtype=np.float64)
    bot = np.array([mxc, my + 0.96 * mh], dtype=np.float64)
    return top, bot, mw, mh


def _apply_mouth_warp(layer, x0, y0, rw, rh, char, view, vm, trace, E, across, down_u, fw):
    """Local vertical bulge of the rendered mouth so the art mouth opening
    follows the traced real mouth opening (mouth_top/mouth_bot)."""
    try:
        art_top, art_bot, mw, mh = _art_mouth_points(char, view)
        disp = _art_to_display(vm, np.stack([art_top, art_bot], axis=0), E, across, down_u, fw)
        c0 = 0.5 * (disp[0] + disp[1])
        top_t = np.asarray(trace.mouth_top, dtype=np.float64)
        bot_t = np.asarray(trace.mouth_bot, dtype=np.float64)
        c1 = 0.5 * (top_t + bot_t)
        # face-frame coords of art mouth top/bot and real mouth top/bot
        def uv(pt):
            rel = np.asarray(pt, dtype=np.float64) - E
            return (float(rel[0] * across[0] + rel[1] * across[1]),
                    float(rel[0] * down_u[0] + rel[1] * down_u[1]))
        _, v_at = uv(disp[0])
        _, v_ab = uv(disp[1])
        u_t, v_tt = uv(top_t)
        _, v_tb = uv(bot_t)
        base_gap = max(2.0, v_ab - v_at)
        real_gap = v_tb - v_tt
        g = float(np.clip(real_gap / base_gap, 0.45, 3.20))
        dv_top = float(v_tt - v_at)
        dv_bot = float(v_tt + base_gap * g - v_ab)
        u_c, v_c = uv(c1)
        half_w = max(1.15 * mw, 0.45 * fw) * 0.38
        v_half = max(0.75 * base_gap, 0.35 * mh * fw / 456.0) + 0.25 * fw
        # sub-ROI
        pad_u = 1.45 * half_w + 4.0
        pad_v = max(base_gap * 1.4, 0.30 * fw) + 6.0
        xs_c = x0 + np.arange(rw, dtype=np.float32) - float(E[0])
        ys_c = y0 + np.arange(rh, dtype=np.float32) - float(E[1])
        uu = xs_c[None, :] * float(across[0]) + ys_c[:, None] * float(across[1])
        vv = xs_c[None, :] * float(down_u[0]) + ys_c[:, None] * float(down_u[1])
        region = (np.abs(uu - u_c) <= pad_u) & (np.abs(vv - v_c) <= pad_v)
        ys_r, xs_r = np.nonzero(region)
        if len(xs_r) < 4:
            return layer, (float(top_t[0]), float(top_t[1])), (float(bot_t[0]), float(bot_t[1]))
        bx0, bx1 = int(xs_r.min()), int(xs_r.max()) + 1
        by0, by1 = int(ys_r.min()), int(ys_r.max()) + 1
        u_sub = uu[by0:by1, bx0:bx1].astype(np.float32)
        v_sub = vv[by0:by1, bx0:bx1].astype(np.float32)
        # horizontal weight: 1 at mouth centre, 0 at mouth corners
        wu = np.clip(1.0 - ((u_sub - u_c) / max(half_w, 1e-3)) ** 2, 0.0, 1.0)
        # vertical interpolation of displacement between art top and bot
        t_v = np.clip((v_sub - v_at) / max(v_ab - v_at, 1e-3), 0.0, 1.0)
        d_v = dv_top * (1.0 - t_v) + dv_bot * t_v
        # fade displacement outside the mouth box
        v_mid = 0.5 * (v_at + v_ab)
        wv = np.clip(1.0 - (np.abs(v_sub - v_mid) - 0.5 * base_gap) / max(pad_v - 0.5 * base_gap, 1e-3), 0.0, 1.0)
        disp_v = d_v * wu * wv
        # source coordinate in ROI space: subtract displacement along down axis
        src_u = u_sub
        src_v = v_sub - disp_v
        # back to display xy offset from E
        dx_s = src_u * float(across[0]) + src_v * float(down_u[0]) + float(E[0])
        dy_s = src_u * float(across[1]) + src_v * float(down_u[1]) + float(E[1])
        # remap coordinates are local to the sub-rectangle
        map_x = (dx_s - x0 - bx0).astype(np.float32)
        map_y = (dy_s - y0 - by0).astype(np.float32)
        sub = layer[by0:by1, bx0:bx1]
        warped = cv2.remap(sub, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        layer[by0:by1, bx0:bx1] = warped
        # rendered art mouth top/bottom positions after the bulge (along down)
        def disp_of(v_new):
            uu_ = u_c
            return E + across * uu_ + down_u * v_new
        top_d = disp_of(float(v_tt))
        bot_d = disp_of(float(v_tt + base_gap * g))
        return layer, (float(top_d[0]), float(top_d[1])), (float(bot_d[0]), float(bot_d[1]))
    except Exception:
        return layer, (float(trace.mouth_top[0]), float(trace.mouth_top[1])), \
            (float(trace.mouth_bot[0]), float(trace.mouth_bot[1]))


def _apply_blink(layer, x0, y0, trace, E, across, down_u, fw):
    """Subtle cute blink: closes the art eye with a skin lid + dark lash arc."""
    bl_r = float(getattr(trace, "blink_R", 0.0))
    bl_l = float(getattr(trace, "blink_L", 0.0))
    if max(bl_r, bl_l) < 0.24:
        return layer
    rh, rw = layer.shape[:2]
    skin = None
    try:
        bx = int(round(E[0] + down_u[0] * 0.02 * fw)) - x0
        by = int(round(E[1] + down_u[1] * 0.02 * fw)) - y0
        bxx0, bxx1 = max(0, bx - 3), min(rw, bx + 4)
        byy0, byy1 = max(0, by - 3), min(rh, by + 4)
        if bxx1 > bxx0 and byy1 > byy0:
            sub = layer[byy0:byy1, bxx0:bxx1]
            m = sub[..., 3] > 200
            if bool(m.any()):
                a = np.maximum(sub[..., 3:4][m].astype(np.float32) / 255.0, 1e-3)
                rgb = sub[..., :3][m].astype(np.float32) / a
                skin = np.clip(np.median(rgb, axis=0), 0.0, 255.0).astype(np.float32)
    except Exception:
        skin = None
    if skin is None:
        skin = np.array([118.0, 158.0, 232.0], dtype=np.float32)
    skin = np.asarray(skin, dtype=np.float32).reshape(3)
    lash = np.array([38.0, 30.0, 48.0], dtype=np.float32).reshape(3)
    for ey_pt, bl in ((trace.eye_R, bl_r), (trace.eye_L, bl_l)):
        b = float(np.clip((float(bl) - 0.22) / 0.62, 0.0, 1.0))
        if b <= 0.02:
            continue
        cx, cy = float(ey_pt[0]), float(ey_pt[1])
        rx = 0.085 * fw
        ry = 0.090 * fw
        if rx < 1.2 or ry < 1.2:
            continue
        xa = max(0, int(math.floor(cx - 1.15 * rx)) - int(x0))
        xb = min(rw, int(math.ceil(cx + 1.15 * rx)) - int(x0) + 1)
        ya = max(0, int(math.floor(cy - 1.15 * ry)) - int(y0))
        yb = min(rh, int(math.ceil(cy + 1.15 * ry)) - int(y0) + 1)
        if xb <= xa or yb <= ya:
            continue
        sub = layer[ya:yb, xa:xb]
        xs = (int(x0) + np.arange(xa, xb, dtype=np.float32))[None, :] - cx
        ys = (int(y0) + np.arange(ya, yb, dtype=np.float32))[:, None] - cy
        u = xs * float(across[0]) + ys * float(across[1])
        v = xs * float(down_u[0]) + ys * float(down_u[1])
        e2 = (u / rx) ** 2 + (v / ry) ** 2
        fe = _smooth((1.0 - e2) / 0.22)
        lid_v = ry * (2.0 * b - 1.0)
        cov = _smooth((lid_v - v) / (0.55 * ry) + 0.5)
        a_src = sub[..., 3].astype(np.float32)
        gate = np.clip(a_src * (1.0 / 60.0), 0.0, 1.0)
        alpha = b * fe * cov * gate
        rgb = sub[..., :3].astype(np.float32)
        rgb = rgb * (1.0 - alpha[..., None]) + skin[None, None, :] * alpha[..., None]
        a8 = a_src * (1.0 - alpha) + 255.0 * alpha
        if b > 0.35:
            blf = (b - 0.35) / 0.65
            qu = np.clip((u / max(0.80 * rx, 1e-3)) ** 2, 0.0, 1.0)
            vcur = lid_v - 0.10 * ry * (1.0 - qu)
            band = np.exp(-((v - vcur) / max(0.085 * ry, 0.5)) ** 2)
            um = np.clip((0.86 * rx - np.abs(u)) / max(0.08 * rx, 0.2), 0.0, 1.0)
            la = blf * fe * band * um * 0.85 * gate
            rgb = rgb * (1.0 - la[..., None]) + lash[None, None, :] * la[..., None]
            a8 = a8 * (1.0 - la) + 255.0 * la
        a8 = np.clip(a8, 0.0, 255.0)
        rgb = np.minimum(rgb, a8[..., None])
        sub[..., :3] = np.clip(rgb + 0.5, 0.0, 255.0).astype(np.uint8)
        sub[..., 3] = np.clip(a8 + 0.5, 0.0, 255.0).astype(np.uint8)
    return layer


# --------------------------------------------------------------------------- hood / visibility
def _warp_channels(r, grid, F, x0, y0, rw, rh, chans, ds):
    try:
        return r._warp_channels_to_roi(grid, F, x0, y0, rw, rh, chans, ds=ds)
    except Exception:
        return None


def _hood_allow(r, x0, y0, rw, rh, fw, hw_cur, E, across, down_u, trace, chin_world,
                grid, F, other_heads, anchors_disp, hood_box):
    """Soft allow map for the hood/drape layer, segmenter occlusion keep map,
    body soft mask (for collar clip), attached hair/face bbox in face axes and
    hair/drape soft map.  Computed at low resolution and upsampled once."""
    ds = max(1, min(8, int(round(max(rw, rh) / 72.0))))
    ow = max(1, int(math.ceil(rw / float(ds))))
    oh = max(1, int(math.ceil(rh / float(ds))))
    xs = (x0 + ds * (np.arange(ow, dtype=np.float32) + 0.5) - 0.5 * (ds - 1))
    ys = (y0 + ds * (np.arange(oh, dtype=np.float32) + 0.5) - 0.5 * (ds - 1))
    dx = xs[None, :] - float(E[0])
    dy = ys[:, None] - float(E[1])
    u = dx * float(across[0]) + dy * float(across[1])
    v = dx * float(down_u[0]) + dy * float(down_u[1])

    rx = 1.16 * fw
    ry = 1.38 * fw
    vc = v - 0.04 * fw
    rr = np.sqrt((u / max(rx, 1e-3)) ** 2 + (vc / max(ry, 1e-3)) ** 2)
    allow = _smooth((1.14 - rr) / 0.10).astype(np.float32)

    chin = np.asarray(chin_world, dtype=np.float64)
    crel = chin - np.asarray(E, dtype=np.float64)
    cu = float(crel[0] * across[0] + crel[1] * across[1])
    cv = float(crel[0] * down_u[0] + crel[1] * down_u[1])
    vch = float(np.clip(cv, 0.42 * fw, 0.70 * fw))
    v0 = vch - 0.05 * fw
    v1 = vch + 0.55 * fw + 0.25 * hw_cur
    halfw = max(0.36 * fw, 0.34 * hw_cur)
    feather = max(0.10 * fw, 2.0)
    au = np.clip((halfw - np.abs(u - cu)) / feather, 0.0, 1.0)
    av = np.clip((v - v0) / feather, 0.0, 1.0) * np.clip((v1 - v) / feather, 0.0, 1.0)
    neck = (_smooth(au) * _smooth(av)).astype(np.float32)

    occ_l = np.ones((oh, ow), dtype=np.float32)
    body_l = None
    hbox = None
    hair_l = None
    if grid is not None and F is not None and grid.ndim == 3 and grid.shape[2] >= 5:
        try:
            chans = _warp_channels(r, grid, F, x0, y0, rw, rh, (0, 1, 2, 3, 4), ds=ds)
            if chans is not None:
                clothes, others, skin_both, hair, face = [chans[..., i].astype(np.float32) for i in range(5)]
                if clothes.shape[:2] != (oh, ow):
                    clothes = cv2.resize(clothes, (ow, oh)); others = cv2.resize(others, (ow, oh))
                    skin_both = cv2.resize(skin_both, (ow, oh)); hair = cv2.resize(hair, (ow, oh))
                    face = cv2.resize(face, (ow, oh))
                body = np.maximum(np.maximum(clothes, skin_both), hair)
                bsoft = _smooth((body - 0.14) / 0.20).astype(np.float32)
                body_l = bsoft
                neck = neck * np.clip(bsoft + 0.15, 0.0, 1.0)
                dist_e2 = dx * dx + dy * dy
                rad_comp = 1.80 * max(fw, 0.9 * hw_cur)
                hml = ((hair > 0.26) | (face > 0.40)) & (dist_e2 <= rad_comp * rad_comp)
                # beard/hair overlapping a collar or jacket still belongs to the
                # head drape when the hair probability itself is strong
                hml &= ((clothes < 0.35) | (hair > 0.55)) & (others < 0.40)
                for ohd in (other_heads or []):
                    try:
                        hx, hy, hw_o = float(ohd[0]), float(ohd[1]), float(ohd[2])
                        rad_o = 0.70 * max(hw_o, 1.0) + 0.10 * fw
                        hml &= ((xs[None, :] - hx) ** 2 + (ys[:, None] - hy) ** 2) > rad_o * rad_o
                    except Exception:
                        pass
                keep_l = np.zeros_like(hml)
                if bool(hml.any()):
                    n_lab, labels, stats, _cen = cv2.connectedComponentsWithStats(
                        hml.astype(np.uint8), connectivity=8)
                    if n_lab > 1:
                        am = np.zeros((oh, ow), dtype=np.uint8)
                        r_att = max(1.0, 0.50 * hw_cur / float(ds))
                        for p in (anchors_disp or []):
                            if p is None:
                                continue
                            jx = int(round((float(p[0]) - x0) / ds - 0.5))
                            jy = int(round((float(p[1]) - y0) / ds - 0.5))
                            if (-int(r_att) - 2 <= jx < ow + int(r_att) + 2
                                    and -int(r_att) - 2 <= jy < oh + int(r_att) + 2):
                                cv2.circle(am, (jx, jy), int(math.ceil(r_att)), 1, -1)
                        for ci in range(1, n_lab):
                            comp = labels == ci
                            if int((comp & (am > 0)).sum()) > 0:
                                keep_l |= comp
                if bool(keep_l.any()):
                    ys_k, xs_k = np.nonzero(keep_l)
                    uu = (xs[xs_k] - float(E[0])) * float(across[0]) + (ys[ys_k] - float(E[1])) * float(across[1])
                    vv = (xs[xs_k] - float(E[0])) * float(down_u[0]) + (ys[ys_k] - float(E[1])) * float(down_u[1])
                    hbox = (float(uu.min()), float(uu.max()), float(vv.min()), float(vv.max()))
                    rad_d = max(1.0, 0.05 * fw / float(ds))
                    k = max(1, int(round(rad_d)))
                    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
                    dil = cv2.dilate(keep_l.astype(np.uint8), ker).astype(np.float32)
                    sig = max(0.6, 0.04 * fw / float(ds))
                    hs = np.clip(cv2.GaussianBlur(dil, (0, 0), sig) * 2.5, 0.0, 1.0).astype(np.float32)
                    hair_l = hs
                    allow = np.maximum(allow, hs)
                fg = np.clip(clothes + others + skin_both + hair, 0.0, 1.0)
                bg = np.clip(1.0 - fg, 0.0, 1.0)
                core_l = (((u / max(0.90 * fw, 1.0)) ** 2 + ((v - 0.08 * fw) / max(1.02 * fw, 1.0)) ** 2) <= 1.0)
                zone_l = (((u / max(1.30 * fw, 1.0)) ** 2 + ((v - 0.20 * fw) / max(1.60 * fw, 1.0)) ** 2) <= 1.0)
                occ_core = _smooth((others - 0.55) / 0.25) * _smooth((0.09 - fg) / 0.09) * core_l
                occ_out = np.maximum(_smooth((others - 0.55) / 0.25),
                                     _smooth((bg - 0.82) / 0.14)) * _smooth((0.08 - fg) / 0.08) * zone_l
                occ_s = np.maximum(occ_core, occ_out)
                try:
                    ap = np.asarray([p for p in (anchors_disp or []) if p is not None and len(p) >= 2],
                                    dtype=np.float32)
                except Exception:
                    ap = np.zeros((0, 2), dtype=np.float32)
                if len(ap):
                    ok_a = ((ap[:, 0] >= x0 - hw_cur) & (ap[:, 0] <= x0 + rw + hw_cur)
                            & (ap[:, 1] >= y0 - hw_cur) & (ap[:, 1] <= y0 + rh + hw_cur))
                    ap = ap[ok_a]
                if len(ap):
                    rr2 = ((xs[None, None, :] - ap[:, 0, None, None]) ** 2
                           + (ys[None, :, None] - ap[:, 1, None, None]) ** 2)
                    keep_l2 = _smooth((0.34 * hw_cur - np.sqrt(rr2))
                                      / max(0.12 * hw_cur, 1.0)).max(axis=0)
                else:
                    keep_l2 = np.zeros((oh, ow), dtype=np.float32)
                occ_s = (occ_s * (1.0 - keep_l2) * zone_l).astype(np.float32)
                occ_l = np.clip(1.0 - occ_s * 0.88, 0.0, 1.0).astype(np.float32)
        except Exception:
            pass
    allow = np.maximum(allow, neck).astype(np.float32)
    try:
        kp_pt = np.asarray([p for p in (anchors_disp or [])[-12:] if p is not None and len(p) >= 2],
                           dtype=np.float32).reshape(-1, 2)
    except Exception:
        kp_pt = np.zeros((0, 2), dtype=np.float32)
    if len(kp_pt):
        ok_k = ((kp_pt[:, 0] >= x0 - 1.5 * hw_cur) & (kp_pt[:, 0] <= x0 + rw + 1.5 * hw_cur)
                & (kp_pt[:, 1] >= y0 - 1.5 * hw_cur) & (kp_pt[:, 1] <= y0 + rh + 1.5 * hw_cur))
        kp_pt = kp_pt[ok_k]
    if len(kp_pt):
        dd = np.sqrt((xs[None, None, :] - kp_pt[:, 0, None, None]) ** 2
                     + (ys[None, :, None] - kp_pt[:, 1, None, None]) ** 2)
        rad_k = max(0.66 * hw_cur, 0.40 * fw)
        feather_k = max(0.22 * hw_cur, 0.14 * fw, 2.0)
        allow = np.maximum(allow, _smooth((rad_k - dd) / feather_k).max(axis=0).astype(np.float32))
    allow_r = cv2.resize(np.clip(allow, 0.0, 1.0), (rw, rh), interpolation=cv2.INTER_LINEAR)
    occ_r = cv2.resize(np.clip(occ_l, 0.0, 1.0), (rw, rh), interpolation=cv2.INTER_LINEAR)
    body_r = None if body_l is None else cv2.resize(body_l, (rw, rh), interpolation=cv2.INTER_LINEAR)
    hair_r = None if hair_l is None else cv2.resize(hair_l, (rw, rh), interpolation=cv2.INTER_LINEAR)
    return (allow_r.astype(np.float32), occ_r.astype(np.float32), body_r, hbox,
            None if hair_r is None else hair_r.astype(np.float32))


def _warp_hood(hood_base, x0, y0, rw, rh, info_b, E, across, down_u, fw, target_uv):
    """Warp the back-of-head art into the face-axis rect ``target_uv``
    (u0,u1,v0,v1 in display px relative to E)."""
    u0, u1, v0, v1 = target_uv
    tw, th = max(6.0, u1 - u0), max(6.0, v1 - v0)
    uc, vc = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    Ct = np.asarray(E, dtype=np.float64) + across * uc + down_u * vc
    fwa = float(info_b.face_w)
    x0a = float(info_b.fcx) + float(info_b.opaque_rel[0]) * fwa
    x1a = float(info_b.fcx) + float(info_b.opaque_rel[1]) * fwa
    y0a = float(info_b.fcy) + float(info_b.opaque_rel[2]) * fwa
    y1a = float(info_b.fcy) + float(info_b.opaque_rel[3]) * fwa
    bw_a = max(4.0, x1a - x0a)
    bh_a = max(4.0, y1a - y0a)
    xc_a, yc_a = 0.5 * (x0a + x1a), 0.5 * (y0a + y1a)
    sx_a = tw / bw_a
    sy_a = th / bh_a
    M = np.zeros((2, 3), dtype=np.float64)
    M[:, 0] = across * sx_a
    M[:, 1] = down_u * sy_a
    M[:, 2] = Ct - np.array([x0, y0], dtype=np.float64) - M[:, 0] * xc_a - M[:, 1] * yc_a
    if hood_base.shape[0] == 384:
        # half-resolution art: src pixels are half-res (full art coord = 2*x)
        M[:, :2] *= 2.0
    return cv2.warpAffine(hood_base, M, (rw, rh), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def _composite_face_over_hood(face_layer, hood, allow, occ_keep=None):
    """Premultiplied face over hood*allow; occlusion clips only the hood/drape
    (the face mask itself always stays opaque over the traced face)."""
    mult = allow if occ_keep is None else (allow * occ_keep)
    a8 = np.clip(mult * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    if bool((a8 < 255).any()):
        hr = cv2.multiply(hood[..., :3], cv2.cvtColor(a8, cv2.COLOR_GRAY2BGR), scale=1.0 / 255.0)
        ha = cv2.multiply(hood[..., 3], a8, scale=1.0 / 255.0)
    else:
        hr, ha = hood[..., :3], hood[..., 3]
    invf = cv2.bitwise_not(face_layer[..., 3])
    invf3 = cv2.cvtColor(invf, cv2.COLOR_GRAY2BGR)
    out = np.empty_like(face_layer)
    out[..., :3] = cv2.add(face_layer[..., :3], cv2.multiply(hr, invf3, scale=1.0 / 255.0))
    out[..., 3] = cv2.add(face_layer[..., 3], cv2.multiply(ha, invf, scale=1.0 / 255.0))
    np.minimum(out[..., :3], out[..., 3:4], out=out[..., :3])
    return out


def _scene_gain(r, scene_ref, x0, y0, rw, rh, E, fw, hw, now, wstate, off=(0, 0), full_wh=None):
    """Cached scene light gain (per-channel LUTs) for the head layer.
    ``scene_ref`` may be a crop of the full frame placed at ``off`` (with
    ``full_wh`` giving the full display size)."""
    t_prev = wstate.get("scene_t", -1e9)
    g = wstate.get("scene_gain")
    if g is not None and 0.0 <= now - t_prev <= 0.5:
        return g
    if full_wh is None:
        H, W = scene_ref.shape[:2]
    else:
        H, W = int(full_wh[0]), int(full_wh[1])
    ox, oy = int(off[0]), int(off[1])
    ch_, cw_ = scene_ref.shape[:2]
    rad = int(max(1.6 * fw, 1.4 * hw, 24.0))
    cx, cy = int(round(float(E[0]))), int(round(float(E[1])))
    xa, xb = max(0, cx - rad), min(W, cx + rad + 1)
    ya, yb = max(0, cy - rad), min(H, cy + rad + 1)
    # intersect with the available crop
    xa, xb = max(xa, ox), min(xb, ox + cw_)
    ya, yb = max(ya, oy), min(yb, oy + ch_)
    if xb - xa < 8 or yb - ya < 8:
        return wstate.get("scene_gain")
    crop = scene_ref[ya - oy:yb - oy:2, xa - ox:xb - ox:2]
    hh, ww = crop.shape[:2]
    yy, xx = np.mgrid[0:hh, 0:ww]
    wx = xa + xx * 2.0
    wy = ya + yy * 2.0
    ecx = E[0]
    ecy = E[1] + 0.10 * fw
    d2 = ((wx - ecx) / max(1.35 * fw, 8.0)) ** 2 + ((wy - ecy) / max(1.45 * fw, 8.0)) ** 2
    ring = d2 > 1.0
    if int(ring.sum()) < 20:
        ring = np.ones_like(d2, dtype=bool)
    m = crop.reshape(-1, 3)[ring.ravel()].astype(np.float32).mean(axis=0)  # BGR
    lum = float(m.mean())
    ref = 118.0
    s_l = float(np.clip((46.0 + 0.72 * lum) / ref, 0.58, 1.18))
    tint = m / max(lum, 1.0)
    tint = np.clip(tint, 0.86, 1.16)
    gain = np.clip(tint * s_l, 0.35, 1.35).astype(np.float32)
    lut = np.empty((256, 3), dtype=np.uint8)
    xs = np.arange(256, dtype=np.float32)
    for c in range(3):
        lut[:, c] = np.clip(xs * gain[c] + 0.5, 0.0, 255.0).astype(np.uint8)
    wstate["scene_t"] = float(now)
    wstate["scene_gain"] = lut
    return lut


def _apply_gain(layer, lut):
    if lut is None:
        return layer
    try:
        lut4 = np.empty((256, 1, 4), dtype=np.uint8)
        lut4[:, 0, 0] = lut[:, 0]
        lut4[:, 0, 1] = lut[:, 1]
        lut4[:, 0, 2] = lut[:, 2]
        lut4[:, 0, 3] = np.arange(256, dtype=np.uint8)
        out = cv2.LUT(layer, lut4)
        np.minimum(out[..., :3], out[..., 3:4], out=out[..., :3])
        return out
    except Exception:
        b = cv2.LUT(layer[..., 0], lut[:, 0])
        g = cv2.LUT(layer[..., 1], lut[:, 1])
        r = cv2.LUT(layer[..., 2], lut[:, 2])
        out = np.empty_like(layer)
        out[..., 0], out[..., 1], out[..., 2] = b, g, r
        out[..., 3] = layer[..., 3]
        np.minimum(out[..., :3], out[..., 3:4], out=out[..., :3])
        return out


# --------------------------------------------------------------------------- collar / occlusion / hands
def _build_collar(r, st, char, view, E, chin_world, x0, y0, rw, rh, fw, D_est, scene_lut=None,
                  wstate=None):
    """Warp the pre-baked collar asset under the chin, clipped to own body +
    neck corridor.  Returns premult BGRA layer or None."""
    import mascot as _m
    frame = None
    try:
        import recolor as _recolor
        frame = _recolor._torso_frame(st.params)
    except Exception:
        frame = None
    if frame is None:
        return None
    sh_mid = np.asarray(frame["sh_mid"], dtype=np.float64)
    right_c = frame.get("right_n")
    if right_c is None:
        try:
            import recolor as _recolor
            right_c = _recolor._unit(frame["right_vec"])
        except Exception:
            right_c = None
    if right_c is None:
        return None
    right_c = np.asarray(right_c, dtype=np.float64)
    up_c = np.asarray(frame["up_n"], dtype=np.float64)
    down_c = -up_c
    sw_raw = max(float(frame["sw"]), 8.0, 0.80 * D_est)
    chin_world = np.asarray(chin_world, dtype=np.float64)
    # quantise the collar frame so a static pose hits the cache even when the
    # head ROI jitters or the head is re-rendered for a new view/shape
    sw_c = max(8.0, round(sw_raw / 6.0) * 6.0)
    sh_q = np.round(sh_mid / 6.0) * 6.0
    chin_q = np.round(chin_world / 6.0) * 6.0
    du_neck = float(np.clip(np.dot(chin_q - sh_q, right_c), -0.75 * sw_c, 0.75 * sw_c))
    collar_anchor = sh_q + right_c * du_neck
    chin_d = float(np.dot(chin_q - sh_q, down_c))
    v_top = chin_d - 0.17 * sw_c
    v_bot = max(v_top + 0.30 * sw_c, 0.125 * sw_c)
    off_ratio = float(np.hypot(chin_q[0] - sh_q[0], chin_q[1] - sh_q[1])) / max(sw_c, 1.0)
    max_h = 0.68 if off_ratio > 0.80 else 1.30
    v_bot = min(v_bot, v_top + max_h * sw_c)
    if v_bot <= v_top + 0.05 * sw_c:
        v_bot = v_top + 0.30 * sw_c
    if v_top > 0.03 * sw_c:
        v_top = 0.01 * sw_c
        v_bot = max(v_bot, v_top + 0.30 * sw_c)
    va = max(2.0, round(v_top / 6.0) * 6.0)
    vb = max(va + 0.30 * sw_c, round(v_bot / 6.0) * 6.0)
    v_top, v_bot = va, vb
    # canonical collar ROI (display coords) derived from the quantised frame
    ck = np.asarray(collar_anchor, dtype=np.float64)
    cpts = np.asarray([
        ck + right_c * (sx_ * sw_c) + down_c * vv_
        for sx_ in (-0.95, 0.95) for vv_ in (v_top - 0.14 * sw_c, v_bot + 0.16 * sw_c)
    ] + [sh_q + right_c * (0.75 * sw_c) + down_c * (0.10 * sw_c),
         sh_q - right_c * (0.75 * sw_c) + down_c * (0.10 * sw_c)], dtype=np.float64)
    xc0 = int(math.floor(float(cpts[:, 0].min()) - 4.0))
    yc0 = int(math.floor(float(cpts[:, 1].min()) - 4.0))
    xc1 = int(math.ceil(float(cpts[:, 0].max()) + 4.0))
    yc1 = int(math.ceil(float(cpts[:, 1].max()) + 4.0))
    cw, ch = max(4, xc1 - xc0), max(4, yc1 - yc0)
    ckey = (str(char), str(view), int(round(xc0)), int(round(yc0)), int(cw), int(ch),
            int(round(math.degrees(math.atan2(float(right_c[1]), float(right_c[0]))) / 1.5)),
            int(round(math.degrees(math.atan2(float(down_c[1]), float(down_c[0]))) / 1.5)))
    c_layer = None
    c_hit = False
    cmap = None
    if wstate is not None:
        cmap = wstate.get("collar_cache")
        if not isinstance(cmap, dict):
            cmap = {}
            wstate["collar_cache"] = cmap
        if ckey in cmap:
            c_layer = cmap[ckey]
            c_hit = True
    if not c_hit:
        try:
            base = r._build_collar_roi(_m._collar_asset(char, view), ck, right_c, down_c,
                                       sw_c, v_top, v_bot, xc0, yc0, cw, ch)
        except Exception:
            base = None
        if base is not None and int((base[..., 3] > 20).sum()) >= 16:
            c_layer = np.ascontiguousarray(base)
            # clip: soft corridor from chin to shoulder midpoint + near-body ellipse
            mask = np.zeros((ch, cw), dtype=np.uint8)
            p_ch = (int(round(float(chin_q[0]) - xc0)), int(round(float(chin_q[1]) - yc0)))
            p_sh = (int(round(float(sh_q[0]) - xc0)), int(round(float(sh_q[1]) - yc0)))
            th = max(4, int(round(0.60 * sw_c)))
            cv2.line(mask, p_ch, p_sh, 255, thickness=th)
            cv2.circle(mask, p_sh, max(3, th // 2), 255, -1)
            cv2.circle(mask, p_ch, max(3, int(th * 0.38)), 255, -1)
            mask_f = cv2.GaussianBlur(mask.astype(np.float32) * (1.0 / 255.0), (0, 0), 1.4)
            keep8 = np.clip(mask_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
            keep3 = cv2.cvtColor(keep8, cv2.COLOR_GRAY2BGR)
            c_layer[..., :3] = cv2.multiply(c_layer[..., :3], keep3, scale=1.0 / 255.0)
            c_layer[..., 3] = cv2.multiply(c_layer[..., 3], keep8, scale=1.0 / 255.0)
            if int((c_layer[..., 3] > 20).sum()) < 12:
                c_layer = None
        else:
            c_layer = None
        if cmap is not None:
            if len(cmap) > 12:
                cmap.clear()
            cmap[ckey] = c_layer
    if c_layer is None:
        return None
    # place the canonical collar layer into the requested head ROI
    ix0 = max(xc0, int(x0))
    iy0 = max(yc0, int(y0))
    ix1 = min(xc0 + cw, int(x0) + int(rw))
    iy1 = min(yc0 + ch, int(y0) + int(rh))
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    if (ix0 == int(x0) and iy0 == int(y0) and ix1 == int(x0) + int(rw)
            and iy1 == int(y0) + int(rh) and cw == int(rw) and ch == int(rh)
            and xc0 == int(x0) and yc0 == int(y0)):
        return c_layer
    out = np.zeros((int(rh), int(rw), 4), dtype=np.uint8)
    out[iy0 - int(y0):iy1 - int(y0), ix0 - int(x0):ix1 - int(x0)] = \
        c_layer[iy0 - yc0:iy1 - yc0, ix0 - xc0:ix1 - xc0]
    return out


def _occlusion_keep(r, st, others, now, x0, y0, rw, rh, W, H, sx, sy, scale):
    front_rel = []
    if others:
        for op in others:
            try:
                b = np.asarray(op.bbox, dtype=np.float64) * np.array([sx, sy, sx, sy], dtype=np.float64)
            except Exception:
                b = np.array([-1e9, -1e9, 1e9, 1e9])
            pad = 0.14 * max(rw, rh) + 6.0
            if b[2] >= x0 - pad and b[0] <= x0 + rw + pad and b[3] >= y0 - pad and b[1] <= y0 + rh + pad:
                front_rel.append((op, b))
    if not front_rel:
        return None
    occ_c = st.params.get("worn_occ_cache")
    fkey = tuple(sorted(int(getattr(op, "track_id", 0)) for op, _b in front_rel))
    fboxes = np.asarray([b for _op, b in front_rel], dtype=np.float64)
    # canonical cover region on a 64 px grid padded by 64 px so a jittering
    # head ROI keeps hitting the cached occluder silhouette (cropped view)
    gx0 = max(0, (int(x0) // 64) * 64 - 64)
    gy0 = max(0, (int(y0) // 64) * 64 - 64)
    gx1 = min(int(W), int(math.ceil((int(x0) + int(rw)) / 64.0)) * 64 + 64)
    gy1 = min(int(H), int(math.ceil((int(y0) + int(rh)) / 64.0)) * 64 + 64)
    gw, gh = gx1 - gx0, gy1 - gy0
    if gw < 4 or gh < 4:
        return None
    keep_map = None
    occ_found = False
    if occ_c is not None:
        try:
            ok_o = (0.0 <= now - occ_c[0] <= 5.0 and occ_c[1] == fkey
                    and occ_c[4] is not None and occ_c[4].shape == fboxes.shape
                    and float(np.abs(occ_c[4] - fboxes).max()) <= 8.0)
            if ok_o:
                px0, py0, prw, prh = occ_c[2]
                if occ_c[3] is None:
                    occ_found = True
                elif (px0 <= int(x0) and py0 <= int(y0) and px0 + prw >= int(x0) + int(rw)
                      and py0 + prh >= int(y0) + int(rh)):
                    keep_map = occ_c[3][int(y0) - py0:int(y0) - py0 + int(rh),
                                        int(x0) - px0:int(x0) - px0 + int(rw)]
                    occ_found = True
        except Exception:
            occ_found = False
    if not occ_found:
        try:
            front_occ = r._front_occlusion_roi([op for op, _b in front_rel], gx0, gy0, gw, gh, W, H, scale=scale)
        except Exception:
            front_occ = None
        if front_occ is None:
            st.params["worn_occ_cache"] = (float(now), fkey, (gx0, gy0, gw, gh), None, fboxes.copy())
            return None
        cc = 255 - front_occ
        st.params["worn_occ_cache"] = (float(now), fkey, (gx0, gy0, gw, gh), cc, fboxes.copy())
        keep_map = cc[int(y0) - gy0:int(y0) - gy0 + int(rh), int(x0) - gx0:int(x0) - gx0 + int(rw)]
    if keep_map is None:
        return None
    # only materialise a full map when the occluder actually clips something
    try:
        if int(keep_map.min()) >= 255:
            return None
    except Exception:
        pass
    return keep_map


def _hand_mask(r, grid, F, gstate, kp, sc, E, hw_cur, fw, x0, y0, rw, rh, across, down_u, back_view):
    if back_view or grid is None or F is None or grid.ndim != 3 or grid.shape[2] < 6:
        return None
    hand_prox = []
    for hi in (7, 8, 9, 10):
        if hi < len(kp) and hi < len(sc) and float(sc[hi]) > 0.15:
            hp = np.asarray(kp[hi], dtype=np.float64)
            if float(np.hypot(hp[0] - E[0], hp[1] - E[1])) <= max(1.6 * hw_cur, 0.85 * fw):
                hand_prox.append((float(hp[0]), float(hp[1])))
    if not hand_prox:
        return None
    try:
        zone_c = E + down_u * (0.02 * fw)
        zone_ax = max(0.95 * fw, 1.05 * hw_cur)
        zone_ay = max(0.85 * fw, 0.90 * hw_cur)
        if gstate is not None:
            if (getattr(gstate, "_skin_ver", None) != getattr(gstate, "seg_version", None)
                    or getattr(gstate, "_skin_ch", None) is None):
                gstate._skin_ch = np.ascontiguousarray(grid[..., 5])
                gstate._skin_ver = getattr(gstate, "seg_version", None)
            skin_ch = gstate._skin_ch
        else:
            skin_ch = np.ascontiguousarray(grid[..., 5])
        hand8 = r._hand_mask_roi(skin_ch, F, x0, y0, rw, rh, zone_c, across, down_u,
                                 zone_ax, zone_ay, anchors=hand_prox,
                                 anchor_r=max(1.15 * hw_cur, 0.55 * fw))
        if hand8 is not None and not bool((hand8 > 40).any()):
            hand8 = None
        return hand8
    except Exception:
        return None


_MARGIN_TABLE = {}


def _margin_dirs(R):
    tb = _MARGIN_TABLE.get(R)
    if tb is None:
        ang = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        ts = np.arange(1, R + 1, dtype=np.float32)[None, :]
        dx = np.round(np.cos(ang).astype(np.float32)[:, None] * ts).astype(np.int32)
        dy = np.round(np.sin(ang).astype(np.float32)[:, None] * ts).astype(np.int32)
        tb = (dx, dy)
        _MARGIN_TABLE[R] = tb
    return tb


def _face_margins(am_bool, kp, sc, x0, y0, hw_cur):
    """Per-visible-keypoint inside-alpha margin in head-widths (Euclidean
    distance to the nearest transparent pixel via a distance transform),
    capped at 0.45 hw."""
    rh, rw = am_bool.shape[:2]
    hw = max(float(hw_cur), 1.0)
    cap = 0.45 * hw
    margins = []
    inside_n = 0
    vis = []
    for i in range(min(5, len(kp))):
        if i >= len(sc) or float(sc[i]) <= 0.30:
            continue
        vis.append(i)
    if not vis:
        return 0, margins
    locs = []
    for i in vis:
        ix = int(round(float(kp[i, 0]))) - int(x0)
        iy = int(round(float(kp[i, 1]))) - int(y0)
        if 0 <= ix < rw and 0 <= iy < rh and bool(am_bool[iy, ix]):
            inside_n += 1
            locs.append((i, ix, iy))
            margins.append(0.0)
        else:
            margins.append(0.0)
    if not locs:
        return inside_n, margins
    # distance transform only on a window covering the keypoints (+ cap + 2)
    R = int(math.ceil(cap)) + 2
    xs_ = [p[1] for p in locs]
    ys_ = [p[2] for p in locs]
    xa, xb = max(0, min(xs_) - R), min(rw, max(xs_) + R + 1)
    ya, yb = max(0, min(ys_) - R), min(rh, max(ys_) + R + 1)
    try:
        win = np.ascontiguousarray(am_bool[ya:yb, xa:xb])
        win8 = win.view(np.uint8) if win.dtype == np.bool_ else win.astype(np.uint8)
        dt = cv2.distanceTransform(win8, cv2.DIST_L2, 3)
    except Exception:
        dt = None
    if dt is not None:
        pos = {i: j for j, i in enumerate(vis)}
        for i, ix, iy in locs:
            margins[pos[i]] = min(cap, float(dt[iy - ya, ix - xa])) / hw
    return inside_n, margins


def _coverage_step(am_bool, kp, sc, x0, y0, E_cur, across, down_u, hw_cur, k, k_abs_max, target=0.17,
                   max_shift_hw=0.45, max_grow=1.5):
    rh0, rw0 = am_bool.shape[:2]
    xs_k, ys_k = np.nonzero(am_bool)
    vis = [i for i in range(min(5, len(kp))) if i < len(sc) and float(sc[i]) > 0.30]
    if len(xs_k) == 0 or not vis:
        return None
    acc = np.asarray(across, dtype=np.float64)
    dw = np.asarray(down_u, dtype=np.float64)
    ax = (float(x0) + xs_k.astype(np.float32) - float(E_cur[0]))
    ay = (float(y0) + ys_k.astype(np.float32) - float(E_cur[1]))
    mu = ax * acc[0] + ay * acc[1]
    mv = ax * dw[0] + ay * dw[1]
    ku = []
    kv = []
    for i in vis:
        dx = float(kp[i, 0]) - float(E_cur[0])
        dy = float(kp[i, 1]) - float(E_cur[1])
        ku.append(dx * acc[0] + dy * acc[1])
        kv.append(dx * dw[0] + dy * dw[1])
    ku = np.asarray(ku, dtype=np.float32)
    kv = np.asarray(kv, dtype=np.float32)
    mt = float(target) * max(float(hw_cur), 1.0)
    pad = np.zeros((rh0 + 2, rw0 + 2), dtype=np.uint8)
    pad[1:-1, 1:-1] = am_bool.astype(np.uint8)
    dt = cv2.distanceTransform(pad, cv2.DIST_L2, 3).astype(np.float32)
    inm = []
    n_out = 0
    for i in vis:
        ix = int(round(float(kp[i, 0]))) - int(x0) + 1
        iy = int(round(float(kp[i, 1]))) - int(y0) + 1
        if 0 <= ix < dt.shape[1] and 0 <= iy < dt.shape[0] and dt[iy, ix] > 0.0:
            inm.append(float(dt[iy, ix]))
        else:
            inm.append(0.0)
            n_out += 1
    min_m = min(inm) if inm else 0.0
    need_u = float(ku.max() - ku.min()) + 2.0 * mt
    need_v = float(kv.max() - kv.min()) + 2.0 * mt
    cur_u = float(mu.max() - mu.min()) + 1.0
    cur_v = float(mv.max() - mv.min()) + 1.0
    g = 1.0
    if n_out == 0:
        if min_m < mt:
            g = float(np.clip(1.0 + 0.8 * (mt - min_m) / max(mt, 1.0) + 0.02, 1.06, max_grow))
            g = min(g, max(1.0, float(k_abs_max) / max(float(k), 1e-6)))
            if g < 1.0005:
                return None
            return 0.0, 0.0, float(k) * g
        return None
    if need_u > cur_u * 1.005 or need_v > cur_v * 1.005:
        g = max(1.06, min(max_grow, 1.02 * max(need_u / max(cur_u, 1.0), need_v / max(cur_v, 1.0))))
        g = min(g, max(1.0, float(k_abs_max) / max(float(k), 1e-6)))
        if g < 1.0:
            g = 1.0
    if g > 1.0:
        uc = 0.5 * (float(mu.min()) + float(mu.max()))
        vc = 0.5 * (float(mv.min()) + float(mv.max()))
        mu0, mu1 = uc + (float(mu.min()) - uc) * g, uc + (float(mu.max()) - uc) * g
        mv0, mv1 = vc + (float(mv.min()) - vc) * g, vc + (float(mv.max()) - vc) * g
    else:
        mu0, mu1 = float(mu.min()), float(mu.max())
        mv0, mv1 = float(mv.min()), float(mv.max())
    lo_u = float(ku.max()) + mt - mu1
    hi_u = float(ku.min()) - mt - mu0
    lo_v = float(kv.max()) + mt - mv1
    hi_v = float(kv.min()) - mt - mv0
    du = 0.0 if lo_u <= 0.0 <= hi_u else (0.5 * (lo_u + hi_u) if lo_u > hi_u else (lo_u if lo_u > 0 else hi_u))
    dv = 0.0 if lo_v <= 0.0 <= hi_v else (0.5 * (lo_v + hi_v) if lo_v > hi_v else (lo_v if lo_v > 0 else hi_v))
    lim = max_shift_hw * max(float(hw_cur), 1.0)
    du = float(np.clip(du, -lim, lim))
    dv = float(np.clip(dv, -lim, lim))
    if g <= 1.0005 and abs(du) < 0.25 and abs(dv) < 0.25:
        return None
    return du, dv, float(k) * g


# --------------------------------------------------------------------------- fresh front render
def _render_front_fresh(r, img, scene_ref, st, char, views, view_weights, grid, F, gstate,
                        trace, across_body, down_body, hw_cur, sw_meas, torso_len, scale,
                        now, noise_sigma, kp, sc, P_visible, other_heads, seg_h, view_infos,
                        wstate, E_shift=(0.0, 0.0), s_mult=1.0, img_off=(0, 0),
                        scene_off=(0, 0), full_wh=None):
    import mascot as _m
    if full_wh is not None:
        H, W = int(full_wh[0]), int(full_wh[1])
    else:
        H, W = img.shape[:2]
    # head axes from traced roll (tilt follows the real head), oriented to body down
    roll = float(getattr(trace, "roll", 0.0) or 0.0)
    across = np.array([math.cos(roll), math.sin(roll)], dtype=np.float64)
    down_u = np.array([-across[1], across[0]], dtype=np.float64)
    if float(down_u[0] * down_body[0] + down_u[1] * down_body[1]) < 0.0:
        across = -across
        down_u = -down_u
    E = np.asarray(trace.eye_mid, dtype=np.float64).copy()
    E = E + across * float(E_shift[0]) * hw_cur + down_u * float(E_shift[1]) * hw_cur
    fw = max(float(trace.fw), 6.0)
    mouth = float(np.clip(getattr(trace, "mouth_open", 0.0), 0.0, 1.0))
    ow_rel = max(a["op"].ow_rel for a in view_infos)
    oh_rel = max(a["op"].oh_rel for a in view_infos)
    floor_h = max(1.32 * hw_cur, 0.62 * sw_meas)
    s_floor = floor_h * 1.02 / max(oh_rel * fw, 1e-3)
    s_wcap = 1.27 * max(sw_meas, 8.0) / max(ow_rel * fw, 1e-3)
    s_hcap = (0.86 * torso_len / max(oh_rel * fw, 1e-3)) if torso_len > 0 else 99.0
    s_base = float(np.clip(max(1.0, s_floor), 1.0, 2.6))
    s_cap = max(1.0, min(s_wcap, s_hcap, 2.6))
    s_abs_max = max(1.0, min(1.27 * max(sw_meas, 8.0) / max(ow_rel * fw, 1e-3),
                             (0.86 * torso_len / max(oh_rel * fw, 1e-3)) if torso_len > 0 else 99.0, 2.5))
    s_abs_max = max(s_abs_max, max(1.0, min(s_base, s_cap)))
    s = min(max(1.0, min(s_base, s_cap)) * float(s_mult), s_abs_max)

    # fit view models + compute ROI from art opaque samples
    vms = []
    for (v, wv) in zip([vv for vv, _w in views], view_weights):
        vms.append(_view_model(char, v, trace, mouth, fw, s, E, across, down_u))
    pts_all = []
    for vm in vms:
        info = vm["info"]
        fwa_b = float(info.face_w)
        op = getattr(info, "opaque_pts", None)
        if op is not None and len(op):
            ap = np.column_stack([float(info.fcx) + np.asarray(op[:, 0], dtype=np.float64) * fwa_b,
                                  float(info.fcy) + np.asarray(op[:, 1], dtype=np.float64) * fwa_b])
        else:
            r_ = info.opaque_rel
            ap = np.array([[info.fcx + r_[0] * fwa_b, info.fcy + r_[2] * fwa_b],
                           [info.fcx + r_[1] * fwa_b, info.fcy + r_[3] * fwa_b],
                           [info.fcx + r_[1] * fwa_b, info.fcy + r_[2] * fwa_b],
                           [info.fcx + r_[0] * fwa_b, info.fcy + r_[3] * fwa_b]], dtype=np.float64)
        pts_all.append(_art_to_display(vm, ap, E, across, down_u, fw))
    allpts = np.vstack(pts_all)
    D0 = s * fw
    Rclamp = max(1.30 * D0, 1.70 * hw_cur) + 24.0
    pad = 0.22 * fw + 8.0
    bx_lo = max(float(allpts[:, 0].min()), float(E[0]) - Rclamp) - pad
    bx_hi = min(float(allpts[:, 0].max()), float(E[0]) + Rclamp) + pad
    by_lo = max(float(allpts[:, 1].min()), float(E[1]) - Rclamp) - pad
    by_hi = min(float(allpts[:, 1].max()), float(E[1]) + Rclamp) + pad
    try:
        km = 0.35 * hw_cur + 0.06 * fw
        for i in range(min(5, len(kp), len(sc))):
            if float(sc[i]) <= 0.30:
                continue
            bx_lo = min(bx_lo, float(kp[i, 0]) - km)
            bx_hi = max(bx_hi, float(kp[i, 0]) + km)
            by_lo = min(by_lo, float(kp[i, 1]) - km)
            by_hi = max(by_hi, float(kp[i, 1]) + km)
    except Exception:
        pass
    # include the collar / neck zone (shoulders + short chest band)
    try:
        fr0 = _recolor_torso_frame(st)
        if fr0 is not None:
            shm = np.asarray(fr0["sh_mid"], dtype=np.float64)
            rgt = fr0.get("right_n")
            if rgt is None:
                import recolor as _rc
                rgt = _rc._unit(fr0["right_vec"])
            rgt = np.asarray(rgt, dtype=np.float64)
            upv = np.asarray(fr0["up_n"], dtype=np.float64)
            sw0 = max(float(fr0["sw"]), 8.0)
            for du_ in (-0.72, 0.72):
                p_ = shm + rgt * (du_ * sw0) - upv * (0.10 * sw0)
                bx_lo = min(bx_lo, float(p_[0]) - 6.0)
                bx_hi = max(bx_hi, float(p_[0]) + 6.0)
                by_lo = min(by_lo, float(p_[1]) - 6.0)
                by_hi = max(by_hi, float(p_[1]) + 6.0)
            p_b = shm - upv * (0.50 * sw0)
            by_hi = max(by_hi, float(p_b[1]) + 6.0)
    except Exception:
        pass
    # reserve room around the traced head for the hood / hair drape so the ROI
    # never clips the hood art (the final layer is cropped to its content)
    ex_s = 1.22 * hw_cur + 8.0
    ex_t = 1.48 * hw_cur + 8.0
    bx_lo = min(bx_lo, float(E[0]) - ex_s)
    bx_hi = max(bx_hi, float(E[0]) + ex_s)
    by_lo = min(by_lo, float(E[1]) - ex_t)
    by_hi = max(by_hi, float(E[1]) + ex_s)
    x0 = int(max(0, math.floor(bx_lo)))
    y0 = int(max(0, math.floor(by_lo)))
    x1 = int(min(W, math.ceil(bx_hi)))
    y1 = int(min(H, math.ceil(by_hi)))
    rw, rh = x1 - x0, y1 - y0
    if rw < 8 or rh < 8:
        return None
    _tm = [time.perf_counter(), []] if TIMING_WORN else None

    def _tk(label):
        if _tm is not None:
            now_ = time.perf_counter()
            _tm[1].append((label, (now_ - _tm[0]) * 1000.0))
            _tm[0] = now_
    # front face layer (blend views if needed)
    if len(vms) == 1:
        face_layer = _warp_art_layer(vms[0], x0, y0, rw, rh, E, across, down_u, fw)
    else:
        acc = np.zeros((rh, rw, 4), dtype=np.float32)
        for vm, wv in zip(vms, view_weights):
            lay = _warp_art_layer(vm, x0, y0, rw, rh, E, across, down_u, fw)
            acc += lay.astype(np.float32) * float(wv)
        face_layer = np.clip(acc + 0.5, 0.0, 255.0).astype(np.uint8)
        np.minimum(face_layer[..., :3], face_layer[..., 3:4], out=face_layer[..., :3])
    # local mouth opening follows the traced real mouth (dominant view)
    try:
        dom_i = int(np.argmax(np.asarray(view_weights, dtype=np.float64)))
        mtop_d = mbot_d = None
        face_layer, mtop_d, mbot_d = _apply_mouth_warp(
            face_layer, x0, y0, rw, rh, char, vm_dom_view(vms, dom_i), vms[dom_i], trace,
            E, across, down_u, fw)
    except Exception:
        mtop_d = mbot_d = None
    _apply_blink(face_layer, x0, y0, trace, E, across, down_u, fw)
    _tk("face_layer")

    # face-layer opaque extents in face axes
    aa = face_layer[..., 3]
    ys_a, xs_a = np.nonzero(aa >= 128)
    if len(xs_a) == 0:
        return None
    ua = (x0 + xs_a.astype(np.float32) - float(E[0])) * float(across[0]) + \
         (y0 + ys_a.astype(np.float32) - float(E[1])) * float(across[1])
    va = (x0 + xs_a.astype(np.float32) - float(E[0])) * float(down_u[0]) + \
         (y0 + ys_a.astype(np.float32) - float(E[1])) * float(down_u[1])
    fu0, fu1, fv0, fv1 = float(ua.min()), float(ua.max()), float(va.min()), float(va.max())
    _tk("face_extents")

    info_b = _m_asset_info(char, "back")
    hood_base = art_canvas_half(char, "back")
    anchors_disp = [np.asarray(getattr(trace, k_), dtype=np.float64) for k_ in _KEY_NAMES]
    anchors_disp += [E, np.asarray(trace.nose, dtype=np.float64), np.asarray(trace.mouth_c, dtype=np.float64)]
    try:
        for i in range(min(len(kp), len(sc))):
            if float(sc[i]) > 0.30:
                anchors_disp.append(np.asarray(kp[i], dtype=np.float64))
    except Exception:
        pass
    _tk("hood_prep")
    allow, occ_keep, body_soft, hbox, hair_soft = _hood_allow(
        r, x0, y0, rw, rh, fw, hw_cur, E, across, down_u, trace,
        getattr(trace, "chin", E), grid, F, other_heads, anchors_disp, None)
    _tk("hood_allow")
    # hood target rect: union of face layer opaque bbox + attached hair/face
    # bbox + visible face keypoints (real ears) with a cover margin + neck
    hu0, hu1, hv0, hv1 = fu0, fu1, fv0, fv1
    if hbox is not None:
        max_u = 1.00 * max(fu1 - fu0, fw)
        max_v = 1.00 * max(fv1 - fv0, fw)
        hu0 = min(hu0, max(hbox[0], fu0 - max_u))
        hu1 = max(hu1, min(hbox[1], fu1 + max_u))
        hv0 = min(hv0, max(hbox[2], fv0 - max_v))
        hv1 = max(hv1, min(hbox[3], fv1 + max_v))
    kp_margin = 0.50 * hw_cur
    try:
        for i in range(min(5, len(kp), len(sc))):
            if float(sc[i]) <= 0.30:
                continue
            relp = np.asarray(kp[i], dtype=np.float64) - E
            uk = float(relp[0] * across[0] + relp[1] * across[1])
            vk = float(relp[0] * down_u[0] + relp[1] * down_u[1])
            hu0 = min(hu0, uk - kp_margin)
            hu1 = max(hu1, uk + kp_margin)
            hv0 = min(hv0, vk - kp_margin)
            hv1 = max(hv1, vk + kp_margin)
    except Exception:
        pass
    hpad = max(0.10 * fw, 3.0)
    # hood target: generous top/side margin so real hair above / beside the
    # face art is covered even when the segmenter hair component is weak
    htop = max(0.22 * fw, 0.14 * hw_cur)
    hside = max(0.26 * fw, 0.15 * hw_cur)
    hbot = max(0.22 * fw, 0.14 * hw_cur)
    target_uv = (hu0 - hpad - hside, hu1 + hpad + hside,
                 hv0 - hpad - htop, hv1 + hpad + hbot)
    hood = _warp_hood(hood_base, x0, y0, rw, rh, info_b, E, across, down_u, fw, target_uv)
    _tk("hood_warp")
    # hair / beard drape: character-coloured soft mane fill under the hood art for
    # the segmenter hair+face component attached to the traced head (long hair,
    # beard, hair beyond the hood silhouette) so no real hair shows through
    if hair_soft is not None and float(hair_soft.max()) > 0.05:
        try:
            mane_col = {
                "santa": (236.0, 241.0, 248.0), "reindeer": (228.0, 240.0, 252.0),
                "snowman": (232.0, 240.0, 250.0), "elf": (52.0, 138.0, 44.0),
                "gingerbread": (86.0, 142.0, 190.0),
            }.get(str(char), (236.0, 241.0, 248.0))
            a_h_full = np.clip(hair_soft * occ_keep, 0.0, 1.0).astype(np.float32)
            if float(a_h_full.max()) > 0.05:
                # computed at <=~96 px and upsampled (premultiplied, so linear
                # resize is exact); keeps the drape off the main-thread budget
                ds_d = max(1, int(round(max(rw, rh) / 96.0)))
                dw_, dh_ = max(2, int(math.ceil(rw / float(ds_d)))), max(2, int(math.ceil(rh / float(ds_d))))
                a_h = cv2.resize(a_h_full, (dw_, dh_), interpolation=cv2.INTER_AREA)
                _ix0 = int(x0) - int(img_off[0])
                _iy0 = int(y0) - int(img_off[1])
                _ipatch = img[_iy0:_iy0 + rh, _ix0:_ix0 + rw]
                if _ipatch.shape[0] != rh or _ipatch.shape[1] != rw:
                    _ipatch = cv2.copyMakeBorder(_ipatch, 0, max(0, rh - _ipatch.shape[0]),
                                                 0, max(0, rw - _ipatch.shape[1]),
                                                 cv2.BORDER_REPLICATE)
                    _ipatch = _ipatch[:rh, :rw]
                roi_g = cv2.cvtColor(np.ascontiguousarray(cv2.resize(_ipatch, (dw_, dh_),
                                                                   interpolation=cv2.INTER_AREA)),
                                     cv2.COLOR_BGR2GRAY).astype(np.float32)
                m_a = a_h > 0.25
                if bool(m_a.any()):
                    gv = roi_g[m_a]
                    gm_ = float(np.median(gv[::3])) if len(gv) > 24 else float(gv.mean())
                else:
                    gm_ = 128.0
                shade = np.clip((roi_g - gm_) / 150.0, -0.22, 0.22)
                col = np.asarray(mane_col, dtype=np.float32)[None, None, :] * (1.0 + shade[..., None])
                a8d = np.clip(a_h * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                drape_s = np.empty((dh_, dw_, 4), dtype=np.uint8)
                drape_s[..., :3] = np.clip(col * a_h[..., None] + 0.5, 0.0, 255.0).astype(np.uint8)
                drape_s[..., 3] = a8d
                np.minimum(drape_s[..., :3], drape_s[..., 3:4], out=drape_s[..., :3])
                drape = cv2.resize(drape_s, (rw, rh), interpolation=cv2.INTER_LINEAR)
                # drape under hood art
                invh = cv2.bitwise_not(hood[..., 3])
                invh3 = cv2.cvtColor(invh, cv2.COLOR_GRAY2BGR)
                h2 = np.empty_like(hood)
                h2[..., :3] = cv2.add(hood[..., :3], cv2.multiply(drape[..., :3], invh3, scale=1.0 / 255.0))
                h2[..., 3] = cv2.add(hood[..., 3], cv2.multiply(drape[..., 3], invh, scale=1.0 / 255.0))
                np.minimum(h2[..., :3], h2[..., 3:4], out=h2[..., :3])
                hood = h2
        except Exception:
            pass
    _tk("drape")
    ov = _composite_face_over_hood(face_layer, hood, allow, occ_keep)
    _tk("composite")

    # collar underneath, graded with the same scene gain as the head/hood
    scene_lut = _scene_gain(r, scene_ref, x0, y0, rw, rh, E, fw, hw_cur, now, wstate,
                            off=scene_off, full_wh=(H, W))
    collar = _build_collar(r, st, char, "front", E, getattr(trace, "chin", E), x0, y0, rw, rh,
                           fw, max(fw, 0.6 * hw_cur), scene_lut, wstate=wstate)
    if collar is not None:
        inv_h = cv2.bitwise_not(ov[..., 3])
        inv_h3 = cv2.cvtColor(inv_h, cv2.COLOR_GRAY2BGR)
        out = np.empty_like(ov)
        out[..., :3] = cv2.add(ov[..., :3], cv2.multiply(collar[..., :3], inv_h3, scale=1.0 / 255.0))
        out[..., 3] = cv2.add(ov[..., 3], cv2.multiply(collar[..., 3], inv_h, scale=1.0 / 255.0))
        np.minimum(out[..., :3], out[..., 3:4], out=out[..., :3])
        ov = out
    _tk("collar")
    ov = _apply_gain(ov, scene_lut)
    ov[..., :3] = np.minimum(ov[..., :3], ov[..., 3:4])
    _tk("gain")

    # anchor error / display anchor positions (vectorised art anchor mapping)
    errs = []
    anchor_dbg = {}
    q_targets = np.empty((len(_RBF_KEYS), 2), dtype=np.float64)
    for i, k in enumerate(_RBF_KEYS):
        tr_pt = np.asarray(getattr(trace, k), dtype=np.float64)
        rel = tr_pt - E
        qu = float(rel[0] * across[0] + rel[1] * across[1]) / fw
        qv = float(rel[0] * down_u[0] + rel[1] * down_u[1]) / fw
        if k in _OUTER_KEYS:
            qu *= s
            qv *= s
        q_targets[i] = (qu, qv)
    tgt_pts = E[None, :] + (q_targets[:, 0] * fw)[:, None] * across[None, :] + \
        (q_targets[:, 1] * fw)[:, None] * down_u[None, :]
    dom_i = int(np.argmax(np.asarray(view_weights, dtype=np.float64)))
    for vi, (vm, wv) in enumerate(zip(vms, view_weights)):
        art_stack = np.asarray([vm["A_art"][k] for k in _RBF_KEYS], dtype=np.float64)
        dsp_all = _art_to_display(vm, art_stack, E, across, down_u, fw)
        e_px = np.hypot(dsp_all[:, 0] - tgt_pts[:, 0], dsp_all[:, 1] - tgt_pts[:, 1])
        for i, k in enumerate(_RBF_KEYS):
            if k in _INNER_KEYS:
                errs.append(float(e_px[i]))
            if vi == dom_i:
                anchor_dbg[k] = (float(dsp_all[i, 0]), float(dsp_all[i, 1]))
    # mouth interior anchors after the local bulge
    if mtop_d is not None and mbot_d is not None:
        anchor_dbg["mouth_top"] = mtop_d
        anchor_dbg["mouth_bot"] = mbot_d
        for nm_, dpt_ in (("mouth_top", mtop_d), ("mouth_bot", mbot_d)):
            tr_pt = np.asarray(getattr(trace, nm_), dtype=np.float64)
            errs.append(float(np.hypot(dpt_[0] - tr_pt[0], dpt_[1] - tr_pt[1])))
        mouth_px = float(np.hypot(mbot_d[0] - mtop_d[0], mbot_d[1] - mtop_d[1]))
    else:
        mouth_px = float(np.hypot(*(trace.mouth_bot - trace.mouth_top)))
        anchor_dbg["mouth_top"] = (float(trace.mouth_top[0]), float(trace.mouth_top[1]))
        anchor_dbg["mouth_bot"] = (float(trace.mouth_bot[0]), float(trace.mouth_bot[1]))
    anchor_err = float(np.sqrt(np.mean(np.square(errs)))) / max(hw_cur, 1.0) if errs else 0.0

    _tk("anchors")
    rendered_h = float(fv1 - fv0 + 1.0)
    # overall opaque bbox after hood/collar; tighten the ROI to the content
    # (+2 px) so the per-frame composite/reprojection only touches real pixels
    ys_o, xs_o = np.nonzero(ov[..., 3] >= 8)
    if len(xs_o):
        sel_ = ov[ys_o, xs_o, 3] >= 128
        if bool(sel_.any()):
            vo = (x0 + xs_o[sel_].astype(np.float32) - float(E[0])) * float(down_u[0]) + \
                 (y0 + ys_o[sel_].astype(np.float32) - float(E[1])) * float(down_u[1])
            rendered_h = float(vo.max() - vo.min() + 1.0)
        cx0_ = max(0, int(xs_o.min()) - 2)
        cy0_ = max(0, int(ys_o.min()) - 2)
        cx1_ = min(rw, int(xs_o.max()) + 3)
        cy1_ = min(rh, int(ys_o.max()) + 3)
        if cx1_ > cx0_ + 4 and cy1_ > cy0_ + 4 and (cx0_ or cy0_ or cx1_ != rw or cy1_ != rh):
            ov = np.ascontiguousarray(ov[cy0_:cy1_, cx0_:cx1_])
            x0 += cx0_
            y0 += cy0_
            rw = cx1_ - cx0_
            rh = cy1_ - cy0_
    wt = ow_rel * s * fw
    ht = oh_rel * s * fw
    cover_over = bool(wt > 1.10 * sw_meas or ht > 0.75 * torso_len)
    all_in = (allpts[:, 0] >= 0.0) & (allpts[:, 0] < W) & (allpts[:, 1] >= 0.0) & (allpts[:, 1] < H)
    head_out = 1.0 - float(all_in.mean()) if len(all_in) else 0.0
    _tk("tail")
    if _tm is not None:
        print("[tm]", char, views, f"box={rw}x{rh}", " ".join(f"{k}={v:.1f}" for k, v in _tm[1]))
    return {
        "x0": int(x0), "y0": int(y0), "rw": int(rw), "rh": int(rh),
        "layer": np.ascontiguousarray(ov), "E": E, "across": across, "down": down_u,
        "fw": float(fw), "s": float(s), "D": float(s * fw), "k": float(s),
        "mouth": float(mouth), "yaw": float(getattr(trace, "yaw", 0.0) or 0.0),
        "pitch": float(getattr(trace, "pitch", 0.0) or 0.0),
        "rendered_h": float(rendered_h), "cover_over": cover_over,
        "head_out_frac": float(head_out), "anchor_err": float(anchor_err),
        "anchors": anchor_dbg, "mouth_px": float(mouth_px),
        "ow_rel": float(ow_rel), "oh_rel": float(oh_rel),
        "fallback": bool(trace.src in ("pose", "back")), "back": False,
        "occ_keep": occ_keep, "face_layer_alpha": None, "s_abs_max": float(s_abs_max),
    }


# --------------------------------------------------------------------------- fresh back render
def _render_back_fresh(r, img, scene_ref, st, char, trace, pose_centre, across, down_u,
                       hw_cur, sw_meas, torso_len, scale, now, noise_sigma, kp, sc, grid, F,
                       gstate, others, sx, sy, seg_h, wstate, s_mult=1.0, scene_off=(0, 0),
                       full_wh=None, img_off=(0, 0)):
    import mascot as _m
    if full_wh is not None:
        H, W = int(full_wh[0]), int(full_wh[1])
    else:
        H, W = img.shape[:2]
    E = np.asarray(trace.eye_mid, dtype=np.float64)
    info_b = _m._asset_info(char, "back")
    base = art_canvas_half(char, "back")
    rl = info_b.opaque_rel
    ow_rel = max(0.25, float(rl[1] - rl[0]))
    oh_rel = max(0.25, float(rl[3] - rl[2]))
    fw_b = max(1.0, float(info_b.face_w))
    floor_h = max(1.32 * hw_cur, 0.62 * sw_meas)
    D_cap = min(1.24 * max(sw_meas, 8.0) / ow_rel, (0.845 * torso_len / oh_rel) if torso_len > 0 else 1e9)
    D_back = max(1.0, min(1.03 * floor_h / oh_rel, D_cap)) * float(s_mult)
    D_abs_max = max(D_back, min(1.28 * max(sw_meas, 8.0) / ow_rel,
                                (0.87 * torso_len / oh_rel) if torso_len > 0 else 1e9))
    k_start = D_back
    C0 = np.asarray(pose_centre, dtype=np.float64) + down_u * (0.05 * hw_cur)
    vis_kps = [np.asarray(kp[i], dtype=np.float64) for i in range(min(5, len(kp)))
               if i < len(sc) and float(sc[i]) > 0.30]
    op = getattr(info_b, "opaque_pts", None)
    if op is not None and len(op):
        op_art = np.column_stack([float(info_b.fcx) + np.asarray(op[:, 0], dtype=np.float64) * fw_b,
                                  float(info_b.fcy) + np.asarray(op[:, 1], dtype=np.float64) * fw_b])
    else:
        op_art = np.array([[info_b.fcx + rl[0] * fw_b, info_b.fcy + rl[2] * fw_b],
                           [info_b.fcx + rl[1] * fw_b, info_b.fcy + rl[2] * fw_b],
                           [info_b.fcx + rl[1] * fw_b, info_b.fcy + rl[3] * fw_b],
                           [info_b.fcx + rl[0] * fw_b, info_b.fcy + rl[3] * fw_b]], dtype=np.float64)
    s = D_back / fw_b
    M_disp = np.zeros((2, 3), dtype=np.float64)
    M_disp[:, 0] = across * s
    M_disp[:, 1] = down_u * s
    M_disp[:, 2] = C0 - M_disp[:, 0] * float(info_b.fcx) - M_disp[:, 1] * float(info_b.fcy)
    disp_op = op_art @ M_disp[:, :2].T + M_disp[:, 2][None, :]
    corners = np.array([[info_b.fcx + rl[0] * fw_b, info_b.fcy + rl[2] * fw_b],
                        [info_b.fcx + rl[1] * fw_b, info_b.fcy + rl[2] * fw_b],
                        [info_b.fcx + rl[1] * fw_b, info_b.fcy + rl[3] * fw_b],
                        [info_b.fcx + rl[0] * fw_b, info_b.fcy + rl[3] * fw_b]], dtype=np.float64)
    disp_c = corners @ M_disp[:, :2].T + M_disp[:, 2][None, :]
    bp = np.vstack([disp_c] + ([np.asarray(vis_kps, dtype=np.float64)] if vis_kps else []))
    pad = 0.12 * D_back + 8.0
    x0 = int(max(0, math.floor(float(bp[:, 0].min()) - pad)))
    y0 = int(max(0, math.floor(float(bp[:, 1].min()) - pad)))
    x1 = int(min(W, math.ceil(float(bp[:, 0].max()) + pad)))
    y1 = int(min(H, math.ceil(float(bp[:, 1].max()) + pad)))
    rw, rh = x1 - x0, y1 - y0
    if rw < 8 or rh < 8:
        return None
    M = M_disp.copy()
    M[:, 2] -= np.array([x0, y0], dtype=np.float64)
    if base.shape[0] == 384:
        # half-resolution art: src pixels are half-res (full art coord = 2*x)
        M[:, :2] *= 2.0
    layer = cv2.warpAffine(base, M, (rw, rh), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    scene_lut = _scene_gain(r, scene_ref, x0, y0, rw, rh, E, D_back * 0.7, hw_cur, now, wstate,
                            off=scene_off, full_wh=(H, W))
    collar = _build_collar(r, st, char, "back", E, np.asarray(trace.chin, dtype=np.float64),
                           x0, y0, rw, rh, D_back * 0.7, D_back * 0.7, scene_lut, wstate=wstate)
    if collar is not None:
        inv_h = cv2.bitwise_not(layer[..., 3])
        inv_h3 = cv2.cvtColor(inv_h, cv2.COLOR_GRAY2BGR)
        outl = np.empty_like(layer)
        outl[..., :3] = cv2.add(layer[..., :3], cv2.multiply(collar[..., :3], inv_h3, scale=1.0 / 255.0))
        outl[..., 3] = cv2.add(layer[..., 3], cv2.multiply(collar[..., 3], inv_h, scale=1.0 / 255.0))
        np.minimum(outl[..., :3], outl[..., 3:4], out=outl[..., :3])
        layer = outl
    layer = _apply_gain(layer, scene_lut)
    aa = layer[..., 3]
    ys_a, xs_a = np.nonzero(aa >= 128)
    if len(xs_a):
        vv_ = ((float(x0) + xs_a.astype(np.float32)) - float(E[0])) * float(down_u[0]) + \
              ((float(y0) + ys_a.astype(np.float32)) - float(E[1])) * float(down_u[1])
        rendered_h = float(vv_.max() - vv_.min() + 1.0)
    else:
        rendered_h = 0.0
    all_in = (disp_op[:, 0] >= 0.0) & (disp_op[:, 0] < W) & (disp_op[:, 1] >= 0.0) & (disp_op[:, 1] < H)
    head_out = 1.0 - float(all_in.mean()) if len(all_in) else 0.0
    wt = ow_rel * D_back
    ht = oh_rel * D_back
    cover_over = bool(wt > 1.10 * sw_meas or ht > 0.75 * torso_len)
    return {
        "x0": int(x0), "y0": int(y0), "rw": int(rw), "rh": int(rh),
        "layer": np.ascontiguousarray(layer), "E": C0, "across": across, "down": down_u,
        "fw": float(D_back), "s": 1.0, "D": float(D_back), "k": 1.0,
        "mouth": 0.0, "yaw": 0.0, "pitch": 0.0,
        "rendered_h": float(rendered_h), "cover_over": cover_over,
        "head_out_frac": float(head_out), "anchor_err": 0.0, "anchors": {},
        "mouth_px": 0.0, "ow_rel": float(ow_rel), "oh_rel": float(oh_rel),
        "fallback": True, "back": True, "occ_keep": None, "d_back": float(D_back),
        "center": (float(C0[0]), float(C0[1])),
    }


# --------------------------------------------------------------------------- compose
def _compose_and_keep(img, x0, y0, rw, rh, layer, keep_map, hand8, prev_roi, occ_keep=None,
                      pre_am=None, pre_inv3=None):
    rgb = layer[..., :3]
    a = layer[..., 3]
    clipped = False
    if keep_map is not None:
        kf8 = keep_map if keep_map.dtype == np.uint8 else (keep_map.astype(np.uint8) * 255)
        if int(kf8.min()) < 255:
            kf3 = cv2.cvtColor(kf8, cv2.COLOR_GRAY2BGR)
            rgb = cv2.multiply(rgb, kf3, scale=1.0 / 255.0)
            a = cv2.multiply(a, kf8, scale=1.0 / 255.0)
            clipped = True
    if pre_inv3 is not None and not clipped:
        inv3 = pre_inv3
    else:
        inv = cv2.bitwise_not(a)
        inv3 = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
    roi = img[y0:y0 + rh, x0:x0 + rw]
    comp = cv2.multiply(roi, inv3, scale=1.0 / 255.0)
    cv2.add(comp, rgb, dst=comp)
    if hand8 is not None and prev_roi is not None:
        h3 = cv2.cvtColor(hand8, cv2.COLOR_GRAY2BGR)
        hinv = cv2.bitwise_not(h3)
        comp = cv2.add(cv2.multiply(prev_roi, h3, scale=1.0 / 255.0),
                       cv2.multiply(comp, hinv, scale=1.0 / 255.0))
    if pre_am is not None and not clipped:
        am_bool = pre_am
    else:
        am_bool = a > 127
    return am_bool, a, comp


def _reproject_layer(old, out, new_E, new_across, new_down, new_fw, old_fw, yaw_new, yaw_old):
    """Re-project the cached premult BGRA layer with a face-frame affine."""
    ox0, oy0, orw, orh = old["x0"], old["y0"], old["rw"], old["rh"]
    Eo = old["E"]
    ao = old["across"]
    do = old["down"]
    # old ROI corners -> q (old face frame) -> new display
    sx = 1.0 + 0.0032 * float(np.clip(yaw_new - yaw_old, -12.0, 12.0))
    Ao = np.array([[ao[0], do[0]], [ao[1], do[1]]], dtype=np.float64)
    An = np.array([[new_across[0], new_down[0]], [new_across[1], new_down[1]]], dtype=np.float64)
    # display_new = E_new + An @ diag(fw_new/fw_old, fw_new/fw_old) @ diag(sx,1) @ Ao.T @ (p_old - E_old)
    # for pixel p_old = (ox0 + x, oy0 + y)
    L = An @ np.diag([new_fw / max(old_fw, 1e-6) * sx, new_fw / max(old_fw, 1e-6)]) @ Ao.T
    corners = np.array([[ox0, oy0], [ox0 + orw, oy0], [ox0, oy0 + orh], [ox0 + orw, oy0 + orh]], dtype=np.float64)
    nc = (corners - Eo[None, :]) @ L.T + np.asarray(new_E, dtype=np.float64)[None, :]
    H, W = out["img_shape"]
    x0 = int(max(0, math.floor(float(nc[:, 0].min())) - 2))
    y0 = int(max(0, math.floor(float(nc[:, 1].min())) - 2))
    x1 = int(min(W, math.ceil(float(nc[:, 0].max())) + 2))
    y1 = int(min(H, math.ceil(float(nc[:, 1].max())) + 2))
    rw, rh = x1 - x0, y1 - y0
    if rw < 4 or rh < 4:
        return None
    # warpAffine with WARP_INVERSE_MAP: dst pixel p_new = E_new + L@(p_old - Eo)
    # -> p_old = inv(L) @ (p_new - E_new) + Eo
    Linv = np.linalg.inv(L)
    M = np.zeros((2, 3), dtype=np.float64)
    M[:, :2] = Linv
    # dst pixel d (new ROI local) -> display p_new = d + (x0,y0) -> p_old display
    # -> old ROI local q_old = p_old - (ox0, oy0)
    M[:, 2] = (Linv @ (np.array([x0, y0], dtype=np.float64) - np.asarray(new_E, dtype=np.float64))
               + Eo - np.array([ox0, oy0], dtype=np.float64))
    layer = cv2.warpAffine(old["layer"], M, (rw, rh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    return layer, x0, y0, rw, rh, L


# --------------------------------------------------------------------------- fresh render loop / cache / async
def _fresh_render_loop(r, img, scene_ref, st, char, views, view_weights, grid, F, gstate, trace,
                       pose_centre, across_body, down_body, hw_cur, sw_meas, torso_len, scale,
                       now, noise_sigma, kp, sc, P_visible, other_heads, seg_h, view_infos,
                       wstate, back_view, face_visible_n, others=None, sx=1.0, sy=1.0, E=None,
                       img_off=(0, 0), scene_off=(0, 0), full_wh=None):
    """Fresh front/back render with face-coverage retries (growing the mask
    around the face so the art anchors stay locked to the traced points)."""
    attempts = 0
    E_shift = (0.0, 0.0)
    s_mult = 1.0
    pose_centre = np.asarray(pose_centre, dtype=np.float64).copy()
    out = None
    while attempts < 4:
        attempts += 1
        if back_view:
            out = _render_back_fresh(r, img, scene_ref, st, char, trace, pose_centre,
                                     across_body, down_body, hw_cur, sw_meas, torso_len,
                                     scale, now, noise_sigma, kp, sc, grid, F, gstate,
                                     others, sx, sy, seg_h, wstate, s_mult=s_mult,
                                     scene_off=scene_off, full_wh=full_wh, img_off=img_off)
        else:
            out = _render_front_fresh(r, img, scene_ref, st, char, views, view_weights, grid,
                                      F, gstate, trace, across_body, down_body, hw_cur,
                                      sw_meas, torso_len, scale, now, noise_sigma, kp, sc,
                                      P_visible, other_heads, seg_h, view_infos, wstate,
                                      E_shift=E_shift, s_mult=s_mult, img_off=img_off,
                                      scene_off=scene_off, full_wh=full_wh)
        if out is None:
            return None
        lay = out["layer"]
        x0, y0, rw, rh = out["x0"], out["y0"], out["rw"], out["rh"]
        am = lay[..., 3] > 127
        in_n, margins = _face_margins(am, kp, sc, x0, y0, hw_cur)
        min_m = min(margins) if margins else 0.0
        if (min_m >= 0.157 and (face_visible_n == 0 or in_n >= face_visible_n)) or attempts >= 4:
            break
        if back_view:
            step = _coverage_step(am, kp, sc, x0, y0, pose_centre, across_body, down_body,
                                  hw_cur, 1.0, 1.5)
            if step is None:
                s_mult = s_mult * 1.14
                continue
            du, dv, gr = step
            if abs(du) > 0.5 or abs(dv) > 0.5:
                pose_centre = pose_centre + across_body * float(du) + down_body * float(dv)
            if float(gr) > 1.001:
                s_mult = s_mult * max(1.03, float(gr))
            else:
                s_mult = s_mult * 1.10
            continue
        s_abs_max = float(out.get("s_abs_max", 2.4))
        step = _coverage_step(am, kp, sc, x0, y0, out["E"], out["across"], out["down"],
                              hw_cur, out["s"], s_abs_max * 1.02)
        # keep art anchors locked to the traced points: grow the mask around
        # the face (the outer anchors scale with s) instead of translating it
        gr = 1.06
        if step is not None:
            du, dv, s_new = step
            gr = max(1.05, float(s_new) / max(out["s"], 1e-6))
            if abs(du) > 0.5 or abs(dv) > 0.5:
                gr = max(gr, min(1.18, 1.0 + 0.32 * max(abs(du), abs(dv)) / max(hw_cur, 1.0)))
        s_new_mult = s_mult * gr
        if out["s"] >= s_abs_max * 0.995:
            break
        s_mult = s_new_mult
        if DEBUG_WORN:
            print(f"[worn] cover retry attempt={attempts} minM={min_m:.2f} in={in_n}/{face_visible_n} "
                  f"s={out['s']:.2f}->{s_new_mult:.2f} cap={s_abs_max:.2f} "
                  f"margins={[round(m, 3) for m in margins]}")
    if E is not None:
        out["E"] = out.get("E", E)
    out["across"] = out.get("across", across_body)
    out["down"] = out.get("down", down_body)
    return out


def _cache_from_out(out, char, views, views_key, trace, mouth_now, yaw_now, pitch_now, hw_cur,
                    back_view, t_now=None):
    q_now = None
    if not back_view and trace is not None:
        try:
            fwn_ = max(float(out["fw"]), 1e-6)
            tp_ = np.asarray(trace.pts(), dtype=np.float64) - np.asarray(out["E"], dtype=np.float64)[None, :]
            q_now = np.column_stack([(tp_ @ np.asarray(out["across"], dtype=np.float64)) / fwn_,
                                     (tp_ @ np.asarray(out["down"], dtype=np.float64)) / fwn_]).tolist()
        except Exception:
            q_now = []
            for k_ in _KEY_NAMES:
                rel_ = np.asarray(getattr(trace, k_), dtype=np.float64) - out["E"]
                q_now.append((float(rel_[0] * out["across"][0] + rel_[1] * out["across"][1]) / max(out["fw"], 1e-6),
                              float(rel_[0] * out["down"][0] + rel_[1] * out["down"][1]) / max(out["fw"], 1e-6)))
    layer_c = out["layer"]
    a_c = layer_c[..., 3]
    am_c = a_c > 127
    inv3_c = cv2.cvtColor(cv2.bitwise_not(a_c), cv2.COLOR_GRAY2BGR)
    return {
        "char": char, "views_key": views_key, "views": [(v, float(w)) for v, w in views],
        "back": bool(back_view), "src": str(getattr(trace, "src", "pose")) if trace is not None else "pose",
        "t": float(t_now) if t_now is not None else 0.0,
        "x0": int(out["x0"]), "y0": int(out["y0"]), "rw": int(out["rw"]), "rh": int(out["rh"]),
        "layer": layer_c, "_am": am_c, "_inv3": inv3_c, "E": np.asarray(out["E"], dtype=np.float64).copy(),
        "across": np.asarray(out["across"], dtype=np.float64).copy(),
        "down": np.asarray(out["down"], dtype=np.float64).copy(),
        "fw": float(out["fw"]), "s": float(out["s"]), "D": float(out["D"]), "k": float(out["k"]),
        "mouth": float(mouth_now), "yaw": float(yaw_now), "pitch": float(pitch_now),
        "blink": (float(getattr(trace, "blink_R", 0.0)) if trace is not None else 0.0,
                  float(getattr(trace, "blink_L", 0.0)) if trace is not None else 0.0),
        "hw": float(hw_cur), "anchors_q": q_now,
        "rendered_h": float(out["rendered_h"]), "cover_over": bool(out["cover_over"]),
        "head_out_frac": float(out["head_out_frac"]), "anchor_err": float(out["anchor_err"]),
        "anchors": out.get("anchors", {}), "mouth_px": float(out.get("mouth_px", 0.0)),
        "ow_rel": float(out["ow_rel"]), "oh_rel": float(out["oh_rel"]),
        "fallback": bool(out["fallback"]),
    }


def _run_worn_job(job):
    try:
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadPriority(
                ctypes.windll.kernel32.GetCurrentThread(), -1)
        except Exception:
            pass
        job["result"] = _fresh_render_loop(*job["args"])
    except Exception as _ex:
        job["error"] = repr(_ex)
    finally:
        job["done"] = True


# --------------------------------------------------------------------------- main entry
def render_worn(r, person, img, scene_ref, st, char, views, back_view, view_cat, grid, F, gstate,
                trace, pose_centre, across, down_u, hw_cur, sw_meas, torso_len, alpha_head,
                kp, sc, P_visible, face_visible_n, sx, sy, scale, now, noise_sigma, all_people,
                others, yaw_s, prof, other_pts_pre=None):
    import mascot as _m
    _tw = [time.perf_counter()] if TIMING_WORN else None

    if _tw is not None:
        prof["_wt"] = {}

    def _twk(label):
        if _tw is not None:
            prof["_wt"][label] = round((time.perf_counter() - _tw[0]) * 1000.0, 2)

    H, W = img.shape[:2]
    across_body = np.asarray(across, dtype=np.float64)
    down_body = np.asarray(down_u, dtype=np.float64)
    wstate = st.params.get("w11")
    if not isinstance(wstate, dict):
        wstate = {}
        st.params["w11"] = wstate
    other_heads = []
    if other_pts_pre:
        for c in other_pts_pre:
            if c is None:
                continue
            try:
                hw_o = float(c[2]) if len(c) > 2 else 0.5 * float(hw_cur)
            except Exception:
                hw_o = 0.5 * float(hw_cur)
            other_heads.append((float(c[0]), float(c[1]), hw_o))
    elif all_people and len(all_people) > 1:
        try:
            other_heads = r._other_head_centres(all_people, person, sx, sy)
        except Exception:
            other_heads = []
    seg_h = 0.0  # round 11: sizing comes from the traced face outline (no segmenter region pass)
    if back_view:
        views = [("back", 1.0)]
    view_infos = [{"v": v, "w": float(w), "op": _m._asset_info(char, v)} for v, w in views]
    view_weights = [float(w) for _v, w in views]
    views_key = (char, tuple((v, round(float(w), 2)) for v, w in views), bool(back_view))

    live_mode = bool(int(getattr(r, "workers", 0) or 0) > 0)
    # ------------------------------------------------------------------ pick up a finished background render
    job0 = wstate.get("worn_job")
    if job0 is not None and job0.get("done"):
        wstate["worn_job"] = None
        try:
            res0 = job0.get("result")
            meta0 = job0.get("meta")
            if res0 is not None and meta0 is not None and meta0["char"] == char \
                    and bool(meta0["back"]) == bool(back_view):
                cache0 = _cache_from_out(res0, meta0["char"], meta0["views"], meta0["views_key"],
                                         meta0["trace"], meta0["mouth"], meta0["yaw"],
                                         meta0["pitch"], meta0["hw"], meta0["back"],
                                         t_now=meta0.get("t"))
                wstate["last"] = cache0
                if DEBUG_WORN:
                    print(f"[worn] bg job applied char={char} views={meta0['views']}")
        except Exception as _ex0:
            if DEBUG_WORN:
                print("[worn] bg job apply failed", repr(_ex0))

    # ------------------------------------------------------------------ decide fresh vs cached
    last = wstate.get("last")
    reuse = False
    if DEBUG_WORN:
        print(f"[worn] enter char={char} last={'yes' if last is not None else 'no'} "
              f"back={bool(back_view)} lback={None if last is None else last.get('back')} "
              f"lchar={None if last is None else last.get('char')}")
    E = np.asarray(trace.eye_mid, dtype=np.float64).copy()
    roll = float(getattr(trace, "roll", 0.0) or 0.0)
    across_h = np.array([math.cos(roll), math.sin(roll)], dtype=np.float64)
    down_h = np.array([-across_h[1], across_h[0]], dtype=np.float64)
    if float(down_h[0] * down_body[0] + down_h[1] * down_body[1]) < 0.0:
        across_h = -across_h
        down_h = -down_h
    yaw_now = 0.0 if back_view else float(getattr(trace, "yaw", 0.0) or 0.0)
    pitch_now = 0.0 if back_view else float(getattr(trace, "pitch", 0.0) or 0.0)
    mouth_now = float(np.clip(getattr(trace, "mouth_open", 0.0), 0.0, 1.0))
    if last is not None and last.get("back") == bool(back_view) and last.get("char") == char:
        try:
            same_views = (last["views_key"] == views_key)
            if not same_views and len(views) == len(last["views"]) and all(
                    a[0] == b[0] for a, b in zip(views, last["views"])):
                maxwd = max(abs(float(a[1]) - float(b[1])) for a, b in zip(views, last["views"]))
                same_views = maxwd <= 0.85
            if same_views:
                view_ok = True
            elif (not back_view) and last.get("views_key") is not None \
                    and len(views) > 0 and len(last.get("views") or []) > 0:
                # the cached layer can stand in for a nearby blended/single view
                # (reprojected with pose motion) until a background refresh lands
                _v_tol = 0.62 if live_mode else 0.36
                view_ok = abs(_views_turn(views) - _views_turn(last["views"])) <= _v_tol
            else:
                view_ok = False
            dyaw = abs(yaw_now - last["yaw"])
            dpitch = abs(pitch_now - last["pitch"])
            dmouth = abs(mouth_now - last["mouth"])
            dblink = max(abs(float(getattr(trace, "blink_R", 0.0)) - last["blink"][0]),
                         abs(float(getattr(trace, "blink_L", 0.0)) - last["blink"][1]))
            fw_now = max(float(getattr(trace, "fw", 6.0)), 6.0)
            dfw = abs(math.log(fw_now / max(last["fw"], 1e-3)))
            dface = float(np.hypot(*(E - last["E"]))) / max(fw_now, 1.0)
            shape_ok = True
            src_prev = str(last.get("src", "pose"))
            src_now = str(getattr(trace, "src", "pose"))
            # pose-template <-> model-template switches change the art warp, but
            # landmarker <-> yunet can keep reusing the cached layer when the
            # traced face-frame shape is close (tiny faces flap between them)
            if src_prev != src_now and ("pose" in (src_prev, src_now)):
                shape_ok = False
            if (not back_view) and last.get("anchors_q") is not None:
                try:
                    if hasattr(trace, "pts"):
                        tp_ = np.asarray(trace.pts(), dtype=np.float64)
                        rel_ = tp_ - E[None, :]
                        cur_rel = np.column_stack([(rel_ @ across_h) / fw_now,
                                                   (rel_ @ down_h) / fw_now])
                    else:
                        cur_rel = np.asarray([(float((np.asarray(getattr(trace, k_), dtype=np.float64) - E) @ across_h) / fw_now,
                                               float((np.asarray(getattr(trace, k_), dtype=np.float64) - E) @ down_h) / fw_now)
                                              for k_ in _KEY_NAMES], dtype=np.float64)
                    dq = np.abs(cur_rel - np.asarray(last["anchors_q"]))
                    if src_prev == "pose":
                        thr_q = 0.060
                    elif live_mode:
                        thr_q = 0.22
                    elif src_prev != src_now:
                        thr_q = 0.130
                    else:
                        thr_q = 0.090
                    if float(dq.max()) > thr_q:
                        shape_ok = False
                except Exception:
                    shape_ok = False
            pose_src_l = (last.get("src") == "pose")
            age_c = float(now) - float(last.get("t", now) if last.get("t") is not None else now)
            if live_mode and not pose_src_l:
                # live model trace: noisy landmarker output jumps frame to frame;
                # keep the cached layer warped by pose motion and refresh it in
                # the background periodically (sooner when the mouth moves)
                dyaw_lim = 40.0
                dpitch_lim = 25.0
                dmouth_lim = 0.45
                dblink_lim = 1.01
                dfw_lim = 0.12
                stale = bool(age_c > 1.6 or (dmouth > 0.22 and age_c > 0.16))
            else:
                dyaw_lim = 12.0 if pose_src_l else 24.0
                dpitch_lim = 10.0 if pose_src_l else 14.0
                dmouth_lim = 0.10
                dblink_lim = 0.20
                dfw_lim = 0.09
                stale = False
            if (view_ok and shape_ok and dyaw <= dyaw_lim and dpitch <= dpitch_lim
                    and dmouth <= dmouth_lim and dblink <= dblink_lim and dfw <= dfw_lim
                    and dface <= 0.45 and (not stale)
                    and abs(hw_cur - last["hw"]) <= 0.08 * max(hw_cur, 1.0)):
                reuse = True
            elif DEBUG_WORN:
                print(f"[worn] no-reuse char={last.get('char')==char} views={view_ok} shape={shape_ok} "
                      f"dyaw={dyaw:.2f} dpitch={dpitch:.2f} dmouth={dmouth:.3f} dblink={dblink:.2f} "
                      f"dfw={dfw:.3f} dface={dface:.2f} dhw={abs(hw_cur-last['hw']):.2f} stale={stale} "
                      f"src={last.get('src')}->{trace.src}")
        except Exception as _ex:
            reuse = False
            if DEBUG_WORN:
                print("[worn] reuse exception", repr(_ex))

    out = None
    _twk("decide")
    if reuse:
        try:
            fw_old = last["fw"]
            fw_new = max(float(getattr(trace, "fw", 6.0)), 6.0)
            old_like = {"x0": last["x0"], "y0": last["y0"], "rw": last["rw"], "rh": last["rh"],
                        "layer": last["layer"], "E": last["E"], "across": last["across"],
                        "down": last["down"]}
            sx_l = 1.0 + 0.0032 * float(np.clip(yaw_now - last["yaw"], -12.0, 12.0))
            An_l = np.array([[across_h[0], down_h[0]], [across_h[1], down_h[1]]], dtype=np.float64)
            Ao_l = np.array([[last["across"][0], last["down"][0]],
                             [last["across"][1], last["down"][1]]], dtype=np.float64)
            Lw = An_l @ np.diag([fw_new / max(fw_old, 1e-6) * sx_l,
                                 fw_new / max(fw_old, 1e-6)]) @ Ao_l.T
            dE_l = float(np.hypot(*(E - np.asarray(last["E"], dtype=np.float64))))
            near_id = bool(dE_l < 1.0 and abs(fw_new / max(fw_old, 1e-6) - 1.0) < 0.010
                           and abs(An_l[0, 0] * Ao_l[0, 0] + An_l[1, 0] * Ao_l[1, 0] - 1.0) < 0.006
                           and abs(An_l[0, 1] * Ao_l[0, 1] + An_l[1, 1] * Ao_l[1, 1] - 1.0) < 0.006
                           and abs(yaw_now - last["yaw"]) <= 3.0)
            res = None
            if near_id:
                res = (last["layer"], last["x0"], last["y0"], last["rw"], last["rh"], Lw)
            else:
                res = _reproject_layer(old_like, {"img_shape": (H, W)}, E, across_h, down_h,
                                       fw_new, fw_old, yaw_now, last["yaw"])
            _twk("decision")
            if res is not None:
                layer, x0, y0, rw, rh, Lw = res
                _twk("reproj")
                out = dict(last)
                out.update({"layer": layer, "x0": int(x0), "y0": int(y0), "rw": int(rw), "rh": int(rh),
                            "E": E, "across": across_h, "down": down_h, "fw": float(fw_new),
                            "mouth": float(mouth_now), "yaw": float(yaw_now), "pitch": float(pitch_now),
                            "reused": True, "_same_layer": bool(near_id)})
                # move the stored anchor debug positions with the same face affine
                try:
                    anc_old = last.get("anchors") or {}
                    if anc_old:
                        Eo_ = np.asarray(last["E"], dtype=np.float64)
                        anc_new = {}
                        for k_, pt_ in anc_old.items():
                            q_ = (np.asarray(pt_, dtype=np.float64) - Eo_)
                            anc_new[k_] = (float(np.asarray(E)[0] + Lw[0, 0] * q_[0] + Lw[0, 1] * q_[1]),
                                           float(np.asarray(E)[1] + Lw[1, 0] * q_[0] + Lw[1, 1] * q_[1]))
                        out["anchors"] = anc_new
                except Exception:
                    pass
                _twk("anchors")
                # verify margins before accepting the cached layer
                am = last.get("_am") if (near_id and last.get("_am") is not None) else None
                if am is None:
                    am = layer[..., 3] > 127
                in_n, margins = _face_margins(am, kp, sc, x0, y0, hw_cur)
                _twk("margins")
                min_m = min(margins) if margins else 0.0
                if DEBUG_WORN:
                    print(f"[worn] reuse check box=({x0},{y0},{rw},{rh}) in={in_n}/{face_visible_n} "
                          f"minM={min_m:.3f} margins={[round(m,3) for m in margins]}")
                if face_visible_n > 0 and in_n < face_visible_n:
                    out = None
                elif min_m < 0.155:
                    out = None
                else:
                    # refresh live fields (subsampled opaque extent; +-2 px)
                    ys_a, xs_a = np.nonzero(am[::2, ::2])
                    if len(xs_a):
                        xs_a = xs_a.astype(np.float32) * 2.0
                        ys_a = ys_a.astype(np.float32) * 2.0
                        vo = (x0 + xs_a - float(E[0])) * down_h[0] + \
                             (y0 + ys_a - float(E[1])) * down_h[1]
                        out["rendered_h"] = float(vo.max() - vo.min() + 1.0)
                    out["_pre_margins"] = (in_n, margins)
                    _twk("reuse_end")
                    if DEBUG_WORN:
                        print("[worn] reuse ok", char, in_n, round(min_m, 2))
            elif DEBUG_WORN:
                print("[worn] reproj none")
        except Exception as _exr:
            out = None
            if DEBUG_WORN:
                print("[worn] reuse failed", repr(_exr))
    live_mode = bool(int(getattr(r, "workers", 0) or 0) > 0)
    if out is None and live_mode and last is not None and last.get("char") == char \
            and last.get("back") == bool(back_view):
        # live fallback: keep the last mask warped by the pose motion while a
        # fresh render is prepared in the background (never blocks the frame)
        try:
            fw_new = max(float(getattr(trace, "fw", 6.0)), 6.0)
            old_like = {"x0": last["x0"], "y0": last["y0"], "rw": last["rw"], "rh": last["rh"],
                        "layer": last["layer"], "E": last["E"], "across": last["across"],
                        "down": last["down"]}
            res = _reproject_layer(old_like, {"img_shape": (H, W)}, E, across_h, down_h,
                                   fw_new, last["fw"], yaw_now, last["yaw"])
            _twk("fb_reproj")
            if res is not None:
                layer, x0, y0, rw, rh, Lw = res
                fb = dict(last)
                fb.update({"layer": layer, "x0": int(x0), "y0": int(y0), "rw": int(rw),
                           "rh": int(rh), "E": E, "across": across_h, "down": down_h,
                           "fw": float(fw_new), "mouth": float(mouth_now), "yaw": float(yaw_now),
                           "pitch": float(pitch_now), "reused": True, "fallback_warp": True,
                           "_same_layer": False})
                try:
                    anc_old = last.get("anchors") or {}
                    if anc_old:
                        Eo_ = np.asarray(last["E"], dtype=np.float64)
                        anc_new = {}
                        for k_, pt_ in anc_old.items():
                            q_ = (np.asarray(pt_, dtype=np.float64) - Eo_)
                            anc_new[k_] = (float(E[0] + Lw[0, 0] * q_[0] + Lw[0, 1] * q_[1]),
                                           float(E[1] + Lw[1, 0] * q_[0] + Lw[1, 1] * q_[1]))
                        fb["anchors"] = anc_new
                except Exception:
                    pass
                am = layer[..., 3] > 127
                _twk("fb_am")
                in_n, margins = _face_margins(am, kp, sc, x0, y0, hw_cur)
                _twk("fb_margins")
                if face_visible_n == 0 or in_n >= face_visible_n:
                    ys_a, xs_a = np.nonzero(am[::2, ::2])
                    if len(xs_a):
                        xs_a = xs_a.astype(np.float32) * 2.0
                        ys_a = ys_a.astype(np.float32) * 2.0
                        vo = (x0 + xs_a.astype(np.float32) - float(E[0])) * down_h[0] + \
                             (y0 + ys_a.astype(np.float32) - float(E[1])) * down_h[1]
                        fb["rendered_h"] = float(vo.max() - vo.min() + 1.0)
                    fb["_pre_margins"] = (in_n, margins)
                    out = fb
                if DEBUG_WORN:
                    print(f"[worn] live fallback in={in_n}/{face_visible_n} ok={out is not None}")
            # schedule a fresh background render when none is in flight (and
            # not more often than every 0.18 s per person)
            job = wstate.get("worn_job")
            _cool = float(now) - float(wstate.get("job_t", -9.0))
            if (job is None or job.get("done")) and _cool >= 0.35 and img is not None and trace is not None:
                try:
                    trace_s = trace.copy()
                    # snapshot only a padded crop around the head (scene gain
                    # ring + drape shading); avoids copying two full frames
                    Hf, Wf = img.shape[:2]
                    ha_ = int(max(2.4 * float(hw_cur), 1.45 * float(sw_meas), 120.0) + 24.0)
                    cx_ = int(round(float(E[0])))
                    cy_ = int(round(float(E[1])))
                    cx0_ = max(0, cx_ - ha_)
                    cy0_ = max(0, cy_ - ha_)
                    cx1_ = min(Wf, cx_ + ha_)
                    cy1_ = min(Hf, cy_ + ha_)
                    _src_snap = scene_ref if scene_ref is not None else img
                    scene_s = np.ascontiguousarray(_src_snap[cy0_:cy1_, cx0_:cx1_])
                    img_s = scene_s
                    img_off_j = (int(cx0_), int(cy0_))
                    scene_off_j = img_off_j
                    full_wh_j = (int(Hf), int(Wf))
                    kp_s = np.array(kp, dtype=np.float32, copy=True)
                    sc_s = np.array(sc, dtype=np.float32, copy=True)
                    Pv_s = np.array(P_visible, dtype=np.float64, copy=True)
                    wstate_s = {k_: v_ for k_, v_ in wstate.items() if k_ not in ("worn_job", "last")}
                    params_s = dict(st.params)
                    params_s["w11"] = wstate_s
                    st_s = types.SimpleNamespace(params=params_s)
                    job_args = (
                        r, img_s, scene_s, st_s, char, list(views), list(view_weights), grid, F,
                        gstate, trace_s, np.array(pose_centre, dtype=np.float64, copy=True),
                        np.array(across_body, dtype=np.float64, copy=True),
                        np.array(down_body, dtype=np.float64, copy=True), float(hw_cur),
                        float(sw_meas), float(torso_len), scale, float(now), float(noise_sigma),
                        kp_s, sc_s, Pv_s, list(other_heads), float(seg_h), list(view_infos),
                        wstate_s, bool(back_view), int(face_visible_n),
                        list(others) if others else None, float(sx), float(sy), E.copy(),
                        img_off_j, scene_off_j, full_wh_j)
                    job_d = {
                        "done": False, "result": None, "error": None, "args": job_args,
                        "meta": {"char": char, "views": [(v_, float(w_)) for v_, w_ in views],
                                 "views_key": views_key, "back": bool(back_view),
                                 "trace": trace_s, "mouth": float(mouth_now), "yaw": float(yaw_now),
                                 "pitch": float(pitch_now), "hw": float(hw_cur), "t": float(now)},
                    }
                    wstate["worn_job"] = job_d
                    wstate["job_t"] = float(now)
                    _twk("fb_snap")
                    threading.Thread(target=_run_worn_job, args=(job_d,), daemon=True,
                                     name="worn-head-bg").start()
                    _twk("fb_thread")
                    if DEBUG_WORN:
                        print(f"[worn] bg job submitted char={char} views={views} out_ok={out is not None}")
                except Exception as _exj:
                    wstate["worn_job"] = None
                    if DEBUG_WORN:
                        print("[worn] bg job submit failed", repr(_exj))
        except Exception as _exf:
            if DEBUG_WORN:
                print("[worn] live fallback failed", repr(_exf))
    if out is None:
        # synchronous fresh render with coverage retry (first appearance / workers=0)
        out = _fresh_render_loop(r, img, scene_ref, st, char, views, view_weights, grid, F, gstate,
                                 trace, pose_centre, across_body, down_body, hw_cur, sw_meas,
                                 torso_len, scale, now, noise_sigma, kp, sc, P_visible, other_heads,
                                 seg_h, view_infos, wstate, back_view, face_visible_n,
                                 others=others, sx=sx, sy=sy, E=E)
        if out is None:
            return False
        out["E"] = out.get("E", E)
        out["across"] = out.get("across", across_h)
        out["down"] = out.get("down", down_h)
        # store cache entry (only after fresh render)
        try:
            cache = _cache_from_out(out, char, views, views_key, trace, mouth_now, yaw_now,
                                    pitch_now, hw_cur, back_view, t_now=now)
            wstate["last"] = cache
            last = cache
        except Exception:
            pass

    # ------------------------------------------------------------------ common finalize
    _twk("layer")
    x0, y0, rw, rh = int(out["x0"]), int(out["y0"]), int(out["rw"]), int(out["rh"])
    x1, y1 = x0 + rw, y0 + rh
    layer = out["layer"]
    E = np.asarray(out["E"], dtype=np.float64)
    across_o = np.asarray(out["across"], dtype=np.float64)
    down_o = np.asarray(out["down"], dtype=np.float64)
    D = float(out.get("D", out.get("d_back", out["fw"] * out.get("s", 1.0))))
    k = float(out.get("k", 1.0))
    keep_map = _occlusion_keep(r, st, others, now, x0, y0, rw, rh, W, H, sx, sy, scale)
    _twk("occ")
    hand8 = _hand_mask(r, grid, F, gstate, kp, sc, E, hw_cur, float(out["fw"]), x0, y0, rw, rh,
                       across_o, down_o, bool(back_view))
    _twk("hand")
    prev_roi = img[y0:y1, x0:x1].copy() if hand8 is not None else None
    _same = bool(out.get("_same_layer"))
    am_bool, a_kept, comp = _compose_and_keep(
        img, x0, y0, rw, rh, layer, keep_map, hand8, prev_roi,
        pre_am=out.get("_am") if _same else None,
        pre_inv3=out.get("_inv3") if _same else None)
    img[y0:y1, x0:x1] = comp
    _twk("compose")
    if "_pre_margins" in out:
        inside_n, margins = out["_pre_margins"]
    else:
        inside_n, margins = _face_margins(am_bool, kp, sc, x0, y0, hw_cur)
    min_m = min(margins) if margins else 0.0
    rows_top = np.flatnonzero(a_kept[::2].max(axis=1) > 60)
    top_world = float(y0 + (int(rows_top[0]) * 2 if len(rows_top) else 0))
    head_out = float(out.get("head_out_frac", 0.0))
    real_frac = 1.0 - head_out
    rendered_h = float(out.get("rendered_h", 0.0))
    ctr = out.get("center", (float(E[0]), float(E[1])))
    tag_hw = max(float(hw_cur * 1.12), float(D * 0.55))
    tag = (float(ctr[0]), float(top_world), float(tag_hw))
    person.mascot_tag = tag
    views_out = [v for v, _w in views]
    prof.update({
        "view": views_out[-1] if len(views_out) == 1 else f"{views_out[0]}+{views_out[-1]}",
        "views": views_out,
        "yaw": float(yaw_s),
        "back": bool(back_view),
        "view_cat": str(view_cat),
        "char": char,
        "alpha": float(alpha_head),
        "hw": float(hw_cur),
        "fallback": bool(out.get("fallback", False)),
        "profile_override": False,
        "eff_hw": float(D / max(_m.MASCOT_HW_SCALE, 1.0)),
        "scale": float(k),
        "face_w_px": float(D),
        "center": [float(ctr[0]), float(ctr[1])],
        "roll_deg": float(math.degrees(math.atan2(float(across_o[1]), float(across_o[0])))),
        "box": (int(x0), int(y0), int(rw), int(rh)),
        "hand_px": int((hand8 > 60).sum()) if hand8 is not None else 0,
        "mascot_h": rendered_h,
        "torso_len": float(torso_len),
        "height_ratio": float(rendered_h / max(torso_len, 1.0)),
        "head_out_frac": float(head_out),
        "real_head_frac": float(real_frac),
        "seg_h": float(seg_h),
        "sw_meas": float(sw_meas),
        "face_visible": int(face_visible_n),
        "face_inside": int(inside_n),
        "face_min_margin": float(min_m),
        "cover_over": bool(out.get("cover_over", False)),
        "grain_std": 0.0,
        "frame_noise": float(noise_sigma),
        "fast_hit": bool(out.get("reused", False)),
        "body_scale_chg": float(st.params.get("body_scale_chg", 0.0) or 0.0),
        "tracer_src": str(trace.src),
        "anchor_err": float(out.get("anchor_err", 0.0)),
        "mouth_open": float(getattr(trace, "mouth_open", 0.0)),
        "pose_yaw": float(getattr(trace, "yaw", 0.0)),
        "pose_pitch": float(getattr(trace, "pitch", 0.0)),
        "pose_roll_deg": float(math.degrees(float(getattr(trace, "roll", 0.0)))),
        "mouth_px": float(out.get("mouth_px", 0.0)),
    })
    prof.setdefault("draw_ms", 0.0)
    _twk("end")
    if _tw is not None:
        prof["_wt_total"] = round((time.perf_counter() - _tw[0]) * 1000.0, 2)
    try:
        tp_dbg = np.asarray(trace.pts(), dtype=np.float64)
        _tp_names = _KEY_NAMES
        trace_pts_dbg = {k_: (float(tp_dbg[i_, 0]), float(tp_dbg[i_, 1]))
                         for i_, k_ in enumerate(_tp_names)}
    except Exception:
        trace_pts_dbg = {k_: (float(getattr(trace, k_)[0]), float(getattr(trace, k_)[1]))
                         for k_ in (_RBF_KEYS + ("mouth_top", "mouth_bot", "lip_low"))}
    dbg = {
        "alpha_mask": (int(x0), int(y0), am_bool),
        "occlusion_mask": None if keep_map is None else (int(x0), int(y0), keep_map.copy()),
        "hand_mask": None if hand8 is None else (int(x0), int(y0), hand8.copy()),
        "views": views_out,
        "weights": [float(w) for _v, w in views],
        "char": char,
        "yaw": float(yaw_s),
        "back": bool(back_view),
        "view_cat": str(view_cat),
        "tag": tag,
        "center": (float(ctr[0]), float(ctr[1])),
        "scale": float(k),
        "fallback": bool(out.get("fallback", False)),
        "worn": {
            "real_head_frac": float(real_frac),
            "real_frac": float(real_frac),
            "head_out_frac": float(head_out),
            "cover_over": bool(out.get("cover_over", False)),
            "views": views_out,
            "view_cat": str(view_cat),
            "chin_world": (float(trace.chin[0]), float(trace.chin[1])),
            "face_visible_n": int(face_visible_n),
            "face_inside_n": int(inside_n),
            "face_min_margin": float(min_m),
            "face_margins_hw": [float(m) for m in margins],
            "tracer_src": str(trace.src),
            "anchor_err": float(out.get("anchor_err", 0.0)),
            "anchors": out.get("anchors", {}),
            "mouth_open": float(getattr(trace, "mouth_open", 0.0)),
            "mouth_px": float(out.get("mouth_px", 0.0)),
            "pose_yaw": float(getattr(trace, "yaw", 0.0)),
            "pose_pitch": float(getattr(trace, "pitch", 0.0)),
            "pose_roll": float(getattr(trace, "roll", 0.0)),
            "sw_meas": float(sw_meas),
            "face_w": float(D),
            "sw": float(sw_meas),
            "eye_mid": (float(E[0]), float(E[1])),
            "reused": bool(out.get("reused", False)),
            "trace_pts": trace_pts_dbg,
            "blink": (float(getattr(trace, "blink_R", 0.0)), float(getattr(trace, "blink_L", 0.0))),
        },
        "worn_layer": {"x0": int(x0), "y0": int(y0), "layer": layer},
    }
    prof["debug"] = dbg
    return True
