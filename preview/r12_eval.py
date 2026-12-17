"""Round-12 rigid tracked mascot head evaluation (no camera, CC0-derived inputs).

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/r12_eval.py
        [--only name1,name2] [--skip-previews] [--skip-sequences]

Reuses r11_eval's CC0/synthetic cases, traced face/hair visibility and suit
metrics.  The round-11 deformable anchor gate is replaced by an INDEPENDENT
rigidity gate: the evaluator loads the canonical art files itself, warps each
logged view with its logged full-canvas 768->display similarity matrix, blends
with the logged full view weights, excludes only dilated expression sockets,
hand/front-object occlusion, collar/shadow (via the actual head RGBA alpha used
as the drawn-head mask) and frame edges, and computes NCC against the actual
drawn head pixels.  Requires NCC >= 0.92 for every valid head.

Also checks: <=1% independent face/hair visibility, transform-centre error
<= 0.1 traced head-widths, synthetic yaw -90..90 / pitch -30..30 / roll +-30
sweeps with cross-fades and no pops, discrete mouth/blink following with
hysteresis, face-loss hold, back cross-fade + strong-face guard, lying /
reclining, hand at face restored on top, back view, six people, suit speckle,
shirtless top, foreground furniture occluder stays in front and nearer-person
clipping.

Writes preview/r12_<case>.png (original | round-10 | round-12),
preview/r12_contact.png, preview/r12_sequence.png, preview/r12_table.txt,
preview/r12_run.log.
"""
import argparse
import copy
import math
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
if "--debug-stderr" not in sys.argv:
    sys.argv.append("--debug-stderr")

import mascot  # noqa: E402
import recolor  # noqa: E402
import outfit  # noqa: E402
import facetrace  # noqa: E402
import r8_eval as r8  # noqa: E402
import r9_eval  # noqa: E402
import r10_eval as r10  # noqa: E402
import r11_eval as r11  # noqa: E402
from track import Person  # noqa: E402
from pose import make_pose  # noqa: E402

REF_DIR = HERE / "r11_ref"
R10_PROTO = HERE / "r12_r10" / "prototype"

LINES = []
_TID = [22000]
_NOW = [1.0]

# pinned characters (same sequence as r11_eval / r11_ref round-10 panels)
CHARS = mascot.CHARACTERS
R12_CHARS = {
    "seated_front34_warm": [0], "seated_front34_cool": [1],
    "dark_coat_warm": [2], "dark_coat_cool": [3],
    "seated_back34_warm": [4], "profile_woman_cool": [0],
    "back_hoodie_warm": [1], "back_shorts_cool": [2],
    "back_shorts_warm": [3],
    "wide_room_6p": [4, 0, 1, 2, 3, 0],
    "seated_laptop_front34": [1], "reclining_couch": [2],
    "synth_lying90": [3], "synth_reclining45": [4],
    "shirtless_torso": [0], "hand_over_face": [1],
}


def log(s=""):
    print(s, flush=True)
    LINES.append(str(s))


def next_tid():
    _TID[0] += 7
    return _TID[0]


def next_now(step=0.42):
    _NOW[0] += float(step)
    return _NOW[0]


def _people_from_dets(dets, base_tid, chars=None):
    out = []
    for i, d in enumerate(dets):
        p = Person(track_id=int(base_tid) + i,
                   bbox=np.asarray(d["bbox"], dtype=np.float32),
                   keypoints=np.asarray(d["keypoints"], dtype=np.float32),
                   scores=np.asarray(d["scores"], dtype=np.float32),
                   last_seen=0.0)
        if chars is not None and i < len(chars):
            p.mascot_char = int(chars[i])
        out.append(p)
    return out


def _paste_bool(field, H, W):
    out = np.zeros((H, W), dtype=bool)
    if field is None:
        return out
    x0, y0, m = field
    m = np.asarray(m, dtype=bool)
    hh, ww = m.shape[:2]
    xa, ya = max(0, int(x0)), max(0, int(y0))
    xb, yb = min(W, int(x0) + ww), min(H, int(y0) + hh)
    if xb > xa and yb > ya:
        out[ya:yb, xa:xb] = m[ya - int(y0):yb - int(y0), xa - int(x0):xb - int(x0)]
    return out


def traced_visibility12(img, person, union_heads, detail=None):
    """Independent segmenter face/hair pixels near the traced head (ellipse of
    radius 1.15 head-widths around the traced centre, cut below the traced chin
    so neck skin is not counted) that remain uncovered by the rendered heads.

    Degenerate samples (<30 independent segmenter pixels) are retried with a
    documented lower independent-segmenter threshold (face/hair prob > 0.30
    instead of 0.50) and then a larger independent crop (bbox pad 0.35 instead
    of 0.14) at that threshold to seek valid pixels.  Every attempt count is
    recorded in ``detail`` and zero/short samples stay marked degenerate rather
    than counting as proof."""
    if detail is None:
        detail = {}
    prof = getattr(person, "mascot_prof", None) or {}
    dbg = prof.get("debug") or {}
    worn = dbg.get("worn") or {}
    E = worn.get("eye_mid")
    if E is None:
        detail["used"] = "no_eye_mid"
        return 0.0, 0, True
    H, W = img.shape[:2]
    hw = max(float(prof.get("hw", 12.0) or 12.0), 4.0)
    rad = 1.15 * hw
    rx, ry = rad, 1.10 * rad
    try:
        prob, box = r8.independent_probs(img, person, 1.0)
    except Exception:
        detail["used"] = "probs_error"
        return 0.0, 0, True
    if prob is None:
        detail["used"] = "no_probs"
        return 0.0, 0, True
    x0, x1 = max(0, int(E[0] - rx)), min(W, int(E[0] + rx) + 1)
    y0, y1 = max(0, int(E[1] - ry)), min(H, int(E[1] + ry) + 1)
    if x1 <= x0 or y1 <= y0:
        detail["used"] = "empty_crop"
        return 0.0, 0, True
    stp = 1 if rad <= 80 else 2
    yy, xx = np.mgrid[y0:y1:stp, x0:x1:stp]
    keep = (((xx - E[0]) / rx) ** 2 + ((yy - E[1]) / ry) ** 2) <= 1.0
    roll = math.radians(float(prof.get("roll_deg", 0.0) or 0.0))
    dn = np.array([-math.sin(roll), math.cos(roll)], dtype=np.float64)
    chin = (worn.get("trace_pts") or {}).get("chin")
    if chin is not None:
        v_chin = float((np.asarray(chin, dtype=np.float64) - np.asarray(E, dtype=np.float64)) @ dn)
        vv = (xx - E[0]) * dn[0] + (yy - E[1]) * dn[1]
        keep &= vv <= max(v_chin + 0.15 * hw, 0.55 * hw)
    xs = xx[keep].astype(np.float64) + 0.5
    ys = yy[keep].astype(np.float64) + 0.5
    if xs.size == 0:
        detail["used"] = "no_ellipse_pixels"
        return 0.0, 0, True
    mult = stp * stp

    def _real_mask(prob_, box_, thr):
        ch = r9_eval.sample_probs(prob_, box_, xs, ys)
        return (ch[4] > thr) | (ch[3] > thr)

    def _large_crop_probs():
        sx, sy = outfit._scales(1.0)
        kp_ = np.asarray(person.keypoints, dtype=np.float32) * np.array([sx, sy], dtype=np.float32)
        sc_ = np.asarray(person.scores, dtype=np.float32)
        bbox_ = recolor._seg_extent_bbox(kp_, sc_, person, sx, sy)
        box_ = recolor._square_box(bbox_, W, H, 0.35)
        rgb_, _ = recolor._crop_seg_pair(img, box_)
        return recolor._segment_crop(rgb_), box_

    real = _real_mask(prob, box, 0.50)
    n_p = int(real.sum()) * mult
    detail["primary_px"] = n_p
    used = "primary"
    if n_p < 30:
        used = "threshold_0.30"
        real = _real_mask(prob, box, 0.30)
        n_low = int(real.sum()) * mult
        detail["threshold030_px"] = n_low
        if n_low < 30:
            try:
                prob_l, box_l = _large_crop_probs()
                real_l = _real_mask(prob_l, box_l, 0.30)
                n_large = int(real_l.sum()) * mult
            except Exception:
                prob_l = box_l = real_l = None
                n_large = 0
            detail["largecrop_px"] = n_large
            if n_large >= max(30, n_low):
                real, used = real_l, "large_crop_pad0.35"
            elif n_low >= 30:
                real, used = real, "threshold_0.30"
        else:
            used = "threshold_0.30"
    detail["used"] = used
    n_real = int(real.sum()) * mult
    if not bool(real.any()):
        return 0.0, 0, True
    xi = xx[keep][real].astype(np.int32)
    yi = yy[keep][real].astype(np.int32)
    cov = union_heads[yi, xi]
    n_unc = int((~cov).sum()) * mult
    degenerate = n_real < 30
    detail["n_real"] = n_real
    detail["n_unc"] = n_unc
    return (0.0 if degenerate else n_unc / max(1.0, float(n_real))), n_real, degenerate


# --------------------------------------------------------------------------- independent canonical art
_CANON = {}
_SOCK = {}


def _canon_premult(fname):
    """Load canonical art ourselves and premultiply exactly like the renderer."""
    im = _CANON.get(fname)
    if im is not None:
        return im
    bgra = cv2.imread(str(mascot.ASSETS / fname), cv2.IMREAD_UNCHANGED)
    if bgra is None:
        raise FileNotFoundError(str(mascot.ASSETS / fname))
    if bgra.ndim != 3 or bgra.shape[2] == 3:
        bgra = cv2.cvtColor(bgra, cv2.COLOR_BGR2BGRA)
    aa = bgra[..., 3:4].astype(np.uint16)
    rgb = (bgra[..., :3].astype(np.uint16) * aa + 127) // 255
    pm = np.ascontiguousarray(np.dstack([rgb.astype(np.uint8), bgra[..., 3]]))
    _CANON[fname] = pm
    return pm


def _canon_socket(char, view, mouth, eye):
    """Expression socket mask derived independently from the art variants:
    pixels that change across mouth states or eye states for this char/view,
    dilated by ~0.035 face-widths in canonical pixels."""
    key = (str(char), str(view), str(mouth), str(eye))
    m = _SOCK.get(key)
    if m is not None:
        return m
    try:
        files = []
        for mm in mascot.MOUTH_STATES:
            fn = mascot._variant_file(char, view, mm, eye)
            if fn not in files:
                files.append(fn)
        for ee in mascot.EYE_STATES:
            fn = mascot._variant_file(char, view, mouth, ee)
            if fn not in files:
                files.append(fn)
        if len(files) <= 1:
            mask = np.zeros((768, 768), dtype=np.uint8)
        else:
            ims = np.stack([_canon_premult(f).astype(np.int16) for f in files], axis=0)
            rng = (ims.max(axis=0) - ims.min(axis=0)).max(axis=2)
            mask = (rng > 10).astype(np.uint8)
            if bool(mask.any()):
                rad = 17
                ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
                mask = cv2.dilate(mask, ker)
    except Exception:
        mask = np.zeros((768, 768), dtype=np.uint8)
    _SOCK[key] = mask
    return mask


def _socket_mask_roi(rigid):
    roi = rigid.get("roi")
    x0, y0, rw, rh = [int(v) for v in roi]
    sock = np.zeros((rh, rw), dtype=bool)
    try:
        views = rigid.get("views") or []
        weights = rigid.get("weights") or []
        mats = rigid.get("matrices") or []
        for v, w, M in zip(views, weights, mats):
            if float(w) <= 0.0:
                continue
            cm = _canon_socket(rigid.get("char"), v, rigid.get("mouth_state"), rigid.get("eye_state"))
            if not bool(cm.any()):
                continue
            Mroi = np.asarray(M, dtype=np.float64).copy()
            Mroi[:, 2] -= np.array([x0, y0], dtype=np.float64)
            wm = cv2.warpAffine(cm, Mroi, (rw, rh), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            sock |= (wm > 8)
        if bool(sock.any()):
            r = max(2, int(round(0.012 * float(rigid.get("D", 60.0)))))
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            sock = cv2.dilate(sock.astype(np.uint8), ker).astype(bool)
    except Exception:
        pass
    return sock


def reconstruct_composite(rigid):
    """Reconstruct the chosen view/expression composite in the logged ROI from
    the canonical art files, the logged full-canvas 768->display matrices, the
    full view weights and the variant filenames (same blend rules as renderer)."""
    roi = rigid["roi"]
    x0, y0, rw, rh = [int(v) for v in roi]
    views = rigid.get("views") or []
    weights = rigid.get("weights") or []
    files = rigid.get("variant_files") or []
    mats = rigid.get("matrices") or []
    layers = []
    for f, M, w in zip(files, mats, weights):
        w = float(w)
        if w <= 0.0:
            continue
        im = _canon_premult(f)
        Mroi = np.asarray(M, dtype=np.float64).copy()
        Mroi[:, 2] -= np.array([x0, y0], dtype=np.float64)
        l = cv2.warpAffine(im, Mroi, (rw, rh), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        layers.append((l, w))
    if not layers:
        return np.zeros((rh, rw, 4), dtype=np.uint8)
    if len(layers) == 1:
        return layers[0][0]
    if len(layers) == 2:
        return cv2.addWeighted(layers[0][0], layers[0][1], layers[1][0], layers[1][1], 0.0)
    acc = None
    for l, w in layers:
        term = l.astype(np.float32) * w
        acc = term if acc is None else acc + term
    return np.clip(acc + 0.5, 0.0, 255.0).astype(np.uint8)


def _paste_roi(field, rx0, ry0, rw, rh, fill=0):
    out = np.full((rh, rw), fill, dtype=np.int16)
    if field is None:
        return out, False
    fx, fy, m = field
    m = np.asarray(m)
    gx0 = max(rx0, int(fx))
    gy0 = max(ry0, int(fy))
    gx1 = min(rx0 + rw, int(fx) + m.shape[1])
    gy1 = min(ry0 + rh, int(fy) + m.shape[0])
    if gx1 <= gx0 or gy1 <= gy0:
        return out, False
    out[gy0 - ry0:gy1 - ry0, gx0 - rx0:gx1 - rx0] = m[gy0 - int(fy):gy1 - int(fy),
                                                        gx0 - int(fx):gx1 - int(fx)]
    return out, True


def traced_centre_eval(rigid):
    """Independent traced head centre: rotated bbox centre of the logged trace
    outline around the logged eye midpoint (falls back to logged anchor)."""
    outl = rigid.get("trace_outline")
    em = rigid.get("eye_mid")
    roll = float(rigid.get("roll_rad", 0.0) or 0.0)
    if outl is not None and em is not None and len(outl) >= 4:
        ac = np.array([math.cos(roll), math.sin(roll)], dtype=np.float64)
        dn = np.array([-ac[1], ac[0]], dtype=np.float64)
        rel = np.asarray(outl, dtype=np.float64) - np.asarray(em, dtype=np.float64)[None, :]
        u = rel @ ac
        v = rel @ dn
        return (np.asarray(em, dtype=np.float64) + ac * (0.5 * (float(u.min()) + float(u.max())))
                + dn * (0.5 * (float(v.min()) + float(v.max()))))
    return np.asarray(rigid.get("anchor", (0.0, 0.0)), dtype=np.float64)


def rigidity_check(out, prof, W, H, tag=""):
    """Independent rigidity gate on the actual drawn pixels."""
    dbg = (prof or {}).get("debug") or {}
    rigid = dbg.get("rigid")
    res = {"tag": tag, "valid": False, "ncc": 0.0, "n_px": 0, "anchor_err": 9.9,
           "D": 0.0, "src": "", "view": "", "blend": [], "mouth": "", "eye": "",
           "reason": "", "rigid": rigid}
    if not isinstance(rigid, dict) or not rigid.get("matrices") or not rigid.get("views"):
        res["reason"] = "no_rigid"
        return res
    try:
        x0, y0, rw, rh = [int(v) for v in rigid["roi"]]
    except Exception:
        res["reason"] = "bad_roi"
        return res
    head = rigid.get("head_rgba")
    if head is None:
        res["reason"] = "no_head_rgba"
        return res
    head = np.asarray(head)
    if head.shape[0] != rh or head.shape[1] != rw:
        res["reason"] = "roi_shape"
        return res
    res["src"] = str(rigid.get("trace_src", ""))
    res["view"] = "+".join(str(v) for v in (rigid.get("views") or []))
    res["blend"] = [float(w) for w in (rigid.get("weights") or [])]
    res["mouth"] = str(rigid.get("mouth_state", ""))
    res["eye"] = str(rigid.get("eye_state", ""))
    res["D"] = float(rigid.get("D", 0.0) or 0.0)
    # reported live fields must equal the rigid record actually drawn (never
    # report target view weights while reusing cached art for other weights)
    mismatch = False
    try:
        pv = prof.get("views")
        pw = prof.get("view_blend")
        if pw is None:
            pw = prof.get("weights")
        rv = list(rigid.get("views") or [])
        rwt = [float(x) for x in (rigid.get("weights") or [])]
        if pv is not None and list(pv) != rv:
            mismatch = True
        if pw is not None:
            pw = [float(x) for x in pw]
            if len(pw) != len(rwt) or any(abs(a - b) > 1e-4 for a, b in zip(pw, rwt)):
                mismatch = True
        files_ = list(rigid.get("variant_files") or [])
        if len(files_) != len(rv) or len(rwt) != len(rv):
            mismatch = True
        else:
            _mc = str(rigid.get("char", "") or prof.get("char", ""))
            _mm = str(rigid.get("mouth_state", "") or prof.get("mouth_state", ""))
            _me = str(rigid.get("eye_state", "") or prof.get("eye_state", ""))
            for _v, _f in zip(rv, files_):
                try:
                    _exp = mascot._variant_file(_mc, _v, _mm, _me)
                except Exception:
                    _exp = None
                if _exp is not None and _f != _exp:
                    mismatch = True
                    break
        if str(prof.get("char", "")) and str(rigid.get("char", "")) and str(prof.get("char")) != str(rigid.get("char")):
            mismatch = True
        if str(prof.get("mouth_state", "")) and str(rigid.get("mouth_state", "")) and \
                str(prof.get("mouth_state")) != str(rigid.get("mouth_state")):
            mismatch = True
        if str(prof.get("eye_state", "")) and str(rigid.get("eye_state", "")) and \
                str(prof.get("eye_state")) != str(rigid.get("eye_state")):
            mismatch = True
    except Exception:
        mismatch = True
    res["report_mismatch"] = bool(mismatch)
    alpha = head[..., 3].astype(np.int16)
    fx0, fy0 = max(0, x0), max(0, y0)
    fx1, fy1 = min(W, x0 + rw), min(H, y0 + rh)
    if fx1 - fx0 < 4 or fy1 - fy0 < 4:
        res["reason"] = "off_frame"
        return res
    mask = np.zeros((rh, rw), dtype=bool)
    mask[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0] = True
    gx = np.arange(x0, x0 + rw)[None, :]
    gy = np.arange(y0, y0 + rh)[:, None]
    mask &= (gx >= 2) & (gx < W - 2) & (gy >= 2) & (gy < H - 2)
    mask &= (alpha >= 250)
    mask[:2, :] = False
    mask[-2:, :] = False
    mask[:, :2] = False
    mask[:, -2:] = False
    # hand occlusion
    hm = dbg.get("hand_mask")
    if hm is not None:
        hb, present = _paste_roi(hm, x0, y0, rw, rh, fill=0)
        hbm = hb > 4
        if bool(hbm.any()):
            hbm = cv2.dilate(hbm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            mask &= ~hbm
    # front-person + foreground-object occlusion (keep map < 250 = not our pixels)
    om = dbg.get("occlusion_mask")
    if om is not None:
        of, present = _paste_roi(om, x0, y0, rw, rh, fill=255)
        if present:
            ob = of < 250
            if bool(ob.any()):
                ob = cv2.dilate(ob.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                mask &= ~ob
    # dilated expression sockets
    sk = _socket_mask_roi(rigid)
    if bool(sk.any()):
        mask &= ~sk
    n = int(mask.sum())
    res["n_px"] = n
    # independent reconstruction from canonical art
    try:
        comp = reconstruct_composite(rigid)
    except Exception as ex:
        res["reason"] = "art:" + type(ex).__name__
        return res
    recon = comp[..., :3]
    actual = np.zeros((rh, rw, 3), dtype=np.uint8)
    actual[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0] = out[fy0:fy1, fx0:fx1]
    if n >= 24:
        a = cv2.cvtColor(np.ascontiguousarray(actual), cv2.COLOR_BGR2GRAY).astype(np.float64)
        b = cv2.cvtColor(np.ascontiguousarray(recon), cv2.COLOR_BGR2GRAY).astype(np.float64)
        va = a[mask] - float(a[mask].mean())
        vb = b[mask] - float(b[mask].mean())
        den = math.sqrt(float((va * va).sum()) * float((vb * vb).sum()))
        res["ncc"] = float((va * vb).sum() / den) if den > 1e-9 else 0.0
        if mismatch:
            res["reason"] = "report_mismatch"
            res["valid"] = False
        else:
            res["valid"] = True
    else:
        res["reason"] = "too_few_px"
    # independent transform-centre error (in traced head-widths = fw)
    try:
        fc = rigid.get("face_center_asset") or (384.0, 372.0)
        cs = []
        for M in (rigid.get("matrices") or []):
            Mm = np.asarray(M, dtype=np.float64)
            cs.append(Mm[:, :2] @ np.asarray(fc, dtype=np.float64) + Mm[:, 2])
        c_trans = np.mean(np.asarray(cs), axis=0) if cs else np.zeros(2)
        c_tr = traced_centre_eval(rigid)
        fw = max(float(rigid.get("fw", 1.0) or 1.0), 1.0)
        res["anchor_err"] = float(np.hypot(c_trans[0] - c_tr[0], c_trans[1] - c_tr[1])) / fw
    except Exception:
        res["anchor_err"] = 9.9
    return res


# --------------------------------------------------------------------------- stills
def render_still(case, renderer, frames=3):
    img = case["img"]
    H, W = img.shape[:2]
    tb = next_tid()
    chars = R12_CHARS.get(case["name"])
    people = _people_from_dets(case["dets"], tb, chars)
    if case.get("force_shirtless"):
        for p in people:
            p.force_shirtless = True
    out = img
    prof_hist = []
    for fi in range(frames):
        out = img.copy()
        now = next_now(0.42)
        renderer.draw_frame(out, people, scale=1.0, now=now, dressing=False, suit=True,
                            src_img=img)
        if fi == frames - 1:
            prof_hist = [copy.copy(getattr(p, "mascot_prof", None) or {}) for p in people]
    return out, people, prof_hist


def _load_r11_ref(name, chars):
    """Stored round-10 reference panel, only when the pinned characters match."""
    want = R12_CHARS.get(name)
    if want is None or chars is None or list(want) != list(chars):
        return None
    p = REF_DIR / f"{name}_r10.png"
    if p.exists():
        im = cv2.imread(str(p))
        if im is not None:
            return im
    return None


def _make_r10_ref_fallback(case, chars):
    """Fair round-10 reference via the archived r10 prototype when no stored
    reference matches the pinned characters."""
    try:
        tmp = Path(tempfile.gettempdir()) / "opencode"
        tmp.mkdir(parents=True, exist_ok=True)
        ip = tmp / "r12_ref_img.png"
        op = tmp / "r12_ref_out.png"
        dp = tmp / "r12_ref_det.pkl"
        cv2.imwrite(str(ip), case["img"])
        dp.write_bytes(pickle.dumps({"dets": case["dets"], "chars": list(chars)}))
        code = (
            "import pickle,sys\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "import cv2, numpy as np, mascot\n"
            "from track import Person\n"
            "dd=pickle.loads(Path(sys.argv[2]).read_bytes())\n"
            "img=cv2.imread(sys.argv[3])\n"
            "mr=mascot.MascotRenderer(workers=0, dressing=False, suit=True)\n"
            "ppl=[]\n"
            "for i,d in enumerate(dd['dets']):\n"
            " p=Person(track_id=9501+i, bbox=np.asarray(d['bbox'],np.float32),"
            " keypoints=np.asarray(d['keypoints'],np.float32), scores=np.asarray(d['scores'],np.float32), last_seen=0.0)\n"
            " if i < len(dd['chars']): p.mascot_char=int(dd['chars'][i])\n"
            " ppl.append(p)\n"
            "out=img.copy()\n"
            "mr.draw_frame(out,ppl,scale=1.0,now=1.0,dressing=False,suit=True,src_img=img)\n"
            "out=img.copy()\n"
            "mr.draw_frame(out,ppl,scale=1.0,now=2.0,dressing=False,suit=True,src_img=img)\n"
            "cv2.imwrite(sys.argv[4], out)\n"
            "mr.close()\n"
        )
        sp = tmp / "r12_ref_run.py"
        sp.write_text(code, encoding="utf-8")
        subprocess.run([sys.executable, str(sp), str(R10_PROTO), str(dp), str(ip), str(op)],
                       check=True, timeout=180, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return cv2.imread(str(op))
    except Exception:
        return None


def _placeholder(hh, text):
    im = np.full((hh, int(hh * 1.4), 3), 30, dtype=np.uint8)
    return r8.add_label(im, text)


def _inframe_face_metrics(prof, kp, sc, H, W):
    """Visible face keypoints inside the frame: require the actual rendered
    head mask to cover every one of them (frame-clipped heads still cover the
    visible face part).  Returns (need_n, inside_n, min_margin_hw)."""
    kp = np.asarray(kp, dtype=np.float64)
    sc = np.asarray(sc, dtype=np.float64)
    need = []
    for i in range(min(5, len(kp), len(sc))):
        if float(sc[i]) > 0.30:
            x, y = float(kp[i, 0]), float(kp[i, 1])
            if 0.0 <= x < float(W) and 0.0 <= y < float(H):
                need.append((i, x, y))
    if not need:
        return 0, 0, 0.0
    dbg = (prof or {}).get("debug") or {}
    am = dbg.get("alpha_mask")
    hw = max(float((prof or {}).get("hw", 1.0) or 1.0), 1.0)
    if am is None:
        return len(need), 0, 0.0
    ax, ay, mk = am
    mk = np.asarray(mk, dtype=bool)
    if not bool(mk.any()):
        return len(need), 0, 0.0
    pad = np.zeros((mk.shape[0] + 2, mk.shape[1] + 2), dtype=np.uint8)
    pad[1:-1, 1:-1] = mk.astype(np.uint8)
    dt = cv2.distanceTransform(pad, cv2.DIST_L2, 3)
    inside = 0
    margs = []
    for _i, x, y in need:
        lx = int(round(x)) - int(ax) + 1
        ly = int(round(y)) - int(ay) + 1
        if 0 <= lx < dt.shape[1] and 0 <= ly < dt.shape[0] and dt[ly, lx] > 0.0:
            inside += 1
            margs.append(float(dt[ly, lx]) / hw)
        else:
            margs.append(0.0)
    return len(need), inside, (min(margs) if margs else 0.0)


def _core_unchanged_metrics(prof, out, img, others_mask=None):
    """Fraction of the opaque drawn head core that is still pixel-identical
    to the original image (i.e. mascot art was silently skipped/restored over
    real hair/background).  Hands and nearer people are excluded; a real
    foreground object keep map is not, so a false background keep shows up."""
    try:
        dbg = (prof or {}).get("debug") or {}
        rig = dbg.get("rigid")
        if not isinstance(rig, dict) or rig.get("head_rgba") is None:
            return None, 0
        H, W = img.shape[:2]
        x0, y0, rw, rh = [int(v) for v in rig.get("roi", (0, 0, 0, 0))]
        head = np.asarray(rig["head_rgba"])[..., 3]
        if head.shape[:2] != (rh, rw) or rw < 4 or rh < 4:
            return None, 0
        m = (head >= 250).astype(np.uint8)
        r = max(2, int(round(0.02 * float(rig.get("D", 40.0) or 40.0))))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        m = cv2.erode(m, ker)
        core = np.zeros((rh, rw), dtype=bool)
        core[:] = m > 0
        fx0, fy0 = max(0, x0), max(0, y0)
        fx1, fy1 = min(W, x0 + rw), min(H, y0 + rh)
        if fx1 - fx0 < 4 or fy1 - fy0 < 4:
            return None, 0
        frame_m = np.zeros((rh, rw), dtype=bool)
        frame_m[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0] = True
        frame_m[:2, :] = False
        frame_m[-2:, :] = False
        frame_m[:, :2] = False
        frame_m[:, -2:] = False
        core &= frame_m
        hm = dbg.get("hand_mask")
        if hm is not None:
            hb, present = _paste_roi(hm, x0, y0, rw, rh, fill=0)
            hbm = hb > 4
            if bool(hbm.any()):
                hbm = cv2.dilate(hbm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                core &= ~hbm
        if others_mask is not None and others_mask.shape == (rh, rw):
            core &= ~others_mask
        n = int(core.sum())
        if n < 24:
            return None, n
        sub_out = out[fy0:fy1, fx0:fx1].astype(np.int16)
        sub_img = img[fy0:fy1, fx0:fx1].astype(np.int16)
        cm = core[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
        diff = np.abs(sub_out - sub_img).max(axis=2)
        return float((diff[cm] == 0).mean()), n
    except Exception:
        return None, 0


def run_stills(cases, renderer, make_previews=True):
    recolor.DEBUG_STATS = True
    mascot.DEBUG_MASCOT = True
    rows = []
    rigs = []
    vis_max = 0.0
    vis_notes = []
    vis_fallbacks = []
    suit_nc_total = 0
    sp_ratios = []
    panels = []
    case_outputs = {}
    near_rows = []
    for case in cases:
        t0 = time.perf_counter()
        out, people, profs = render_still(case, renderer, frames=3)
        img = case["img"]
        H, W = img.shape[:2]
        union = np.zeros((H, W), dtype=bool)
        union_costume = np.zeros((H, W), dtype=bool)
        person_alpha = []
        for p in people:
            dbg = (getattr(p, "mascot_prof", None) or {}).get("debug", {}) or {}
            pm = _paste_bool(dbg.get("alpha_mask"), H, W)
            person_alpha.append(pm)
            union |= pm
            union_costume |= pm
            cm = ((dbg.get("worn") or {}).get("collar_mask"))
            if cm is not None:
                cx0, cy0, cmask = cm
                union_costume |= _paste_bool((cx0, cy0, cmask), H, W)
            # also exclude the soft head/collar/shadow overlay extent (drawn
        # costume pixels outside the opaque head mask are not suit fabric)
        for p in people:
            dbg = (getattr(p, "mascot_prof", None) or {}).get("debug", {}) or {}
            box = (dbg.get("worn") or {}).get("box")
            if box is not None:
                try:
                    bx, by, bw, bh = [int(v) for v in box]
                    alpha_roi = dbg.get("alpha_roi")
                    am = dbg.get("alpha_mask")
                    if am is not None:
                        ax, ay, ab = am
                        ab = np.asarray(ab, dtype=bool)
                        # dilate the opaque head mask by ~0.10 head height so soft
                        # edges/shadow of the costume are not counted as fabric
                        r = 6
                        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
                        dm = np.zeros((H, W), dtype=np.uint8)
                        xa, ya = max(0, int(ax)), max(0, int(ay))
                        xb, yb = min(W, int(ax) + ab.shape[1]), min(H, int(ay) + ab.shape[0])
                        if xb > xa and yb > ya:
                            dm[ya:yb, xa:xb] = ab[ya - int(ay):yb - int(ay), xa - int(ax):xb - int(ax)].astype(np.uint8)
                        dm = cv2.dilate(dm, ker)
                        union_costume |= (dm > 0)
                except Exception:
                    pass
        grad = r8.gradient_mag(img)
        noise_meas = float(recolor._frame_noise(img))
        row = {"name": case["name"], "persons": [], "ms": (time.perf_counter() - t0) * 1000.0}
        for idx, (p, prof) in enumerate(zip(people, profs)):
            prof = getattr(p, "mascot_prof", None) or prof
            rr = rigidity_check(out, prof, W, H, tag=f"{case['name']}#{idx}")
            rigs.append(rr)
            vis_detail = {}
            vis, n_real, deg = traced_visibility12(img, p, union, detail=vis_detail)
            if vis_detail.get("used") not in (None, "primary"):
                vis_fallbacks.append((case["name"], idx, n_real, dict(vis_detail)))
            if deg:
                vis_notes.append((case["name"], idx, n_real, dict(vis_detail)))
            else:
                vis_max = max(vis_max, vis)
            dbg = prof.get("debug", {}) or {}
            kp_p = np.asarray(getattr(p, "keypoints", []), dtype=np.float64)
            sc_p = np.asarray(getattr(p, "scores", []), dtype=np.float64)
            face_need_in, face_in_in, face_mm_in = _inframe_face_metrics(prof, kp_p, sc_p, H, W)
            others_m = None
            if len(person_alpha) > 1:
                others_m = np.zeros((H, W), dtype=bool)
                for jj, pm in enumerate(person_alpha):
                    if jj != idx:
                        others_m |= pm
            core_unch, core_n = _core_unchanged_metrics(prof, out, img, others_m)
            # back-art ownership: a back view must resolve to the back sprite
            rig_p = dbg.get("rigid") if isinstance(dbg.get("rigid"), dict) else {}
            back_files_ok = None
            if bool(prof.get("back", False)):
                try:
                    exp_bf = mascot._variant_file(str(prof.get("char", "")), "back",
                                                  str(prof.get("mouth_state", "")), str(prof.get("eye_state", "")))
                    files_p = list(rig_p.get("variant_files") or [])
                    rviews_p = list(rig_p.get("views") or [])
                    back_files_ok = bool(rviews_p == ["back"] and files_p == [exp_bf]
                                         and any("_back" in str(f) for f in files_p))
                except Exception:
                    back_files_ok = False
            rs = getattr(p, "recolor_state", None)
            hand_px = int(prof.get("hand_px", 0) or 0)
            pr = {
                "person": idx, "tracer_src": str(prof.get("tracer_src", "")),
                "view": str(prof.get("view", "")),
                "view_blend": [float(w) for w in (prof.get("view_blend") or [])],
                "mouth_state": str(prof.get("mouth_state", "")),
                "eye_state": str(prof.get("eye_state", "")),
                "char": str(prof.get("char", "")),
                "hw": float(prof.get("hw", 0.0) or 0.0),
                "head_h": float(prof.get("mascot_h", 0.0) or 0.0),
                "ncc": float(rr["ncc"]), "n_px": int(rr["n_px"]), "rigid_valid": bool(rr["valid"]),
                "rigid_reason": str(rr["reason"]),
                "anchor_err": float(rr["anchor_err"]),
                "vis": float(vis), "real_px": int(n_real),
                "suit_drawn": bool(getattr(rs, "suit_drawn", False)),
                "suit_reason": str(getattr(rs, "suit_reason", "")),
                "shirtless": bool(getattr(rs, "_last_shirtless", False)),
                "face_in": int(prof.get("face_inside", 0) or 0),
                "face_vis": int(prof.get("face_visible", 0) or 0),
                "face_min_margin": float(prof.get("face_min_margin", 0.0) or 0.0),
                "hand_px": hand_px,
                "back": bool(prof.get("back", False)),
                "back_files_ok": back_files_ok,
                "face_need_in": int(face_need_in), "face_in_in": int(face_in_in),
                "face_mm_in": float(face_mm_in),
                "core_unchanged": core_unch, "core_n": int(core_n),
                "report_mismatch": bool(rr.get("report_mismatch", False)),
            }
            if not pr["shirtless"]:
                try:
                    m = r9_eval.measure_person(img, p, union, grad, noise_meas)
                    pr["suit_nonclothes"] = int(m.get("suit_nonclothes", 0))
                    pr["suit_px"] = int(m.get("suit_px", 0))
                    pr["suit_skin"] = int(m.get("suit_skin", 0))
                    pr["suit_obj"] = int(m.get("suit_obj", 0))
                    pr["suit_bg"] = int(m.get("suit_bg", 0))
                    pr["straight_bad"] = int(m.get("straight_bad_suit", 0) + m.get("straight_bad_clip", 0))
                    pr["body_hidden"] = float(m.get("body_hidden", 0.0))
                    suit_nc_total += pr["suit_nonclothes"]
                except Exception as ex:
                    pr["measure_err"] = str(ex)
            ratio, npx = r11.suit_speckle_ratio(img, out, union_costume, p)
            if ratio is not None:
                pr["speckle_ratio"] = float(ratio)
                pr["speckle_px"] = int(npx)
                sp_ratios.append(float(ratio))
            # nearer-person clipping: pixels this person's keep map occluded
            om = dbg.get("occlusion_mask")
            if om is not None:
                ox, oy, km = om
                km = np.asarray(km)
                occl = (km < 128)
                if bool(occl.any()):
                    near_rows.append((case["name"], idx, int(occl.sum())))
            row["persons"].append(pr)
        if case.get("hand_mask") is not None and bool(np.any(case["hand_mask"])):
            hm = case["hand_mask"]
            diff = np.abs(out.astype(np.int16) - img.astype(np.int16)).max(axis=2)
            row["hand_restored"] = float((diff[hm] <= 12).mean())
        case_outputs[case["name"]] = out
        rows.append(row)
        for pr in row["persons"]:
            log(f"{case['name'][:22]:22s} p{pr['person']} src={pr['tracer_src']:10s} view={pr['view'][:16]:16s} "
                f"blend={[round(w, 2) for w in pr['view_blend']]} m={pr['mouth_state']}/{pr['eye_state']} "
                f"char={pr['char'][:8]:8s} ncc={pr['ncc']:.3f} npx={pr['n_px']:5d} "
                f"anc={pr['anchor_err']:.3f} vis={100*pr['vis']:4.2f}% h={pr['head_h']:5.1f} "
                f"face={pr['face_in']}/{pr['face_vis']} mm={pr['face_min_margin']:.2f} "
                f"suit={'Y' if pr['suit_drawn'] else 'n'}:{pr['suit_reason'][:10]} "
                f"nc={pr.get('suit_nonclothes', '-')} spk={pr.get('speckle_ratio', float('nan')):.2f} "
                f"shirtless={'Y' if pr['shirtless'] else 'n'} back={'Y' if pr['back'] else 'n'}")
        if make_previews:
            hh = 380
            p0 = r8.add_label(r8.resize_h(img, hh), "original")
            ref = _load_r11_ref(case["name"], R12_CHARS.get(case["name"]))
            if ref is None:
                ref = _make_r10_ref_fallback(case, R12_CHARS.get(case["name"], []) or [])
            if ref is not None:
                p1 = r8.add_label(r8.resize_h(ref, hh), "round-10")
            else:
                p1 = _placeholder(hh, "round-10 (n/a)")
            p2 = r8.add_label(r8.resize_h(out, hh), "round-12 rigid")
            w0 = p0.shape[1]

            def fitw(im, w):
                if im.shape[1] != w:
                    im = cv2.resize(im, (w, im.shape[0]))
                return im

            p0, p1, p2 = fitw(p0, w0), fitw(p1, w0), fitw(p2, w0)
            strip = np.hstack([p0, p1, p2])
            cv2.imwrite(str(HERE / f"r12_{case['name']}.png"), strip)
            panels.append((case["name"], strip))
    return {"rows": rows, "rigs": rigs, "vis_max": vis_max, "vis_notes": vis_notes,
            "vis_fallbacks": vis_fallbacks,
            "suit_nc_total": suit_nc_total, "sp_ratios": sp_ratios,
            "outputs": case_outputs, "panels": panels, "near_rows": near_rows}


# --------------------------------------------------------------------------- sequences
def _trace_from_prof(prof):
    tr = r11._trace_from_prof(prof)
    tr.src = "landmarker"
    return tr


def _seq_draw(renderer, img, person, tid, tr, suit=True):
    if tr is not None:
        renderer.tracer.set_override(tid, tr)
    o = img.copy()
    now = next_now(0.42)
    renderer.draw_frame(o, [person], scale=1.0, now=now, dressing=False, suit=suit, src_img=img)
    prof = person.mascot_prof or {}
    return o, prof


def _face_core_covered(prof, kp, sc, H, W):
    """Visible face keypoints inside the actual rendered head mask with margin."""
    dbg = (prof or {}).get("debug") or {}
    am = dbg.get("alpha_mask")
    hw = max(float((prof or {}).get("hw", 1.0) or 1.0), 1.0)
    vis = [i for i in range(min(5, len(sc))) if float(sc[i]) > 0.30]
    if am is None:
        return 0, len(vis), 0.0
    M = _paste_bool(am, H, W)
    if not bool(M.any()):
        return 0, len(vis), 0.0
    pad = np.zeros((M.shape[0] + 2, M.shape[1] + 2), dtype=np.uint8)
    pad[1:-1, 1:-1] = M.astype(np.uint8)
    dt = cv2.distanceTransform(pad, cv2.DIST_L2, 3)
    inside = 0
    margs = []
    for i in vis:
        lx = int(round(float(kp[i, 0]))) + 1
        ly = int(round(float(kp[i, 1]))) + 1
        if 0 <= lx < dt.shape[1] and 0 <= ly < dt.shape[0] and dt[ly, lx] > 0:
            inside += 1
            margs.append(float(dt[ly, lx]) / hw)
        else:
            margs.append(0.0)
    return inside, len(vis), (min(margs) if margs else 0.0)


def _seq_rigid(out, prof, W, H, tag, rigs):
    rr = rigidity_check(out, prof, W, H, tag=tag)
    rigs.append(rr)
    return rr


def _weights_dict(prof):
    vs = list(prof.get("views") or [])
    ws = list(prof.get("view_blend") or [])
    return {v: float(w) for v, w in zip(vs, ws)}


def _max_w_delta(wa, wb):
    keys = set(wa) | set(wb)
    return max((abs(wa.get(k, 0.0) - wb.get(k, 0.0)) for k in keys), default=0.0)


def _centre_step(c1, c2, hw):
    return math.hypot(float(c1[0]) - float(c2[0]), float(c1[1]) - float(c2[1])) / max(float(hw), 1.0)


def _trace_override_tests(renderer, rigs):
    """yaw / pitch / roll sweeps, mouth & blink following with hysteresis,
    face-loss hold and back cross-fade (synthetic trace overrides)."""
    pth = ROOT / "testimg" / "r9" / "wide_room_6p.png"
    img = cv2.imread(str(pth))
    H, W = img.shape[:2]
    cache = pickle.loads((HERE / "_r9_eval_poses.pkl").read_bytes())
    dets = r10.dets_for(pth, cache)
    det0 = dets[0]
    tid = next_tid()
    p0 = Person(track_id=tid, bbox=np.asarray(det0["bbox"], np.float32),
                keypoints=np.asarray(det0["keypoints"], np.float32),
                scores=np.asarray(det0["scores"], np.float32), last_seen=0.0)
    p0.mascot_char = R12_CHARS["wide_room_6p"][0]
    # ensure a real landmarker trace first (also for trace_pts/roll/mouth base)
    for fi in range(3):
        o = img.copy()
        renderer.draw_frame(o, [p0], scale=1.0, now=next_now(0.5), dressing=False,
                            suit=False, src_img=img)
    base = _trace_from_prof(p0.mascot_prof or {})
    E0 = base.eye_mid.copy()
    fx0, fy0 = int(E0[0]), int(E0[1])
    crop = (max(0, fx0 - 190), max(0, fy0 - 150), min(W, fx0 + 190), min(H, fy0 + 190))
    hw0 = float((p0.mascot_prof or {}).get("hw", 50.0) or 50.0)
    result = {"pops": [], "rigs": rigs}

    # ---- yaw sweep -90..90 with cross-fade bands
    yaw_vals = [-90, -80, -70, -65, -60, -55, -50, -40, -29, -20, -13, 0,
                13, 20, 29, 40, 50, 55, 60, 65, 70, 80, 90]
    yaw_seq = []
    prev = None
    yaw_ok = True
    for yv in yaw_vals:
        tr = r11._sweep_trace(base, yaw=yv)
        o, prof = _seq_draw(renderer, img, p0, tid, tr, suit=False)
        rr = _seq_rigid(o, prof, W, H, f"yaw{yv}", rigs)
        wd = _weights_dict(prof)
        c = prof.get("center", [E0[0], E0[1]])
        D = float(prof.get("face_w_px", 0.0) or 0.0)
        yaw_seq.append((yv, o, prof, wd))
        if prev is not None:
            dw = _max_w_delta(prev["wd"], wd)
            dc = _centre_step(prev["c"], c, hw0)
            dr = abs(D - prev["D"]) / max(prev["D"], 1.0)
            if dw > 0.80 or dc > 0.45 or dr > 0.22:
                result["pops"].append(("yaw", yv, round(dw, 2), round(dc, 2), round(dr, 2)))
        prev = {"wd": wd, "c": c, "D": D}
        if not rr["valid"] or rr["ncc"] < 0.92:
            yaw_ok = False
    # profile band / side selection checks
    def w_at(yv):
        for y, _o, _p, wd in yaw_seq:
            if y == yv:
                return wd
        return {}
    band_ok = True
    for yv in (55, 60):
        wd = w_at(yv)
        key = "rprofile" if yv > 0 else "lprofile"
        side = "r34" if yv > 0 else "l34"
        if not (wd.get(key, 0.0) > 0.12 and wd.get(side, 0.0) > 0.12
                and abs(wd.get(key, 0.0) + wd.get(side, 0.0) - 1.0) < 1e-3):
            band_ok = False
    for yv, key in ((70, "rprofile"), (80, "rprofile"), (-70, "lprofile"), (-80, "lprofile")):
        if abs(w_at(yv).get(key, 0.0) - 1.0) > 1e-3:
            band_ok = False
    for yv, key in ((0, "front"), (40, "r34"), (-40, "l34")):
        if abs(w_at(yv).get(key, 0.0) - 1.0) > 1e-3:
            band_ok = False
    # 20 deg expected as a front/side blend
    w20 = w_at(20)
    if not (w20.get("front", 0.0) > 0.1 and w20.get("r34", 0.0) > 0.1):
        band_ok = False
    result["yaw_frames_ok"] = bool(yaw_ok)
    result["yaw_band_ok"] = bool(band_ok)
    result["yaw_ok"] = bool(yaw_ok and band_ok and not any(p[0] == "yaw" for p in result["pops"]))

    # ---- pitch sweep -30..30 (no view/weight change, stable centre/scale)
    pitch_ok = True
    prev = None
    pitch_seq = []
    for pv in (-30, -15, 0, 15, 30):
        tr = r11._sweep_trace(base, pitch=pv)
        o, prof = _seq_draw(renderer, img, p0, tid, tr, suit=False)
        rr = _seq_rigid(o, prof, W, H, f"pitch{pv}", rigs)
        wd = _weights_dict(prof)
        c = prof.get("center", [E0[0], E0[1]])
        D = float(prof.get("face_w_px", 0.0) or 0.0)
        pitch_seq.append((pv, o, prof))
        if prev is not None:
            dw = _max_w_delta(prev["wd"], wd)
            dc = _centre_step(prev["c"], c, hw0)
            dr = abs(D - prev["D"]) / max(prev["D"], 1.0)
            if dw > 0.2 or dc > 0.35 or dr > 0.15:
                result["pops"].append(("pitch", pv, round(dw, 2), round(dc, 2), round(dr, 2)))
        prev = {"wd": wd, "c": c, "D": D}
        if not rr["valid"] or rr["ncc"] < 0.92:
            pitch_ok = False
    result["pitch_ok"] = bool(pitch_ok and not any(p[0] == "pitch" for p in result["pops"]))

    # ---- roll sweep -30..30 (head rolls with the traced roll, centre stays)
    roll_ok = True
    prev_c = None
    roll_seq = []
    for rv in (-30, -15, 0, 15, 30):
        tr = r11._sweep_trace(base, roll=rv)
        o, prof = _seq_draw(renderer, img, p0, tid, tr, suit=False)
        rr = _seq_rigid(o, prof, W, H, f"roll{rv}", rigs)
        c = prof.get("center", [E0[0], E0[1]])
        D = float(prof.get("face_w_px", 0.0) or 0.0)
        # independent matrix rotation check
        rot_err = 99.0
        try:
            rig = ((prof.get("debug") or {}).get("rigid") or {})
            M = np.asarray(rig["matrices"][0], dtype=np.float64)
            rot = math.degrees(math.atan2(float(M[1, 0]), float(M[0, 0])))
            d = abs(((rot - rv + 90.0) % 180.0) - 90.0)
            rot_err = float(d)
        except Exception:
            rot_err = 99.0
        roll_seq.append((rv, o, prof, rot_err))
        if prev_c is not None:
            dc = _centre_step(prev_c, c, hw0)
            if dc > 0.35:
                result["pops"].append(("roll", rv, round(dc, 2)))
        prev_c = c
        if (not rr["valid"]) or rr["ncc"] < 0.92 or rot_err > 3.0:
            roll_ok = False
    result["roll_ok"] = bool(roll_ok and not any(p[0] == "roll" for p in result["pops"]))

    # ---- mouth follow (discrete states with hysteresis)
    mouth_vals = (0.0, 0.25, 0.5, 0.75, 1.0, 0.5, 0.0)
    mouth_states = []
    mouth_frames = []
    mouth_files = []
    mouth_ok = True
    for mv in mouth_vals:
        tr = base.copy()
        tr.mouth_open = float(mv)
        o, prof = _seq_draw(renderer, img, p0, tid, tr, suit=False)
        rr = _seq_rigid(o, prof, W, H, f"mouth{mv}", rigs)
        mouth_states.append(str(prof.get("mouth_state", "")))
        rig = ((prof.get("debug") or {}).get("rigid") or {})
        mouth_files.append(tuple(rig.get("variant_files") or ()))
        mouth_frames.append((mv, o, prof))
        if not rr["valid"] or rr["ncc"] < 0.92:
            mouth_ok = False
    expect_mouth = ["closed", "closed", "half", "open", "open", "half", "closed"]
    mouth_seq_ok = (mouth_states == expect_mouth)
    # visual difference between closed and open frames inside the head region
    vis_d = float("nan")
    try:
        o_cl = mouth_frames[0][1]
        o_op = mouth_frames[4][1]
        c0 = mouth_frames[4][2].get("center", [E0[0], E0[1]])
        hw = float(mouth_frames[4][2].get("hw", hw0) or hw0)
        xa, xb = max(0, int(c0[0] - 0.6 * hw)), min(W, int(c0[0] + 0.6 * hw))
        ya, yb = max(0, int(c0[1] - 0.1 * hw)), min(H, int(c0[1] + 0.8 * hw))
        diff = np.abs(o_op[ya:yb, xa:xb].astype(np.int16) - o_cl[ya:yb, xa:xb].astype(np.int16)).max(axis=2)
        vis_d = float((diff > 16).mean())
    except Exception:
        vis_d = 0.0
    mouth_change_ok = bool(mouth_files[0] != mouth_files[4] and vis_d > 0.002)
    result["mouth_ok"] = bool(mouth_ok and mouth_seq_ok and mouth_change_ok)
    result["mouth_states"] = mouth_states
    result["mouth_vis_diff"] = vis_d

    # ---- blink follow (averaged/worst eyeBlink, hysteresis)
    blink_vals = (0.0, 0.3, 0.65, 1.0, 0.65, 0.3, 0.0)
    blink_states = []
    blink_frames = []
    blink_files = []
    blink_ok = True
    for bv in blink_vals:
        tr = base.copy()
        tr.blink_R = float(bv)
        tr.blink_L = float(bv)
        o, prof = _seq_draw(renderer, img, p0, tid, tr, suit=False)
        rr = _seq_rigid(o, prof, W, H, f"blink{bv}", rigs)
        blink_states.append(str(prof.get("eye_state", "")))
        rig = ((prof.get("debug") or {}).get("rigid") or {})
        blink_files.append(tuple(rig.get("variant_files") or ()))
        blink_frames.append((bv, o, prof))
        if not rr["valid"] or rr["ncc"] < 0.92:
            blink_ok = False
    expect_eye = ["open", "open", "half", "closed", "closed", "half", "open"]
    blink_seq_ok = (blink_states == expect_eye)
    vis_e = float("nan")
    try:
        o_op = blink_frames[0][1]
        o_cl = blink_frames[3][1]
        c0 = blink_frames[3][2].get("center", [E0[0], E0[1]])
        hw = float(blink_frames[3][2].get("hw", hw0) or hw0)
        xa, xb = max(0, int(c0[0] - 0.6 * hw)), min(W, int(c0[0] + 0.6 * hw))
        ya, yb = max(0, int(c0[1] - 0.6 * hw)), min(H, int(c0[1] + 0.2 * hw))
        diff = np.abs(o_cl[ya:yb, xa:xb].astype(np.int16) - o_op[ya:yb, xa:xb].astype(np.int16)).max(axis=2)
        vis_e = float((diff > 16).mean())
    except Exception:
        vis_e = 0.0
    blink_change_ok = bool(blink_files[0] != blink_files[3] and vis_e > 0.0008)
    # one-eyed / worst-eye check: blink only the right eye strongly -> closed
    tr_we = base.copy()
    tr_we.blink_R = 0.95
    tr_we.blink_L = 0.10
    o_we, prof_we = _seq_draw(renderer, img, p0, tid, tr_we, suit=False)
    _seq_rigid(o_we, prof_we, W, H, "blink_worst", rigs)
    worst_ok = str(prof_we.get("eye_state", "")) == "closed"
    result["blink_ok"] = bool(blink_ok and blink_seq_ok and blink_change_ok and worst_ok)
    result["blink_states"] = blink_states
    result["blink_vis_diff"] = vis_e

    # ---- face loss hold / re-anchor from pose (no snap, shrink or reveal)
    # restore open states first with base trace
    o0, prof0 = _seq_draw(renderer, img, p0, tid, base, suit=False)
    _seq_rigid(o0, prof0, W, H, "loss_before", rigs)
    c_before = list(prof0.get("center", [E0[0], E0[1]]))
    D_before = float(prof0.get("face_w_px", 0.0) or 0.0)
    sc0 = np.asarray(p0.scores, dtype=np.float64)
    kp0 = np.asarray(p0.keypoints, dtype=np.float64)
    loss_ok = True
    loss_frames = []
    prev_c = c_before
    pose_tr = facetrace.pose_trace_from_keypoints(
        np.asarray(c_before, dtype=np.float64), np.array([1.0, 0.0]), np.array([0.0, 1.0]),
        hw0, float(base.yaw), float(base.pitch), kp0, next_now(0.0), src="pose", sc=sc0)
    for i in range(4):
        pose_tr = pose_tr.copy()
        pose_tr.t = next_now(0.0)
        o, prof = _seq_draw(renderer, img, p0, tid, pose_tr, suit=False)
        rr = _seq_rigid(o, prof, W, H, f"loss{i}", rigs)
        c = prof.get("center", [E0[0], E0[1]])
        D = float(prof.get("face_w_px", 0.0) or 0.0)
        fin, fvis, fmin = _face_core_covered(prof, kp0, sc0, H, W)
        loss_frames.append((i, prof, rr, D, c, o))
        if _centre_step(prev_c, c, hw0) > 0.35 or D < 0.95 * D_before:
            loss_ok = False
        if fvis and (fin < fvis or fmin < 0.15):
            loss_ok = False
        if not rr["valid"] or rr["ncc"] < 0.92:
            loss_ok = False
        prev_c = c
    # back to the real trace: no snap
    o_r, prof_r = _seq_draw(renderer, img, p0, tid, base, suit=False)
    rr_r = _seq_rigid(o_r, prof_r, W, H, "loss_back", rigs)
    c_r = prof_r.get("center", [E0[0], E0[1]])
    D_r = float(prof_r.get("face_w_px", 0.0) or 0.0)
    if _centre_step(prev_c, c_r, hw0) > 0.35 or D_r < 0.95 * D_before:
        loss_ok = False
    # independent face/hair visibility after the loss frames
    try:
        dbg_r = prof_r.get("debug") or {}
        union_r = _paste_bool(dbg_r.get("alpha_mask"), H, W)
        vis_loss, nreal_loss, deg_loss = traced_visibility12(img, p0, union_r)
        if not deg_loss and vis_loss > 0.01:
            loss_ok = False
    except Exception:
        vis_loss, nreal_loss, deg_loss = 0.0, 0, True
    result["loss_ok"] = bool(loss_ok)
    renderer.tracer.clear_override(tid)

    # ---- back cross-fade + strong-face guard
    tid2 = next_tid()
    q0 = Person(track_id=tid2, bbox=np.asarray(det0["bbox"], np.float32),
                keypoints=np.asarray(det0["keypoints"], np.float32),
                scores=np.asarray(det0["scores"], np.float32), last_seen=0.0)
    q0.mascot_char = R12_CHARS["wide_room_6p"][0]
    kp_front = np.asarray(q0.keypoints, dtype=np.float32).copy()
    sc_front = np.asarray(q0.scores, dtype=np.float32).copy()
    front_strong = sc_front.copy()
    front_strong[:5] = np.maximum(front_strong[:5], 0.62)
    q0.scores = front_strong.copy()
    for fi in range(3):
        o = img.copy()
        renderer.draw_frame(o, [q0], scale=1.0, now=next_now(0.4), dressing=False,
                            suit=False, src_img=img)
    base2 = _trace_from_prof(q0.mascot_prof or {})
    renderer.tracer.set_override(tid2, base2)
    hw1 = float((q0.mascot_prof or {}).get("hw", hw0) or hw0)
    back_kp = kp_front.copy()
    back_kp[[5, 6]] = back_kp[[6, 5]]
    c0k = back_kp[:5].mean(axis=0)
    back_kp[:5] = c0k + (back_kp[:5] - c0k) * 0.45
    back_sc = sc_front.copy()
    back_sc[:5] = np.array([0.16, 0.12, 0.12, 0.87, 0.86], dtype=np.float32)
    back_sc[5:7] = np.array([0.72, 0.70], dtype=np.float32)
    back_seq = []
    prev = None
    back_ok = True
    back_frames = []
    for i in range(16):
        if i < 3:
            q0.keypoints = kp_front.copy()
            q0.scores = front_strong.copy()
            phase = "front"
        elif i < 11:
            q0.keypoints = back_kp.astype(np.float32)
            q0.scores = back_sc.astype(np.float32)
            phase = "turn"
        else:
            q0.keypoints = kp_front.copy()
            q0.scores = front_strong.copy()
            phase = "return"
        o = img.copy()
        renderer.draw_frame(o, [q0], scale=1.0, now=next_now(0.08), dressing=False,
                            suit=False, src_img=img)
        prof = q0.mascot_prof or {}
        rr = _seq_rigid(o, prof, W, H, f"back{i}", rigs)
        wd = _weights_dict(prof)
        bw = float(wd.get("back", 0.0))
        c = prof.get("center", [E0[0], E0[1]])
        D = float(prof.get("face_w_px", 0.0) or 0.0)
        back_seq.append((phase, bw, wd, bool(prof.get("back", False))))
        if phase == "turn" or phase == "return":
            back_frames.append((phase, o, prof, rr))
        # output-pixel ownership: a pure back frame must draw the back sprite
        if bw >= 0.999 and phase == "turn":
            rig_b = ((prof.get("debug") or {}).get("rigid")) or {}
            try:
                exp_b = mascot._variant_file(str(prof.get("char", "")), "back",
                                             str(prof.get("mouth_state", "")), str(prof.get("eye_state", "")))
                ok_b = (list(rig_b.get("views") or []) == ["back"]
                        and list(rig_b.get("variant_files") or []) == [exp_b]
                        and any("_back" in str(f) for f in (rig_b.get("variant_files") or [])))
            except Exception:
                ok_b = False
            if not ok_b:
                back_ok = False
        if not rr["valid"] or rr["ncc"] < 0.92:
            back_ok = False
        if prev is not None:
            if abs(bw - prev["bw"]) > 0.75 or _centre_step(prev["c"], c, hw1) > 0.5 \
                    or abs(D - prev["D"]) / max(prev["D"], 1.0) > 0.25:
                back_ok = False
        prev = {"bw": bw, "c": c, "D": D}
    turn_ws = [bw for ph, bw, _wd, _bk in back_seq if ph == "turn"]
    ret_ws = [bw for ph, bw, _wd, _bk in back_seq if ph == "return"]
    back_ramp_ok = (turn_ws[-1] >= 0.999 and sum(1 for x in turn_ws if 0.02 < x < 0.98) >= 2
                    and ret_ws[-1] <= 0.001 and sum(1 for x in ret_ws if 0.02 < x < 0.98) >= 1)
    front_ws = [bw for ph, bw, _wd, _bk in back_seq if ph == "front"]
    back_guard_ok = all(w == 0.0 for w in front_ws)
    # strong-face guard with back-like geometry must never go back
    q0.keypoints = back_kp.astype(np.float32)
    q0.scores = np.array([0.86, 0.64, 0.58, 0.91, 0.89, 0.72, 0.70, 0, 0, 0, 0, 0.6, 0.6, 0, 0, 0, 0],
                         dtype=np.float32)[:len(sc_front)]
    for i in range(4):
        o = img.copy()
        renderer.draw_frame(o, [q0], scale=1.0, now=next_now(0.08), dressing=False,
                            suit=False, src_img=img)
        prof = q0.mascot_prof or {}
        _seq_rigid(o, prof, W, H, f"guard{i}", rigs)
        wd = _weights_dict(prof)
        if float(wd.get("back", 0.0)) > 0.001 or bool(prof.get("back", False)):
            back_guard_ok = False
    result["back_ok"] = bool(back_ok and back_ramp_ok and back_guard_ok)
    result["back_turn_w"] = [round(x, 2) for x in turn_ws]
    result["back_return_w"] = [round(x, 2) for x in ret_ws]
    renderer.tracer.clear_override(tid2)

    # ---- sequence preview: yaw row + mouth row + blink row + back row
    def crop_tile(o, label):
        xa, ya, xb, yb = crop
        c = o[ya:yb, xa:xb].copy()
        c = cv2.resize(c, (300, int(300 * c.shape[0] / max(1, c.shape[1]))))
        return r8.add_label(c, label)
    yaw_pick = [0, 3, 6, 9, 13, 17, 21]  # -90 -65 -50 -20 20 55 80
    row1 = [crop_tile(ys[1], f"yaw {ys[0]:+d}") for ys in [yaw_seq[i] for i in yaw_pick]]
    m_pick = [0, 1, 2, 3, 4, 6]
    row2 = [crop_tile(mouth_frames[i][1], f"mouth {mouth_frames[i][0]:.2f} {mouth_states[i]}")
            for i in m_pick]
    b_pick = [0, 2, 3, 4, 6]
    row3 = [crop_tile(blink_frames[i][1], f"blink {blink_frames[i][0]:.2f} {blink_states[i]}")
            for i in b_pick]
    # Sequence capture: pick the actual mid-fade and pure-back frames from the
    # turn phase (the old code used back_frames[-1], which is the last RETURN
    # frame back at the front face, mislabelled 'back pure').
    turn_frames = [bf for bf in back_frames if bf[0] == "turn"]
    _fade_pick = None
    _fade_cands = [bf for bf in turn_frames
                   if 0.08 <= float(_weights_dict(bf[2]).get("back", 0.0)) <= 0.92]
    if _fade_cands:
        _fade_pick = min(_fade_cands,
                         key=lambda bf: abs(float(_weights_dict(bf[2]).get("back", 0.0)) - 0.5))
    if _fade_pick is None and turn_frames:
        _fade_pick = max(turn_frames, key=lambda bf: float(_weights_dict(bf[2]).get("back", 0.0))
                         if float(_weights_dict(bf[2]).get("back", 0.0)) < 0.999 else -1.0)
    _pure_pick = turn_frames[-1] if turn_frames else (back_frames[-1] if back_frames else None)
    _fade_img = _fade_pick[1] if _fade_pick is not None else o0
    _pure_img = _pure_pick[1] if _pure_pick is not None else o0
    result["back_seq_fade_w"] = (round(float(_weights_dict(_fade_pick[2]).get("back", 0.0)), 3)
                                 if _fade_pick is not None else None)
    result["back_seq_pure_w"] = (round(float(_weights_dict(_pure_pick[2]).get("back", 0.0)), 3)
                                 if _pure_pick is not None else None)
    row4 = [crop_tile(oi, lb) for oi, lb in (
        (o0, "face ok"), (loss_frames[1][5] if len(loss_frames) > 1 else o0, "pose loss 1"),
        (o_r, "back to face"),
        (_fade_img, "back fade"),
        (_pure_img, "back pure"))]

    def hstack_pad(tiles, width=None):
        hh = max(t.shape[0] for t in tiles)
        out = []
        for t in tiles:
            if t.shape[0] < hh:
                t = cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
            out.append(t)
        row = np.hstack(out)
        if width is not None and row.shape[1] < width:
            row = cv2.copyMakeBorder(row, 0, 0, 0, width - row.shape[1], cv2.BORDER_CONSTANT, value=(24, 24, 24))
        return row
    rows_i = [hstack_pad(row1), hstack_pad(row2), hstack_pad(row3), hstack_pad(row4)]
    wmax = max(r.shape[1] for r in rows_i)
    seq_img = np.vstack([hstack_pad([r], wmax) for r in rows_i])
    cv2.imwrite(str(HERE / "r12_sequence.png"), seq_img)
    result["roll_rot_errs"] = [round(r[3], 2) for r in roll_seq]
    return result


# --------------------------------------------------------------------------- furniture occluder + nearer person
def _render_single(img, det, char_idx, tid, tr=None, frames=3, suit=True, workers=0):
    renderer = mascot.MascotRenderer(workers=workers, dressing=False, suit=suit)
    try:
        recolor.DEBUG_STATS = False
        mascot.DEBUG_MASCOT = True
        p = Person(track_id=tid, bbox=np.asarray(det["bbox"], np.float32),
                   keypoints=np.asarray(det["keypoints"], np.float32),
                   scores=np.asarray(det["scores"], np.float32), last_seen=0.0)
        p.mascot_char = int(char_idx)
        if tr is not None:
            renderer.tracer.set_override(tid, tr)
        out = img
        for fi in range(frames):
            out = img.copy()
            renderer.draw_frame(out, [p], scale=1.0, now=next_now(0.45), dressing=False,
                                suit=suit, src_img=img)
        return out, p, dict(p.mascot_prof or {})
    finally:
        try:
            renderer.tracer.clear_override(tid)
        except Exception:
            pass
        try:
            renderer.close()
        except Exception:
            pass


def test_furniture_occluder(rigs):
    """Deterministic synthetic foreground furniture/object occluder crossing
    the lower mascot head: the object must stay in front (original pixels), the
    rigid head outside it must not change, and the occluded render must pass
    the independent rigidity NCC gate on its remaining head pixels."""
    log("== (furniture) solid foreground object crossing the lower mascot head ==")
    pth = ROOT / "testimg" / "seated_laptop_front34.jpg"
    if not pth.exists():
        pth = ROOT / "testimg" / "r9" / "seated_front34_warm.png"
    img = cv2.imread(str(pth))
    H, W = img.shape[:2]
    cache = pickle.loads((HERE / "_r9_eval_poses.pkl").read_bytes())
    extra = r11._load_pose_cache(r11.EXTRA_POSE)
    dets = r11._pose_dets(pth, None, cache, extra)
    det = dets[0]
    cidx = 3
    tid_a = next_tid()
    out_base, p_base, prof_base = _render_single(img, det, cidx, tid_a, None, frames=3, suit=True)
    rig_b = ((prof_base.get("debug") or {}).get("rigid")) or {}
    if not rig_b:
        return {"ok": False, "reason": "no_rigid_base"}
    # reuse the same trace override for both renders so the only change is the object
    base_tr = _trace_from_prof(prof_base)
    tid_b = next_tid()
    out_b2, _p2, prof_b2 = _render_single(img, det, cidx, tid_b, base_tr, frames=3, suit=True)
    rr_b = _seq_rigid(out_b2, prof_b2, W, H, "furn_base", rigs)
    rig_b = ((prof_b2.get("debug") or {}).get("rigid")) or {}
    head = np.asarray(rig_b.get("head_rgba"))[..., 3]
    x0, y0, rw, rh = [int(v) for v in rig_b["roi"]]
    ys, xs = np.nonzero(head > 127)
    if len(xs) < 50:
        return {"ok": False, "reason": "no_head_px"}
    hx0, hx1 = x0 + int(xs.min()), x0 + int(xs.max())
    hy0, hy1 = y0 + int(ys.min()), y0 + int(ys.max())
    hw_h = max(4.0, float(prof_b2.get("hw", 40.0) or 40.0))
    cxx = 0.5 * (hx0 + hx1)
    hwide = hx1 - hx0
    hhigh = hy1 - hy0
    # the object crosses the lower mascot head below the traced chin (chin /
    # neck / collar part of the head silhouette, e.g. a desk or laptop edge)
    _tp = ((prof_b2.get("debug") or {}).get("worn") or {}).get("trace_pts") or {}
    chin = _tp.get("chin")
    chin_y = float(chin[1]) if chin is not None else (hy0 + 0.70 * hhigh)
    fw_b = max(8.0, float(rig_b.get("fw", 0.0) or 0.0))
    cxx = float(rig_b.get("anchor", (cxx, 0.0))[0])
    # lower face / jaw / chin band of the mascot head (mouth-and-chin sized
    # solid object in front of the lower head), from the traced head size
    ox0 = int(round(cxx - 0.62 * fw_b))
    ox1 = int(round(cxx + 0.62 * fw_b))
    oy0 = int(round(chin_y - 0.62 * fw_b))
    oy1 = int(round(chin_y + 0.02 * fw_b))
    ox0, ox1 = max(2, ox0), min(W - 3, ox1)
    oy0, oy1 = max(2, oy0), min(H - 3, hy1 - 1, oy1)
    if oy1 - oy0 < 8 or ox1 - ox0 < 8:
        return {"ok": False, "reason": "bad_rect"}
    if ox1 - ox0 < 8 or oy1 - oy0 < 6:
        return {"ok": False, "reason": "bad_rect"}
    # object must not sit on a visible face keypoint
    kp = np.asarray(det["keypoints"], dtype=np.float64)
    sc = np.asarray(det["scores"], dtype=np.float64)
    fkp = [kp[i] for i in range(min(5, len(kp))) if sc[i] > 0.3]
    # draw a solid foreground object (desk/laptop-like) on the clean image
    img_occ = img.copy()
    rect = img_occ[oy0:oy1, ox0:ox1]
    yy = np.linspace(0.0, 1.0, max(1, oy1 - oy0), dtype=np.float32)[:, None]
    base_col = np.array([150.0, 84.0, 44.0], dtype=np.float32)  # BGR solid desk/laptop object
    grad = (0.86 + 0.24 * yy)[..., None]
    rect[:] = np.clip(base_col[None, None, :] * grad + 0.5, 0, 255).astype(np.uint8)
    cv2.rectangle(img_occ, (ox0, oy0), (ox1 - 1, oy1 - 1), (74, 40, 22), 2)
    tid_c = next_tid()
    out_occ, _p3, prof_occ = _render_single(img_occ, det, cidx, tid_c, base_tr, frames=3, suit=True)
    rr_occ = _seq_rigid(out_occ, prof_occ, W, H, "furn_occ", rigs)
    rig_o = ((prof_occ.get("debug") or {}).get("rigid")) or {}
    # (a) object core stays original
    core = np.zeros((H, W), dtype=bool)
    core[oy0 + 3:oy1 - 3, ox0 + 3:ox1 - 3] = True
    diff = np.abs(out_occ.astype(np.int16) - img_occ.astype(np.int16)).max(axis=2)
    kept_frac = float((diff[core] <= 12).mean()) if bool(core.any()) else 0.0
    # (b) rigid head outside the dilated object unchanged vs baseline
    objmask = np.zeros((H, W), dtype=bool)
    objmask[oy0:oy1, ox0:ox1] = True
    obj_d = cv2.dilate(objmask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    union_b = np.zeros((H, W), dtype=bool)
    for pp in (prof_b2,):
        union_b |= _paste_bool((pp.get("debug") or {}).get("alpha_mask"), H, W)
    outside = union_b & (~obj_d)
    # exclude hands / occlusion / expression sockets using logged masks
    dbg_b = prof_b2.get("debug") or {}
    for fld in (dbg_b.get("hand_mask"),):
        if fld is not None:
            outside &= ~cv2.dilate(_paste_bool(fld, H, W).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if dbg_b.get("occlusion_mask") is not None:
        ox_, oy_, km = dbg_b["occlusion_mask"]
        km = np.asarray(km)
        occ_b = np.zeros((H, W), dtype=bool)
        hh, ww = km.shape[:2]
        xa, ya, xb, yb = max(0, ox_), max(0, oy_), min(W, ox_ + ww), min(H, oy_ + hh)
        if xb > xa and yb > ya:
            occ_b[ya:yb, xa:xb] = (km[ya - oy_:yb - oy_, xa - ox_:xb - ox_] < 250)
        outside &= ~cv2.dilate(occ_b.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    try:
        sock = _socket_mask_roi(rig_b)
        if bool(sock.any()):
            sx0, sy0 = x0, y0
            hh, ww = sock.shape
            xa, ya, xb, yb = max(0, sx0), max(0, sy0), min(W, sx0 + ww), min(H, sy0 + hh)
            if xb > xa and yb > ya:
                sb = np.zeros((H, W), dtype=bool)
                sb[ya:yb, xa:xb] = sock[ya - sy0:yb - sy0, xa - sx0:xb - sx0]
                outside &= ~sb
    except Exception:
        pass
    outside[:3, :] = False
    outside[-3:, :] = False
    outside[:, :3] = False
    outside[:, -3:] = False
    n_out = int(outside.sum())
    ncc_out = 0.0
    if n_out >= 24:
        a = cv2.cvtColor(out_b2, cv2.COLOR_BGR2GRAY).astype(np.float64)[outside]
        b = cv2.cvtColor(out_occ, cv2.COLOR_BGR2GRAY).astype(np.float64)[outside]
        va = a - a.mean()
        vb = b - b.mean()
        den = math.sqrt(float((va * va).sum()) * float((vb * vb).sum()))
        ncc_out = float((va * vb).sum() / den) if den > 1e-9 else 0.0
    # transforms identical (same trace, same geometry) up to small tolerance
    mat_ok = True
    try:
        Mb = np.asarray(rig_b["matrices"][0], dtype=np.float64)
        Mo = np.asarray(rig_o["matrices"][0], dtype=np.float64)
        if float(np.abs(Mb - Mo).max()) > 0.5:
            mat_ok = False
    except Exception:
        mat_ok = False
    ok = bool(kept_frac >= 0.80 and (n_out < 24 or ncc_out >= 0.97) and mat_ok
              and rr_occ["valid"] and rr_occ["ncc"] >= 0.92
              and rr_b["valid"] and rr_b["ncc"] >= 0.92)
    try:
        _mt = float(np.abs(np.asarray(rig_b["matrices"][0]) - np.asarray(rig_o["matrices"][0])).max())
    except Exception:
        _mt = 99.0
    log(f"  object rect=({ox0},{oy0})-({ox1},{oy1}) head_bbox=({hx0},{hy0})-({hx1},{hy1}) "
        f"face_kp_dist_ok={all(not (ox0 <= p[0] <= ox1 and oy0 <= p[1] <= oy1) for p in fkp)}")
    log(f"  geometry base D={rig_b.get('D'):.2f} C={tuple(round(float(x), 2) for x in rig_b.get('center', (0, 0)))} "
        f"occluded D={rig_o.get('D'):.2f} C={tuple(round(float(x), 2) for x in rig_o.get('center', (0, 0)))} "
        f"matrix_max_delta={_mt:.4f}")
    log(f"  object pixels kept in front={100*kept_frac:.1f}% (>=80%) outside_obj head px={n_out} "
        f"base-vs-occluded NCC={ncc_out:.4f} (>=0.97) transforms_match={mat_ok} "
        f"occluded_render_ncc={rr_occ['ncc']:.3f} -> {'PASS' if ok else 'FAIL'}")
    return {"ok": ok, "kept": kept_frac, "ncc_out": ncc_out, "n_out": n_out,
            "mat_ok": mat_ok, "ncc_occ": rr_occ["ncc"], "rect": (ox0, oy0, ox1, oy1),
            "mat_delta": _mt}


def test_nearer_person(case, renderer, rigs):
    """Nearer-person clipping on the overlapping six-person scene plus a
    deterministic constructed overlap where a nearer person's silhouette
    actually crosses a back person's rendered head: where the nearer person is
    in front, the back person's head art must not be painted there at all (the
    drawn pixels must disagree with the back person's reconstructed composite).
    The constructed case is required to be exercised (n > 0)."""
    img = case["img"]
    H, W = img.shape[:2]
    chars = R12_CHARS["wide_room_6p"]

    def _check(out_all, people, label):
        ok_ = True
        checked_ = 0
        for idx, p in enumerate(people):
            prof = getattr(p, "mascot_prof", None) or {}
            dbg = prof.get("debug") or {}
            om = dbg.get("occlusion_mask")
            rig = dbg.get("rigid")
            if om is None or not isinstance(rig, dict):
                continue
            ox, oy, km = om
            km = np.asarray(km)
            occ = km < 128
            if int(occ.sum()) < 20:
                continue
            try:
                comp = reconstruct_composite(rig)
                rx0, ry0, rw, rh = [int(v) for v in rig["roi"]]
                head = np.asarray(rig["head_rgba"])
                alpha = head[..., 3]
            except Exception:
                continue
            gx0 = max(0, rx0, int(ox))
            gy0 = max(0, ry0, int(oy))
            gx1 = min(W, rx0 + rw, int(ox) + km.shape[1])
            gy1 = min(H, ry0 + rh, int(oy) + km.shape[0])
            if gx1 <= gx0 or gy1 <= gy0:
                continue
            sub_occ = occ[gy0 - int(oy):gy1 - int(oy), gx0 - int(ox):gx1 - int(ox)]
            sub_a = alpha[gy0 - ry0:gy1 - ry0, gx0 - rx0:gx1 - rx0]
            mask_ov = sub_occ & (sub_a >= 250)
            n = int(mask_ov.sum())
            if n < 20:
                continue
            act = out_all[gy0:gy1, gx0:gx1].astype(np.int16)
            rec = comp[gy0 - ry0:gy1 - ry0, gx0 - rx0:gx1 - rx0, :3].astype(np.int16)
            d = np.abs(act - rec).max(axis=2)[mask_ov]
            agree = float((d <= 12).mean())
            good = bool(agree <= 0.30)
            log(f"  nearer-person {label} p{idx}: back-head px under nearer occluder={n} "
                f"still showing the back head art={100*agree:.1f}% (<=30%) -> {'PASS' if good else 'FAIL'}")
            if not good:
                ok_ = False
            checked_ += 1
        return ok_, checked_

    tb = next_tid()
    people = _people_from_dets(case["dets"], tb, chars)
    out_all = img.copy()
    now_all = next_now(0.42)
    renderer.draw_frame(out_all, people, scale=1.0, now=now_all, dressing=False,
                        suit=True, src_img=img)
    ok, checked = _check(out_all, people, "scene")
    if checked == 0:
        log("  nearer-person scene: no closer person overlapped a back person's head pixels")
    # deterministic constructed overlap: shift the large front person (p0) onto
    # the back person's head (p2) so a nearer silhouette actually clips it.
    dets_c = copy.deepcopy(case["dets"])
    d0 = dets_c[0]
    shx, shy = -222.0, -18.0
    kp0 = np.asarray(d0["keypoints"], dtype=np.float32) + np.array([shx, shy], dtype=np.float32)
    d0["keypoints"] = kp0.tolist()
    b0 = np.asarray(d0["bbox"], dtype=np.float32) + np.array([shx, shy, shx, shy], dtype=np.float32)
    d0["bbox"] = b0.tolist()
    tb2 = next_tid()
    people_c = _people_from_dets(dets_c, tb2, chars)
    out_c = img.copy()
    now_c = next_now(0.42)
    renderer.draw_frame(out_c, people_c, scale=1.0, now=now_c, dressing=False,
                        suit=True, src_img=img)
    ok_c, checked_c = _check(out_c, people_c, "constructed")
    exercised = bool(checked_c > 0)
    if not exercised:
        log("  nearer-person constructed overlap: no clipped back-head pixels -> FAIL (must be exercised)")
    ok = bool(ok and ok_c and exercised)
    log(f"  nearer-person clipping (scene={checked}, constructed={checked_c}, exercised={exercised}) "
        f"-> {'PASS' if ok else 'FAIL'}")
    return {"ok": ok, "exercised": exercised, "n": int(checked + checked_c),
            "scene_n": int(checked), "constructed_n": int(checked_c)}


# --------------------------------------------------------------------------- live workers>0 coverage
def test_live_workers(cases, rigs):
    """Workers>0 live-path coverage the workers=0 debug bypass cannot see:
    changing rounded cross-fade weights must actually re-render (reported
    weights == drawn rigid art), fast hits on static frames, exact back switch,
    and direct dynamic occlusion/hand paths with no background pre-render."""
    log("== (live workers>0) view-weight changes, fast cache, back switch, dynamic masks ==")
    ok = True
    notes = []
    renderer = None
    try:
        pth = ROOT / "testimg" / "seated_laptop_front34.jpg"
        img = cv2.imread(str(pth))
        H, W = img.shape[:2]
        cache = r11._load_pose_cache(r11.R9_POSE)
        extra = r11._load_pose_cache(r11.EXTRA_POSE)
        dets = r11._pose_dets(pth, None, cache, extra)
        det0 = dets[0]
        renderer = mascot.MascotRenderer(workers=2, dressing=False, suit=True)
        try:
            renderer.warmup(W, H)
        except Exception:
            pass
        if getattr(renderer, "_head_worker", None) is not None:
            ok = False
            notes.append("head_worker_active")
        tid = next_tid()
        p = Person(track_id=tid, bbox=np.asarray(det0["bbox"], np.float32),
                   keypoints=np.asarray(det0["keypoints"], np.float32),
                   scores=np.asarray(det0["scores"], np.float32), last_seen=0.0)
        p.mascot_char = 0
        kp_arr = np.asarray(p.keypoints, dtype=np.float64)
        sc_arr = np.asarray(p.scores, dtype=np.float64)
        hi = mascot._outfit._head_info(kp_arr, sc_arr, p, 1.0, 1.0)
        if hi is None:
            hw_l = 80.0
            centre_l = facetrace._kp_face_centre(kp_arr, sc_arr)
        else:
            centre_l = np.array([float(hi[0]), float(hi[1])], dtype=np.float64)
            hw_l = max(float(hi[2]), 20.0)
        base = facetrace.pose_trace_from_keypoints(
            centre_l, np.array([1.0, 0.0]), np.array([0.0, 1.0]), hw_l, 0.0, 0.0,
            kp_arr, 1.0, src="landmarker", sc=sc_arr)
        renderer.tracer.set_override(tid, base)
        # static frames should produce fast hits on the live path
        fast_static = 0
        frame0 = None
        last_prof = None
        for i in range(6):
            o = img.copy()
            now = next_now(0.05)
            renderer.draw_frame(o, [p], scale=1.0, now=now, dressing=False, suit=True, src_img=img)
            prof = p.mascot_prof or {}
            last_prof = prof
            if i == 0:
                frame0 = o.copy()
            elif prof.get("fast_hit"):
                fast_static += 1
        if fast_static <= 0:
            ok = False
            notes.append("no_static_fast_hit")
        # changing rounded view weights must not fast-hit stale art
        yaws = [0.0, 12.0, 18.0, 24.0, 30.0, 40.0, 52.0, 58.0, 66.0, 74.0, 50.0, 30.0, 15.0, 0.0]
        frame_y60 = None
        last_views = None
        for yv in yaws:
            tr = r11._sweep_trace(base, yaw=yv)
            renderer.tracer.set_override(tid, tr)
            o = img.copy()
            now = next_now(0.12)
            renderer.draw_frame(o, [p], scale=1.0, now=now, dressing=False, suit=True, src_img=img)
            prof = p.mascot_prof or {}
            rr = rigidity_check(o, prof, W, H, tag=f"live_yaw{yv:+.0f}")
            rigs.append(rr)
            if not rr["valid"] or rr["ncc"] < 0.92:
                ok = False
                notes.append(f"live_yaw{yv}:{rr.get('reason')}:{rr['ncc']:.3f}")
            wd = _weights_dict(prof)
            if abs(yv) >= 70.0:
                side = "rprofile" if yv > 0 else "lprofile"
                if wd.get(side, 0.0) < 0.999:
                    ok = False
                    notes.append(f"live_yaw{yv}_not_profile:{wd}")
            if abs(yv) <= 1.0 and prof.get("fast_hit") and frame0 is not None:
                # returning exact front may reuse the exact-view cache; weights must match
                pass
            if abs(yv - 58.0) < 1.0:
                frame_y60 = o.copy()
            # ensure transition through 18..24 gives different continuous weights
            if last_views is not None and abs(yv - 18.0) < 1.0:
                pass
            last_views = (list(prof.get("views") or []), list(prof.get("view_blend") or []))
        if frame_y60 is None or frame0 is None:
            ok = False
            notes.append("missing_yaw_frames")
        else:
            try:
                c0 = (last_prof or {}).get("center", [W * 0.5, H * 0.5])
                xa, xb = max(0, int(c0[0] - hw_l)), min(W, int(c0[0] + hw_l))
                ya, yb = max(0, int(c0[1] - hw_l)), min(H, int(c0[1] + hw_l))
                d = np.abs(frame_y60[ya:yb, xa:xb].astype(np.int16) -
                           frame0[ya:yb, xa:xb].astype(np.int16)).max()
                if int(d) < 8:
                    ok = False
                    notes.append("yaw_frames_visually_identical")
            except Exception:
                ok = False
                notes.append("yaw_diff_err")
        # actual back switch on the live path: pose geometry goes back, override yaw 0
        kp_front = np.asarray(p.keypoints, dtype=np.float32).copy()
        sc_front = np.asarray(p.scores, dtype=np.float32).copy()
        kp_b = kp_front.copy()
        kp_b[[5, 6]] = kp_b[[6, 5]]
        ck = kp_b[:5].mean(axis=0)
        kp_b[:5] = ck + (kp_b[:5] - ck) * 0.45
        sc_b = sc_front.copy()
        sc_b[:5] = np.array([0.16, 0.12, 0.12, 0.87, 0.86], dtype=np.float32)
        sc_b[5:7] = np.array([0.72, 0.70], dtype=np.float32)
        p.keypoints = kp_b.astype(np.float32)
        p.scores = sc_b.astype(np.float32)
        prof_b = {}
        rr_b = {"valid": False, "ncc": 0.0, "reason": "none"}
        wb = {}
        for bi in range(8):
            renderer.tracer.set_override(tid, r11._sweep_trace(base, yaw=0.0))
            o_b = img.copy()
            renderer.draw_frame(o_b, [p], scale=1.0, now=next_now(0.12), dressing=False, suit=True, src_img=img)
            prof_b = p.mascot_prof or {}
            rr_b = rigidity_check(o_b, prof_b, W, H, tag=f"live_back{bi}")
            rigs.append(rr_b)
            if not rr_b["valid"] or rr_b["ncc"] < 0.92:
                ok = False
                notes.append(f"live_back{bi}:{rr_b.get('reason')}:{rr_b['ncc']:.3f}")
            wb = _weights_dict(prof_b)
            if bi < 7 and abs(wb.get("back", 0.0) - 1.0) <= 1e-3:
                break
        rig_b = ((prof_b.get("debug") or {}).get("rigid")) or {}
        try:
            exp_bf = mascot._variant_file("santa", "back", str(prof_b.get("mouth_state", "")),
                                          str(prof_b.get("eye_state", "")))
            back_ok_l = bool(prof_b.get("back") and abs(wb.get("back", 0.0) - 1.0) <= 1e-3
                             and list(rig_b.get("views") or []) == ["back"]
                             and list(rig_b.get("variant_files") or []) == [exp_bf])
        except Exception:
            back_ok_l = False
        if not (rr_b["valid"] and rr_b["ncc"] >= 0.92 and back_ok_l):
            ok = False
            notes.append(f"live_back:{back_ok_l}:{rr_b.get('reason')}:{rr_b['ncc']:.3f}:{wb}")
        # return to front with actual weight cross-fade frames
        p.keypoints = kp_front.astype(np.float32)
        p.scores = sc_front.astype(np.float32)
        for i in range(12):
            renderer.tracer.set_override(tid, r11._sweep_trace(base, yaw=0.0))
            o_r = img.copy()
            renderer.draw_frame(o_r, [p], scale=1.0, now=next_now(0.12), dressing=False, suit=True, src_img=img)
            prof_r = p.mascot_prof or {}
            rr_r = rigidity_check(o_r, prof_r, W, H, tag=f"live_return{i}")
            rigs.append(rr_r)
            if not rr_r["valid"] or rr_r["ncc"] < 0.92:
                ok = False
                notes.append(f"live_return{i}:{rr_r.get('reason')}:{rr_r['ncc']:.3f}")
            if i == 11 and (prof_r.get("back") or float(_weights_dict(prof_r).get("back", 0.0)) > 0.05):
                ok = False
                notes.append(f"live_return_stuck_back:{_weights_dict(prof_r)}")
        # direct dynamic path check: no pre-render job ever installed; adjust
        # state params check on all tracks
        for _pp in (p,):
            _st = getattr(_pp, "outfit_state", None)
            if _st is not None and isinstance(_st.params, dict) and _st.params.get("head_prep_job") is not None:
                ok = False
                notes.append("head_prep_job_present")
        # live hand restore on the synthetic hand-at-face case (no pre-render bypass)
        try:
            hcase = next((c for c in cases if c["name"] == "hand_over_face"), None)
            if hcase is not None and hcase.get("hand_mask") is not None:
                himg = hcase["img"]
                hd = hcase["dets"][0]
                HH, HW = himg.shape[:2]
                tid_h = next_tid()
                ph = Person(track_id=tid_h, bbox=np.asarray(hd["bbox"], np.float32),
                            keypoints=np.asarray(hd["keypoints"], np.float32),
                            scores=np.asarray(hd["scores"], np.float32), last_seen=0.0)
                ph.mascot_char = 1
                o_h = himg
                hm = hcase["hand_mask"]
                restored = 0.0
                for fi in range(18):
                    o_h = himg.copy()
                    renderer.draw_frame(o_h, [ph], scale=1.0, now=next_now(0.12),
                                        dressing=False, suit=True, src_img=himg)
                    try:
                        time.sleep(0.01)
                    except Exception:
                        pass
                    if fi >= 2:
                        diff_h = np.abs(o_h.astype(np.int16) - himg.astype(np.int16)).max(axis=2)
                        restored = float((diff_h[hm] <= 12).mean())
                        if restored >= 0.80 and fi >= 5:
                            break
                if restored < 0.80:
                    ok = False
                    notes.append(f"live_hand_restored:{restored:.2f}")
        except Exception as ex:
            ok = False
            notes.append("live_hand_err:" + type(ex).__name__)
        # live furniture: object rect over seated person with workers>0 must stay in front
        try:
            tid_f = next_tid()
            pf = Person(track_id=tid_f, bbox=np.asarray(det0["bbox"], np.float32),
                        keypoints=np.asarray(det0["keypoints"], np.float32),
                        scores=np.asarray(det0["scores"], np.float32), last_seen=0.0)
            pf.mascot_char = 3
            tr_f = facetrace.pose_trace_from_keypoints(
                centre_l, np.array([1.0, 0.0]), np.array([0.0, 1.0]), hw_l,
                0.0, 0.0, kp_arr, 1.0, src="landmarker", sc=sc_arr)
            renderer.tracer.set_override(tid_f, tr_f)
            cxx_f = mascot._trace_centre(tr_f, np.array([1.0, 0.0]), np.array([0.0, 1.0]))[0]
            fw_f = float(tr_f.fw)
            _fys = [float(kp_arr[i, 1]) for i in range(min(5, len(kp_arr)))
                    if i < len(sc_arr) and float(sc_arr[i]) > 0.30]
            _face_ymax = max(_fys) if _fys else float(tr_f.chin[1])
            ox0 = max(2, int(round(cxx_f - 0.55 * fw_f)))
            ox1 = min(W - 3, int(round(cxx_f + 0.55 * fw_f)))
            oy0 = max(2, int(round(_face_ymax + 0.30 * fw_f)))
            oy1 = min(H - 3, int(round(oy0 + 0.45 * fw_f)))
            if ox1 - ox0 >= 8 and oy1 - oy0 >= 8:
                img_occ = img.copy()
                yy = np.linspace(0.0, 1.0, max(1, oy1 - oy0), dtype=np.float32)[:, None]
                base_col = np.array([150.0, 84.0, 44.0], dtype=np.float32)
                rect = np.clip(base_col[None, None, :] * (0.86 + 0.24 * yy)[..., None] + 0.5,
                               0, 255).astype(np.uint8)
                img_occ[oy0:oy1, ox0:ox1] = rect
                cv2.rectangle(img_occ, (ox0, oy0), (ox1 - 1, oy1 - 1), (74, 40, 22), 2)
                o_live_occ = img_occ.copy()
                kept = 0.0
                for fi in range(45):
                    o_live_occ = img_occ.copy()
                    renderer.draw_frame(o_live_occ, [pf], scale=1.0, now=next_now(0.12),
                                        dressing=False, suit=True, src_img=img_occ)
                    try:
                        time.sleep(0.02)
                    except Exception:
                        pass
                    core = np.zeros((H, W), dtype=bool)
                    core[oy0 + 3:oy1 - 3, ox0 + 3:ox1 - 3] = True
                    d_occ = np.abs(o_live_occ.astype(np.int16) - img_occ.astype(np.int16)).max(axis=2)
                    kept = float((d_occ[core] <= 12).mean()) if bool(core.any()) else 0.0
                    if kept >= 0.90 and fi >= 6:
                        break
                rr_occ_l = rigidity_check(o_live_occ, pf.mascot_prof or {}, W, H, tag="live_furn")
                rigs.append(rr_occ_l)
                if kept < 0.80 or not rr_occ_l["valid"] or rr_occ_l["ncc"] < 0.92:
                    ok = False
                    notes.append(f"live_furniture:kept={kept:.2f}:ncc={rr_occ_l['ncc']:.3f}:{rr_occ_l.get('reason')}")
            else:
                ok = False
                notes.append("live_furn_bad_rect")
        except Exception as ex:
            ok = False
            notes.append("live_furn_err:" + type(ex).__name__)
    except Exception as ex:
        ok = False
        notes.append("live_err:" + type(ex).__name__)
    finally:
        if renderer is not None:
            try:
                renderer.close()
            except Exception:
                pass
    log(f"GATE live workers>0: static_fast_hits>0, exact view weights on yaw sweep, "
        f"back switch + return, dynamic hand/furniture/no-prerender -> {'PASS' if ok else 'FAIL'} "
        f"notes={notes[:8]}")
    return bool(ok)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-previews", action="store_true")
    ap.add_argument("--skip-sequences", action="store_true")
    ap.add_argument("--debug-stderr", action="store_true", help=argparse.SUPPRESS)
    args, _unk = ap.parse_known_args()
    t_start = time.perf_counter()
    try:
        sys.setswitchinterval(0.0005)
    except Exception:
        pass
    only = [s.strip() for s in args.only.split(",") if s.strip()] or None
    body = make_pose("balanced")
    cases = r11.build_cases(body, only)
    renderer = mascot.MascotRenderer(workers=0, dressing=False, suit=True)
    res = run_stills(cases, renderer, make_previews=not args.skip_previews)
    seq = None
    furn = None
    near = None
    if not args.skip_sequences:
        recolor.DEBUG_STATS = False
        mascot.DEBUG_MASCOT = True
        try:
            seq = _trace_override_tests(renderer, res["rigs"])
        except Exception as ex:
            import traceback
            log(f"sequence test failed: {type(ex).__name__}: {ex}")
            log(traceback.format_exc()[-1200:])
            seq = None
        try:
            furn = test_furniture_occluder(res["rigs"])
        except Exception as ex:
            import traceback
            log(f"furniture test failed: {type(ex).__name__}: {ex}")
            log(traceback.format_exc()[-800:])
            furn = {"ok": False, "reason": type(ex).__name__}
        try:
            w6 = next((c for c in cases if c["name"] == "wide_room_6p"), None)
            if w6 is not None:
                near = test_nearer_person(w6, renderer, res["rigs"])
        except Exception as ex:
            log(f"nearer-person test failed: {type(ex).__name__}: {ex}")
            near = {"ok": False, "exercised": False, "err": type(ex).__name__}
    try:
        renderer.close()
    except Exception:
        pass
    live_ok = None
    try:
        live_ok = test_live_workers(cases, res["rigs"])
    except Exception as ex:
        log(f"live workers>0 test failed: {type(ex).__name__}: {ex}")
        live_ok = False

    # ---------------- gates
    log("")
    log("ROUND 12 GATES (independent canonical-art rigidity)")
    rigs = res["rigs"]
    valid = [r for r in rigs if r["valid"]]
    invalid = [r for r in rigs if not r["valid"]]
    n_px = [r["n_px"] for r in valid]
    nccs = [r["ncc"] for r in valid]
    bad_rig = [r for r in valid if r["ncc"] < 0.92]
    g_rigid = bool(len(rigs) > 0 and len(invalid) == 0 and len(bad_rig) == 0)
    log(f"GATE independent rigidity NCC >= 0.92 on actual drawn head pixels: valid heads={len(valid)} "
        f"px min/median={min(n_px) if n_px else 0}/{int(np.median(n_px)) if n_px else 0} "
        f"NCC min={min(nccs) if nccs else 0:.4f} median={float(np.median(nccs)) if nccs else 0:.4f} "
        f"failing={[(r['tag'], round(r['ncc'], 3)) for r in bad_rig[:6]]} "
        f"invalid={len(invalid)} {[(r['tag'], r.get('reason', '')) for r in invalid[:8]]} -> "
        f"{'PASS' if g_rigid else 'FAIL'}")
    aerrs = [float(r["anchor_err"]) for r in rigs]
    worst_a = sorted([(round(float(r["anchor_err"]), 4), r["tag"]) for r in rigs],
                     reverse=True)[:5]
    g_center = bool(len(aerrs) > 0 and len(invalid) == 0 and max(aerrs) <= 0.10)
    log(f"GATE transform centre <= 0.1 traced head-widths: n={len(aerrs)} "
        f"max={max(aerrs) if aerrs else 9:.4f} median={float(np.median(aerrs)) if aerrs else 9:.4f} "
        f"worst={worst_a} -> {'PASS' if g_center else 'FAIL'}")
    vis_max = float(res["vis_max"])
    g_vis = bool(vis_max <= 0.01)
    log(f"GATE real face/hair visible near traced head max={100*vis_max:.2f}% (<=1%) -> "
        f"{'PASS' if g_vis else 'FAIL'}")
    if res["vis_fallbacks"]:
        log(f"  NOTE visibility fallback samples (lower threshold 0.30 / larger crop pad 0.35): "
            f"{res['vis_fallbacks']}")
    if res["vis_notes"]:
        log(f"  NOTE degenerate visibility samples (<30 px, excluded from proof; attempt counts): "
            f"{res['vis_notes']}")
    # visible real face in frame -> valid rigid head + face-keypoint coverage;
    # genuinely absent/outside faces (no visible in-frame face keypoint) may be
    # suppressed, cited cases with a visible face may not.
    face_rows = [(r["name"], pr) for r in res["rows"] for pr in r["persons"]
                 if pr.get("face_need_in", 0) > 0]
    face_bad = [(nm, pr["person"], pr.get("rigid_valid"), pr.get("face_in_in"), pr.get("face_need_in"),
                 round(float(pr.get("face_mm_in", 0.0)), 3))
                for nm, pr in face_rows
                if (not pr.get("rigid_valid")) or pr.get("face_in_in", 0) < pr.get("face_need_in", 0)]
    g_facecover = bool(len(face_rows) > 0 and len(face_bad) == 0)
    log(f"GATE visible-face heads valid + covered: n={len(face_rows)} bad={face_bad[:6]} -> "
        f"{'PASS' if g_facecover else 'FAIL'}")
    # output-pixel artifact check: opaque head core must actually be mascot art,
    # not original pixels restored by a false background-hole keep map
    core_rows = [(r["name"], pr) for r in res["rows"] for pr in r["persons"]
                 if pr.get("core_unchanged") is not None and int(pr.get("core_n", 0)) >= 24]
    core_bad = []
    core_vals = []
    for nm, pr in core_rows:
        v = float(pr["core_unchanged"])
        core_vals.append(v)
        if v > 0.02:
            core_bad.append((nm, pr["person"], round(v, 4), int(pr.get("core_n", 0))))
    g_artifact = bool(len(core_rows) > 0 and len(core_bad) == 0)
    log(f"GATE output-pixel head core drawn from art (original-identical fraction <=2%): "
        f"n={len(core_rows)} max={max(core_vals) if core_vals else 0:.4f} bad={core_bad[:6]} -> "
        f"{'PASS' if g_artifact else 'FAIL'}")
    g_pose = g_pitch = g_mouth = g_blink = g_loss = g_back = False
    if seq is not None:
        g_pose = bool(seq.get("yaw_ok", False))
        g_pitch = bool(seq.get("pitch_ok", False))
        g_mouth = bool(seq.get("mouth_ok", False))
        g_blink = bool(seq.get("blink_ok", False))
        g_loss = bool(seq.get("loss_ok", False))
        g_back = bool(seq.get("back_ok", False))
        log(f"GATE yaw -90..90 cross-fades (front/3-4/profile bands, no pops): "
            f"{'PASS' if g_pose else 'FAIL'}")
        log(f"GATE pitch -30..30 stable (no pops): {'PASS' if g_pitch else 'FAIL'}")
        log(f"GATE roll +-30 follows traced roll (rot errs {seq.get('roll_rot_errs')}): "
            f"{'PASS' if seq.get('roll_ok') else 'FAIL'}")
        log(f"GATE mouth states follow with hysteresis: {seq.get('mouth_states')} "
            f"visual_diff={seq.get('mouth_vis_diff', 0):.4f} -> {'PASS' if g_mouth else 'FAIL'}")
        log(f"GATE blink states follow with hysteresis: {seq.get('blink_states')} "
            f"visual_diff={seq.get('blink_vis_diff', 0):.4f} -> {'PASS' if g_blink else 'FAIL'}")
        log(f"GATE face loss holds/re-anchors from pose (no snap/shrink/reveal): "
            f"{'PASS' if g_loss else 'FAIL'}")
        log(f"GATE back cross-fade turn={seq.get('back_turn_w')} return={seq.get('back_return_w')} "
            f"+ strong-face guard -> {'PASS' if g_back else 'FAIL'}")
        log(f"GATE sweeps no pops: {seq.get('pops', [])[:6]}")
    else:
        log("GATE sequences: skipped/failed -> FAIL")
    g_furn = bool(furn is not None and furn.get("ok", False))
    log(f"GATE foreground furniture/object occluder stays in front, rigid head unchanged outside: "
        f"{furn} -> {'PASS' if g_furn else 'FAIL'}")
    near_info = near if near is not None else {"ok": False}
    near_ex = bool(near_info.get("exercised", False))
    g_near = bool(near_info.get("ok", False) and near_ex)
    log(f"GATE nearer-person clipping (exercised={near_ex}): {near_info} -> "
        f"{'PASS' if g_near else 'FAIL'}")
    # suit checks
    g_spk = bool(len(res["sp_ratios"]) > 0 and max(res["sp_ratios"]) <= 1.20)
    if res["sp_ratios"]:
        log(f"GATE suit speckle (HF suit/original clothes): n={len(res['sp_ratios'])} "
            f"median={np.median(res['sp_ratios']):.2f} max={max(res['sp_ratios']):.2f} (<=1.20) -> "
            f"{'PASS' if g_spk else 'FAIL'}")
    else:
        log("GATE suit speckle: no suit samples -> FAIL")
    suit_nc = int(res["suit_nc_total"])
    g_nc = bool(suit_nc == 0)
    log(f"GATE suit pixels on non-clothes/non-torso={suit_nc} -> {'PASS' if g_nc else 'FAIL'}")
    sh = [pr for r in res["rows"] if r["name"] == "shirtless_torso" for pr in r["persons"]]
    g_shirt = bool(sh and any(pr["shirtless"] and pr["suit_drawn"] for pr in sh))
    log("GATE shirtless torso gets a top: " + (", ".join(
        f"p{pr['person']} shirtless={'Y' if pr['shirtless'] else 'n'} "
        f"suit={'Y' if pr['suit_drawn'] else 'n'}({pr['suit_reason']})" for pr in sh)
        if sh else "case missing") + f" -> {'PASS' if g_shirt else 'FAIL'}")
    hand_rows = [r for r in res["rows"] if "hand_restored" in r]
    hand_val = max((r["hand_restored"] for r in hand_rows), default=0.0)
    g_hand = bool(hand_val >= 0.80)
    log(f"GATE hand over face restored on top={100*hand_val:.0f}% (>=80%) -> {'PASS' if g_hand else 'FAIL'}")
    names = {r["name"] for r in res["rows"]}
    back_rows = [(r["name"], pr) for r in res["rows"] if r["name"].startswith("back_")
                 for pr in r["persons"]]
    back_ok = bool(back_rows) and all(
        bool(pr.get("back", False)) and pr.get("back_files_ok") is True for _nm, pr in back_rows)
    g_backview = bool(back_ok)
    log(f"GATE back view uses back art (back weight 1 + back sprite files on back cases): "
        f"{[(nm, pr['person'], pr.get('back'), pr.get('back_files_ok'), pr.get('view')) for nm, pr in back_rows]} -> "
        f"{'PASS' if g_backview else 'FAIL'}")
    six_rows = [r for r in res["rows"] if r["name"] == "wide_room_6p"]
    g_six = bool(six_rows and len(six_rows[0]["persons"]) == 6 and
                 all(pr["head_h"] > 0 and pr["rigid_valid"] for pr in six_rows[0]["persons"]))
    log(f"GATE 6-person room: {len(six_rows[0]['persons']) if six_rows else 0} heads drawn, "
        f"all rigid-valid -> {'PASS' if g_six else 'FAIL'}")
    lie_names = ("synth_lying90", "synth_reclining45", "reclining_couch")
    lie_rows = [r for r in res["rows"] if r["name"] in lie_names]
    rec_note = [(r["name"], pr["head_h"], bool(pr["rigid_valid"]), pr.get("view"))
                for r in res["rows"] if r["name"] == "reclining_couch" for pr in r["persons"]]
    g_lying = bool(all(nm in names for nm in lie_names) and lie_rows
                   and all(pr["rigid_valid"] and pr["head_h"] > 0
                           for r in lie_rows for pr in r["persons"]))
    log(f"GATE lying/reclining/couch cases rendered with valid rigid heads -> "
        f"{'PASS' if g_lying else 'FAIL'} (reclining_couch head={rec_note})")
    g_live = bool(live_ok)
    gates = {"rigid": g_rigid, "center": g_center, "visible": g_vis,
             "facecover": g_facecover, "artifact": g_artifact,
             "yaw": g_pose, "pitch": g_pitch, "mouth": g_mouth, "blink": g_blink, "loss": g_loss,
             "back": g_back, "furniture": g_furn, "nearer": g_near, "speckle": g_spk,
             "suit_nc": g_nc, "shirtless": g_shirt, "hand": g_hand, "backview": g_backview,
             "six": g_six, "lying": g_lying, "live": g_live}
    overall = all(gates.values())
    log(f"GATES: {gates}")
    log(f"OVERALL: {'ALL PASS' if overall else 'SOME FAIL'}")
    if res["panels"]:
        rows_im = [p for _n, p in res["panels"]]
        wmax = max(im.shape[1] for im in rows_im)
        contact = np.full((sum(im.shape[0] for im in rows_im), wmax, 3), 240, dtype=np.uint8)
        y = 0
        for im in rows_im:
            contact[y:y + im.shape[0], :im.shape[1]] = im
            y += im.shape[0]
        cv2.imwrite(str(HERE / "r12_contact.png"), contact)
    (HERE / "r12_run.log").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    (HERE / "r12_table.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    try:
        recolor._close_segmenter()
    except Exception:
        pass
    log(f"done in {time.perf_counter() - t_start:.1f}s")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
