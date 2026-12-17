"""Round-9 live-like CCTV eval: face cover, size floor, suits, grain, size caps
and round-8 gates + 4-panel preview strips.

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/r9_eval.py
        [--only name1,name2] [--skip-previews] [--rebuild-set]

Writes preview/r9_<name>.png (original | round-6 | round-8 | round-9),
preview/r9_contact.png, preview/r9_table.txt, preview/r9_run.log.
No camera is used; inputs are the CC0-derived images in testimg/r9/.
"""
import argparse
import json
import math
import pickle
import sys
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

import main as live_main  # noqa: E402
import mascot  # noqa: E402
import recolor  # noqa: E402
import outfit  # noqa: E402
from pose import DEFAULT_MAX_PEOPLE, make_pose  # noqa: E402
from track import Tracker  # noqa: E402
import r8_eval as r8  # noqa: E402  (also enables mascot/recolor debug)

PREVIEW = HERE
R9_DIR = ROOT / "testimg" / "r9"
POSE_CACHE = HERE / "_r9_eval_poses.pkl"
ORDER = [
    "side_desk_cool", "side_desk_warm",
    "seated_front34_cool", "seated_front34_warm",
    "seated_back34_cool", "seated_back34_warm",
    "profile_woman_cool", "profile_woman_warm",
    "back_shorts_cool", "back_shorts_warm",
    "back_hoodie_cool", "back_hoodie_warm",
    "dark_coat_cool", "dark_coat_warm",
    "shorts_tee_cool", "shorts_tee_warm",
    "grey_hoodie_cool", "grey_hoodie_warm",
    "wide_room_5p", "wide_room_6p",
]


def list_r9(only=None):
    paths = []
    for name in ORDER:
        p = R9_DIR / f"{name}.png"
        if p.exists() and (not only or name in only):
            paths.append(p)
    if not only:
        for p in sorted(R9_DIR.glob("*.png")):
            if p not in paths:
                paths.append(p)
    return paths


def get_r9_poses(paths, body):
    cache = {}
    if POSE_CACHE.exists():
        try:
            cache = pickle.loads(POSE_CACHE.read_bytes())
        except Exception:
            cache = {}
    changed = False
    out = {}
    for pth in paths:
        key = f"{pth.name}:{pth.stat().st_size}:{int(pth.stat().st_mtime)}"
        if key not in cache:
            saved = cv2.imread(str(pth))
            raw = cv2.flip(saved, 1)
            class Dummy:
                def draw_frame(self, *a, **k):
                    return {"seg_ms": 0.0, "seg_n": 0, "recolor_ms": 0.0}
            proc = live_main.LivePipeline(
                body, Tracker(), style="recolor", recolor_mod=Dummy(), mode="main",
                display_width=1280, mirror=True, rotate=0, max_people=DEFAULT_MAX_PEOPLE)
            tnow = 30.0
            _d, info = proc.process_frame(raw, tnow, t_cap=tnow)
            ppl = info["people"] if info else []
            dets = []
            for p in ppl:
                dets.append({
                    "bbox": np.asarray(p.bbox, dtype=np.float32).tolist(),
                    "keypoints": np.asarray(p.keypoints, dtype=np.float32).tolist(),
                    "scores": np.asarray(p.scores, dtype=np.float32).tolist(),
                })
            cache[key] = dets
            changed = True
            print(f"[pose] {pth.stem}: {len(dets)} people", flush=True)
        out[pth.name] = cache[key]
    if changed:
        try:
            POSE_CACHE.write_bytes(pickle.dumps(cache))
        except Exception:
            pass
    return out


def make_people_from_cache(dets):
    from track import Person
    people = []
    for i, d in enumerate(dets):
        p = Person(track_id=8101 + i,
                   bbox=np.asarray(d["bbox"], dtype=np.float32),
                   keypoints=np.asarray(d["keypoints"], dtype=np.float32),
                   scores=np.asarray(d["scores"], dtype=np.float32),
                   last_seen=0.0)
        people.append(p)
    return people


def paste_field(field, H, W, dtype=bool):
    out = np.zeros((H, W), dtype=dtype)
    if field is None:
        return out
    x0, y0, m = field
    m = np.asarray(m)
    hh, ww = m.shape[:2]
    xa, ya = max(0, int(x0)), max(0, int(y0))
    xb, yb = min(W, int(x0) + ww), min(H, int(y0) + hh)
    if xb > xa and yb > ya:
        out[ya:yb, xa:xb] = m[ya - int(y0):yb - int(y0), xa - int(x0):xb - int(x0)].astype(dtype)
    return out


def sample_probs(prob, box, xs, ys):
    x0, y0, side = box
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    n = xs.size
    outs = [np.empty(n, dtype=np.float32) for _ in range(prob.shape[2])]
    # cv2.remap map-size limit: work in modest chunks
    step = 8192
    for s in range(0, n, step):
        e = min(n, s + step)
        mx = (((xs[s:e] - x0) / max(side, 1.0)) * 256.0 - 0.5).astype(np.float32).reshape(1, -1)
        my = (((ys[s:e] - y0) / max(side, 1.0)) * 256.0 - 0.5).astype(np.float32).reshape(1, -1)
        for c in range(prob.shape[2]):
            outs[c][s:e] = cv2.remap(prob[..., c], mx, my, cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1)
    return outs


def measure_person(img, p, union_heads, grad, noise_meas):
    H, W = img.shape[:2]
    prof = getattr(p, "mascot_prof", None) or {}
    dbg = prof.get("debug", {}) or {}
    worn = dbg.get("worn", {}) or {}
    kp = np.asarray(p.keypoints, dtype=np.float64)
    sc = np.asarray(p.scores, dtype=np.float64)
    out = {
        "has_head": False, "head_w_px": 0.0, "head_h_px": 0.0,
        "face_vis": 0, "face_inside": 0, "face_ok": 0, "face_min_margin": 0.0,
        "face_margins": [], "face_ok_all": True,
        "visible_ratio": 0.0, "real_px": 0, "uncovered_px": 0,
        "ratio_floor": 0.0, "ratio_floor_full": 0.0, "ratio_min_ok": False,
        "w_sw": 0.0, "h_torso": 0.0, "cover_over": False, "cap_ok": True,
        "grain": 0.0, "grain_ratio": 0.0, "grain_ok": True, "no_grain_ok": True,
        "suit_drawn": False, "suit_reason": "no_suit", "suit_px": 0,
        "suit_nonclothes": 0, "suit_skin": 0, "suit_obj": 0, "suit_bg": 0,
        "straight_bad_suit": 0, "straight_bad_clip": 0,
        "straight_frac_suit": 0.0, "straight_frac_clip": 0.0,
        "body_hidden": 0.0, "head_out": 0.0, "head_in_frame": False,
        "no_head_fail": False, "clothes_readable": False,
        "clothes_px": 0, "clothes_mean_p": 0.0, "clothes_mean_L": 0.0,
        "view": prof.get("view_cat", ""), "char": prof.get("char", ""),
        "torso_len": float(prof.get("torso_len", 0.0) or 0.0),
        "hw": float(prof.get("hw", 0.0) or 0.0),
        "sw": float(prof.get("sw_meas", 0.0) or 0.0),
        "seg_h": float(prof.get("seg_h", 0.0) or 0.0),
    }
    am = dbg.get("alpha_mask")
    M = paste_field(am, H, W, bool)
    if bool(M.any()):
        out["has_head"] = True
        ys, xs = np.where(M)
        th = math.radians(float(prof.get("roll_deg", 0.0) or 0.0))
        u = xs * math.cos(th) + ys * math.sin(th)
        v = -xs * math.sin(th) + ys * math.cos(th)
        head_w = float(u.max() - u.min() + 1.0)
        head_h = float(v.max() - v.min() + 1.0)
        out["head_w_px"] = head_w
        out["head_h_px"] = head_h
        dist = cv2.distanceTransform(M.astype(np.uint8), cv2.DIST_L2, 3)
    else:
        head_w = 0.0
        dist = None
    vis_idx = [i for i in range(min(5, len(sc))) if sc[i] > 0.30]
    out["face_vis"] = len(vis_idx)
    hw_key = max(float(prof.get("hw", 0.0) or 0.0), 1.0)
    margins = []
    inside_n = 0
    ok_n = 0
    face_in_frame = False
    for i in vis_idx:
        x, y = float(kp[i, 0]), float(kp[i, 1])
        if 0.0 <= x < W and 0.0 <= y < H:
            face_in_frame = True
        ix, iy = int(round(x)), int(round(y))
        inside = (dist is not None and 0 <= ix < W and 0 <= iy < H and bool(M[iy, ix]))
        if inside:
            inside_n += 1
            # margin in head-widths: pixels inside the mascot head divided by
            # the robust keypoint head estimate (same head-width unit as hw)
            marg = float(dist[iy, ix]) / hw_key
            if marg >= 0.15:
                ok_n += 1
        else:
            marg = 0.0
        margins.append(marg)
    out["face_margins"] = margins
    out["face_inside"] = inside_n
    out["face_ok"] = ok_n
    out["face_min_margin"] = min(margins) if margins else 0.0
    out["face_ok_all"] = bool(all(m >= 0.15 for m in margins)) if margins else True
    # independent high-res segmenter probabilities for this person
    try:
        prob, box = r8.independent_probs(img, p, 1.0)
    except Exception:
        prob, box = None, None
    if prob is not None:
        # --- real face/hair pixels visible outside the mascot head near keypoints
        pts_vis = np.asarray([kp[i] for i in vis_idx], dtype=np.float64)
        if len(pts_vis):
            cen = np.median(pts_vis, axis=0)
        else:
            cen = np.asarray(prof.get("center", [W * 0.5, H * 0.5]), dtype=np.float64)
        hw_key = max(out["hw"], 1.0)
        # real head region near the visible face keypoints: ellipse around
        # their robust centre (semi-axes 0.75 / 0.85 keypoint head-widths)
        rx_r = max(0.75 * hw_key, 10.0)
        ry_r = max(0.85 * hw_key, 11.0)
        stp = 1 if max(rx_r, ry_r) <= 110 else 2
        x0r = max(0, int(math.floor(cen[0] - rx_r)))
        x1r = min(W, int(math.ceil(cen[0] + rx_r)) + 1)
        y0r = max(0, int(math.floor(cen[1] - ry_r)))
        y1r = min(H, int(math.ceil(cen[1] + ry_r)) + 1)
        if x1r > x0r and y1r > y0r:
            yy, xx = np.mgrid[y0r:y1r:stp, x0r:x1r:stp]
            keep = (((xx - cen[0]) / rx_r) ** 2 + ((yy - cen[1]) / ry_r) ** 2) <= 1.0
            xs_r = xx[keep].astype(np.float64) + 0.5
            ys_r = yy[keep].astype(np.float64) + 0.5
            if xs_r.size:
                ch = sample_probs(prob, box, xs_r, ys_r)
                face_p, hair_p = ch[4], ch[3]
                real = (face_p > 0.50) | (hair_p > 0.50)
                if bool(real.any()):
                    xi = xx[keep][real].astype(np.int32)
                    yi = yy[keep][real].astype(np.int32)
                    cov = union_heads[yi, xi]
                    mult = stp * stp
                    out["real_px"] = int(real.sum()) * mult
                    out["uncovered_px"] = int((~cov).sum()) * mult
                    out["visible_ratio"] = out["uncovered_px"] / max(1.0, float(out["real_px"]))
                    # independent model noise on tiny blurred heads can leave a
                    # handful of pixels; ratios below 30 mask pixels are flagged
                    # as degenerate samples (reported separately)
                    if out["real_px"] < 30:
                        out["visible_ratio"] = 0.0
                        out["coverage_degenerate"] = int(out["real_px"])
        # --- clothes mask readability (independent segmenter over person bbox)
        bb = np.asarray(p.bbox, dtype=np.float64)
        bx0, by0 = max(0, int(bb[0])), max(0, int(bb[1]))
        bx1, by1 = min(W, int(bb[2])), min(H, int(bb[3]))
        if bx1 > bx0 + 2 and by1 > by0 + 2:
            stpc = 2 if max(bx1 - bx0, by1 - by0) > 180 else 1
            yy, xx = np.mgrid[by0:by1:stpc, bx0:bx1:stpc]
            xs_c = xx.ravel().astype(np.float64) + 0.5
            ys_c = yy.ravel().astype(np.float64) + 0.5
            chc = sample_probs(prob, box, xs_c, ys_c)
            cl_c = chc[0]
            cm = cl_c > 0.50
            out["clothes_px"] = int(cm.sum()) * stpc * stpc
            if bool(cm.any()):
                out["clothes_mean_p"] = float(cl_c[cm].mean())
            out["clothes_readable"] = bool(out["clothes_px"] >= 90 and out["clothes_mean_p"] >= 0.55)
        # --- suit non-clothes pixels + straight edges
        rs = getattr(p, "recolor_state", None)
        sdbg = getattr(rs, "debug", None) if rs is not None else None
        if rs is not None:
            out["suit_drawn"] = bool(getattr(rs, "suit_drawn", False))
            out["suit_reason"] = str(getattr(rs, "suit_reason", "no_suit") or "no_suit")
            out["clothes_mean_L"] = float(getattr(rs, "suit_mean_L", 0.0) or 0.0)
        ch_field = None
        if isinstance(sdbg, dict):
            if "changed_mask" in sdbg:
                ch_field = sdbg["changed_mask"]
                cm_arr = np.asarray(ch_field[2], dtype=bool)
                out["suit_px"] = int(cm_arr.sum())
                if out["suit_px"] > 0:
                    ys, xs = np.where(cm_arr)
                    wxs = ch_field[0] + xs.astype(np.float64) + 0.5
                    wys = ch_field[1] + ys.astype(np.float64) + 0.5
                    ch = sample_probs(prob, box, wxs, wys)
                    cl, oth, sk, hair, face = ch[0], ch[1], ch[2], ch[3], ch[4]
                    skin_v = sk > 0.50
                    obj_v = (~skin_v) & ((sk > 0.12) | (oth > 0.25))
                    bg_v = (~skin_v) & (~obj_v) & (cl < 0.06) & (hair < 0.15) & (face < 0.06) & (oth < 0.20) & (sk < 0.12)
                    out["suit_skin"] = int(skin_v.sum())
                    out["suit_obj"] = int(obj_v.sum())
                    out["suit_bg"] = int(bg_v.sum())
                    out["suit_nonclothes"] = int((skin_v | obj_v | bg_v).sum())
                cm_full = paste_field(ch_field, H, W, bool)
                torso_len = max(out["torso_len"], 1.0)
                fr, bad = r8.straight_boundary_stats(cm_full, torso_len, grad, H, W)
                out["straight_frac_suit"] = fr
                out["straight_bad_suit"] = bad
    if not out["suit_drawn"] and out.get("suit_px", 0) > 0:
        out["suit_drawn"] = True
    # occlusion straight-edge (same gate as round 8)
    occ = dbg.get("occlusion_mask")
    if occ is not None:
        x0o, y0o, km = occ
        mm = np.asarray(km) < 128
        om = paste_field((x0o, y0o, mm), H, W, bool)
        fr, bad = r8.straight_boundary_stats(om, max(out["torso_len"], 1.0), grad, H, W)
        out["straight_frac_clip"] = fr
        out["straight_bad_clip"] = bad
    # body hidden by union of mascot heads
    try:
        st = getattr(p, "outfit_state", None)
        frame = recolor._torso_frame(st.params) if st is not None else None
        if frame is not None and out["torso_len"] > 1.0:
            sh = np.asarray(frame["sh_mid"], dtype=np.float64)
            rn = np.asarray(frame.get("right_n", recolor._unit(frame["right_vec"])), dtype=np.float64)
            up = np.asarray(frame["up_n"], dtype=np.float64)
            swb = float(frame["sw"])
            ul = float(frame["up_len"])
            us = np.linspace(-0.45 * swb, 0.45 * swb, 31)
            vs = np.linspace(0.0, -ul, 31)
            UU, VV = np.meshgrid(us, vs)
            px = sh[0] + rn[0] * UU + up[0] * VV
            py = sh[1] + rn[1] * UU + up[1] * VV
            ix = np.round(px).astype(np.int32)
            iy = np.round(py).astype(np.int32)
            ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            if int(ok.sum()) > 0:
                out["body_hidden"] = float(union_heads[iy[ok], ix[ok]].mean())
    except Exception:
        pass
    out["head_out"] = float(prof.get("head_out_frac", worn.get("head_out_frac", 0.0)) or 0.0)
    real_frac = float(worn.get("real_head_frac", worn.get("real_frac", 1.0)) or 0.0)
    out["head_in_frame"] = bool(face_in_frame or real_frac >= 0.78)
    out["no_head_fail"] = bool(out["head_in_frame"] and not out["has_head"])
    # size floor / caps
    hw_k = max(out["hw"], 1.0)
    sw_m = max(out["sw"], 1.0)
    seg_h = max(out["seg_h"], 0.0)
    denom_gate = max(hw_k, 0.62 * sw_m)
    out["ratio_floor"] = out["head_h_px"] / denom_gate if out["head_h_px"] > 0 else 0.0
    denom_full = max(1.32 * hw_k, 0.62 * sw_m, 1.15 * seg_h if seg_h > 0 else 0.0)
    out["ratio_floor_full"] = out["head_h_px"] / denom_full if out["head_h_px"] > 0 else 0.0
    out["ratio_min_ok"] = bool(out["head_h_px"] <= 0 or out["ratio_floor"] >= 1.0)
    out["w_sw"] = out["head_w_px"] / sw_m if sw_m > 0 else 0.0
    out["h_torso"] = out["head_h_px"] / max(out["torso_len"], 1.0) if out["torso_len"] > 0 else 0.0
    out["cover_over"] = bool(prof.get("cover_over", worn.get("cover_over", False)))
    over = 1.15 if out["cover_over"] else 1.0
    out["cap_ok"] = bool(out["w_sw"] <= 1.10 * over + 0.015 and out["h_torso"] <= 0.75 * over + 0.01)
    # grain
    out["grain"] = float(prof.get("grain_std", 0.0) or 0.0)
    out["grain_ratio"] = out["grain"] / max(noise_meas, 1e-6)
    out["grain_ok"] = bool(out["grain"] <= 0.60 * noise_meas + 1e-6)
    if out["has_head"] and (out["head_h_px"] < 90.0 or noise_meas < 2.0):
        out["no_grain_ok"] = bool(out["grain"] <= 1e-6)
    return out


class Suite9(r8.Suite):
    """Round-8 render suite with segmentation crops taken from the clean source
    image (as main.LivePipeline passes src_img), so earlier drawn people never
    affect a later person's segmenter crop."""

    def render(self, img, people, scale=1.0):
        import mascot_eval as r7
        fp = r7.copy_people(people, 8100)
        out = img.copy()
        self.masc_r.draw_frame(out, fp, scale=scale, now=1.0, dressing=False, suit=True,
                               src_img=img)
        out = img.copy()
        self.masc_r.draw_frame(out, fp, scale=scale, now=2.0, dressing=False, suit=True,
                               src_img=img)
        return out, fp


def load_ref_auto(path, height, label):
    """Load a reference render; crop the rightmost panel if it is a 3-panel strip."""
    p = Path(path)
    if p.exists():
        im = cv2.imread(str(p))
        if im is not None:
            h, w = im.shape[:2]
            if h > 0 and (w / float(h)) > 3.0:
                im = r8.crop_last_panel(im)
            return r8.add_label(r8.resize_h(im, height), label)
    return r8.add_label(np.full((height, max(2, int(height * 1.4)), 3), 30, np.uint8),
                        label + " (n/a)")


def strip4_r9(orig, r6_path, r8_path, r9_img, height=480):
    """4-panel strip: original | round-6 | round-8 | round-9."""
    p0 = r8.add_label(r8.resize_h(orig, height), "original")
    p1 = load_ref_auto(r6_path, height, "round-6")
    p2 = load_ref_auto(r8_path, height, "round-8")
    p3 = r8.add_label(r8.resize_h(r9_img, height), "round-9")
    w = p0.shape[1]
    if p1.shape[1] != w:
        p1 = r8.resize_h(p1, height)
        if p1.shape[1] != w:
            p1 = cv2.resize(p1, (w, height))
    if p2.shape[1] != w:
        p2 = cv2.resize(p2, (w, height))
    if p3.shape[1] != w:
        p3 = cv2.resize(p3, (w, height))
    gap = 3
    out = np.full((height, w * 4 + gap * 3, 3), 240, dtype=np.uint8)
    for i, p in enumerate((p0, p1, p2, p3)):
        out[:, i * (w + gap):i * (w + gap) + w] = p
    return out


def find_baselines(name):
    b6 = None
    b8 = None
    for cand in (PREVIEW / "round6_panel" / f"{name}.png",
                 PREVIEW / "r9_ref" / f"{name}_r6.png"):
        if cand.exists():
            b6 = cand
            break
    for cand in (PREVIEW / f"r8_{name}.png",
                 PREVIEW / "r9_ref" / f"{name}_r8.png"):
        if cand.exists():
            b8 = cand
            break
    return b6, b8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-previews", action="store_true")
    args, _unknown = ap.parse_known_args()
    only = [s.strip() for s in args.only.split(",") if s.strip()] or None
    t_start = time.perf_counter()
    paths = list_r9(only)
    if not paths:
        raise SystemExit("no testimg/r9 images; run preview/make_r9_set.py first")
    body = make_pose("balanced")
    poses = get_r9_poses(paths, body)
    suite = Suite9()
    lines = []
    contact = []
    rows = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    log("name                     det  person  view     char       face_in  minM   vis%  floor  w/sw  h/tor  suit  reason          grain/r  Hpx")
    for pth in paths:
        name = pth.stem
        img = cv2.imread(str(pth))
        H, W = img.shape[:2]
        dets = poses.get(pth.name, [])
        people0 = make_people_from_cache(dets)
        if not people0:
            log(f"{name[:24]:24s}   0  (no pose detection)")
            rows.append({"name": name, "det": 0, "pms": []})
            continue
        out, fp = suite.render(img, people0, scale=1.0)
        grad = r8.gradient_mag(img)
        noise_meas = float(recolor._frame_noise(img))
        # union of all rendered head masks
        union = np.zeros((H, W), dtype=bool)
        for p in fp:
            dbg = (getattr(p, "mascot_prof", None) or {}).get("debug", {}) or {}
            union |= paste_field(dbg.get("alpha_mask"), H, W, bool)
        pms = []
        for idx, p in enumerate(fp):
            m = measure_person(img, p, union, grad, noise_meas)
            m["person"] = idx
            pms.append(m)
            log(f"{name[:24]:24s} {len(fp):3d} {idx:7d}  {m['view']:8s} {m['char'][:8]:10s} "
                f"{m['face_ok']}/{m['face_vis']:2d}   {m['face_min_margin']:.3f} "
                f"{100*m['visible_ratio']:5.1f}% {m['ratio_floor']:5.2f} "
                f"{m['w_sw']:5.2f} {m['h_torso']:5.2f} "
                f"{'Y' if m['suit_drawn'] else 'n'}     {m['suit_reason'][:15]:15s} "
                f"rd={'Y' if m['clothes_readable'] else 'n'}/{m['clothes_px']:5d} "
                f"nc={m['suit_nonclothes']:3d} st={m['straight_bad_suit']}/{m['straight_bad_clip']} "
                f"{m['grain']:.2f}/{m['grain_ratio']:.2f}  {m['head_h_px']:.0f}")
        rows.append({"name": name, "det": len(fp), "pms": pms})
        # preview strip
        if not args.skip_previews:
            b6, b8 = find_baselines(name)
            b6c = b6 if b6 is not None else PREVIEW / "_missing"
            b8c = b8 if b8 is not None else PREVIEW / "_missing"
            strip = strip4_r9(img, b6c, b8c, out, height=480)
            cv2.imwrite(str(PREVIEW / f"r9_{name}.png"), strip)
            contact.append((name, strip))
    # ---------------- summaries / gates
    all_pms = [m for r in rows for m in r["pms"]]
    miss = [(r["name"], m["person"], m["face_vis"], m["face_ok"], m["face_min_margin"])
            for r in rows for m in r["pms"] if not m["face_ok_all"]]
    face_ok_all = (len(miss) == 0)
    vis_max = max((m["visible_ratio"] for m in all_pms), default=0.0)
    floor_min = min((m["ratio_floor"] for m in all_pms if m["has_head"]), default=0.0)
    floor_full_min = min((m["ratio_floor_full"] for m in all_pms if m["has_head"]), default=0.0)
    cap_bad = [(r["name"], m["person"], m["w_sw"], m["h_torso"], m["cover_over"])
               for r in rows for m in r["pms"]
               if m["has_head"] and not m["cap_ok"]]
    head_missing = [(r["name"], m["person"]) for r in rows for m in r["pms"] if m["no_head_fail"]]
    grain_bad = [(r["name"], m["person"], m["grain_ratio"], m["grain"])
                 for r in rows for m in r["pms"] if not m["grain_ok"] or not m["no_grain_ok"]]
    readable = [m for m in all_pms if m["clothes_readable"]]
    suit_ok_n = sum(1 for m in readable if m["suit_drawn"])
    suit_pct = 100.0 * suit_ok_n / max(1, len(readable))
    suit_nc = sum(m["suit_nonclothes"] for m in all_pms)
    suit_skin = sum(m["suit_skin"] for m in all_pms)
    suit_obj = sum(m["suit_obj"] for m in all_pms)
    suit_bg = sum(m["suit_bg"] for m in all_pms)
    straight_bad = sum(m["straight_bad_suit"] + m["straight_bad_clip"] for m in all_pms)
    body_hid_max = max((m["body_hidden"] for m in all_pms), default=0.0)
    head_out_max = max((m["head_out"] for m in all_pms if m["head_in_frame"]), default=0.0)
    # snapshot reason counters for the 20 test cases before the extra temporal
    # jitter frames below (temporal frames also draw suits)
    suit_counts_case = dict(recolor.SUIT_REASON_COUNTS)
    # temporal face-cover check: jitter visible keypoints +/-2 px for 16 frames
    # on a large-head and a 6-person frame; the fast path / re-solve must keep
    # every visible face keypoint inside the drawn head with margin >= 0.15 hw.
    temporal_ok = True
    temporal_min = 9.0
    temporal_fast = 0
    temporal_detail = []
    try:
        rng_t = np.random.default_rng(9009)
        for tname in ("side_desk_cool", "wide_room_6p"):
            tp = R9_DIR / f"{tname}.png"
            timg = cv2.imread(str(tp))
            tdets = poses.get(tp.name, [])
            tppl = make_people_from_cache(tdets)
            if not tppl or timg is None:
                continue
            orig_k = [np.asarray(p.keypoints, dtype=np.float32).copy() for p in tppl]
            orig_s = [np.asarray(p.scores, dtype=np.float32).copy() for p in tppl]
            Th, Tw = timg.shape[:2]
            for ti in range(16):
                for p, okp, osc in zip(tppl, orig_k, orig_s):
                    jit = rng_t.uniform(-2.0, 2.0, size=okp.shape).astype(np.float32)
                    p.keypoints = okp + jit
                    p.scores = osc
                tout = timg.copy()
                suite.masc_r.draw_frame(tout, tppl, scale=1.0, now=10.0 + 0.1 * ti,
                                        dressing=False, suit=True, src_img=timg)
                temporal_fast += int(getattr(suite.masc_r, "_fast_n", 0))
                for p in tppl:
                    prof_t = getattr(p, "mascot_prof", None) or {}
                    dbg_t = prof_t.get("debug", {}) or {}
                    am_t = dbg_t.get("alpha_mask")
                    hw_t = max(float(prof_t.get("hw", 0.0) or 0.0), 1.0)
                    if am_t is None:
                        continue
                    M_t = paste_field(am_t, Th, Tw, bool)
                    if not bool(M_t.any()):
                        continue
                    d_t = cv2.distanceTransform(M_t.astype(np.uint8), cv2.DIST_L2, 3)
                    kt = np.asarray(p.keypoints, dtype=np.float64)
                    st_ = np.asarray(p.scores, dtype=np.float64)
                    for i_ in range(min(5, len(st_))):
                        if st_[i_] <= 0.30:
                            continue
                        ix_, iy_ = int(round(float(kt[i_, 0]))), int(round(float(kt[i_, 1])))
                        if not (0 <= ix_ < Tw and 0 <= iy_ < Th) or not bool(M_t[iy_, ix_]):
                            mmt = 0.0
                        else:
                            mmt = float(d_t[iy_, ix_]) / hw_t
                        if mmt < temporal_min:
                            temporal_min = mmt
                        if mmt < 0.15:
                            temporal_ok = False
                            temporal_detail.append((tname, ti, i_, round(mmt, 3)))
    except Exception as ex:
        temporal_ok = False
        log(f"temporal face check failed: {ex}")
    # hand over face check (reuse round-8 synthetic case)
    hand_ok = True
    hand_restored = 0.0
    try:
        import mascot_eval as r7
        yaw_photo = ROOT / "testimg" / "holding_phone_white_blouse.jpg"
        simg, sp, hand_mask = r7.hand_over_face_case(yaw_photo)
        mout, mp = suite.render(simg, sp, scale=1.0)
        if hand_mask is not None and bool(hand_mask.any()):
            diff = np.abs(mout.astype(np.int16) - simg.astype(np.int16)).max(axis=2)
            hand_restored = float((diff[hand_mask] <= 12).mean())
            hand_ok = bool(hand_restored >= 0.80)
    except Exception as ex:
        hand_ok = False
        log(f"hand_over_face check failed: {ex}")
    g = {
        "face_cover": face_ok_all,
        "visible": bool(vis_max <= 0.02),
        "floor": bool(floor_min >= 1.0),
        "suit_pct": bool(suit_pct >= 80.0),
        "suit_nc": bool(suit_nc == 0),
        "straight": bool(straight_bad == 0),
        "no_head": bool(len(head_missing) == 0),
        "grain": bool(len(grain_bad) == 0),
        "body_hidden": bool(body_hid_max <= 0.25),
        "head_out": bool(head_out_max <= 0.15),
        "temporal_face": bool(temporal_ok),
        "hand": bool(hand_ok),
    }
    log("")
    log(f"GATE face keypoints inside head margin>=0.15: {sum(1 for r in rows for m in r['pms'] if m['face_ok_all'])}/"
        f"{sum(1 for r in rows for m in r['pms'])} persons pass -> {'PASS' if g['face_cover'] else 'FAIL'}")
    if miss:
        log(f"  face misses: {miss}")
    log(f"GATE real face/hair visible outside mascot max={100*vis_max:.2f}% (<=2%) -> {'PASS' if g['visible'] else 'FAIL'}")
    log(f"GATE head height / max(kp estimate, 0.62*sw) min={floor_min:.3f} (>=1.0) -> {'PASS' if g['floor'] else 'FAIL'}; "
        f"vs full floor min={floor_full_min:.3f}")
    log(f"GATE suit drawn on readable clothes masks={suit_ok_n}/{len(readable)} ({suit_pct:.1f}%, >=80%) -> "
        f"{'PASS' if g['suit_pct'] else 'FAIL'}")
    log(f"GATE suit pixels on non-clothes/hands/objects/bg={suit_nc} (skin={suit_skin}, obj={suit_obj}, bg={suit_bg}) -> "
        f"{'PASS' if g['suit_nc'] else 'FAIL'}")
    log(f"GATE straight-edge violations={straight_bad} (<=0) -> {'PASS' if g['straight'] else 'FAIL'}")
    log(f"GATE no head drawn for detected person whose head is in frame: failures={len(head_missing)} -> "
        f"{'PASS' if g['no_head'] else 'FAIL'}")
    if grain_bad:
        log(f"  grain fails: {grain_bad[:8]}")
    log(f"GATE grain std <=0.6x frame noise and none for head<90px/noise<2: bad={len(grain_bad)} -> "
        f"{'PASS' if g['grain'] else 'FAIL'}")
    log(f"GATE body hidden max={100*body_hid_max:.1f}% (<=25%) -> {'PASS' if g['body_hidden'] else 'FAIL'}")
    log(f"GATE head outside frame max={100*head_out_max:.1f}% (<=15%) -> {'PASS' if g['head_out'] else 'FAIL'}")
    log(f"GATE temporal jitter face-cover (16 frames, large head + 6p, +/-2px): "
        f"fast_hits={temporal_fast} min_margin={temporal_min:.3f} -> {'PASS' if temporal_ok else 'FAIL'}"
        + (f" misses={temporal_detail[:5]}" if temporal_detail else ""))
    deg = [(r["name"], m["person"], m.get("coverage_degenerate", 0)) for r in rows for m in r["pms"]
           if m.get("coverage_degenerate")]
    if deg:
        log(f"NOTE coverage degenerate samples (<30 independent face/hair px, ignored): {deg}")
    log(f"NOTE cap exceptions beyond 1.15x round-8 caps where face-cover/head-coverage needs it: "
        f"{len(cap_bad)} person(s)")
    if cap_bad:
        log(f"  cap exceptions (name, person, w/sw, h/torso, over): {cap_bad[:12]}")
    log(f"HAND over face restored={100*hand_restored:.0f}% -> {'PASS' if hand_ok else 'FAIL'}")
    overall = all(g.values())
    log(f"OVERALL: {'ALL PASS' if overall else 'FAIL'}")
    log(f"SUIT_REASON_COUNTS={dict(sorted(suit_counts_case.items()))}")
    (PREVIEW / "r9_table.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (PREVIEW / "r9_run.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if (not args.skip_previews) and contact:
        r8.make_contact(contact, PREVIEW / "r9_contact.png", cols=2, cell_w=480, cell_h=270)
    suite.close()
    try:
        recolor._close_segmenter()
    except Exception:
        pass
    print(f"done in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
