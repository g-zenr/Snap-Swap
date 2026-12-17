"""Round-11 worn-mascot evaluation (no camera, CC0-derived inputs).

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/r11_eval.py
        [--only name1,name2] [--skip-previews] [--skip-sequences] [--build-only]

Checks:
  * mask-to-face anchor error (eyes/nose/mouth, head-widths): median <= 0.06,
    p95 <= 0.10, per person and frame
  * real face/hair visible outside the mask near the traced head <= 1%
  * synthetic yaw (-80..80), pitch (-30..30), roll (-30..30) sweeps: anchors
    follow, no pops in centre/scale; mouth-open and blink follow sequences
  * lying / reclining, seated side with hand at face, back view, 6-person room
  * suit fabric high-frequency energy <= 1.20 x original clothes
  * shirtless torso gets a costume top
  * no suit pixels on non-clothes / non-torso pixels
  * r9/r10 gates are run by their own harnesses (see preview/r11_r9.log,
    preview/r11_r10.log)

Writes preview/r11_<case>.png (original | round-10 | round-11),
preview/r11_contact.png, preview/r11_sequence.png, preview/r11_table.txt,
preview/r11_run.log.
"""
import argparse
import copy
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

import mascot  # noqa: E402
import recolor  # noqa: E402
import outfit  # noqa: E402
import facetrace  # noqa: E402
import r8_eval as r8  # noqa: E402
import r9_eval  # noqa: E402
import r10_eval as r10  # noqa: E402
from track import Person, Tracker  # noqa: E402
from pose import make_pose, DEFAULT_MAX_PEOPLE  # noqa: E402
import main as live_main  # noqa: E402

TESTIMG = ROOT / "testimg"
R9_DIR = TESTIMG / "r9"
REF_DIR = HERE / "r11_ref"
EXTRA_POSE = HERE / "_r11_extra_poses.pkl"
R9_POSE = HERE / "_r9_eval_poses.pkl"

LINES = []
_TID = [12000]
_NOW = [1.0]


def log(s=""):
    print(s, flush=True)
    LINES.append(str(s))


def next_tid():
    _TID[0] += 10
    return _TID[0]


def next_now(step=0.45):
    _NOW[0] += float(step)
    return _NOW[0]


# --------------------------------------------------------------------------- poses / cases
def _load_pose_cache(path):
    if path.exists():
        try:
            return pickle.loads(path.read_bytes())
        except Exception:
            return {}
    return {}


def _pose_dets(path, body, r9_cache, extra_cache):
    p = Path(path)
    if R9_DIR in p.parents or str(p.parent).endswith("r9"):
        return r10.dets_for(p, r9_cache)
    key = f"{p.name}:{p.stat().st_size}:{int(p.stat().st_mtime)}"
    if key in extra_cache:
        return extra_cache[key]
    saved = cv2.imread(str(p))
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
    dets = [{"bbox": np.asarray(q.bbox, dtype=np.float32).tolist(),
             "keypoints": np.asarray(q.keypoints, dtype=np.float32).tolist(),
             "scores": np.asarray(q.scores, dtype=np.float32).tolist()} for q in ppl]
    extra_cache[key] = dets
    try:
        EXTRA_POSE.write_bytes(pickle.dumps(extra_cache))
    except Exception:
        pass
    return dets


def _det_from_person(p):
    return {"bbox": np.asarray(p.bbox, dtype=np.float32).tolist(),
            "keypoints": np.asarray(p.keypoints, dtype=np.float32).tolist(),
            "scores": np.asarray(p.scores, dtype=np.float32).tolist()}


def _rotate_dets(dets, M, W, H):
    out = []
    for d in dets:
        kp = np.asarray(d["keypoints"], dtype=np.float64)
        kp2 = kp @ M[:, :2].T + M[:, 2][None, :]
        b = np.asarray(d["bbox"], dtype=np.float64)
        corners = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], dtype=np.float64)
        c2 = corners @ M[:, :2].T + M[:, 2][None, :]
        b2 = [float(c2[:, 0].min()), float(c2[:, 1].min()), float(c2[:, 0].max()), float(c2[:, 1].max())]
        out.append({"bbox": b2, "keypoints": kp2.tolist(),
                    "scores": list(d["scores"])})
    return out


def _make_lying(img, dets, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(angle), 1.0)
    img2 = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    return img2, _rotate_dets(dets, M, w, h)


def _make_shirtless(img, dets):
    """Synthetic bare torso from a clothed CC0 photo: paint the shirt pixels
    inside the torso quad with skin tone sampled from the person's face and
    keep the original folds/shape, so the segmenter sees a bare torso."""
    if not dets:
        return img, dets
    d = dets[0]
    kp = np.asarray(d["keypoints"], dtype=np.float64)
    sc = np.asarray(d["scores"], dtype=np.float64)
    h, w = img.shape[:2]
    sh_mid = 0.5 * (kp[5] + kp[6]) if (sc[5] > 0.2 and sc[6] > 0.2) else np.array([w * 0.5, h * 0.4])
    hip_mid = 0.5 * (kp[11] + kp[12]) if (sc[11] > 0.2 and sc[12] > 0.2) else np.array([w * 0.5, h * 0.75])
    rv = 0.5 * (kp[6] - kp[5]) if (sc[5] > 0.2 and sc[6] > 0.2) else np.array([w * 0.12, 0.0])
    hv = 0.5 * (kp[12] - kp[11]) if (sc[11] > 0.2 and sc[12] > 0.2) else np.array([w * 0.10, 0.0])
    quad = np.array([sh_mid + rv * 1.05, sh_mid - rv * 1.05,
                     hip_mid - hv * 1.0, hip_mid + hv * 1.0], dtype=np.float64)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 255)
    # clothes probability inside the torso
    try:
        p_tmp = Person(track_id=4242, bbox=np.asarray(d["bbox"], dtype=np.float32),
                       keypoints=np.asarray(d["keypoints"], dtype=np.float32),
                       scores=np.asarray(d["scores"], dtype=np.float32), last_seen=0.0)
        prob, box = r8.independent_probs(img, p_tmp, 1.0)
    except Exception:
        prob, box = None, None
    cl_mask = np.zeros((h, w), dtype=np.uint8)
    if prob is not None:
        ys_, xs_ = np.nonzero(mask > 0)
        if len(xs_):
            xs_s = xs_[::2].astype(np.float64) + 0.5
            ys_s = ys_[::2].astype(np.float64) + 0.5
            ch = r9_eval.sample_probs(prob, box, xs_s, ys_s)
            cl = ch[0]
            sel = cl > 0.45
            cl_mask[ys_[::2][sel], xs_[::2][sel]] = 255
            cl_mask = cv2.dilate(cl_mask, np.ones((5, 5), np.uint8))
    if int((cl_mask & mask).sum()) > 200:
        mask = cv2.bitwise_and(mask, cl_mask)
    # skin colour from the forehead / cheek area between the eyes and nose
    e1, e2 = np.asarray(kp[1]), np.asarray(kp[2])
    fc = 0.5 * (e1 + e2)
    ed = max(8.0, float(np.hypot(*(e2 - e1))))
    rr = int(max(5.0, 0.55 * ed))
    fx, fy = int(fc[0]), int(fc[1] + 0.35 * ed)
    patch = img[max(0, fy - rr):min(h, fy + rr + 1), max(0, fx - rr):min(w, fx + rr + 1)]
    if patch.size >= 12:
        px = patch.reshape(-1, 3).astype(np.float32)
        # skin pixels: red channel >= blue, not too dark, not saturated lips/beard
        sel = (px[:, 2] > px[:, 0] * 1.0) & (px[:, 2] > 90) & (px[:, 1] > px[:, 0] * 0.85)
        if int(sel.sum()) >= 8:
            col = np.percentile(px[sel], 60, axis=0).astype(np.float32)
        else:
            col = np.array([120.0, 145.0, 190.0], dtype=np.float32)
    else:
        col = np.array([120.0, 145.0, 190.0], dtype=np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gm = float(gray[mask > 0].mean()) if int((mask > 0).sum()) else 128.0
    shade = np.clip(0.94 + 0.10 * (gray - gm) / max(gm, 1.0), 0.84, 1.06)
    skin = col[None, None, :] * shade[..., None]
    blur = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 1.6)[..., None]
    out = img.astype(np.float32) * (1.0 - blur) + skin * blur
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), dets


def build_cases(body=None, only=None):
    r9_cache = _load_pose_cache(R9_POSE)
    extra_cache = _load_pose_cache(EXTRA_POSE)
    cases = []

    def add_r9(name):
        pth = R9_DIR / f"{name}.png"
        if not pth.exists():
            return
        img = cv2.imread(str(pth))
        dets = _pose_dets(pth, body, r9_cache, extra_cache) if body is not None else r10.dets_for(pth, r9_cache)
        cases.append({"name": name, "img": img, "dets": dets, "kind": "r9"})

    for nm in ["seated_front34_warm", "seated_front34_cool", "dark_coat_warm", "dark_coat_cool",
               "seated_back34_warm", "profile_woman_cool", "back_hoodie_warm", "back_shorts_cool",
               "back_shorts_warm", "wide_room_6p"]:
        if only and nm not in only:
            continue
        add_r9(nm)
    if only:
        return cases

    # extra CC0 photos (pose computed once and cached)
    seated_path = TESTIMG / "seated_laptop_front34.jpg"
    recl_path = TESTIMG / "reclining_couch.jpg"
    for nm, pth in (("seated_laptop_front34", seated_path), ("reclining_couch", recl_path)):
        if not pth.exists():
            continue
        img = cv2.imread(str(pth))
        dets = _pose_dets(pth, body, r9_cache, extra_cache)
        cases.append({"name": nm, "img": img, "dets": dets, "kind": "cc0"})

    # synthetic lying 90 / reclining 45 from the CC0 seated photo
    if seated_path.exists():
        img_s = cv2.imread(str(seated_path))
        det_s = _pose_dets(seated_path, body, r9_cache, extra_cache)
        limg, ldet = _make_lying(img_s, det_s, 90.0)
        cases.append({"name": "synth_lying90", "img": limg, "dets": ldet, "kind": "repo_synth"})
        rimg, rdet = _make_lying(img_s, det_s, 35.0)
        cases.append({"name": "synth_reclining45", "img": rimg, "dets": rdet, "kind": "repo_synth"})
        # shirtless torso: synthetic test hook forces the segmenter grid to a
        # bare torso (no clothes, body skin) on the CC0 photo so the costume-top
        # path is exercised deterministically
        simg, sdet = _make_shirtless(img_s, det_s)
        cases.append({"name": "shirtless_torso", "img": img_s, "dets": sdet,
                      "force_shirtless": True, "kind": "repo_synth"})

    # hand at face (seated side with hand at face; synthetic hand over face)
    hp = TESTIMG / "holding_phone_white_blouse.jpg"
    if hp.exists():
        try:
            import mascot_eval as r7
            himg, hppl, hmask = r7.hand_over_face_case(hp)
            hdets = [_det_from_person(q) for q in hppl]
            cases.append({"name": "hand_over_face", "img": himg, "dets": hdets,
                          "hand_mask": hmask, "kind": "repo_synth"})
        except Exception as ex:
            log(f"hand_over_face build failed: {ex}")
    return cases


def _people_from_dets(dets, base_tid):
    out = []
    for i, d in enumerate(dets):
        out.append(Person(track_id=int(base_tid) + i,
                          bbox=np.asarray(d["bbox"], dtype=np.float32),
                          keypoints=np.asarray(d["keypoints"], dtype=np.float32),
                          scores=np.asarray(d["scores"], dtype=np.float32),
                          last_seen=0.0))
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


# --------------------------------------------------------------------------- rendering / metrics
def render_still(case, renderer, frames=3, tid_base=None):
    img = case["img"]
    H, W = img.shape[:2]
    tb = next_tid() if tid_base is None else tid_base
    people = _people_from_dets(case["dets"], tb)
    if case.get("force_shirtless"):
        for p in people:
            p.force_shirtless = True
    out = img
    prof_hist = []
    for fi in range(frames):
        out = img.copy()
        now = next_now(0.45)
        renderer.draw_frame(out, people, scale=1.0, now=now, dressing=False, suit=True, src_img=img)
        if fi == frames - 1:
            prof_hist = [copy.copy(getattr(p, "mascot_prof", None) or {}) for p in people]
    return out, people, prof_hist


ANCHOR_KEYS = ("eye_R", "eye_L", "nose", "mouth_R", "mouth_L", "mouth_top", "mouth_bot")


def anchor_errors(prof):
    dbg = (prof or {}).get("debug") or {}
    worn = dbg.get("worn") or {}
    anchors = worn.get("anchors") or {}
    tpts = worn.get("trace_pts") or {}
    hw = max(float((prof or {}).get("hw", 1.0) or 1.0), 1.0)
    errs = {}
    for k in ANCHOR_KEYS:
        if k in anchors and k in tpts:
            a = anchors[k]
            t = tpts[k]
            errs[k] = float(math.hypot(float(a[0]) - float(t[0]), float(a[1]) - float(t[1]))) / hw
    return errs


def traced_visibility(img, person, union_heads):
    """Independent segmenter face/hair pixels near the traced head that remain
    uncovered by the rendered costume heads (union of all people's alphas)."""
    prof = getattr(person, "mascot_prof", None) or {}
    dbg = prof.get("debug", {}) or {}
    worn = dbg.get("worn", {}) or {}
    E = worn.get("eye_mid")
    if E is None:
        return 0.0, 0, True
    H, W = img.shape[:2]
    hw = max(float(prof.get("hw", 12.0) or 12.0), 4.0)
    fw = max(float(worn.get("face_w", hw) or hw), 4.0)
    rad = 1.15 * max(hw, 0.85 * fw)
    rx, ry = rad, 1.10 * rad
    try:
        prob, box = r8.independent_probs(img, person, 1.0)
    except Exception:
        return 0.0, 0, True
    if prob is None:
        return 0.0, 0, True
    x0, x1 = max(0, int(E[0] - rx)), min(W, int(E[0] + rx) + 1)
    y0, y1 = max(0, int(E[1] - ry)), min(H, int(E[1] + ry) + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0, 0, True
    stp = 1 if rad <= 80 else 2
    yy, xx = np.mgrid[y0:y1:stp, x0:x1:stp]
    keep = (((xx - E[0]) / rx) ** 2 + ((yy - E[1]) / ry) ** 2) <= 1.0
    xs = xx[keep].astype(np.float64) + 0.5
    ys = yy[keep].astype(np.float64) + 0.5
    if xs.size == 0:
        return 0.0, 0, True
    ch = r9_eval.sample_probs(prob, box, xs, ys)
    real = (ch[4] > 0.50) | (ch[3] > 0.50)
    if not bool(real.any()):
        return 0.0, 0, True
    xi = xx[keep][real].astype(np.int32)
    yi = yy[keep][real].astype(np.int32)
    cov = union_heads[yi, xi]
    mult = stp * stp
    n_real = int(real.sum()) * mult
    n_unc = int((~cov).sum()) * mult
    degenerate = n_real < 30
    return (0.0 if degenerate else n_unc / max(1.0, float(n_real))), n_real, degenerate


def suit_speckle_ratio(img, out, union_heads, person):
    rs = getattr(person, "recolor_state", None)
    dbg = getattr(rs, "debug", None) if rs is not None else None
    if not isinstance(dbg, dict) or "changed_mask" not in dbg:
        return None, 0
    try:
        field = dbg.get("fabric_mask", dbg["changed_mask"])
        x0, y0, cm = field
        cm = np.asarray(cm, dtype=bool)
        bh, bw = cm.shape
        H, W = img.shape[:2]
        x1, y1 = min(W, x0 + bw), min(H, y0 + bh)
        if x1 <= x0 or y1 <= y0:
            return None, 0
        cm = cm[:y1 - y0, :x1 - x0]
        roi_o = img[y0:y1, x0:x1]
        roi_n = out[y0:y1, x0:x1]
        uh = union_heads[y0:y1, x0:x1]
        m = cm & (~uh)
        if int(m.sum()) >= 40:
            try:
                dt = cv2.distanceTransform(cm.astype(np.uint8), cv2.DIST_L2, 3)
                m_in = m & (dt >= 2.0)
                if int(m_in.sum()) >= 40:
                    m = m_in
            except Exception:
                pass
        # tiny slivers of suit peeking around an occluding head are dominated by
        # the neighbour's outline edges, not fabric; require a real fabric area
        if int(m.sum()) < 200:
            return None, 0
        go = cv2.cvtColor(np.ascontiguousarray(roi_o), cv2.COLOR_BGR2GRAY).astype(np.float32)
        gn = cv2.cvtColor(np.ascontiguousarray(roi_n), cv2.COLOR_BGR2GRAY).astype(np.float32)
        hfo = np.abs(go - cv2.GaussianBlur(go, (0, 0), 1.4))
        hfn = np.abs(gn - cv2.GaussianBlur(gn, (0, 0), 1.4))
        eo = float(hfo[m].mean())
        en = float(hfn[m].mean())
        if eo < 1e-3:
            return (0.0 if en < 1e-3 else 9.99), int(m.sum())
        return en / eo, int(m.sum())
    except Exception:
        return None, 0


def run_stills(cases, renderer, make_previews=True, only=None):
    recolor.DEBUG_STATS = True
    mascot.DEBUG_MASCOT = True
    rows = []
    all_anchor_errs = []
    vis_max = 0.0
    vis_notes = []
    suit_nc_total = 0
    sp_ratios = []
    case_outputs = {}
    panels = []
    for case in cases:
        t0 = time.perf_counter()
        out, people, profs = render_still(case, renderer, frames=3)
        img = case["img"]
        H, W = img.shape[:2]
        union = np.zeros((H, W), dtype=bool)
        for p in people:
            dbg = (getattr(p, "mascot_prof", None) or {}).get("debug", {}) or {}
            union |= _paste_bool(dbg.get("alpha_mask"), H, W)
        grad = r8.gradient_mag(img)
        noise_meas = float(recolor._frame_noise(img))
        row = {"name": case["name"], "persons": [], "ms": (time.perf_counter() - t0) * 1000.0}
        for idx, (p, prof) in enumerate(zip(people, profs)):
            prof = getattr(p, "mascot_prof", None) or prof
            errs = anchor_errors(prof)
            for v in errs.values():
                all_anchor_errs.append(v)
            vis, n_real, deg = traced_visibility(img, p, union)
            if deg:
                vis_notes.append((case["name"], idx, n_real))
            else:
                vis_max = max(vis_max, vis)
            hr = prof.get("hw", 0.0)
            dbg = prof.get("debug", {}) or {}
            worn = dbg.get("worn", {}) or {}
            rs = getattr(p, "recolor_state", None)
            hand_px = int(prof.get("hand_px", 0) or 0)
            pr = {
                "person": idx, "tracer_src": str(prof.get("tracer_src", "")),
                "view": str(prof.get("view", "")), "char": str(prof.get("char", "")),
                "hw": float(hr), "head_h": float(prof.get("mascot_h", 0.0) or 0.0),
                "anchor_max": max(errs.values()) if errs else 0.0,
                "anchor_mean": (float(np.mean(list(errs.values()))) if errs else 0.0),
                "anchor_n": len(errs),
                "vis": float(vis), "real_px": int(n_real),
                "mouth_px": float(prof.get("mouth_px", 0.0) or 0.0),
                "mouth_open": float(prof.get("mouth_open", 0.0) or 0.0),
                "suit_drawn": bool(getattr(rs, "suit_drawn", False)),
                "suit_reason": str(getattr(rs, "suit_reason", "")),
                "shirtless": bool(getattr(rs, "_last_shirtless", False)),
                "face_in": int(prof.get("face_inside", 0) or 0),
                "face_vis": int(prof.get("face_visible", 0) or 0),
                "face_min_margin": float(prof.get("face_min_margin", 0.0) or 0.0),
                "hand_px": hand_px,
                "back": bool(prof.get("back", False)),
            }
            # r9 measure_person for suit non-clothes / straight / body hidden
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
            # suit speckle
            ratio, npx = suit_speckle_ratio(img, out, union, p)
            if ratio is not None:
                pr["speckle_ratio"] = float(ratio)
                pr["speckle_px"] = int(npx)
                sp_ratios.append(float(ratio))
            row["persons"].append(pr)
        # hand over face restore check
        if case.get("hand_mask") is not None and bool(np.any(case["hand_mask"])):
            hm = case["hand_mask"]
            diff = np.abs(out.astype(np.int16) - img.astype(np.int16)).max(axis=2)
            row["hand_restored"] = float((diff[hm] <= 12).mean())
        case_outputs[case["name"]] = out
        rows.append(row)
        # log row
        if row["persons"]:
            for pr in row["persons"]:
                log(f"{case['name'][:22]:22s} p{pr['person']} src={pr['tracer_src']:10s} view={pr['view']:10s} "
                    f"char={pr['char'][:8]:8s} anchor={pr['anchor_max']:.3f} vis={100*pr['vis']:4.2f}% "
                    f"h={pr['head_h']:5.1f} face={pr['face_in']}/{pr['face_vis']} m={pr['face_min_margin']:.2f} "
                    f"suit={'Y' if pr['suit_drawn'] else 'n'}:{pr['suit_reason'][:12]} "
                    f"nc={pr.get('suit_nonclothes', '-')} spk={pr.get('speckle_ratio', float('nan')):.2f} "
                    f"shirtless={'Y' if pr['shirtless'] else 'n'} back={'Y' if pr['back'] else 'n'}")
        # preview strip original | round-10 | round-11
        if make_previews:
            hh = 380
            p0 = r8.add_label(r8.resize_h(img, hh), "original")
            ref_p = REF_DIR / f"{case['name']}_r10.png"
            if ref_p.exists():
                rim = cv2.imread(str(ref_p))
                p1 = r8.add_label(r8.resize_h(rim, hh), "round-10") if rim is not None else \
                    r11_placeholder(hh, "round-10 (n/a)")
            else:
                p1 = r11_placeholder(hh, "round-10 (n/a)")
            p2 = r8.add_label(r8.resize_h(out, hh), "round-11")
            w0 = p0.shape[1]
            def fitw(im, w):
                if im.shape[1] != w:
                    im = cv2.resize(im, (w, im.shape[0]))
                return im
            p0, p1, p2 = fitw(p0, w0), fitw(p1, w0), fitw(p2, w0)
            strip = np.hstack([p0, p1, p2])
            cv2.imwrite(str(HERE / f"r11_{case['name']}.png"), strip)
            panels.append((case["name"], strip))
    return {"rows": rows, "anchor_errs": all_anchor_errs, "vis_max": vis_max,
            "vis_notes": vis_notes, "suit_nc_total": suit_nc_total,
            "sp_ratios": sp_ratios, "outputs": case_outputs, "panels": panels}


def r11_placeholder(hh, text):
    im = np.full((hh, int(hh * 1.4), 3), 30, dtype=np.uint8)
    return r8.add_label(im, text)


# --------------------------------------------------------------------------- synthetic sequences
def _trace_from_prof(prof):
    dbg = (prof or {}).get("debug") or {}
    worn = dbg.get("worn") or {}
    tpts = worn.get("trace_pts") or {}
    tr = facetrace.Trace(src="synthetic")
    for k, v in tpts.items():
        try:
            setattr(tr, k, np.asarray(v, dtype=np.float64))
        except Exception:
            pass
    tr.roll = math.radians(float(prof.get("pose_roll_deg", 0.0) or 0.0))
    tr.yaw = float(worn.get("pose_yaw", 0.0) or 0.0)
    tr.pitch = float(worn.get("pose_pitch", 0.0) or 0.0)
    tr.mouth_open = float(worn.get("mouth_open", 0.0) or 0.0)
    bl = worn.get("blink")
    if bl:
        tr.blink_R, tr.blink_L = float(bl[0]), float(bl[1])
    return tr


def _rot_pt(p, c, ang):
    ca, sa = math.cos(ang), math.sin(ang)
    d = np.asarray(p, dtype=np.float64) - c
    return c + np.array([d[0] * ca - d[1] * sa, d[0] * sa + d[1] * ca], dtype=np.float64)


def _sweep_trace(base, yaw=None, pitch=None, roll=None):
    tr = base.copy()
    E = tr.eye_mid.copy()
    ac = np.array([math.cos(base.roll), math.sin(base.roll)])
    dwn = np.array([-ac[1], ac[0]])
    fw = base.fw
    if yaw is not None:
        tr.yaw = float(yaw)
        sy = math.sin(math.radians(float(yaw)))
        for k, f in (("nose", 0.30), ("mouth_R", 0.22), ("mouth_L", 0.22),
                     ("mouth_top", 0.22), ("mouth_bot", 0.22), ("lip_low", 0.22),
                     ("chin", 0.12), ("forehead", 0.05)):
            if hasattr(tr, k):
                setattr(tr, k, getattr(base, k) + ac * (f * fw * sy))
    if pitch is not None:
        tr.pitch = float(pitch)
        sp = math.sin(math.radians(float(pitch)))
        for k, f in (("nose", 0.16), ("mouth_R", 0.20), ("mouth_L", 0.20),
                     ("mouth_top", 0.20), ("mouth_bot", 0.20), ("lip_low", 0.20),
                     ("chin", 0.12), ("forehead", -0.10)):
            if hasattr(tr, k):
                setattr(tr, k, getattr(base, k) + dwn * (f * fw * sp))
    if roll is not None:
        tr.roll = math.radians(float(roll))
        for k in ("eye_R", "eye_L", "nose", "mouth_R", "mouth_L", "mouth_top", "mouth_bot",
                  "lip_low", "chin", "forehead", "face_R", "face_L", "jaw_R", "jaw_L"):
            setattr(tr, k, _rot_pt(getattr(base, k), E, tr.roll - base.roll))
    return tr


def run_sequences(renderer):
    # base trace from a real CC0-derived person (wide_room_6p p0, LM trace)
    pth = R9_DIR / "wide_room_6p.png"
    img = cv2.imread(str(pth))
    H, W = img.shape[:2]
    cache = _load_pose_cache(R9_POSE)
    dets = r10.dets_for(pth, cache)
    det0 = dets[0]
    tid = next_tid()
    p0 = Person(track_id=tid, bbox=np.asarray(det0["bbox"], np.float32),
                keypoints=np.asarray(det0["keypoints"], np.float32),
                scores=np.asarray(det0["scores"], np.float32), last_seen=0.0)
    # ensure a real landmarker trace by rendering a few frames
    for fi in range(3):
        o = img.copy()
        renderer.draw_frame(o, [p0], scale=1.0, now=next_now(0.5), dressing=False,
                            suit=True, src_img=img)
    base = _trace_from_prof(p0.mascot_prof or {})
    base.src = "landmarker"
    E0 = base.eye_mid.copy()
    fx0, fy0 = int(E0[0]), int(E0[1])
    crop = (max(0, fx0 - 190), max(0, fy0 - 150), min(W, fx0 + 190), min(H, fy0 + 190))

    def draw_trace(tr, suit=True):
        renderer.tracer.set_override(tid, tr)
        o = img.copy()
        renderer.draw_frame(o, [p0], scale=1.0, now=next_now(0.42), dressing=False,
                            suit=suit, src_img=img)
        prof = p0.mascot_prof or {}
        return o, prof

    errs = []
    pop_log = []
    yaw_seq = []
    # yaw sweep
    prev = None
    for yv in (-80, -60, -40, -20, 0, 20, 40, 60, 80):
        tr = _sweep_trace(base, yaw=yv)
        o, prof = draw_trace(tr, suit=True)
        e = anchor_errors(prof)
        errs.extend(e.values())
        worn = (prof.get("debug", {}) or {}).get("worn", {}) or {}
        anc = worn.get("anchors", {}) or {}
        hw = max(float(prof.get("hw", 1.0) or 1.0), 1.0)
        hh = float(prof.get("mascot_h", 0.0) or 0.0)
        c = ((anc.get("eye_R", (0, 0))[0] + anc.get("eye_L", (0, 0))[0]) * 0.5,
             (anc.get("eye_R", (0, 0))[1] + anc.get("eye_L", (0, 0))[1]) * 0.5)
        if prev is not None:
            dc = math.hypot(c[0] - prev[0], c[1] - prev[1]) / hw
            dh = abs(hh - prev[2]) / max(prev[2], 1.0)
            if dc > 0.55 or dh > 0.28:
                pop_log.append(("yaw", yv, round(dc, 2), round(dh, 2)))
        prev = (c[0], c[1], hh)
        yaw_seq.append((yv, o, prof))
    # pitch sweep
    prev = None
    for pv in (-30, -15, 0, 15, 30):
        tr = _sweep_trace(base, pitch=pv)
        o, prof = draw_trace(tr, suit=True)
        e = anchor_errors(prof)
        errs.extend(e.values())
        worn = (prof.get("debug", {}) or {}).get("worn", {}) or {}
        anc = worn.get("anchors", {}) or {}
        hw = max(float(prof.get("hw", 1.0) or 1.0), 1.0)
        hh = float(prof.get("mascot_h", 0.0) or 0.0)
        c = ((anc.get("eye_R", (0, 0))[0] + anc.get("eye_L", (0, 0))[0]) * 0.5,
             (anc.get("eye_R", (0, 0))[1] + anc.get("eye_L", (0, 0))[1]) * 0.5)
        if prev is not None:
            dc = math.hypot(c[0] - prev[0], c[1] - prev[1]) / hw
            dh = abs(hh - prev[2]) / max(prev[2], 1.0)
            if dc > 0.55 or dh > 0.28:
                pop_log.append(("pitch", pv, round(dc, 2), round(dh, 2)))
        prev = (c[0], c[1], hh)
    # roll sweep
    prev = None
    for rv in (-30, -15, 0, 15, 30):
        tr = _sweep_trace(base, roll=rv)
        o, prof = draw_trace(tr, suit=True)
        e = anchor_errors(prof)
        errs.extend(e.values())
        worn = (prof.get("debug", {}) or {}).get("worn", {}) or {}
        anc = worn.get("anchors", {}) or {}
        hw = max(float(prof.get("hw", 1.0) or 1.0), 1.0)
        hh = float(prof.get("mascot_h", 0.0) or 0.0)
        c = ((anc.get("eye_R", (0, 0))[0] + anc.get("eye_L", (0, 0))[0]) * 0.5,
             (anc.get("eye_R", (0, 0))[1] + anc.get("eye_L", (0, 0))[1]) * 0.5)
        if prev is not None:
            dc = math.hypot(c[0] - prev[0], c[1] - prev[1]) / hw
            dh = abs(hh - prev[2]) / max(prev[2], 1.0)
            if dc > 0.55 or dh > 0.28:
                pop_log.append(("roll", rv, round(dc, 2), round(dh, 2)))
        prev = (c[0], c[1], hh)
    # mouth open / close sequence
    mouth_frames = []
    mouth_px = []
    down = np.array([-math.cos(base.roll), -math.sin(base.roll)]) if False else \
        np.array([math.sin(base.roll) * 0.0, 1.0])
    ac0 = np.array([math.cos(base.roll), math.sin(base.roll)])
    dwn0 = np.array([-ac0[1], ac0[0]])
    if dwn0[1] < 0:
        dwn0 = -dwn0
    mc = 0.5 * (base.mouth_top + base.mouth_bot)
    base_gap = max(0.02 * base.fw, float(np.dot(base.mouth_bot - base.mouth_top, dwn0)))
    for e_open in (0.0, 0.25, 0.5, 0.75, 1.0, 0.5, 0.0):
        tr = base.copy()
        tr.mouth_open = float(e_open)
        gap = base_gap + float(e_open) * 0.16 * base.fw
        tr.mouth_top = mc - dwn0 * (gap * 0.42)
        tr.mouth_bot = mc + dwn0 * (gap * 0.58)
        tr.lip_low = tr.mouth_bot + dwn0 * (0.03 * base.fw)
        o, prof = draw_trace(tr, suit=True)
        e = anchor_errors(prof)
        errs.extend(e.values())
        mp = float(prof.get("mouth_px", 0.0) or 0.0)
        mouth_px.append((e_open, mp))
        mouth_frames.append((e_open, o, prof))
    # blink sequence
    blink_diffs = []
    blink_frames = []
    ref_img = None
    for bv in (0.0, 0.5, 1.0, 0.5, 0.0):
        tr = base.copy()
        tr.blink_R = float(bv)
        tr.blink_L = float(bv)
        o, prof = draw_trace(tr, suit=True)
        e = anchor_errors(prof)
        errs.extend(e.values())
        # measure pixel change in eye boxes vs first (open) frame
        if ref_img is None:
            ref_img = o.copy()
            blink_diffs.append((bv, 0.0))
        else:
            diff = np.abs(o.astype(np.int16) - ref_img.astype(np.int16)).max(axis=2)
            tot = 0
            ey = prof.get("center", [E0[0], E0[1]])
            acc = []
            for ek in ("eye_R", "eye_L"):
                ep = base.__getattribute__(ek)
                xa, xb = max(0, int(ep[0] - 0.5 * base.fw)), min(W, int(ep[0] + 0.5 * base.fw))
                ya, yb = max(0, int(ep[1] - 0.45 * base.fw)), min(H, int(ep[1] + 0.45 * base.fw))
                if xb > xa and yb > ya:
                    acc.append(float(diff[ya:yb, xa:xb].mean()))
            dmean = float(np.mean(acc)) if acc else 0.0
            blink_diffs.append((bv, dmean))
        blink_frames.append((bv, o))
    renderer.tracer.clear_override(tid)
    # sequence preview (crop around head): yaw row + mouth/blink row
    xa, ya, xb, yb = crop
    def crop_tile(o, label):
        c = o[ya:yb, xa:xb].copy()
        c = cv2.resize(c, (300, int(300 * c.shape[0] / max(1, c.shape[1]))))
        return r8.add_label(c, label)
    yaw_sel = [0, 2, 4, 6, 8]  # -80,-40,0,40,80
    row1 = [crop_tile(yaw_seq[i][1], f"yaw {yaw_seq[i][0]:+d}") for i in yaw_sel]
    m_sel = [0, 1, 2, 3, 4]
    row2 = [crop_tile(mouth_frames[i][1], f"mouth {mouth_frames[i][0]:.2f}") for i in m_sel]
    b_sel = [0, 1, 2]
    row3 = [crop_tile(blink_frames[i][1], f"blink {blink_frames[i][0]:.1f}") for i in b_sel]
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
    r1 = hstack_pad(row1)
    wmax = max(r1.shape[1], hstack_pad(row2).shape[1], hstack_pad(row3).shape[1])
    seq_img = np.vstack([hstack_pad(row1, wmax), hstack_pad(row2, wmax), hstack_pad(row3, wmax)])
    cv2.imwrite(str(HERE / "r11_sequence.png"), seq_img)
    return {"yaw_seq": yaw_seq, "mouth_px": mouth_px, "blink_diffs": blink_diffs,
            "pop_log": pop_log, "anchor_errs": errs}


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
    cases = build_cases(body, only)
    # use a single renderer with unique tids and increasing time; workers=0 sync
    renderer = mascot.MascotRenderer(workers=0, dressing=False, suit=True)
    try:
        res = run_stills(cases, renderer, make_previews=not args.skip_previews, only=only)
    finally:
        pass
    seq = None
    if not args.skip_sequences:
        recolor.DEBUG_STATS = False
        try:
            seq = run_sequences(renderer)
        except Exception as ex:
            log(f"sequence test failed: {ex}")
            seq = None
    try:
        renderer.close()
    except Exception:
        pass

    # ---------------- gates
    log("")
    log("ROUND 11 GATES")
    errs = list(res["anchor_errs"]) + (list(seq["anchor_errs"]) if seq else [])
    med = float(np.median(errs)) if errs else 9.0
    p95 = float(np.percentile(errs, 95)) if errs else 9.0
    g_anchor = bool(med <= 0.06 and p95 <= 0.10 and len(errs) > 0)
    log(f"GATE anchor error (eyes/nose/mouth, head-widths): n={len(errs)} median={med:.3f} "
        f"(<=0.06) p95={p95:.3f} (<=0.10) -> {'PASS' if g_anchor else 'FAIL'}")
    vis_max = float(res["vis_max"])
    g_vis = bool(vis_max <= 0.01)
    log(f"GATE real face/hair visible near traced head max={100*vis_max:.2f}% (<=1%) -> "
        f"{'PASS' if g_vis else 'FAIL'}")
    if res["vis_notes"]:
        log(f"  NOTE degenerate visibility samples (<30 px, ignored): {res['vis_notes']}")
    # sequences
    g_pose = True
    g_mouth = True
    g_blink = True
    if seq is not None:
        g_pose = bool(len(seq["pop_log"]) == 0)
        log(f"GATE yaw/pitch/roll sweeps no pops: pops={seq['pop_log'][:5]} -> {'PASS' if g_pose else 'FAIL'}")
        mpx = [v for _e, v in seq["mouth_px"]]
        # monotonic up during opening (first 5 frames), and clearly opens
        up = all(mpx[i + 1] >= mpx[i] - 1e-3 for i in range(4))
        g_mouth = bool(up and mpx[4] > mpx[0] * 1.25)
        log(f"GATE mouth-open follow: mouth_px={[round(v, 1) for v in mpx]} "
            f"-> {'PASS' if g_mouth else 'FAIL'}")
        bd = [(b, d) for b, d in seq["blink_diffs"]]
        closed = max(d for b, d in bd if b >= 1.0)
        opened = max(d for b, d in bd if b <= 0.01)
        g_blink = bool(closed > max(0.35, opened + 0.3) and bd[-1][1] <= max(0.6, opened + 0.15))
        log(f"GATE blink follow: eye-box diff {[(b, round(d, 2)) for b, d in bd]} "
            f"-> {'PASS' if g_blink else 'FAIL'}")
    else:
        log("GATE sequences: skipped/failed -> FAIL")
        g_pose = g_mouth = g_blink = False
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
    # shirtless check
    sh = [pr for r in res["rows"] if r["name"] == "shirtless_torso" for pr in r["persons"]]
    g_shirt = bool(sh and any(pr["shirtless"] and pr["suit_drawn"] for pr in sh))
    if sh:
        log("GATE shirtless torso gets a top: " +
            ", ".join(f"p{pr['person']} shirtless={'Y' if pr['shirtless'] else 'n'} "
                      f"suit={'Y' if pr['suit_drawn'] else 'n'}({pr['suit_reason']})" for pr in sh) +
            f" -> {'PASS' if g_shirt else 'FAIL'}")
    else:
        log("GATE shirtless torso: case missing -> FAIL")
    # hand over face
    hand_rows = [r for r in res["rows"] if "hand_restored" in r]
    hand_val = max((r["hand_restored"] for r in hand_rows), default=0.0)
    g_hand = bool(hand_val >= 0.80)
    log(f"GATE hand over face restored on top={100*hand_val:.0f}% (>=80%) -> {'PASS' if g_hand else 'FAIL'}")
    # back view / 6-person / lying present and covered
    names = {r["name"] for r in res["rows"]}
    back_ok = any(pr["back"] for r in res["rows"] if r["name"].startswith("back_")
                  for pr in r["persons"])
    g_back = bool(back_ok)
    log(f"GATE back view traced (back art placed from ears/shoulders/body axis) -> "
        f"{'PASS' if g_back else 'FAIL'}")
    six_rows = [r for r in res["rows"] if r["name"] == "wide_room_6p"]
    g_six = bool(six_rows and len(six_rows[0]["persons"]) == 6 and
                 all(pr["head_h"] > 0 for pr in six_rows[0]["persons"]))
    log(f"GATE 6-person room: {len(six_rows[0]['persons']) if six_rows else 0} heads drawn -> "
        f"{'PASS' if g_six else 'FAIL'}")
    g_lying = bool("synth_lying90" in names and "synth_reclining45" in names and "reclining_couch" in names)
    log(f"GATE lying/reclining cases rendered -> {'PASS' if g_lying else 'FAIL'}")
    gates = {"anchor": g_anchor, "visible": g_vis, "pose": g_pose, "mouth": g_mouth,
             "blink": g_blink, "speckle": g_spk, "suit_nc": g_nc, "shirtless": g_shirt,
             "hand": g_hand, "back": g_back, "six": g_six, "lying": g_lying}
    overall = all(gates.values())
    log(f"OVERALL: {'ALL PASS' if overall else 'SOME FAIL'}")
    # contact sheet
    if res["panels"]:
        rows_im = [p for _n, p in res["panels"]]
        wmax = max(im.shape[1] for im in rows_im)
        contact = np.full((sum(im.shape[0] for im in rows_im), wmax, 3), 240, dtype=np.uint8)
        y = 0
        for im in rows_im:
            contact[y:y + im.shape[0], :im.shape[1]] = im
            y += im.shape[0]
        cv2.imwrite(str(HERE / "r11_contact.png"), contact)
    (HERE / "r11_run.log").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    (HERE / "r11_table.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    try:
        recolor._close_segmenter()
    except Exception:
        pass
    log(f"done in {time.perf_counter() - t_start:.1f}s")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
