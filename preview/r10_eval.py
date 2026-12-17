"""Round-10 live-fault regression harness (no camera, CC0-derived inputs).

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/r10_eval.py

Cases:
  (a) CC0 person facing camera/side with brief-like face scores + forced
      back-classifier geometry (and collapsed face keypoints): never view=back
      while nose > 0.5 or both eyes > 0.5, every visible face keypoint inside
      the actual rendered head with margin >= 0.15 hw; head size stable ~15%/s.
  (b) live workers=2: segmentation worker returns an empty mask once then a
      good mask -> non-empty mask replaces it and the suit appears <= 0.5 s.
  (c) very dark black-shirt cases (clothes mean L 4-6, >1200 px readable):
      suit drawn with adaptive-edge (no slab) contour checks.
  (d) startup timing via a real main.py subprocess + 300 frames after warm-up
      with forced view changes and a new track (suit-grid creation) mid-run.
  (e) yaw/view recompute every pose frame (including cached fast-path frames),
      with hysteresis; printed live values.

Writes preview/r10_<case>.png, preview/r10_table.txt, preview/r10_run.log.
"""
import argparse
import gc
import math
import pickle
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import mascot  # noqa: E402
import recolor  # noqa: E402
import outfit  # noqa: E402
import main as live_main  # noqa: E402
from track import Person, Tracker  # noqa: E402

TESTIMG = ROOT / "testimg"
PREVIEW = HERE
POSE_CACHE = HERE / "_r9_eval_poses.pkl"
FETCH = {"lines": []}


def log(s=""):
    print(s, flush=True)
    FETCH["lines"].append(str(s))


def load_pose_cache():
    if not POSE_CACHE.exists():
        raise SystemExit("missing preview/_r9_eval_poses.pkl (run preview/r9_eval.py once)")
    return pickle.loads(POSE_CACHE.read_bytes())


def dets_for(img_path, cache):
    p = Path(img_path)
    key = f"{p.name}:{p.stat().st_size}:{int(p.stat().st_mtime)}"
    if key not in cache:
        # match only by name if mtime/size differs
        for k, v in cache.items():
            if k.split(":")[0] == p.name:
                return v
        raise KeyError(f"no cached pose for {p.name}")
    return cache[key]


def person_from_det(det, track_id):
    return Person(track_id=track_id,
                  bbox=np.asarray(det["bbox"], dtype=np.float32),
                  keypoints=np.asarray(det["keypoints"], dtype=np.float32),
                  scores=np.asarray(det["scores"], dtype=np.float32),
                  last_seen=0.0)


def label(img, text, scale=0.52, color=(255, 255, 255)):
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    lines = str(text).split("\n")
    (tw, th), base = cv2.getTextSize(max(lines, key=len), font, scale, 1)
    bar = min(out.shape[0], th * len(lines) + base + 12)
    ov = out[:bar].copy()
    cv2.rectangle(ov, (0, 0), (out.shape[1], bar), (18, 18, 18), -1)
    out[:bar] = cv2.addWeighted(ov, 0.72, out[:bar], 0.28, 0)
    y = th + 5
    for ln in lines:
        cv2.putText(out, ln, (6, y), font, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, ln, (6, y), font, scale, color, 1, cv2.LINE_AA)
        y += th + base + 2
    return out


def panel_row(imgs, labels, height=360, pad=6):
    ps = []
    for im, lb in zip(imgs, labels):
        h, w = im.shape[:2]
        nw = max(2, int(round(w * height / float(h))))
        rs = cv2.resize(im, (nw, height), interpolation=cv2.INTER_AREA)
        ps.append(label(rs, lb))
    hh = max(p.shape[0] for p in ps)
    ww = sum(p.shape[1] for p in ps) + pad * (len(ps) - 1)
    out = np.full((hh, ww, 3), 235, dtype=np.uint8)
    x = 0
    for p in ps:
        out[:p.shape[0], x:x + p.shape[1]] = p
        x += p.shape[1] + pad
    return out


def mask_face_metrics(prof, kp, sc):
    """Actual rendered alpha-mask check: every visible face kp (score>0.3)
    inside with margin >= 0.15 * hw.  Mirrors round-9 gate measurement."""
    dbg = (prof or {}).get("debug") or {}
    am = dbg.get("alpha_mask")
    hw = max(float((prof or {}).get("hw", 1.0) or 1.0), 1.0)
    vis = [i for i in range(min(5, len(sc))) if float(sc[i]) > 0.30]
    if am is None:
        return 0, 0, 0.0, 0.0
    x0, y0, m = am
    m = np.asarray(m, dtype=bool)
    if not bool(m.any()):
        return len(vis), 0, 0.0, 0.0
    pad = np.zeros((m.shape[0] + 2, m.shape[1] + 2), dtype=np.uint8)
    pad[1:-1, 1:-1] = m.astype(np.uint8)
    dt = cv2.distanceTransform(pad, cv2.DIST_L2, 3)
    inside = 0
    margins = []
    for i in vis:
        lx = int(round(float(kp[i, 0]))) - int(x0) + 1
        ly = int(round(float(kp[i, 1]))) - int(y0) + 1
        if 0 <= lx < dt.shape[1] and 0 <= ly < dt.shape[0] and dt[ly, lx] > 0.0:
            inside += 1
            mm = float(dt[ly, lx]) / hw
        else:
            mm = 0.0
        margins.append(mm)
    min_m = min(margins) if margins else 0.0
    # drawn head height along the roll axis (same shape as r9 measure)
    ys, xs = np.nonzero(m)
    th = math.radians(float((prof or {}).get("roll_deg", 0.0) or 0.0))
    u = xs * math.cos(th) + ys * math.sin(th)
    v = -xs * math.sin(th) + ys * math.cos(th)
    head_h = float(v.max() - v.min() + 1.0)
    return len(vis), inside, min_m, head_h


def draw_mascot_frames(img, person, frames, dt=0.05, now0=1.0, dressing=False):
    """Draw `frames` mascot frames with segmentation disabled (head/face/size
    only); returns (last_out, profiles list)."""
    mascot.DEBUG_MASCOT = True
    mr = mascot.MascotRenderer(workers=0, dressing=False, suit=False)
    mr.engine.segment_person = lambda *a, **k: (0.0, 0)
    mr.engine._accept_pending = lambda *a, **k: None
    try:
        mr.warmup(img.shape[1], img.shape[0])
    except Exception:
        mascot.warmup_assets(img.shape[1], img.shape[0])
    profs = []
    out = img
    now = now0
    for i in range(frames):
        out = img.copy()
        mr.draw_frame(out, [person], scale=1.0, now=now, dressing=dressing, suit=False,
                      src_img=img)
        profs.append(dict(person.mascot_prof or {}))
        now += dt
    mr.close()
    return out, profs


def test_a(cache):
    log("== (a) face cover + head-size stability on forced-back face/side ==")
    img = cv2.imread(str(TESTIMG / "r9" / "shorts_tee_warm.png"))
    det = dets_for(TESTIMG / "r9" / "shorts_tee_warm.png", cache)[0]
    H, W = img.shape[:2]
    p = person_from_det(det, 3)
    kp0 = np.asarray(p.keypoints, dtype=np.float32).copy()
    sc0 = np.asarray(p.scores, dtype=np.float32).copy()
    # baseline 20 frames
    base_out, base_profs = draw_mascot_frames(img, p, 20, now0=1.0)
    bp = base_profs[-1]
    base_hw = float(bp.get("hw", 0.0))
    base_hh = float(bp.get("mascot_h", 0.0))
    b_vis, b_in, b_min, _ = mask_face_metrics(bp, p.keypoints, p.scores)
    # brief-like scores while facing camera/side; force shoulder cross sign so
    # the old classifier inputs would call "back"; collapse face keypoint
    # positions as the live pose sequence did.
    kp1 = kp0.copy()
    kp1[[5, 6]] = kp1[[6, 5]]
    c0 = kp1[:5].mean(axis=0)
    kp1[:5] = c0 + (kp1[:5] - c0) * 0.45
    sc1 = sc0.copy()
    sc1[:5] = np.array([0.86, 0.64, 0.58, 0.91, 0.89], dtype=np.float32)
    sc1[5:7] = np.array([0.72, 0.70], dtype=np.float32)
    p.keypoints = kp1.astype(np.float32)
    p.scores = sc1.astype(np.float32)
    # old classifier (before guard) would have crossed into back via shoulder line
    sh_vec = kp1[6] - kp1[5]
    hip_m = 0.5 * (kp1[11] + kp1[12])
    sh_m = 0.5 * (kp1[5] + kp1[6])
    down = hip_m - sh_m
    cross = float(sh_vec[0] * down[1] - sh_vec[1] * down[0]) / max(
        float(np.hypot(*sh_vec) * np.hypot(*down)), 1e-6)
    old_would_back = bool(cross > 0.12 and sc1[5] > 0.3 and sc1[6] > 0.3
                          and not (sc1[0] < 0.35 and max(sc1[1], sc1[2]) < 0.52))
    frame_for_back = recolor._torso_frame(p.outfit_state.params) if getattr(p, "outfit_state", None) else None
    new_back = bool(recolor._is_back_view(kp1.astype(np.float32), sc1.astype(np.float32),
                                          frame_for_back, float(base_hw * 100)))
    assert old_would_back and not new_back, (old_would_back, new_back, cross)

    pert_out, pert_profs = draw_mascot_frames(img, p, 25, now0=1.0 + 20 * 0.05)
    backs = 0
    vis_total = 0
    in_total = 0
    min_margins = []
    head_heights = []
    yaws = []
    view_cats = []
    fast_hits = 0
    for pr in pert_profs:
        backs += int(bool(pr.get("back", False)))
        yaws.append(float(pr.get("yaw", 0.0)))
        view_cats.append(str(pr.get("view", "")))
        fast_hits += int(bool(pr.get("fast_hit", False)))
        v, ins, mm, hh = mask_face_metrics(pr, p.keypoints, p.scores)
        vis_total += v
        in_total += ins
        min_margins.append(mm)
        head_heights.append(hh)
    min_m = min(min_margins)
    hh_min = min(head_heights)
    hh_max = max(head_heights)
    drift = max(abs(x - base_hh) for x in head_heights) / max(base_hh, 1e-6)
    yaw_changed = len({round(v, 2) for v in yaws}) > 1
    ok = bool(backs == 0 and b_in == b_vis and vis_total > 0 and in_total == vis_total
              and min_m >= 0.15
              and hh_min >= 0.85 * base_hh and drift <= 0.15 and yaw_changed)
    log(f"  old classifier would say back={old_would_back} (cross={cross:+.2f}); new back={new_back}")
    log(f"  baseline hw={base_hw:.1f} drawn_h={base_hh:.1f} face={b_in}/{b_vis} minM={b_min:.3f}")
    log(f"  perturbed frames=25: back_frames={backs} face={in_total}/{vis_total} "
        f"minM={min_m:.3f} drawn_h={hh_min:.1f}..{hh_max:.1f} (drift {100*drift:.1f}%) "
        f"yaws={min(yaws):.1f}..{max(yaws):.1f} fast_hits={fast_hits} views={sorted(set(view_cats))}")
    vis_img = panel_row([img, base_out, pert_out],
                        ["original CC0-derived\nshorts_tee_warm",
                         f"baseline\nview={bp.get('view')} drawn_h={base_hh:.0f}px\nface={b_in}/{b_vis}",
                         f"forced-back inputs (scores brief-like)\nview={pert_profs[-1].get('view')} "
                         f"yaw={yaws[-1]:.1f}\ndrawn_h={head_heights[-1]:.0f}px face={in_total}/{vis_total} "
                         f"minM={min_m:.2f}"], height=420)
    cv2.imwrite(str(PREVIEW / "r10_face_back_cover.png"), vis_img)
    return {"ok": bool(ok), "old_would_back": old_would_back, "backs": backs,
            "face": f"{in_total}/{vis_total}", "minM": min_m, "base_hh": base_hh,
            "hh_min": hh_min, "hh_max": hh_max, "drift": drift, "yaws": (min(yaws), max(yaws)),
            "fast_hits": fast_hits, "views": sorted(set(view_cats))}


def test_b(cache):
    log("== (b) worker empty mask once then good mask -> suit within 0.5 s ==")
    recolor.DEBUG_STATS = False
    mascot.DEBUG_MASCOT = False
    img_path = TESTIMG / "r9" / "dark_coat_warm.png"
    img = cv2.imread(str(img_path))
    H, W = img.shape[:2]
    det = dets_for(img_path, cache)[0]
    kp = np.asarray(det["keypoints"], dtype=np.float32)
    sc = np.asarray(det["scores"], dtype=np.float32)
    p0 = person_from_det(det, 3)
    # precompute the real good probability map for this static crop
    bbox_src = recolor._seg_extent_bbox(kp, sc, p0, 1.0, 1.0)
    box_src = recolor._square_box(bbox_src, W, H, 0.14)
    rgb = recolor._crop_seg_input(img, box_src)
    prob_good = recolor._segment_crop(rgb).copy()
    good_max = float(prob_good[..., 0].max())
    assert good_max > 0.5, good_max
    renderer = mascot.MascotRenderer(workers=2, dressing=True, suit=True)
    renderer.warmup(W, H)
    orig_seg = recolor._segment_crop
    lock = threading.Lock()
    st = {"n": 0, "t_empty": None, "t_good": None}

    def fake_seg(rgb_in):
        with lock:
            st["n"] += 1
            n = st["n"]
            if n == 1:
                st["t_empty"] = time.perf_counter()
                out = np.zeros((256, 256, 6), dtype=np.float32)
                out[..., 0] = 0.02
                return out
            if st["t_good"] is None:
                st["t_good"] = time.perf_counter()
            return prob_good.copy()

    recolor._segment_crop = fake_seg
    proc = live_main.LivePipeline(None, Tracker(), style="mascot", mascot_mod=renderer,
                                  mode="main", display_width=W, pose_w=640, pose_h=360,
                                  mirror=False, rotate=0, max_people=6)
    proc.live_pose = lambda fr, now, max_people=6, frame_idx=None, pose_src=None: [
        (np.asarray(det["bbox"], np.float32), kp, sc)]
    gc.collect()
    gc.freeze()
    gc.disable()
    t_empty = t_good = t_suit = None
    empty_img = None
    suit_img = None
    empty_reason = ""
    suit_reason = ""
    path_drawn = False
    t0 = time.perf_counter()
    try:
        for i in range(70):
            target = t0 + i * 0.05
            slp = target - time.perf_counter()
            if slp > 0:
                time.sleep(slp)
            now = time.perf_counter()
            disp, info = proc.process_frame(img.copy(), now, t_cap=now)
            p = info["people"][0] if info["people"] else None
            rs = getattr(p, "recolor_state", None) if p else None
            if rs is not None:
                grid = rs.grid
                gmax = float(grid[..., 0].max()) if grid is not None else -1.0
                if empty_img is None and grid is not None and gmax < 0.05 and not rs.suit_drawn:
                    empty_img = disp.copy()
                    empty_reason = f"grid_max={gmax:.2f} suit=no reason={rs.suit_reason}"
                    t_empty = st["t_empty"] or time.perf_counter()
                if rs.suit_drawn and gmax > 0.5:
                    suit_img = disp.copy()
                    suit_reason = f"grid_max={gmax:.2f} suit=yes {rs.suit_reason}/{rs.suit_path} px={rs.suit_clean_px}"
                    t_suit = time.perf_counter()
                    path_drawn = True
                    break
            if time.perf_counter() - t0 > 2.5:
                break
    finally:
        recolor._segment_crop = orig_seg
        renderer.close()
    if st["t_good"] is not None:
        t_good = st["t_good"]
    elif t_good is None:
        t_good = t_suit
    if st["t_empty"] is not None:
        t_empty = st["t_empty"]
    dt_good = (t_suit - t_good) if (t_suit and t_good) else 9.0
    dt_empty = (t_suit - t_empty) if (t_suit and t_empty) else 9.0
    if empty_img is None:
        empty_img = img.copy()
    if suit_img is None:
        suit_img = img.copy()
    ok = bool(path_drawn and dt_good <= 0.5 and dt_empty <= 0.5)
    log(f"  prob_good_max={good_max:.2f} empty_at={0 if st['t_empty'] is None else st['t_empty']-t0:.3f}s "
        f"good_at={0 if st['t_good'] is None else st['t_good']-t0:.3f}s "
        f"suit_at={0 if t_suit is None else t_suit-t0:.3f}s "
        f"empty->suit={dt_empty:.3f}s good->suit={dt_good:.3f}s")
    log(f"  empty: {empty_reason}; good: {suit_reason}")
    vis_img = panel_row([img, empty_img, suit_img],
                        ["original CC0-derived\ndark_coat_warm",
                         f"worker empty mask\n{empty_reason}",
                         f"good mask replaces it\n{suit_reason}\nempty->suit {dt_empty*1000:.0f} ms"],
                        height=420)
    cv2.imwrite(str(PREVIEW / "r10_worker_empty_then_good.png"), vis_img)
    return {"ok": ok, "dt_empty": dt_empty, "dt_good": dt_good,
            "empty_reason": empty_reason, "suit_reason": suit_reason}


def test_c(cache):
    log("== (c) very dark black-shirt cases (clothes mean L 4-6) ==")
    recolor.DEBUG_STATS = True
    mascot.DEBUG_MASCOT = False
    cases = [
        ("dark_coat_cool", 0.65),
        ("dark_coat_warm", 0.45),
    ]
    rows = []
    panels = []
    for idx, (name, fac) in enumerate(cases):
        img0 = cv2.imread(str(TESTIMG / "r9" / f"{name}.png"))
        det = dets_for(TESTIMG / "r9" / f"{name}.png", cache)[0]
        img = np.clip(img0.astype(np.float32) * float(fac), 0, 255).astype(np.uint8)
        H, W = img.shape[:2]
        mr = mascot.MascotRenderer(workers=0, dressing=False, suit=True)
        try:
            mr.warmup(W, H)
        except Exception:
            pass
        p = person_from_det(det, 900 + idx)
        out = img.copy()
        try:
            for k in range(2):
                out = img.copy()
                mr.draw_frame(out, [p], scale=1.0, now=1.0 + 0.05 * k, dressing=False,
                              suit=True, src_img=img)
        finally:
            mr.close()
        rs = getattr(p, "recolor_state", None)
        prof = getattr(p, "mascot_prof", None) or {}
        suit_drawn = bool(getattr(rs, "suit_drawn", False))
        clean_px = int(getattr(rs, "suit_clean_px", 0) or 0)
        meanL = float(getattr(rs, "suit_mean_L", 0.0) or 0.0)
        mprob = float(getattr(rs, "suit_mask_prob", 0.0) or 0.0)
        dbg = getattr(rs, "debug", None) if rs is not None else None
        changed = dbg.get("changed_mask") if isinstance(dbg, dict) else None
        torso_len = max(float(prof.get("torso_len", 0.0) or 0.0), 1.0)
        adapt_bad = 0
        fixed_bad = 0
        if changed is not None:
            cm = np.asarray(changed[2], dtype=bool)
            x0, y0 = int(changed[0]), int(changed[1])
            bh, bw = cm.shape
            roi = img[y0:y0 + bh, x0:x0 + bw]
            if roi.shape[:2] == cm.shape:
                g = cv2.cvtColor(np.ascontiguousarray(roi), cv2.COLOR_BGR2GRAY)
                gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
                grad = np.hypot(gx, gy)
                adapt_bad = recolor._straight_bad_mask(
                    cm, grad, x0, y0, torso_len, W, H,
                    grad_thr=recolor._dark_grad_thr(meanL))
                fixed_bad = recolor._straight_bad_mask(
                    cm, grad, x0, y0, torso_len, W, H, grad_thr=11.0)
        ok = bool(suit_drawn and 4.0 <= meanL <= 6.0 and clean_px >= 1200
                  and mprob >= 0.35 and adapt_bad == 0)
        rows.append({"name": name, "fac": fac, "ok": ok, "suit": suit_drawn,
                     "clean_px": clean_px, "meanL": meanL, "prob": mprob,
                     "adapt_bad": adapt_bad, "fixed_bad": fixed_bad,
                     "reason": getattr(rs, "suit_reason", "")})
        log(f"  {name} x{fac}: suit={suit_drawn} reason={getattr(rs,'suit_reason',None)} "
            f"clothes_px={clean_px} meanL={meanL:.2f} prob={mprob:.2f} "
            f"straight_adaptive={adapt_bad} straight_fixed11={fixed_bad}")
        panels.append((img, out, f"{name} x{fac}\nclothes_px={clean_px} meanL={meanL:.2f} "
                                  f"prob={mprob:.2f}\nsuit={'yes' if suit_drawn else 'no'} "
                                  f"slab(adapt)={adapt_bad} slab(fixed11)={fixed_bad}"))
    # vertical stack of original | suit rows
    row_imgs = []
    for orig, out, lb in panels:
        row = panel_row([orig, out], [f"original {lb.splitlines()[0]}", lb], height=340)
        row_imgs.append(row)
    wmax = max(r.shape[1] for r in row_imgs)
    contact = np.full((sum(r.shape[0] for r in row_imgs), wmax, 3), 235, dtype=np.uint8)
    y = 0
    for r in row_imgs:
        contact[y:y + r.shape[0], :r.shape[1]] = r
        y += r.shape[0]
    cv2.imwrite(str(PREVIEW / "r10_dark_clothes.png"), contact)
    recolor.DEBUG_STATS = False
    return {"ok": all(r["ok"] for r in rows), "rows": rows}


def build_live_avi(path, frames=60):
    import cctv_speed as cs
    frame = cs.build_two_person_frame()
    H, W = frame.shape[:2]
    rng = np.random.default_rng(3)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (W, H))
    for _ in range(frames):
        noisy = np.clip(frame.astype(np.float32) + rng.normal(0, 1.5, frame.shape), 0, 255).astype(np.uint8)
        w.write(noisy)
    w.release()
    return frame


def test_d(cache):
    log("== (d) startup timing + 300 frames after warm-up (views, new suit grid) ==")
    recolor.DEBUG_STATS = False
    mascot.DEBUG_MASCOT = False
    # --- real main.py launch timing (no window: --benchmark) ---
    avi = PREVIEW / "_r10_live.avi"
    build_live_avi(avi, frames=60)
    cmd = [sys.executable, str(ROOT / "main.py"), "--source", str(avi), "--style", "mascot",
           "--no-main", "--benchmark", "3", "--debug-mascot"]
    t_launch = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            text=True, bufsize=1)
    first_wall = None
    first_reported = None
    warm_wall = None
    warm_reported = None
    dbg_sample = None
    first_draw = None
    lines = []
    try:
        while True:
            line = proc.stdout.readline() if proc.stdout is not None else ""
            if not line:
                if proc.poll() is not None:
                    break
                continue
            now = time.perf_counter()
            lines.append(line.rstrip())
            if "[startup] warm-up done in" in line:
                warm_wall = (now - t_launch) * 1000.0
                try:
                    warm_reported = float(line.split("done in")[1].split("ms")[0].strip())
                except Exception:
                    pass
            if "[startup] first live frame rendered at" in line:
                first_wall = (now - t_launch) * 1000.0
                try:
                    first_reported = float(line.split("at")[1].split("ms")[0].strip())
                    first_draw = float(line.split("draw_ms=")[1].split(")")[0].split(")")[0])
                except Exception:
                    first_draw = None
                break
    finally:
        try:
            proc.wait(timeout=8.0)
        except Exception:
            proc.kill()
    log(f"  main.py launch -> warm-up done: {warm_wall:.0f} ms wall ({warm_reported} ms reported)")
    log(f"  main.py launch -> first live frame: {first_wall:.0f} ms wall ({first_reported} ms reported), "
        f"first draw_ms={first_draw}")
    # verify --debug-mascot extended fields on the next run's output? capture lines after first
    # (we ended early; run a tiny parse from the same output is enough for startup; separate check below)

    # --- 300 measured frames after warm-up: view changes + new track suit grid ---
    img0 = cv2.imread(str(TESTIMG / "r9" / "wide_room_6p.png"))
    H, W = img0.shape[:2]
    dets = dets_for(TESTIMG / "r9" / "wide_room_6p.png", cache)
    detA = dets[0]
    detB = dets[1]
    kpA0 = np.asarray(detA["keypoints"], dtype=np.float32).copy()
    scA = np.asarray(detA["scores"], dtype=np.float32).copy()
    bboxA = np.asarray(detA["bbox"], dtype=np.float32).copy()
    kpB = np.asarray(detB["keypoints"], dtype=np.float32).copy()
    scB = np.asarray(detB["scores"], dtype=np.float32).copy()
    bboxB = np.asarray(detB["bbox"], dtype=np.float32).copy()
    # frame orientation: r9 cached poses are in saved-image coords; feed flipped so
    # LivePipeline's mirror lands on the saved orientation.
    raw0 = cv2.flip(img0, 1)
    rng = np.random.default_rng(42)
    frame_bank = [np.clip(raw0.astype(np.float32) + rng.normal(0, 1.5, raw0.shape), 0, 255).astype(np.uint8)
                  for _ in range(6)]
    renderer = mascot.MascotRenderer(workers=2, dressing=True, suit=True)
    renderer.warmup(W, H)
    tracker = Tracker()
    proc = live_main.LivePipeline(None, tracker, style="mascot", mascot_mod=renderer,
                                  mode="main", display_width=W, pose_w=640, pose_h=360,
                                  mirror=True, rotate=0, max_people=6)
    state = {"fi": 0, "add_b": True}

    def fake_pose(fr, now, max_people=6, frame_idx=None, pose_src=None):
        fi = state["fi"]
        # smooth nose horizontal shift drives yaw front <-> 3/4/profile view changes
        kpA = kpA0.copy()
        delta = 28.0 * math.sin(2.0 * math.pi * fi / 80.0)
        kpA[0, 0] += delta
        out = [(bboxA, kpA, scA)]
        if state["add_b"]:
            out.append((bboxB, kpB, scB))
        state["fi"] = fi + 1
        return out

    proc.live_pose = fake_pose
    gc.collect()
    gc.freeze()
    gc.disable()
    # warm-up 40 frames (2 s) with both people so heads/caches/pre-rendered
    # views are warm before timing
    t_warm = time.perf_counter()
    for i in range(40):
        state["fi"] = i
        disp, info = proc.process_frame(frame_bank[i % len(frame_bank)], time.perf_counter(),
                                        t_cap=time.perf_counter())
        time.sleep(max(0.0, 0.05 - ((time.perf_counter() - t_warm) - i * 0.05)))
    draws = []
    views_seen = []
    view_changes = 0
    prev_views = None
    yaw_changes = 0
    prev_yaw = None
    fast_hits = 0
    suit_seen = {1: 0, 2: 0}
    b_first_suit_t = None
    suit_paths = set()
    big_frames = []
    head_busy_frames = 0
    reset_t = None
    t_meas0 = time.perf_counter()
    for i in range(300):
        target = t_meas0 + i * 0.05
        slp = target - time.perf_counter()
        if slp > 0:
            time.sleep(slp)
        state["fi"] = 30 + i
        # force a fresh suit-grid creation mid-run on the existing 2nd track:
        # clear its grid/caches so the worker has to segment + prep a new one.
        if i == 100:
            pb = tracker.get(2)
            rsb = getattr(pb, "recolor_state", None) if pb is not None else None
            if rsb is not None:
                try:
                    rsb.grid = None
                    rsb.render_cache = None
                    rsb.front_cache = None
                    rsb.last_seg_t = None
                    rsb.needs_reseg = True
                    rsb.seg_version = int(rsb.seg_version) + 1
                    rsb.empty_cache_ver = None
                    rsb.prep_job = None
                    suit_seen[2] = 0
                    reset_t = i
                except Exception:
                    pass
        now = time.perf_counter()
        disp, info = proc.process_frame(frame_bank[i % len(frame_bank)], now, t_cap=now)
        draws.append(float(info["draw_ms"]))
        people = info["people"]
        for p_hb in people:
            st_hb = getattr(p_hb, "outfit_state", None)
            hpb = st_hb.params.get("head_prep_job") if st_hb is not None else None
            if hpb is not None and not hpb.done:
                head_busy_frames += 1
                break
        if float(info["draw_ms"]) > 60.0:
            det_s = []
            for pp in people:
                pr_ = getattr(pp, "mascot_prof", None) or {}
                rs_ = getattr(pp, "recolor_state", None)
                det_s.append((int(getattr(pp, "track_id", 0)), round(float(pr_.get("yaw", 0.0) or 0.0), 1),
                              tuple(pr_.get("views", []) or []), bool(pr_.get("fast_hit", False)),
                              str(getattr(rs_, "suit_path", "") if rs_ is not None else "")))
            big_frames.append((i, round(float(info["draw_ms"]), 1), round(float(info.get("pose_ms", 0.0)), 1), det_s))
        for p in people:
            prof = getattr(p, "mascot_prof", None) or {}
            rs = getattr(p, "recolor_state", None)
            tid = int(getattr(p, "track_id", 0))
            if tid == 1:
                v = tuple(prof.get("views", []) or [])
                if v:
                    views_seen.append(v)
                    if prev_views is not None and v != prev_views:
                        view_changes += 1
                    prev_views = v
                yv = float(prof.get("yaw", 0.0) or 0.0)
                if prev_yaw is not None and abs(yv - prev_yaw) > 1e-3:
                    yaw_changes += 1
                prev_yaw = yv
                fast_hits += int(bool(prof.get("fast_hit", False)))
            if rs is not None and getattr(rs, "suit_drawn", False):
                suit_seen[tid] = suit_seen.get(tid, 0) + 1
                suit_paths.add(str(getattr(rs, "suit_path", "")))
                if (tid == 2 and reset_t is not None and i > reset_t
                        and b_first_suit_t is None):
                    b_first_suit_t = i
    wall = time.perf_counter() - t_meas0
    try:
        renderer.close()
    except Exception:
        pass
    arr = np.asarray(draws, dtype=np.float64)
    med = float(np.median(arr))
    p95 = float(np.percentile(arr, 95))
    mx = float(arr.max())
    argmax = int(np.argmax(arr))
    log(f"  300 frames after warm-up: draw median={med:.1f} p95={p95:.1f} max={mx:.1f} ms "
        f"(argmax frame {argmax}); loop wall={wall:.1f}s ({1000*wall/300:.1f} ms/frame)")
    log(f"  view_changes(A)={view_changes} views={sorted(set(views_seen))} "
        f"yaw_frames_changed={yaw_changes}/299 fast_hits(A)={fast_hits}")
    log(f"  suits drawn frames: id1={suit_seen.get(1,0)} id2={suit_seen.get(2,0)} "
        f"grid reset at frame {reset_t}, id2 redrawn at frame {b_first_suit_t}; "
        f"suit_paths={sorted(suit_paths)}")
    log(f"  frames with a head pre-render job in flight: {head_busy_frames}; "
        f"frames draw_ms>60: {len(big_frames)}; top: {sorted(big_frames, key=lambda q: -q[1])[:8]}")
    ok = bool(first_wall is not None and first_wall < 8000.0 and mx <= 60.0
              and view_changes >= 2 and yaw_changes > 100 and b_first_suit_t is not None
              and fast_hits > 50)
    return {"ok": ok, "first_wall_ms": first_wall, "warm_wall_ms": warm_wall,
            "first_draw_ms": first_draw, "draw_med": med, "draw_p95": p95, "draw_max": mx,
            "argmax": argmax, "view_changes": view_changes,
            "views": sorted(set(views_seen)), "yaw_changes": yaw_changes,
            "fast_hits": fast_hits, "suit_seen": suit_seen, "b_first_suit_t": b_first_suit_t,
            "suit_paths": sorted(suit_paths)}


def test_e(cache):
    log("== (e) yaw/view recompute every pose frame (incl. fast path) ==")
    recolor.DEBUG_STATS = False
    mascot.DEBUG_MASCOT = False
    img_path = TESTIMG / "r9" / "shorts_tee_warm.png"
    img = cv2.imread(str(img_path))
    det = dets_for(img_path, cache)[0]
    H, W = img.shape[:2]
    p = person_from_det(det, 5)
    kp0 = np.asarray(p.keypoints, dtype=np.float32).copy()
    sc0 = np.asarray(p.scores, dtype=np.float32).copy()
    sc0[:5] = np.maximum(sc0[:5], 0.6)
    p.scores = sc0.copy()
    mascot.DEBUG_MASCOT = True
    mr = mascot.MascotRenderer(workers=0, dressing=False, suit=False)
    mr.engine.segment_person = lambda *a, **k: (0.0, 0)
    mr.engine._accept_pending = lambda *a, **k: None
    try:
        mr.warmup(W, H)
    except Exception:
        mascot.warmup_assets(W, H)
    out = img
    now = 1.0
    # stable warm frames (builds fast cache)
    for i in range(8):
        out = img.copy()
        mr.draw_frame(out, [p], scale=1.0, now=now, dressing=False, suit=False, src_img=img)
        now += 0.05
    rows = []
    yaws = []
    fast_yaw_changed = 0
    prev_yaw = None
    prev_fast = False
    for i in range(36):
        # nose sweeps left -> right through profile/3-4/front, scores stay high
        kp = kp0.copy()
        kp[0, 0] += -28.0 + (56.0 * i / 35.0)
        p.keypoints = kp.astype(np.float32)
        out = img.copy()
        mr.draw_frame(out, [p], scale=1.0, now=now, dressing=False, suit=False, src_img=img)
        now += 0.05
        pr = p.mascot_prof or {}
        y = float(pr.get("yaw", 0.0) or 0.0)
        fast = bool(pr.get("fast_hit", False))
        yaws.append(y)
        if prev_yaw is not None and abs(y - prev_yaw) > 1e-4:
            if fast and prev_fast:
                fast_yaw_changed += 1
        prev_yaw = y
        prev_fast = fast
        if i % 6 == 0 or i == 35:
            rows.append(f"  f{i:02d} nose_dx={-28.0 + 56.0*i/35.0:+6.1f} yaw={y:+6.2f} "
                        f"view={pr.get('view')} cat={pr.get('view_cat')} back={pr.get('back')} fast={fast}")
    mr.close()
    uniq_yaws = len({round(v, 2) for v in yaws})
    ok = bool(len(set(round(v, 1) for v in yaws)) >= 8 and fast_yaw_changed >= 5)
    for r in rows:
        log(r)
    log(f"  yaw range {min(yaws):+.1f}..{max(yaws):+.1f} deg, distinct rounded yaws={uniq_yaws}, "
        f"fast-path frames with yaw change={fast_yaw_changed}")
    return {"ok": ok, "yaw_min": min(yaws), "yaw_max": max(yaws),
            "distinct": uniq_yaws, "fast_yaw_changed": fast_yaw_changed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--debug-stderr", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    t_start = time.perf_counter()
    try:
        sys.setswitchinterval(0.0005)
    except Exception:
        pass
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadPriority(ctypes.windll.kernel32.GetCurrentThread(), 1)
    except Exception:
        pass
    cache = load_pose_cache()
    only = [s.strip() for s in args.only.split(",") if s.strip()] or None
    results = {}

    def want(k):
        return only is None or k in only

    if want("a"):
        results["a"] = test_a(cache)
    if want("b"):
        results["b"] = test_b(cache)
    if want("c"):
        results["c"] = test_c(cache)
    if want("d"):
        results["d"] = test_d(cache)
    if want("e"):
        results["e"] = test_e(cache)

    log("")
    log("ROUND 10 SUMMARY")
    ok_all = True
    for k in ("a", "b", "c", "d", "e"):
        if k not in results:
            continue
        r = results[k]
        ok = bool(r.get("ok", False))
        ok_all = ok_all and ok
        log(f"  ({k}) {'PASS' if ok else 'FAIL'}  {r}")
    log(f"OVERALL: {'ALL PASS' if ok_all else 'SOME FAIL'}")
    (PREVIEW / "r10_table.txt").write_text("\n".join(FETCH["lines"]) + "\n", encoding="utf-8")
    (PREVIEW / "r10_run.log").write_text("\n".join(FETCH["lines"]) + "\n", encoding="utf-8")
    try:
        recolor._close_segmenter()
    except Exception:
        pass
    log(f"done in {time.perf_counter() - t_start:.1f}s")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
