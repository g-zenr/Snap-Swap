"""Synthetic close-heads name-tag harness (no camera, no private data).

Composes frames from CC0 photos in testimg/ with heads 0.5-1.5 head-widths
apart, overlapping 3x-head crops, different face sizes, mirrored and crossed
trajectories.  Enrolls ONE photo (holding_phone_white_blouse.jpg) as "Guest"
into a temporary npz in preview/ (never prototype/private), then drives the
real faces.FaceWorker/label_people + track.Tracker loop the same way main.py's
face_hook does.  The old faces.py/track.py snapshots (preview/names_old_*.py)
run on the same frames for the before table.

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/names_eval.py
Writes preview/names_table.txt and preview/names_<case>.png.
"""
import json
import math
import os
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

import faces  # noqa: E402
import outfit  # noqa: E402
import track  # noqa: E402
import names_old_faces  # noqa: E402
import names_old_track  # noqa: E402
import main as live_main  # noqa: E402

TESTIMG = ROOT / "testimg"
IDENTITY = "Guest"
POSE_JSON = HERE / "names_source_poses.json"

SOURCES = {
    "R": "holding_phone_white_blouse.jpg",  # enrolled as Guest
    "A": "holding_jars_white_tee.jpg",
    "B": "dim_bus_stop.jpg",
    "C": "standing_woman_dark.jpg",
}

CANVAS_W, CANVAS_H = 960, 640
FRAME_DT = 0.1
SIM_START = 10.0


class Source:
    def __init__(self, key, img, face_row, pose):
        self.key = key
        self.img = img
        self.face_row = np.asarray(face_row, dtype=np.float32)
        self.kp = np.asarray(pose["keypoints"], dtype=np.float32)
        self.sc = np.asarray(pose["scores"], dtype=np.float32)
        self.bbox = np.asarray(pose["bbox"], dtype=np.float32)
        side, _src = faces._head_side_sub(self.kp, self.sc)
        self.head = float(side)
        self.fw = float(self.face_row[2])
        self.fh = float(self.face_row[3])
        self.nose = self.kp[0].astype(np.float32)


def load_sources(engine):
    poses = json.loads(POSE_JSON.read_text(encoding="utf-8"))
    out = {}
    for key, photo in SOURCES.items():
        img = cv2.imread(str(TESTIMG / photo))
        if img is None:
            raise RuntimeError(f"missing test image {photo}")
        rows = engine.detect_faces(img)
        if rows is None or len(rows) == 0:
            raise RuntimeError(f"no face detected in {photo}")
        areas = rows[:, 2] * rows[:, 3]
        row = rows[int(np.argmax(areas))]
        out[key] = Source(key, img, row, poses[photo])
    return out


def head_px(src, fw_target):
    return src.head * (fw_target / src.fw)


def make_cutout(src, fw_target, cache):
    ck = (src.key, round(float(fw_target), 2))
    if ck in cache:
        return cache[ck]
    scale = fw_target / src.fw
    fx, fy, fw, fh = src.face_row[:4]
    nx, ny = float(src.nose[0]), float(src.nose[1])
    h, w = src.img.shape[:2]
    x1 = max(0, int(round(nx - 1.5 * fw)))
    x2 = min(w, int(round(nx + 1.5 * fw)))
    y1 = max(0, int(round(fy - 0.35 * fh)))
    y2 = min(h, int(round(fy + 2.0 * fh)))
    crop = src.img[y1:y2, x1:x2]
    tw = max(8, int(round((x2 - x1) * scale)))
    th = max(8, int(round((y2 - y1) * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (tw, th), interpolation=interp)
    mask = cv2.GaussianBlur(np.ones((th, tw), np.float32), (0, 0), 2.0)
    out = {
        "img": resized,
        "mask": mask,
        "scale": scale,
        "origin": (x1, y1),
        "nose": (nx, ny),
        "face": (fx, fy, fw, fh),
        "src": src,
    }
    cache[ck] = out
    return out


def _carve(mask, placed_face, left, top, margin=0.14):
    x1, y1, x2, y2 = placed_face
    ex = (x2 - x1) * margin
    ey = (y2 - y1) * margin
    gx1, gy1 = x1 - ex, y1 - ey
    gx2, gy2 = x2 + ex, y2 + ey
    lx1 = max(0, int(math.floor(gx1 - left)))
    ly1 = max(0, int(math.floor(gy1 - top)))
    lx2 = min(mask.shape[1], int(math.ceil(gx2 - left)))
    ly2 = min(mask.shape[0], int(math.ceil(gy2 - top)))
    if lx2 > lx1 and ly2 > ly1:
        mask[ly1:ly2, lx1:lx2] = 0.0


def compose_frame(case, sources, cutout_cache, fi):
    W, H = CANVAS_W, CANVAS_H
    # Background: neutral grey-blue gradient (procedural).
    if "bg" not in cutout_cache:
        yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
        xx = np.linspace(0, 1, W, dtype=np.float32)[None, :]
        bg = np.zeros((H, W, 3), np.uint8)
        bg[..., 0] = (68 + 24 * yy + 8 * xx).astype(np.uint8)
        bg[..., 1] = (76 + 20 * yy + 8 * xx).astype(np.uint8)
        bg[..., 2] = (86 + 18 * yy + 8 * xx).astype(np.uint8)
        cutout_cache["bg"] = bg
    frame = cutout_cache["bg"].copy()

    parts = case["parts"]
    positions = case["motion"](fi, case["frames"]) if "motion" in case else {
        part.get("id", part["who"]): part["pos"] for part in parts
    }
    placements = []
    for idx, part in enumerate(parts):
        src = sources[part["who"]]
        cut = make_cutout(src, part["fw"], cutout_cache)
        tx, ty = positions[part.get("id", part["who"])]
        scale = cut["scale"]
        ox = (cut["nose"][0] - cut["origin"][0]) * scale
        oy = (cut["nose"][1] - cut["origin"][1]) * scale
        left = int(round(tx - ox))
        top = int(round(ty - oy))
        off = np.array(
            [
                left - cut["origin"][0] * scale,
                top - cut["origin"][1] * scale,
            ],
            dtype=np.float32,
        )
        fx, fy, fw, fh = cut["face"]
        face_rect = (
            fx * scale + float(off[0]),
            fy * scale + float(off[1]),
            (fx + fw) * scale + float(off[0]),
            (fy + fh) * scale + float(off[1]),
        )
        placements.append(
            {
                "idx": idx,
                "part": part,
                "cut": cut,
                "left": left,
                "top": top,
                "off": off,
                "face_rect": face_rect,
                "head": head_px(src, part["fw"]),
            }
        )

    paste_order = case.get("paste_order")
    if paste_order is None:
        paste_order = list(range(len(parts)))
    placed_faces = []
    for idx in paste_order:
        pl = placements[idx]
        cut = pl["cut"]
        img = cut["img"]
        mask = cut["mask"].copy()
        left, top = pl["left"], pl["top"]
        for pf in placed_faces:
            _carve(mask, pf, left, top)
        x1 = max(0, left)
        y1 = max(0, top)
        x2 = min(W, left + img.shape[1])
        y2 = min(H, top + img.shape[0])
        if x2 > x1 and y2 > y1:
            sx1, sy1 = x1 - left, y1 - top
            sx2, sy2 = sx1 + (x2 - x1), sy1 + (y2 - y1)
            m = cv2.GaussianBlur(mask[sy1:sy2, sx1:sx2], (0, 0), 1.2)[..., None]
            roi = frame[y1:y2, x1:x2].astype(np.float32)
            src_roi = img[sy1:sy2, sx1:sx2].astype(np.float32)
            frame[y1:y2, x1:x2] = np.clip(roi * (1.0 - m) + src_roi * m, 0, 255).astype(np.uint8)
        placed_faces.append(pl["face_rect"])

    # Detections/keypoints with deterministic per-frame jitter.
    rng = np.random.default_rng(case["seed"] * 100003 + fi)
    dets = []
    gts = []
    jitter = float(case.get("jitter", 1.0))
    for pl in placements:
        cut = pl["cut"]
        src = cut["src"]
        scale = cut["scale"]
        off = pl["off"]
        kp = src.kp * scale + off
        sc = src.sc.copy()
        head = pl["head"]
        kp = kp + rng.normal(0.0, 0.012 * jitter * head, size=kp.shape).astype(np.float32)
        sc = np.clip(sc + rng.normal(0.0, 0.008, size=sc.shape), 0.0, 1.15).astype(np.float32)
        bb = src.bbox * scale + np.array([off[0], off[1], off[0], off[1]], np.float32)
        bb[0] = max(0.0, min(W - 1.0, float(bb[0])))
        bb[1] = max(0.0, min(H - 1.0, float(bb[1])))
        bb[2] = max(bb[0] + 2.0, min(float(W), float(bb[2])))
        bb[3] = max(bb[1] + 2.0, min(float(H), float(bb[3])))
        dets.append((bb.astype(np.float32), kp.astype(np.float32), sc))
        gts.append({"who": pl["part"]["who"], "gt": pl["part"]["gt"]})

    if case.get("mirror"):
        frame = cv2.flip(frame, 1)
        for i, (bb, kp, sc) in enumerate(dets):
            kp = kp.copy()
            kp[:, 0] = (CANVAS_W - 1) - kp[:, 0]
            bb = bb.copy()
            x1, x2 = float(bb[0]), float(bb[2])
            bb[0] = max(0.0, min(CANVAS_W - 1.0, (CANVAS_W - 1) - x2))
            bb[2] = max(bb[0] + 2.0, min(float(CANVAS_W), (CANVAS_W - 1) - x1))
            dets[i] = (bb, kp.astype(np.float32), sc)

    noise = rng.normal(0.0, 1.3, size=frame.shape).astype(np.float32)
    frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return frame, dets, gts


def _pair_centered(parts_spec, sources):
    """Place parts around centre from a list of (who, fw, gt, dx_heads, dy_px)."""
    by_key = {s["who"]: s for s in parts_spec}
    ref = next((s for s in parts_spec if s.get("ref")), parts_spec[0])
    ref_head = head_px(sources[ref["who"]], ref["fw"])
    cx, cy = CANVAS_W * 0.5, CANVAS_H * 0.5
    out = []
    for spec in parts_spec:
        head = head_px(sources[spec["who"]], spec["fw"])
        mean_head = 0.5 * (ref_head + head)
        # dx_heads is measured between this nose and the reference nose.
        pos = (
            cx + float(spec.get("dx_heads", 0.0)) * mean_head,
            cy + float(spec.get("dy_px", 0.0)),
        )
        out.append(
            {
                "who": spec["who"],
                "fw": spec["fw"],
                "gt": spec.get("gt"),
                "pos": pos,
            }
        )
    return out


def make_cases(sources):
    cases = []

    # 1. Live bug shape: enrolled face larger, heads 1 head-width apart.
    # Old code picks Guest's larger face for A's crop -> A also tagged Guest.
    cases.append(
        {
            "name": "pair_1.0_enrolled_bigger",
            "frames": 80,
            "seed": 1,
            "mirror": False,
            "parts": _pair_centered(
                [
                    {"who": "R", "fw": 132, "gt": IDENTITY, "ref": True, "dx_heads": 0.0},
                    {"who": "A", "fw": 98, "gt": None, "dx_heads": 1.0},
                ],
                sources,
            ),
        }
    )

    # 2. Heads 0.5 head-widths apart, non-enrolled face larger and behind.
    cases.append(
        {
            "name": "pair_0.5_occluded_bigger",
            "frames": 80,
            "seed": 2,
            "mirror": False,
            "paste_order": [0, 1],
            "parts": _pair_centered(
                [
                    {"who": "R", "fw": 110, "gt": IDENTITY, "ref": True, "dx_heads": 0.0},
                    {"who": "A", "fw": 152, "gt": None, "dx_heads": 0.5},
                ],
                sources,
            ),
        }
    )

    # 3. Non-enrolled face larger; old code picks it for Guest's crop (miss).
    cases.append(
        {
            "name": "pair_0.9_other_larger",
            "frames": 80,
            "seed": 3,
            "mirror": False,
            "paste_order": [0, 1],
            "parts": _pair_centered(
                [
                    {"who": "R", "fw": 95, "gt": IDENTITY, "ref": True, "dx_heads": 0.0},
                    {"who": "A", "fw": 142, "gt": None, "dx_heads": 0.9},
                ],
                sources,
            ),
        }
    )

    # 4. Heads 1.5 head-widths apart, mirrored.
    cases.append(
        {
            "name": "pair_1.5_mirrored",
            "frames": 80,
            "seed": 4,
            "mirror": True,
            "parts": _pair_centered(
                [
                    {"who": "R", "fw": 105, "gt": IDENTITY, "ref": True, "dx_heads": 0.0},
                    {"who": "B", "fw": 122, "gt": None, "dx_heads": 1.5},
                ],
                sources,
            ),
        }
    )

    # 5. Three people, enrolled face larger, both others close on each side.
    cases.append(
        {
            "name": "triple_0.95_1.15",
            "frames": 80,
            "seed": 5,
            "mirror": False,
            "parts": _pair_centered(
                [
                    {"who": "R", "fw": 125, "gt": IDENTITY, "ref": True, "dx_heads": 0.0},
                    {"who": "A", "fw": 102, "gt": None, "dx_heads": 0.95},
                    {"who": "B", "fw": 96, "gt": None, "dx_heads": -1.15},
                ],
                sources,
            ),
        }
    )

    # 6. Four people, mixed sizes, mirrored.
    cases.append(
        {
            "name": "quad_mixed_mirrored",
            "frames": 80,
            "seed": 6,
            "mirror": True,
            "parts": _pair_centered(
                [
                    {"who": "R", "fw": 112, "gt": IDENTITY, "ref": True, "dx_heads": 0.0},
                    {"who": "A", "fw": 128, "gt": None, "dx_heads": 0.95},
                    {"who": "B", "fw": 94, "gt": None, "dx_heads": 2.15},
                    {"who": "C", "fw": 124, "gt": None, "dx_heads": -1.10},
                ],
                sources,
            ),
        }
    )

    # 7. Two tracks cross/swap positions mid-sequence.
    def swap_motion(fi, n_frames):
        if fi <= 12:
            f = 0.0
        elif fi >= 36:
            f = 1.0
        else:
            f = (fi - 12) / 24.0
            f = f * f * (3.0 - 2.0 * f)
        xr = 365.0 + (595.0 - 365.0) * f
        xa = 595.0 + (365.0 - 595.0) * f
        return {"R": (xr, 292.0), "A": (xa, 312.0)}

    cases.append(
        {
            "name": "swap_crossing",
            "frames": 90,
            "seed": 7,
            "mirror": False,
            "motion": swap_motion,
            "paste_order": [0, 1],
            "parts": [
                {"who": "R", "fw": 115, "gt": IDENTITY, "pos": (365.0, 292.0)},
                {"who": "A", "fw": 105, "gt": None, "pos": (595.0, 312.0)},
            ],
        }
    )
    return cases


def _old_engine(template_path):
    eng = names_old_faces.FaceEngine(load_templates=False)
    names, feats = faces.load_faces(template_path)
    eng.names = names
    if feats.size:
        eng.feats = np.stack([faces._normalize(f) for f in feats]).astype(np.float32)
    else:
        eng.feats = np.zeros((0, 128), dtype=np.float32)
    return eng


def _needs_face(people, now):
    for p in people:
        if float(p.scores[0]) > 0.3 and now - p.last_face_try_t >= 1.0:
            return True
    return False


def _copy_for_preview(p):
    return track.Person(
        track_id=int(p.track_id),
        bbox=np.array(p.bbox, dtype=np.float32, copy=True),
        keypoints=np.array(p.keypoints, dtype=np.float32, copy=True),
        scores=np.array(p.scores, dtype=np.float32, copy=True),
        last_seen=float(p.last_seen),
        name=p.name,
        match_score=float(p.match_score),
        last_match_t=float(p.last_match_t),
        last_face_try_t=float(p.last_face_try_t),
    )


def run_sequence(case, sources, cutout_cache, template_path, mode, capture_preview=False):
    if mode == "old":
        engine = _old_engine(template_path)
        worker = names_old_faces.FaceWorker(engine=engine)
        tracker = names_old_track.Tracker()
    else:
        engine = faces.FaceEngine(templates_path=template_path)
        worker = faces.FaceWorker(engine=engine)
        tracker = track.Tracker()
    worker.start()

    frames = case["frames"]
    wrong_frames = 0
    wrong_track_frames = 0
    shared_frames = 0
    right_frames = 0
    first_correct_frame = None
    first_correct_t = None
    preview_frame = None
    preview_people = None
    preview_now = None
    name_hist = []

    try:
        for fi in range(frames):
            frame, dets, gts = compose_frame(case, sources, cutout_cache, fi)
            now = SIM_START + fi * FRAME_DT
            people = tracker.update(dets, now)
            # Same drain/apply/submit logic as main.py's face_hook (including
            # the round-5 stale-result guard in _apply_face_result).
            for tid, name, score, last_match_t, last_try_t in worker.drain():
                p = tracker.get(tid)
                if p is None:
                    continue
                live_main._apply_face_result(p, name, score, last_match_t, last_try_t, now)
            if not worker.busy() and _needs_face(people, now):
                worker.submit(frame, people, (frame.shape[1], frame.shape[0]), now)
                deadline = time.perf_counter() + 10.0
                while worker.busy() and time.perf_counter() < deadline:
                    time.sleep(0.001)

            # Map track -> ground-truth person by exact detection bbox.
            gt_by_track = {}
            used = set()
            for p in people:
                best_j = None
                best_err = float("inf")
                for j, (bb, _kp, _sc) in enumerate(dets):
                    if j in used:
                        continue
                    err = float(np.max(np.abs(np.asarray(p.bbox) - np.asarray(bb))))
                    if err < best_err:
                        best_err = err
                        best_j = j
                if best_j is not None and best_err < 1e-3:
                    used.add(best_j)
                    gt_by_track[int(p.track_id)] = gts[best_j]["gt"]

            tags = {int(p.track_id): (p.name if p.name else None) for p in people}
            frame_wrong = any(
                tags[tid] is not None and tags[tid] != gt_by_track.get(tid)
                for tid in tags
            )
            if frame_wrong:
                wrong_frames += 1
            for tid in tags:
                if tags[tid] is not None and tags[tid] != gt_by_track.get(tid):
                    wrong_track_frames += 1
            shown = [v for v in tags.values() if v is not None]
            if len(shown) != len(set(shown)):
                shared_frames += 1
            right_here = any(
                tags[tid] == IDENTITY and gt_by_track.get(tid) == IDENTITY
                for tid in tags
            )
            if right_here:
                right_frames += 1
                if first_correct_frame is None:
                    first_correct_frame = fi
                    first_correct_t = fi * FRAME_DT
            name_hist.append({gt_by_track.get(tid): tags[tid] for tid in tags})
            if capture_preview and any(v is not None for v in tags.values()):
                preview_frame = frame.copy()
                preview_people = [_copy_for_preview(p) for p in people]
                preview_now = now
    finally:
        worker.stop()
        worker.join(timeout=2.0)

    return {
        "case": case["name"],
        "mode": mode,
        "frames": frames,
        "wrong_frames": wrong_frames,
        "wrong_track_frames": wrong_track_frames,
        "shared_frames": shared_frames,
        "right_frames": right_frames,
        "right_pct": 100.0 * right_frames / float(frames),
        "first_correct_frame": first_correct_frame,
        "first_correct_s": first_correct_t,
        "preview_frame": preview_frame,
        "preview_people": preview_people,
        "preview_now": preview_now,
        "name_hist": name_hist,
    }


def render_preview(path, frame, people, now):
    t0 = now or 0.0
    # Warm outfit alpha fades in on scratch frames, then draw once on the real one.
    for step in range(14):
        scratch = frame.copy()
        for p in people:
            outfit.draw_outfit(scratch, p, scale=1.0, now=t0 + step * 0.05)
    disp = frame.copy()
    for p in people:
        outfit.draw_outfit(disp, p, scale=1.0, now=t0 + 15 * 0.05)
    for p in people:
        if p.name:
            outfit.name_tag(disp, p, p.name, scale=1.0)
    cv2.imwrite(str(path), disp)


def enroll_template(sources, engine, path):
    src = sources["R"]
    feat = engine.embed(src.img, src.face_row)
    faces.save_faces([IDENTITY], feat[None, :], path)
    return feat


def fmt_time(v):
    return "never" if v is None else f"{v:.1f}s"


def main():
    t_all = time.perf_counter()
    engine = faces.FaceEngine(load_templates=False)
    sources = load_sources(engine)
    cases = make_cases(sources)
    temp_path = HERE / f"names_tmp_templates_{os.getpid()}.npz"
    try:
        enroll_template(sources, engine, temp_path)
        # Verify the new FaceEngine reads an alternate npz (not private/faces.npz).
        check_engine = faces.FaceEngine(templates_path=temp_path)
        assert check_engine.names == [IDENTITY]
        print(f"[names] temp templates: {temp_path.name} names={check_engine.names}", flush=True)

        cutout_cache = {}
        rows = []
        for case in cases:
            new_res = run_sequence(
                case, sources, cutout_cache, temp_path, "new", capture_preview=True
            )
            old_res = run_sequence(case, sources, cutout_cache, temp_path, "old")
            rows.append(new_res)
            rows.append(old_res)
            if new_res["preview_frame"] is not None:
                out_png = HERE / f"names_{case['name']}.png"
                render_preview(
                    out_png,
                    new_res["preview_frame"],
                    new_res["preview_people"],
                    new_res["preview_now"],
                )
            for res in (old_res, new_res):
                print(
                    f"[names] {res['mode']:3s} {res['case']:26s} "
                    f"wrong={res['wrong_frames']:3d} wrongtf={res['wrong_track_frames']:3d} "
                    f"shared={res['shared_frames']:3d} right={res['right_pct']:5.1f}% "
                    f"first={fmt_time(res['first_correct_s'])}",
                    flush=True,
                )

        # Extra direct check of the 0.08 margin rule: two copies of the same
        # enrolled face in one pass must not both get the name (their scores
        # for Guest are within 0.08, so nobody gets it).
        head_r = head_px(sources["R"], 110)
        sep_r = 1.15 * head_r
        cx0, cy0 = CANVAS_W * 0.5, CANVAS_H * 0.5
        margin_case = {
            "name": "margin_duplicate",
            "frames": 40,
            "seed": 11,
            "mirror": False,
            "parts": [
                {"who": "R", "id": "R1", "fw": 110, "gt": IDENTITY,
                 "pos": (cx0 - 0.5 * sep_r, cy0)},
                {"who": "R", "id": "R2", "fw": 110, "gt": None,
                 "pos": (cx0 + 0.5 * sep_r, cy0)},
            ],
        }
        margin_new = run_sequence(margin_case, sources, cutout_cache, temp_path, "new")
        margin_old = run_sequence(margin_case, sources, cutout_cache, temp_path, "old")
        print(
            "[names] margin_duplicate new "
            f"right_frames={margin_new['right_frames']} shared={margin_new['shared_frames']} "
            f"wrong={margin_new['wrong_frames']} | old shared={margin_old['shared_frames']} "
            f"wrong={margin_old['wrong_frames']}",
            flush=True,
        )

        # Table
        lines = []
        lines.append("Synthetic name-tag harness (CC0 testimg photos, one identity Guest enrolled)")
        lines.append(
            "Frames per case: 80 (90 for swap_crossing). "
            "wrong-name frames = frames with any tag on the wrong person; "
            "shared = frames with the same name on two tracks; "
            "right% = frames where the enrolled person shows Guest; "
            "first = simulated seconds to first correct Guest tag."
        )
        lines.append("")
        header = (
            f"{'case':26s} {'mode':4s} {'frames':>6s} {'wrong_frames':>12s} "
            f"{'wrong_trackframes':>17s} {'shared_frames':>13s} {'right%':>8s} "
            f"{'first_correct':>13s}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for res in rows:
            lines.append(
                f"{res['case']:26s} {res['mode']:4s} {res['frames']:6d} "
                f"{res['wrong_frames']:12d} {res['wrong_track_frames']:17d} "
                f"{res['shared_frames']:13d} {res['right_pct']:7.1f}% "
                f"{fmt_time(res['first_correct_s']):>13s}"
            )
        lines.append("-" * len(header))
        for mode in ("old", "new"):
            tot_frames = sum(r["frames"] for r in rows if r["mode"] == mode)
            lines.append(
                f"TOTAL {mode:3s}: frames={tot_frames} "
                f"wrong_name_frames={sum(r['wrong_frames'] for r in rows if r['mode'] == mode)} "
                f"wrong_track_frames={sum(r['wrong_track_frames'] for r in rows if r['mode'] == mode)} "
                f"shared_name_frames={sum(r['shared_frames'] for r in rows if r['mode'] == mode)} "
                f"right_name_frames={sum(r['right_frames'] for r in rows if r['mode'] == mode)}"
            )
        lines.append("")
        lines.append(
            "margin_duplicate (two copies of enrolled face, 1.15 heads apart): "
            f"new right={margin_new['right_frames']}/40 shared={margin_new['shared_frames']} "
            f"wrong={margin_new['wrong_frames']} first={fmt_time(margin_new['first_correct_s'])} | "
            f"old right={margin_old['right_frames']}/40 shared={margin_old['shared_frames']} "
            f"wrong={margin_old['wrong_frames']}"
        )
        table_path = HERE / "names_table.txt"
        table_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines), flush=True)
        print(f"[names] wrote {table_path.name}, elapsed {time.perf_counter() - t_all:.1f}s", flush=True)
    finally:
        try:
            temp_path.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    main()
