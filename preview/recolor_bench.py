"""Two-person 1280x720 live-loop benchmark for the recolor renderer (no camera).

Builds a synthetic 1280x720 frame with two people taken from the CC0 test
photos (scaled to typical CCTV size on a grey room canvas), runs the same
pose -> tracker -> recolor path as main.py --display main (pose on a 640x360
copy, draw on the 1280x720 display frame) for a number of frames and prints
medians for: pose, recolor draw (main thread), segmentation per person
(background workers), recolor per person, and whole frame.

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/recolor_bench.py [--frames 80]
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import recolor  # noqa: E402
from pose import make_pose, detect  # noqa: E402
from track import Tracker  # noqa: E402

TESTIMG = ROOT / "testimg"


def _paste(canvas, photo_path, person_frac_h, cx, feet_y):
    im = cv2.imread(str(photo_path))
    # bounding box of the person in the photo is estimated from the cached pose
    # (fall back to central 80%) -- only used to scale to a target height.
    H, W = im.shape[:2]
    # target person height -> scale photo so the person occupies person_frac_h of 720
    h, w = im.shape[:2]
    target_person = person_frac_h * 720
    # crude person height fraction per chosen photo (measured visually):
    frac = {"standing_woman_dark.jpg": 0.70, "seated_laptop_back34.jpg": 0.62,
            "seated_laptop_front34.jpg": 0.68, "standing_man_hoodie.jpg": 0.85,
            "holding_jars_white_tee.jpg": 0.66, "seated_tshirt_shorts.jpg": 0.90}.get(photo_path.name, 0.75)
    s = target_person / (h * frac)
    nw, nh = max(2, int(round(w * s))), max(2, int(round(h * s)))
    r = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
    x0 = int(round(cx - nw / 2))
    y0 = int(round(feet_y - nh * (frac + (1 - frac) * 0.5)))
    x0 = max(0, min(canvas.shape[1] - nw, x0))
    y0 = max(0, min(canvas.shape[0] - nh, y0))
    a = np.zeros((nh, nw), np.float32)
    m = 14
    if nh > 2 * m and nw > 2 * m:
        a[m:-m, m:-m] = 1.0
        a = cv2.GaussianBlur(a, (0, 0), 8.0)[..., None]
    else:
        a[...] = 1.0
    roi = canvas[y0:y0 + nh, x0:x0 + nw]
    canvas[y0:y0 + nh, x0:x0 + nw] = roi * (1 - a) + r * a


def build_scene():
    H, W = 720, 1280
    canvas = np.full((H, W, 3), (104, 100, 98), np.float32)
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    canvas *= (1.0 - 0.25 * yy)
    canvas[H * 2 // 3:] *= 0.8
    canvas = cv2.GaussianBlur(canvas, (0, 0), 2.0)
    _paste(canvas, TESTIMG / "standing_woman_dark.jpg", 0.47, 300, 690)
    _paste(canvas, TESTIMG / "seated_laptop_front34.jpg", 0.62, 930, 690)
    canvas += np.random.default_rng(3).normal(0, 2.0, canvas.shape).astype(np.float32)
    return np.clip(canvas, 0, 255).astype(np.uint8)


def stats_line(name, vals):
    a = np.asarray(vals, dtype=np.float64)
    print(f"{name}: n={len(a)} min={a.min():.1f} median={np.median(a):.1f} p95={np.percentile(a, 95):.1f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=80)
    ap.add_argument("--style", choices=["recolor", "sticker"], default="recolor")
    args = ap.parse_args()
    scene = build_scene()
    body = make_pose("balanced")
    tracker = Tracker()
    outfit = None
    renderer = None
    if args.style == "recolor":
        renderer = recolor.RecolorRenderer(workers=recolor.DEFAULT_WORKERS)
    else:
        import outfit as outfit_mod
        outfit = outfit_mod
    # warm-up pose & models
    small = cv2.resize(scene, (640, 360), interpolation=cv2.INTER_AREA)
    detect(body, small, 4)

    pose_ms, draw_ms, whole_ms, rec_ms = [], [], [], []
    seg_ms = []
    seen_counts = {}
    prev_counts = {}
    t_end_all = time.perf_counter() + 0.0
    t_start = time.perf_counter()
    for i in range(args.frames):
        dx = int(round(3.0 * np.sin(i * 0.15)))
        dy = int(round(1.5 * np.cos(i * 0.11)))
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        framed = cv2.warpAffine(scene, M, (scene.shape[1], scene.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        t0 = time.perf_counter()
        pose_frame = cv2.resize(framed, (640, 360), interpolation=cv2.INTER_AREA)
        dets = detect(body, pose_frame, 4)
        t1 = time.perf_counter()
        now = t1
        people = tracker.update(dets, now)
        disp = cv2.resize(framed, (1280, 720), interpolation=cv2.INTER_LINEAR)
        kp_scale = (1280 / 640.0, 720 / 360.0)
        if args.style == "recolor":
            st = renderer.draw_frame(disp, people, scale=kp_scale, now=now)
            rec_ms.append(st["recolor_ms"] / max(1, len(people)))
            for p in people:
                s = getattr(p, "recolor_state", None)
                if s is None:
                    continue
                c = s.seg_count
                pc = prev_counts.get(p.track_id, 0)
                if c > pc and s.last_seg_ms:
                    seg_ms.append(s.last_seg_ms)
                prev_counts[p.track_id] = c
        else:
            for p in people:
                outfit.draw_outfit(disp, p, scale=kp_scale, now=now)
        t2 = time.perf_counter()
        pose_ms.append((t1 - t0) * 1000.0)
        draw_ms.append((t2 - t1) * 1000.0)
        whole_ms.append((t2 - t0) * 1000.0)
        time.sleep(0.002)
    elapsed = time.perf_counter() - t_start
    if renderer is not None:
        renderer.close()
    print(f"style={args.style} frames={args.frames} elapsed={elapsed:.2f}s avg_fps={args.frames / elapsed:.1f} "
          f"people_last={len(people)}")
    stats_line("pose_ms", pose_ms)
    stats_line("draw_ms (main thread, all people)", draw_ms)
    stats_line("whole_frame_ms (pose + draw)", whole_ms)
    if args.style == "recolor":
        stats_line("recolor_ms per person", rec_ms)
        if seg_ms:
            stats_line("segmentation_ms per person (worker)", seg_ms)
            print(f"segmentations={len(seg_ms)} over {args.frames} frames, workers={recolor.DEFAULT_WORKERS}")


if __name__ == "__main__":
    main()
