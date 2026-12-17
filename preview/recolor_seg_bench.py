"""Median MediaPipe segmentation time per person on the CC0 test photos.

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/recolor_seg_bench.py
"""
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import recolor  # noqa: E402

TESTIMG = ROOT / "testimg"
POSE_CACHE = Path(__import__("os").environ.get("TEMP", ".")) / "opencode" / "pose_cache_v1.pkl"


def main():
    poses = pickle.loads(POSE_CACHE.read_bytes()) if POSE_CACHE.exists() else {}
    per_crop = []
    per_person = []
    recolor._get_segmenter()  # create once
    # warm-up
    dummy = np.zeros((256, 256, 3), np.uint8)
    recolor._segment_crop(dummy)
    for p in sorted(TESTIMG.iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        if p.name not in poses:
            continue
        img = cv2.imread(str(p))
        dets, _ = poses[p.name]
        for bbox, kp, sc in dets:
            good = sc > 0.3
            pts = kp[good]
            bb = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
            box = recolor._square_box(bb, img.shape[1], img.shape[0], 0.15)
            rgb = recolor._crop_seg_input(img, box)
            times = []
            for _ in range(7):
                t0 = time.perf_counter()
                recolor._segment_crop(rgb)
                times.append((time.perf_counter() - t0) * 1000.0)
            med = float(np.median(times))
            per_person.append(med)
            print(f"{p.name}: {med:.1f} ms")
    a = np.asarray(per_person)
    print(f"segmentation per person over {len(a)} crops: min={a.min():.1f} median={np.median(a):.1f} "
          f"p95={np.percentile(a, 95):.1f} ms (single-thread CPU, MediaPipe XNNPACK)")


if __name__ == "__main__":
    main()
