"""Write preview/synth_bench.avi: a small synthetic moving-shape clip (no camera,
no recorded people) used for the headless pipeline benchmark without a camera.

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/make_bench_video.py
"""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    w, h = 640, 360
    out = HERE / "synth_bench.avi"
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (w, h))
    for i in range(80):
        img = np.full((h, w, 3), (110, 112, 116), dtype=np.uint8)
        x = 120 + (i * 4) % 360
        cv2.circle(img, (x, 140), 18, (150, 190, 232), -1, cv2.LINE_AA)
        cv2.rectangle(img, (x - 28, 160), (x + 28, 270), (12, 0, 226), -1)
        cv2.rectangle(img, (x - 20, 270), (x - 4, 335), (12, 0, 226), -1)
        cv2.rectangle(img, (x + 4, 270), (x + 20, 335), (12, 0, 226), -1)
        vw.write(img)
    vw.release()
    print("wrote", out)


if __name__ == "__main__":
    main()
