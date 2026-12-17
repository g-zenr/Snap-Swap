"""Pre-bake the procedural mascot collar pieces to assets/*.png (once).

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/make_mascot_collars.py
"""
import sys
import time
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import mascot  # noqa: E402


def main():
    out_dir = ROOT / "assets"
    t0 = time.perf_counter()
    for ch in mascot.CHARACTERS:
        for view in ("front", "back"):
            img = mascot._collar_asset(ch, view)
            path = out_dir / f"mascot_collar_{ch}_{view}.png"
            cv2.imwrite(str(path), img)
            print(f"{path.name}: {img.shape[1]}x{img.shape[0]}", flush=True)
    print(f"done in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
