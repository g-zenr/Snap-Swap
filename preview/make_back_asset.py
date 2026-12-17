"""Derive assets/jacket_back.png (round 5 back-view jacket) from jacket.png.

Plain red torso with the original bottom fur hem and dark outer outline; the
front white placket / collar fur is painted over with the row's own red cloth
colour.  Same 429x667 size and alpha silhouette as jacket.png so the existing
jacket anchors/quads place it unchanged.

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/make_back_asset.py
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "jacket.png"
DST = ROOT / "assets" / "jacket_back.png"
HEM_Y = 602  # rows below this keep the original bottom fur hem


def main():
    im = cv2.imread(str(SRC), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise SystemExit(f"missing {SRC}")
    h, w = im.shape[:2]
    out = im.copy()
    a = im[..., 3] > 32
    rgb = im[..., :3].astype(np.float32)
    r, g, b = rgb[..., 2], rgb[..., 1], rgb[..., 0]
    red = a & (r > 120) & (r > g * 2) & (r > b * 2)
    dist = cv2.distanceTransform(a.astype(np.uint8), cv2.DIST_L2, 3)
    dark = (r < 95) & (g < 95) & (b < 95)
    rowmed = np.zeros((h, 3), np.float32)
    have = np.zeros(h, bool)
    for y in range(h):
        if red[y].sum() >= 6:
            rowmed[y] = np.median(rgb[y, red[y]], axis=0)
            have[y] = True
    ys = np.where(have)[0]
    for y in range(h):
        if not have[y]:
            rowmed[y] = rowmed[ys[int(np.argmin(np.abs(ys - y)))]]
    for y in range(HEM_Y):
        row_a = a[y]
        if not row_a.any():
            continue
        med = rowmed[y].copy()
        if y < 62:
            med *= 0.92  # slightly darker collar/neck so the plain top reads as cloth
        fill = np.tile(med, (w, 1))
        edge_dark = row_a & (dist[y] <= 2.5) & dark[y]
        interior = row_a & ~edge_dark
        out[y, interior, :3] = np.clip(fill[interior], 0, 255).astype(np.uint8)
    cv2.imwrite(str(DST), out)
    print(f"wrote {DST} {out.shape}")


if __name__ == "__main__":
    main()
