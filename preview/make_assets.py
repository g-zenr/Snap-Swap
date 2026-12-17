"""Generate the procedural santa pants leg, boot and mascot head assets
(no camera, no downloads).

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/make_assets.py

Writes assets/leg.png and assets/boot.png (2x supersampled: flat red with a darker
shade side, thin dark outline, white fluffy fur cuff made of overlapping circles)
and measures anchors from the alpha masks into assets/anchors.json.
Also runs preview/make_mascot_assets.py for the procedural mascot heads
(5 characters x 4 views at 768x768 RGBA with baked drop shadows).
Existing entries in anchors.json are kept unchanged (mascot entries updated).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = ROOT / "assets"
S = 2  # supersampling

RED = (12, 0, 226, 255)
RED_SHADE = (10, 0, 164, 255)
OUTLINE = (16, 8, 14, 255)
FUR_SHADOW = (176, 194, 218, 255)
FUR_WHITE = (250, 250, 250, 255)
FUR_RIM = (196, 206, 220, 255)

BOOT_FILL = (44, 44, 50, 255)
BOOT_SHADE = (24, 24, 30, 255)
BOOT_RIM = (62, 62, 70, 255)
BOOT_SOLE = (76, 76, 84, 255)
BOOT_OUTLINE = (4, 4, 8, 255)


def _poly(canvas, pts, color):
    p = np.round(np.asarray(pts, dtype=np.float64) * S).astype(np.int32)
    cv2.fillPoly(canvas, [p], color, cv2.LINE_AA)


def _paint_fur(canvas, pts, rng):
    for x, y, r in pts:
        rr = max(2, int(round(r * S * rng.uniform(0.86, 1.10))))
        px = int(round((x + r * 0.14 + rng.uniform(-0.22, 0.22) * r) * S))
        py = int(round((y + r * 0.20 + rng.uniform(-0.22, 0.22) * r) * S))
        cv2.circle(canvas, (px, py), rr + max(1, int(round(0.8 * S))), FUR_RIM, -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), rr, FUR_SHADOW, -1, cv2.LINE_AA)
        cx = int(round((x + rng.uniform(-0.22, 0.22) * r) * S))
        cy = int(round((y + rng.uniform(-0.22, 0.22) * r) * S))
        cv2.circle(canvas, (cx, cy), rr, FUR_WHITE, -1, cv2.LINE_AA)


def make_leg():
    W, H = 240, 632
    big = np.zeros((H * S, W * S, 4), dtype=np.uint8)
    cx = 120.0
    y_top, y_knee, y_ankle, y_end = 8.0, 314.0, 584.0, 622.0
    hw_top, hw_knee, hw_ankle = 76.0, 58.0, 49.0

    def half_w(y):
        if y <= y_knee:
            t = np.clip((y - y_top) / (y_knee - y_top), 0.0, 1.0)
            t = t * t * (3.0 - 2.0 * t) * 0.35 + t * 0.65
            return hw_top + (hw_knee - hw_top) * t
        t = np.clip((y - y_knee) / (y_ankle - y_knee), 0.0, 1.0)
        return hw_knee + (hw_ankle - hw_knee) * t

    # Outer silhouette: dark outline.
    ys = np.linspace(y_top, y_end, 90)
    left = [(cx - half_w(y), y) for y in ys]
    right = [(cx + half_w(y), y) for y in ys[::-1]]
    _poly(big, left + right, OUTLINE)
    _poly(big, [(cx - hw_top + 10, y_top - 2), (cx + hw_top - 10, y_top - 2), (cx + hw_top - 6, y_top + 6), (cx - hw_top + 6, y_top + 6)], OUTLINE)

    # Inner red body (inset from the outline).
    pad = 3.4
    ys_i = np.linspace(y_top + pad, y_end, 80)
    left_i = [(cx - half_w(y) + pad, y) for y in ys_i]
    right_i = [(cx + half_w(y) - pad, y) for y in ys_i[::-1]]
    _poly(big, left_i + right_i, RED)

    # Darker shade on the right side.
    shade = []
    for y in ys_i:
        shade.append((cx + 0.16 * half_w(y), y))
    for y in ys_i[::-1]:
        shade.append((cx + half_w(y) - pad, y))
    _poly(big, shade, RED_SHADE)

    # Fluffy white fur cuff (overlapping circles in the jacket-trim style).
    rng = np.random.default_rng(20261216)
    fur = []
    for row, (dy, xspan, r) in enumerate(((12.0, 64.0, 14.5), (1.0, 67.0, 15.0), (-10.0, 60.0, 13.0))):
        n = int(round(2 * xspan / (r * 0.72)))
        for k in range(n + 1):
            t = k / max(1, n)
            x = cx - xspan + 2 * xspan * t + rng.uniform(-2.5, 2.5)
            bulge = 5.0 * (1.0 - (2.0 * t - 1.0) ** 2)
            fur.append((x, y_ankle + dy + rng.uniform(-2.0, 2.0) + (6.0 if row == 2 else 0.0) - bulge * 0.5, r * rng.uniform(0.9, 1.1)))
    _paint_fur(big, fur, rng)

    small = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
    out = ASSETS / "leg.png"
    cv2.imwrite(str(out), small)

    # Measure anchors from the alpha mask.
    a = small[..., 3] > 16
    def measure(y):
        xs = np.where(a[int(round(y))])[0]
        if len(xs) == 0:
            return cx, 0.0
        return 0.5 * (float(xs.min()) + float(xs.max())), float(xs.max() - xs.min() + 1)

    hip_y = 26.0
    knee_y = 314.0
    ankle_y = 588.0
    hx, hw_hip = measure(hip_y)
    kx, hw_k = measure(knee_y)
    # ankle centre: median row centre across the fur cuff rows (alpha-measured)
    centres = [measure(y)[0] for y in np.linspace(ankle_y - 22, ankle_y + 14, 19)]
    ax = float(np.median(centres))
    # body width at the ankle (red body, measured just above the fur cuff)
    bx, hw_body_a = measure(560.0)
    anchors = {
        "hip": [round(hx, 1), hip_y],
        "knee": [round(kx, 1), knee_y],
        "ankle": [round(ax, 1), ankle_y],
        "width_at_hip": round(hw_hip, 1),
        "width_at_knee": round(hw_k, 1),
        "width_at_ankle": round(hw_body_a, 1),
    }
    print("leg.png", small.shape[1], "x", small.shape[0], anchors)
    return out, anchors


def make_boot():
    W, H = 262, 190
    big = np.zeros((H * S, W * S, 4), dtype=np.uint8)

    # Outer silhouette parts (side view, toe pointing image-right).
    def draw_parts(color, inset=0.0):
        # shaft
        x0, y0, x1, y1 = 54 + inset, 12 + inset, 164 - inset, 138 - inset
        cv2.rectangle(big, (int(round(x0 * S)), int(round(y0 * S))), (int(round(x1 * S)), int(round(y1 * S))), color, -1, cv2.LINE_AA)
        # rounded top of shaft
        cv2.ellipse(big, (int(round((x0 + x1) * 0.5 * S)), int(round((y0 + 14 + inset) * S))),
                    (int(round((x1 - x0) * 0.5 * S)), int(round(14 * S))), 0, 0, 360, color, -1, cv2.LINE_AA)
        # foot body (heel to toe) with rounded toe
        pts = [
            (x0 + 2 + inset, 118 + inset),
            (40 + inset, 142 + inset * 0.4),
            (30 + inset, 166 - inset),
            (36 + inset, 178 - inset),
            (246 - inset, 178 - inset),
            (256 - inset, 170 - inset),
            (256 - inset, 156 + inset * 0.5),
            (244 - inset, 144 + inset),
            (196 - inset, 128 + inset),
            (x1 - 2 - inset, 112 + inset),
        ]
        cv2.fillPoly(big, [np.round(np.asarray(pts) * S).astype(np.int32)], color, cv2.LINE_AA)

    draw_parts(BOOT_OUTLINE, inset=0.0)

    # Inner fill: build a mask of the inner shape, then colour it.
    inner = np.zeros_like(big)
    # reuse drawing on the same canvas by drawing shapes into a temp mask
    tmp = np.zeros_like(big)
    save = big
    big = tmp
    draw_parts((255, 255, 255, 255), inset=4.2)
    big = save
    mask_in = tmp[..., 3] > 128
    yy, xx = np.mgrid[0:H * S, 0:W * S].astype(np.float32) / float(S)
    col = np.zeros((H * S, W * S, 4), dtype=np.uint8)
    col[..., :4] = BOOT_FILL
    # darker shade on the heel and lower back half
    shade = (xx < 92 + 0.35 * (yy - 110)) & (yy > 96)
    col[shade] = BOOT_SHADE
    # sole band along the bottom
    sole = yy > 164
    col[sole] = BOOT_SOLE
    # top rim band
    rim = yy < 30
    col[rim] = BOOT_RIM
    # subtle vertical highlight on the shaft front
    hi = (xx > 132) & (xx < 142) & (yy > 34) & (yy < 108)
    col[hi] = np.array((58, 58, 66, 255), dtype=np.uint8)
    big[mask_in] = col[mask_in]

    small = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
    out = ASSETS / "boot.png"
    cv2.imwrite(str(out), small)

    a = small[..., 3] > 16
    ys, xs = np.where(a)
    y_top = int(ys.min())
    x_min = int(xs.min())
    x_max = int(xs.max())
    y_bot = int(ys.max())
    # ankle: centre of the top opening
    row = a[y_top + 10]
    rx = np.where(row)[0]
    ankle_x = 0.5 * (float(rx.min()) + float(rx.max()))
    ankle_y = float(y_top) + 8.0
    # shaft width a little below the top
    row_w = a[y_top + 26]
    wx = np.where(row_w)[0]
    width_ankle = float(wx.max() - wx.min() + 1)
    toe_ys = ys[xs >= x_max - 2]
    toe = [float(x_max), float(toe_ys.mean())]
    heel_ys = ys[xs <= x_min + 2]
    heel = [float(x_min), float(heel_ys.mean())]
    anchors = {
        "ankle": [round(ankle_x, 1), round(ankle_y, 1)],
        "toe": [round(toe[0], 1), round(toe[1], 1)],
        "heel": [round(heel[0], 1), round(heel[1], 1)],
        "width_at_ankle": round(width_ankle, 1),
        "length": round(float(np.hypot(toe[0] - heel[0], toe[1] - heel[1])), 1),
    }
    print("boot.png", small.shape[1], "x", small.shape[0], anchors)
    return out, anchors


def main():
    _leg, leg_anchors = make_leg()
    _boot, boot_anchors = make_boot()
    anchors_path = ASSETS / "anchors.json"
    anchors = json.loads(anchors_path.read_text(encoding="utf-8"))
    anchors["leg.png"] = {"size": [240, 632], "anchors": leg_anchors}
    anchors["boot.png"] = {"size": [262, 190], "anchors": boot_anchors}
    anchors_path.write_text(json.dumps(anchors, indent=2) + "\n", encoding="utf-8")
    print("updated", anchors_path)
    # procedural kiosk mascot heads (kept in its own module for readability)
    from make_mascot_assets import main as _make_mascot_assets
    _make_mascot_assets()


if __name__ == "__main__":
    main()
