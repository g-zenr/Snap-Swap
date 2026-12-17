import sys, math
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
ASSETS = ROOT / "assets"

# cy, rx, ry, eye (dx,dy,turn), nose (dx,dy,turn), smile (dx,dy,w,h)
ART = {
    "santa":      dict(cy=352, rx=236, ry=222, eye=(88, -22, 0.85), nose=(1.15, 48, 1.15), smile=(76, 66, 0, 0)),
    "reindeer":   dict(cy=372, rx=228, ry=214, eye=(98, -40, 0.85), nose=(1.60, 58, 1.60), smile=(66, 44, 0, 0)),
    "snowman":    dict(cy=392, rx=236, ry=220, eye=(92, -28, 0.85), nose=(1.00, 104, 1.00), smile=(88, 46, 0, 0)),
    "elf":        dict(cy=372, rx=224, ry=214, eye=(90, -6, 0.85), nose=(1.15, 48, 1.15), smile=(82, 40, 54, 0)),
    "gingerbread":dict(cy=380, rx=232, ry=226, eye=(92, -18, 0.85), nose=(1.15, 48, 1.15), smile=(88, 46, 50, 0)),
}


def anchors(char, view):
    a = ART[char]
    cy = a["cy"]
    turn = -1 if view == "l34" else (1 if view == "r34" else 0)
    cx = 384.0
    fx = 52.0 * turn
    edx, edy, et = a["eye"]
    eyes = (cx - edx + fx * et, cy + edy, cx + edx + fx * et, cy + edy)
    ndx, ndy, nt = a["nose"]
    nose = (cx + fx * nt, cy + ndy)
    sdx, sdy, sw, sh = a["smile"]
    mx, my = cx + fx * 1.0, cy + sdy
    return cx, cy, fx, eyes, nose, (mx - sw, my, mx + sw, my), (mx, my, sw, sh)

tiles = []
for ch in ART:
    for view in ("front", "r34", "l34"):
        p = ASSETS / f"mascot_{ch}_{view}.png"
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is None:
            continue
        bgr = im[..., :3].copy()
        bgr = np.clip(bgr.astype(np.float32) + 90 * (im[..., 3:4] < 20), 0, 255).astype(np.uint8)
        cx, cy, fx, eyes, nose, mouth, sm = anchors(ch, view)
        for pt, col in [((eyes[0], eyes[1]), (0, 0, 255)), ((eyes[2], eyes[3]), (0, 0, 255)),
                        (nose, (0, 255, 0)), ((mouth[0], mouth[1]), (255, 0, 0)),
                        ((mouth[2], mouth[3]), (255, 0, 0)), ((cx, cy), (0, 255, 255))]:
            cv2.circle(bgr, (int(round(pt[0])), int(round(pt[1]))), 6, col, -1)
        cv2.ellipse(bgr, (int(round(sm[0])), int(round(sm[1]))), (int(round(sm[2])), int(round(sm[3]))),
                    0, 0, 360, (255, 0, 255), 2)
        cv2.putText(bgr, f"{ch} {view}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(cv2.resize(bgr, (384, 384)))
rows = []
for i in range(0, len(tiles), 5):
    row = tiles[i:i + 5]
    while len(row) < 5:
        row.append(np.zeros_like(tiles[0]))
    rows.append(np.hstack(row))
out = np.vstack(rows)
cv2.imwrite(str(ROOT / "preview" / "_worn_probe_art.png"), out)
print(out.shape, len(tiles))
