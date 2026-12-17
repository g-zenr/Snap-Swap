"""Build round-5 multi-person CCTV-like composites (privacy-safe, CC0 sources).

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/make_r5_set.py

Writes testimg/r5/wide_room_5p.png, wide_room_6p.png and gt.json.  Each frame
is a 1280x720 wide-room CCTV-style canvas with 5 or 6 people including two
small seated people at the back right behind desks and monitors (heads-to-waist
about 60-90 px at 640x360).  All people are cut from the CC0 testimg photos;
backgrounds, desks and monitors are procedural.  No camera or private data.
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import make_cctv_set as mcs  # noqa: E402

W, H = 1280, 720
OUTDIR = ROOT / "testimg" / "r5"
TESTIMG = ROOT / "testimg"


def room_background(seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    top = np.array([88, 92, 96], dtype=np.float32)
    bot = np.array([48, 50, 54], dtype=np.float32)
    t = np.clip(yy / (H * 0.72), 0.0, 1.0)[..., None]
    bg = top[None, None, :] * (1.0 - t) + bot[None, None, :] * t
    # floor
    floor = yy > H * 0.72
    fl = np.array([44, 46, 50], dtype=np.float32)
    bg[floor] = fl + 0.15 * (xx[floor] - W * 0.5)[:, None] * 0.03
    # faint wall panels
    for x in (320, 640, 960):
        bg[:, x - 2:x + 2] *= 0.86
    # vignette
    r2 = ((xx - W * 0.5) / (W * 0.5)) ** 2 + ((yy - H * 0.45) / (H * 0.55)) ** 2
    bg *= (1.0 - 0.22 * np.clip(r2, 0.0, 2.0))[..., None]
    bg += rng.normal(0.0, 1.2, (H, W, 3)).astype(np.float32)
    return np.clip(bg, 0, 255).astype(np.float32)


def place_center(canvas, photo, det, target_h, cx, cy, feather=0.35):
    """Paste the person cutout from `photo` with keypoint-bbox height target_h
    centred at (cx, cy); returns (gt_bbox, kp_canvas, sc)."""
    ih, iw = photo.shape[:2]
    x1, y1, x2, y2 = mcs.person_bbox_from_kp(det[1], det[2], photo.shape, det[0])
    src_h = max(20.0, y2 - y1)
    scale = float(target_h) / src_h
    nw, nh = max(2, int(round(iw * scale))), max(2, int(round(ih * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    scaled = cv2.resize(photo, (nw, nh), interpolation=interp)
    sx1, sy1, sx2, sy2 = x1 * scale, y1 * scale, x2 * scale, y2 * scale
    mw = 0.45 * max(sx2 - sx1, 0.5 * target_h) + 24.0
    mh = 0.20 * target_h + 20.0
    cx0 = max(0, int(math.floor(sx1 - mw)))
    cy0 = max(0, int(math.floor(sy1 - mh)))
    cx1 = min(nw, int(math.ceil(sx2 + mw)))
    cy1 = min(nh, int(math.ceil(sy2 + mh)))
    if cx1 - cx0 < 4 or cy1 - cy0 < 4:
        return None, None, None
    crop = scaled[cy0:cy1, cx0:cx1].astype(np.float32) * 0.80
    ch, cw = crop.shape[:2]
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    nx = (xx - (cw - 1) * 0.5) / max(1.0, cw * 0.5)
    ny = (yy - (ch - 1) * 0.5) / max(1.0, ch * 0.5)
    d = (np.abs(nx) ** 4.0 + np.abs(ny) ** 4.0) ** 0.25
    t = np.clip((0.98 - d) / feather, 0.0, 1.0)
    alpha = (t * t * (3.0 - 2.0 * t))[..., None]
    pcx = float((sx1 + sx2) * 0.5 - cx0)
    pcy = float((sy1 + sy2) * 0.5 - cy0)
    tx = int(round(cx - pcx))
    ty = int(round(cy - pcy))
    ox, oy = tx - cx0, ty - cy0  # scaled-photo origin in canvas coords
    x0, y0 = max(0, tx), max(0, ty)
    x1p, y1p = min(W, tx + cw), min(H, ty + ch)
    if x1p <= x0 or y1p <= y0:
        return None, None, None
    sub = crop[y0 - ty:y1p - ty, x0 - tx:x1p - tx]
    a = alpha[y0 - ty:y1p - ty, x0 - tx:x1p - tx]
    canvas[y0:y1p, x0:x1p] = canvas[y0:y1p, x0:x1p] * (1.0 - a) + sub * a
    kp = np.asarray(det[1], dtype=np.float32) * scale + np.array([ox, oy], dtype=np.float32)
    sc = np.asarray(det[2], dtype=np.float32)
    good = sc > 0.3
    pts = kp[good]
    bx = np.array([float(pts[:, 0].min()), float(pts[:, 1].min()),
                   float(pts[:, 0].max()), float(pts[:, 1].max())], dtype=np.float32)
    # include head/hair margin and clipped to frame
    mx, my = 0.12 * (bx[2] - bx[0]) + 6, 0.10 * (bx[3] - bx[1]) + 6
    bx = np.array([max(0.0, bx[0] - mx), max(0.0, bx[1] - my),
                   min(float(W), bx[2] + mx), min(float(H), bx[3] + my)], dtype=np.float32)
    return bx, kp, sc


def draw_desk(canvas, cx, top_y, width=250, monitor=True):
    """Procedural desk + monitor occluding a seated person's lower body."""
    x0 = max(0, int(cx - width // 2))
    x1 = min(W, int(cx + width // 2))
    y0 = max(0, int(top_y))
    # desk front panel
    if y0 < H and x1 > x0:
        yy = np.linspace(0.0, 1.0, H - y0, dtype=np.float32)[:, None, None]
        col_top = np.array([64, 78, 96], dtype=np.float32)
        col_bot = np.array([46, 54, 66], dtype=np.float32)
        canvas[y0:H, x0:x1] = col_top * (1.0 - yy) + col_bot * yy
        # desk top edge highlight
        canvas[y0:min(H, y0 + 5), x0:x1] = (92, 108, 126)
        # desk legs/drawer lines
        for lx in range(x0 + 18, x1, 62):
            canvas[y0:H, lx:min(x1, lx + 2)] *= 0.78
    if monitor:
        mx0 = max(0, int(cx - 58))
        mx1 = min(W, int(cx + 50))
        my0 = max(0, int(y0 - 74))
        my1 = min(H, int(y0 - 12))
        if mx1 > mx0 + 4 and my1 > my0 + 4:
            canvas[my0:my1, mx0:mx1] = (28, 32, 38)
            canvas[my0 + 5:my1 - 5, mx0 + 5:mx1 - 5] = (18, 24, 36)
            # stand
            sx0, sx1 = int(cx - 10), int(cx + 6)
            canvas[my1:y0, max(0, sx0):min(W, sx1)] = (36, 40, 46)


def degrade_saved(canvas, cast, exposure, seed, noise_std=4.0):
    rng = np.random.default_rng(seed)
    im = canvas.astype(np.float32)
    im = cv2.GaussianBlur(im, (0, 0), 1.1)
    sw, sh = int(round(W * 0.7)), int(round(H * 0.7))
    small = cv2.resize(im, (sw, sh), interpolation=cv2.INTER_AREA)
    im = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    im8 = np.clip(im + 0.5, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", im8, [int(cv2.IMWRITE_JPEG_QUALITY), 42])
    if ok:
        im8 = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    im = im8.astype(np.float32) / 255.0
    im = np.clip(im, 0, 1) ** 1.15 * float(exposure) * 255.0
    if cast == "blue":
        im[..., 0] += 20.0
        im[..., 2] -= 12.0
    elif cast == "warm":
        im[..., 2] += 18.0
        im[..., 1] += 4.0
        im[..., 0] -= 12.0
    im += rng.normal(0.0, noise_std, im.shape).astype(np.float32)
    out = np.clip(im + 0.5, 0, 255).astype(np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    txt = "12-16-2026 Wed 04:11:49"
    (tw, th), _ = cv2.getTextSize(txt, font, 0.62, 2)
    cv2.putText(out, txt, (W - tw - 24 + 1, 24 + th + 1), font, 0.62, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, txt, (W - tw - 24, 24 + th), font, 0.62, (240, 240, 240), 1, cv2.LINE_AA)
    return out


def build_variant(n_people, seed, cast, target_small_h=300):
    poses = mcs.get_source_poses([TESTIMG / n for n in mcs.SOURCE_NAMES], force=False)
    photos = {n: cv2.imread(str(TESTIMG / n)) for n in mcs.SOURCE_NAMES}

    def get_det(name):
        dets, _ = poses[name]
        return dets[0]

    canvas = room_background(seed)
    gts = []
    names = []

    # People in front/left/centre, then two small seated people back-right.
    if n_people == 5:
        front = [
            ("standing_woman_dark.jpg", 390, 150, 405),
            ("holding_phone_white_blouse.jpg", 360, 430, 405),
            ("seated_laptop_front34.jpg", 330, 705, 450),
        ]
        smalls = [
            ("seated_laptop_back34.jpg", 905, 300),
            ("dim_bus_stop.jpg", 1150, 305),
        ]
    else:
        front = [
            ("standing_man_hoodie.jpg", 395, 100, 390),
            ("standing_woman_dark.jpg", 385, 320, 400),
            ("holding_phone_white_blouse.jpg", 360, 545, 400),
            ("seated_laptop_front34.jpg", 320, 770, 455),
        ]
        smalls = [
            ("seated_laptop_back34.jpg", 1010, 305),
            ("dim_bus_stop.jpg", 1190, 315),
        ]
    small_indices = []
    meta_extra = []
    for name, th, cx, cy in front:
        photo = photos[name]
        bb, kp, sc = place_center(canvas, photo, get_det(name), th, cx, cy)
        if bb is None:
            continue
        gts.append(bb.tolist())
        names.append(name)
        hip_y = 0.5 * (float(kp[11, 1]) + float(kp[12, 1]))
        nose_y = float(kp[0, 1])
        meta_extra.append({"name": name, "small": False,
                           "heads_to_waist_640": round((hip_y - nose_y) / 2.0, 1)})
    for name, cx, cy in smalls:
        photo = photos[name]
        # choose keypoint bbox height so heads-to-waist is ~150 px at 1280 (75 at 640)
        det = get_det(name)
        kp0 = np.asarray(det[1], dtype=np.float32)
        sc0 = np.asarray(det[2], dtype=np.float32)
        x1, y1, x2, y2 = mcs.person_bbox_from_kp(det[1], det[2], photo.shape, det[0])
        src_h = max(20.0, y2 - y1)
        # heads-to-waist in source pixels (nose -> hip midpoint) scaled with bbox
        hip_y0 = 0.5 * (float(kp0[11, 1]) + float(kp0[12, 1]))
        nose_y0 = float(kp0[0, 1])
        h2w_src = max(10.0, hip_y0 - nose_y0)
        scale = 150.0 / h2w_src
        th = src_h * scale
        bb, kp, sc = place_center(canvas, photo, det, th, cx, cy)
        if bb is None:
            continue
        # desk+monitor occlude lower body and part of torso (drawn after paste)
        desk_top = float(kp[11, 1]) - 0.20 * 150.0  # around waist
        # draw in a second pass below (list saved)
        gts.append(bb.tolist())
        names.append(name)
        small_indices.append(len(gts) - 1)
        meta_extra.append({"name": name, "small": True, "cx": cx, "desk_top": desk_top,
                           "heads_to_waist_640": round((float(kp[11, 1]) - float(kp[0, 1])) / 2.0, 1)})
    for ex in meta_extra:
        if ex["small"]:
            draw_desk(canvas, ex["cx"], ex["desk_top"], width=235, monitor=True)
    out = degrade_saved(canvas, cast, 0.76 if n_people == 5 else 0.72, seed + 17)
    return out, {"gt_boxes": gts, "small_indices": small_indices,
                 "names": names, "people": meta_extra}


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    gt = {}
    for fname, n, seed, cast in (
        ("wide_room_5p.png", 5, 5101, "blue"),
        ("wide_room_6p.png", 6, 6203, "warm"),
    ):
        img, meta = build_variant(n, seed, cast)
        cv2.imwrite(str(OUTDIR / fname), img)
        gt[fname] = meta
        print(f"wrote {fname} {img.shape} people={len(meta['gt_boxes'])} "
              f"small={meta['small_indices']} "
              f"h2w640={[p.get('heads_to_waist_640') for p in meta['people']]}")
    (OUTDIR / "gt.json").write_text(json.dumps(gt, indent=2), encoding="utf-8")
    print("wrote", OUTDIR / "gt.json")


if __name__ == "__main__":
    main()
