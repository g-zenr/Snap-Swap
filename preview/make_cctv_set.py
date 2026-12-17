"""Build a privacy-safe CCTV-like test set from the 12 CC0 testimg photos.

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/make_cctv_set.py [--force]

For each source photo it writes three 1280x720 variants under testimg/cctv/:
  <name>__v1_blue_250.png    person 250 px tall, blue/cyan monitor light (B+25, R-15)
  <name>__v2_warm_320.png    person 320 px tall, warm lamp
  <name>__v3_dim_400.png     person 400 px tall, neutral dim room

Pipeline per variant: the person is cut out (from the photo's own pose keypoints)
and placed scaled on a 1280x720 canvas made from the photo's blurred, darkened
background -> slight barrel distortion -> Gaussian blur sigma 1.2 -> x0.6
down/upscale -> JPEG q35 twice -> dim exposure/gamma -> colour cast -> sensor
noise std 4-6 -> CCTV text overlay -> horizontal mirror -> PNG.

No camera is connected.  All photos are CC0 (see testimg/SOURCES.md).
"""
import argparse
import math
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

TESTIMG = ROOT / "testimg"
OUTDIR = TESTIMG / "cctv"
POSE_CACHE = HERE / "_cctv_source_poses.pkl"
W, H = 1280, 720

VARIANTS = (
    # name, person height px, cast, exposure, gamma, noise std
    ("v1_blue_250", 250, "blue", 0.72, 1.15, 4.5),
    ("v2_warm_320", 320, "warm", 0.72, 1.15, 5.0),
    ("v3_dim_400", 400, "dim", 0.56, 1.30, 6.0),
)

SOURCE_NAMES = (
    "cctv_small_person.png",
    "dim_bus_stop.jpg",
    "holding_jars_white_tee.jpg",
    "holding_phone_white_blouse.jpg",
    "profile_woman_white.jpg",
    "seated_laptop_back34.jpg",
    "seated_laptop_front34.jpg",
    "seated_tshirt_shorts.jpg",
    "side_desk_laptop.jpg",
    "standing_back_tshirt_shorts.jpg",
    "standing_man_hoodie.jpg",
    "standing_woman_dark.jpg",
)


def source_images():
    out = []
    for name in SOURCE_NAMES:
        p = TESTIMG / name
        if p.exists():
            out.append(p)
    return out


def get_source_poses(paths, force=False):
    cache = {}
    if POSE_CACHE.exists() and not force:
        try:
            cache = pickle.loads(POSE_CACHE.read_bytes())
        except Exception:
            cache = {}
    missing = [p for p in paths if p.name not in cache]
    if missing:
        from pose import detect, make_pose
        body = make_pose("balanced")
        for p in missing:
            img = cv2.imread(str(p))
            t0 = time.perf_counter()
            dets = detect(body, img, 4)
            ms = (time.perf_counter() - t0) * 1000.0
            cache[p.name] = ([(np.asarray(b, np.float32), np.asarray(k, np.float32),
                               np.asarray(s, np.float32)) for b, k, s in dets], ms)
            print(f"[pose] {p.name}: n={len(dets)} {ms:.0f} ms", flush=True)
        try:
            POSE_CACHE.write_bytes(pickle.dumps(cache))
        except Exception:
            pass
    return cache


def cover_resize(img, w, h):
    ih, iw = img.shape[:2]
    s = max(w / float(iw), h / float(ih))
    nw, nh = max(1, int(round(iw * s))), max(1, int(round(ih * s)))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR)
    x0 = max(0, (nw - w) // 2)
    y0 = max(0, (nh - h) // 2)
    return r[y0:y0 + h, x0:x0 + w]


def make_background(photo, seed, det=None):
    # Blurred, darkened canvas made from the photo's OWN background: the person
    # box is first replaced by horizontally interpolated background columns so
    # the canvas does not contain a blurred duplicate of the person (which pose
    # would detect as a ghost second person).
    ih, iw = photo.shape[:2]
    s = max(W / float(iw), H / float(ih))
    nw, nh = max(1, int(round(iw * s))), max(1, int(round(ih * s)))
    r = cv2.resize(photo, (nw, nh), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR).astype(np.float32)
    ox, oy = max(0, (nw - W) // 2), max(0, (nh - H) // 2)
    bg_full = r[oy:oy + H, ox:ox + W]
    if det is not None:
        try:
            px1, py1, px2, py2 = person_bbox_from_kp(det[1], det[2], photo.shape, det[0])
            mx = 0.18 * (px2 - px1) + 14.0
            my = 0.10 * (py2 - py1) + 14.0
            bx1 = int(max(0, math.floor((px1 - mx) * s - ox)))
            bx2 = int(min(W, math.ceil((px2 + mx) * s - ox)))
            by1 = int(max(0, math.floor((py1 - my) * s - oy)))
            by2 = int(min(H, math.ceil((py2 + my) * s - oy)))
            if bx2 - bx1 > 4 and by2 - by1 > 4:
                for y in range(by1, by2):
                    left = bg_full[y, bx1 - 1] if bx1 > 0 else None
                    right = bg_full[y, bx2] if bx2 < W else None
                    if left is None and right is None:
                        continue
                    if left is None:
                        bg_full[y, bx1:bx2] = right
                    elif right is None:
                        bg_full[y, bx1:bx2] = left
                    else:
                        t = np.linspace(0.0, 1.0, bx2 - bx1, dtype=np.float32)[:, None]
                        bg_full[y, bx1:bx2] = left[None, :] * (1.0 - t) + right[None, :] * t
        except Exception:
            pass
    bg = bg_full.astype(np.float32) * 0.48
    bg = cv2.GaussianBlur(bg, (0, 0), 16.0)
    # vignette + slight floor darkening so it reads as a dim room corner
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - W * 0.5) / (W * 0.5)) ** 2 + ((yy - H * 0.45) / (H * 0.55)) ** 2
    vign = 1.0 - 0.28 * np.clip(r2, 0.0, 2.0)
    bg *= vign[..., None]
    rng = np.random.default_rng(seed)
    bg += rng.normal(0, 1.5, bg.shape).astype(np.float32)
    return np.clip(bg, 0, 255)


def person_bbox_from_kp(kp, sc, img_shape, det_bbox=None):
    good = sc > 0.3
    if int(good.sum()) >= 2:
        pts = kp[good]
        x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        if x2 - x1 > 8 and y2 - y1 > 16:
            return x1, y1, x2, y2
    if det_bbox is not None:
        return tuple(float(v) for v in det_bbox)
    hh, ww = img_shape[:2]
    return ww * 0.2, hh * 0.08, ww * 0.8, hh * 0.94


def place_person(canvas, photo, det, target_h, idx, var_idx, offset=None):
    """Scale/crop the person from the photo so its keypoint bbox is target_h px
    tall and composite it (feathered edges) onto the background canvas."""
    ih, iw = photo.shape[:2]
    x1, y1, x2, y2 = person_bbox_from_kp(det[1], det[2], photo.shape, det[0]) if det is not None else \
        (iw * 0.2, ih * 0.08, iw * 0.8, ih * 0.94)
    src_h = max(20.0, y2 - y1)
    scale = float(target_h) / src_h
    nw, nh = max(2, int(round(iw * scale))), max(2, int(round(ih * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    scaled = cv2.resize(photo, (nw, nh), interpolation=interp)
    sx1, sy1, sx2, sy2 = x1 * scale, y1 * scale, x2 * scale, y2 * scale
    # Crop around the person with enough room for hair/feet and soft edges.
    mw = 0.55 * max(sx2 - sx1, 0.5 * target_h) + 30.0
    mh = 0.24 * target_h + 24.0
    cx0 = max(0, int(math.floor(sx1 - mw)))
    cy0 = max(0, int(math.floor(sy1 - mh)))
    cx1 = min(nw, int(math.ceil(sx2 + mw)))
    cy1 = min(nh, int(math.ceil(sy2 + mh)))
    crop = scaled[cy0:cy1, cx0:cx1].astype(np.float32) * 0.80
    ch, cw = crop.shape[:2]
    if ch < 4 or cw < 4:
        return canvas
    # Rounded superellipse feather so the crop melts into the blurred background
    # without a visible rectangular box.
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    nx = (xx - (cw - 1) * 0.5) / max(1.0, cw * 0.5)
    ny = (yy - (ch - 1) * 0.5) / max(1.0, ch * 0.5)
    d = (np.abs(nx) ** 4.0 + np.abs(ny) ** 4.0) ** 0.25
    t = np.clip((0.98 - d) / 0.30, 0.0, 1.0)
    alpha = (t * t * (3.0 - 2.0 * t))[..., None]
    # deterministic placement: keep the person inside the frame with room for hat
    pcx = float((sx1 + sx2) * 0.5 - cx0)
    pcy = float((sy1 + sy2) * 0.5 - cy0)
    offsets = [(-150, 10), (140, 0), (-60, 24)]
    ox, oy = (offsets[(idx + var_idx) % len(offsets)] if offset is None else offset)
    tx = int(round(W * 0.5 + ox - pcx))
    ty = int(round(H * 0.52 + oy - pcy))
    tx = max(-int(cw * 0.12), min(W - int(cw * 0.88), tx))
    ty = max(-int(ch * 0.08), min(H - int(ch * 0.92), ty))
    x0, y0 = max(0, tx), max(0, ty)
    x1p, y1p = min(W, tx + cw), min(H, ty + ch)
    if x1p <= x0 or y1p <= y0:
        return canvas
    sub = crop[y0 - ty:y1p - ty, x0 - tx:x1p - tx]
    a = alpha[y0 - ty:y1p - ty, x0 - tx:x1p - tx]
    canvas[y0:y1p, x0:x1p] = canvas[y0:y1p, x0:x1p] * (1.0 - a) + sub * a
    return canvas


def barrel_distort(img, k=0.045):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    nx = (xx - cx) / (w * 0.5)
    ny = (yy - cy) / (h * 0.5)
    r2 = nx * nx + ny * ny
    factor = 1.0 + k * r2
    map_x = cx + (xx - cx) / factor
    map_y = cy + (yy - cy) / factor
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def degrade(img, variant_name, cast, exposure, gamma, noise_std, seed):
    rng = np.random.default_rng(seed)
    im = img.astype(np.float32)
    # slight blur like a soft-focus ceiling CCTV lens
    im = cv2.GaussianBlur(im, (0, 0), 1.2)
    # down/upscale x0.6 and JPEG q35 twice (H.264-like blocking / mush)
    sw, sh = int(round(W * 0.6)), int(round(H * 0.6))
    small = cv2.resize(im, (sw, sh), interpolation=cv2.INTER_AREA)
    im = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    im8 = np.clip(im + 0.5, 0, 255).astype(np.uint8)
    for _ in range(2):
        ok, enc = cv2.imencode(".jpg", im8, [int(cv2.IMWRITE_JPEG_QUALITY), 35])
        if ok:
            im8 = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    im = im8.astype(np.float32) / 255.0
    # dim exposure + gamma down
    im = np.clip(im, 0.0, 1.0) ** float(gamma) * float(exposure)
    im = im * 255.0
    # colour cast (BGR order)
    if cast == "blue":
        im[..., 0] += 25.0   # B +25 (blue/cyan monitor light)
        im[..., 2] -= 15.0   # R -15
    elif cast == "warm":
        im[..., 2] += 22.0   # warm lamp
        im[..., 1] += 6.0
        im[..., 0] -= 16.0
    # sensor noise (std 4-6)
    im += rng.normal(0.0, float(noise_std), im.shape).astype(np.float32)
    im8 = np.clip(im + 0.5, 0, 255).astype(np.uint8)

    # burned-in CCTV overlay (white text, before the horizontal mirror)
    font = cv2.FONT_HERSHEY_SIMPLEX
    date_txt = "12-16-2026 Wed 04:11:49"
    cam_txt = "Camera 01"
    scale = 0.72
    thick = 2
    (tw, th), _base = cv2.getTextSize(date_txt, font, scale, thick)
    tx, ty = W - tw - 28, 28 + th
    cv2.putText(im8, date_txt, (tx + 1, ty + 1), font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(im8, date_txt, (tx, ty), font, scale, (255, 255, 255), thick, cv2.LINE_AA)
    cv2.putText(im8, cam_txt, (29, H - 26), font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(im8, cam_txt, (28, H - 27), font, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return cv2.flip(im8, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-pose", action="store_true")
    args = ap.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    paths = source_images()
    poses = get_source_poses(paths, force=args.force_pose)
    written = 0
    for idx, p in enumerate(paths):
        photo = cv2.imread(str(p))
        if photo is None:
            print(f"skip unreadable {p.name}")
            continue
        dets, _ms = poses.get(p.name, ([], 0.0))
        det = dets[0] if dets else None
        for vi, (vname, target_h, cast, exposure, gamma, noise_std) in enumerate(VARIANTS):
            seed = 10007 * (idx + 1) + 131 * (vi + 1)
            canvas = make_background(photo, seed + 1, det=det)
            canvas = place_person(canvas, photo, det, target_h, idx, vi)
            canvas = np.clip(canvas, 0, 255).astype(np.uint8)
            canvas = barrel_distort(canvas, k=0.045)
            out = degrade(canvas, vname, cast, exposure, gamma, noise_std, seed + 7)
            out_path = OUTDIR / f"{p.stem}__{vname}.png"
            cv2.imwrite(str(out_path), out)
            written += 1
            print(f"wrote {out_path.name} person_h={target_h}px cast={cast}", flush=True)
    print(f"done: {written} CCTV variants in {OUTDIR}")


if __name__ == "__main__":
    main()
