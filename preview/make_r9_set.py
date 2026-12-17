"""Build the round-9 live-like CCTV test set from the CC0 testimg photos.

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/make_r9_set.py

Writes 1280x720 PNG cases under testimg/r9/ matching the round-8 live-camera
failures: seated side / 3-4 views looking sideways, back views, small heads
(about 25-60 px tall), cool/warm indoor night light, CCTV blur/noise, plus the
5- and 6-person wide-room composites copied from the CC0 r5 set.

No camera is connected and no newer source photos are downloaded: people and
backgrounds are derived only from the CC0 photos in testimg/ (see SOURCES.md).
"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TESTIMG = ROOT / "testimg"
OUTDIR = TESTIMG / "r9"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import make_cctv_set as mcs  # noqa: E402

# name, source photo, keypoint-bbox person height px (-> head ~25-60 px),
# cast, exposure, gamma, sensor noise std, placement offset, degrade preset
# ("cctv" = full CCTV blur/downscale/JPEG; "mild" keeps small side profiles
# detectable by the pose detector while still blurred/noisy)
CASES = (
    ("side_desk_cool", "side_desk_laptop.jpg", 160, "blue", 0.95, 1.00, 2.5, (0, 0), "mild"),
    ("side_desk_warm", "side_desk_laptop.jpg", 160, "warm", 0.95, 1.00, 2.5, (0, 0), "mild"),
    ("seated_front34_cool", "seated_laptop_front34.jpg", 132, "blue", 0.72, 1.20, 4.8, (-30, 18), "cctv"),
    ("seated_front34_warm", "seated_laptop_front34.jpg", 195, "warm", 0.76, 1.12, 4.2, (30, 12), "cctv"),
    ("seated_back34_cool", "seated_laptop_back34.jpg", 126, "blue", 0.72, 1.20, 4.7, (-20, 18), "cctv"),
    ("seated_back34_warm", "seated_laptop_back34.jpg", 192, "warm", 0.76, 1.12, 4.2, (24, 12), "cctv"),
    ("profile_woman_cool", "profile_woman_white.jpg", 155, "blue", 0.70, 1.20, 4.8, (-20, 8), "cctv"),
    ("profile_woman_warm", "profile_woman_white.jpg", 230, "warm", 0.76, 1.12, 4.0, (24, 8), "cctv"),
    ("back_shorts_cool", "standing_back_tshirt_shorts.jpg", 168, "blue", 0.72, 1.20, 4.8, (-30, 12), "cctv"),
    ("back_shorts_warm", "standing_back_tshirt_shorts.jpg", 262, "warm", 0.76, 1.12, 4.2, (30, 10), "cctv"),
    ("back_hoodie_cool", "standing_man_hoodie.jpg", 185, "blue", 0.72, 1.20, 4.6, (20, 0), "cctv"),
    ("back_hoodie_warm", "standing_man_hoodie.jpg", 285, "warm", 0.76, 1.12, 4.0, (-24, 0), "cctv"),
    ("dark_coat_cool", "standing_woman_dark.jpg", 190, "blue", 0.72, 1.20, 4.8, (-36, 0), "cctv"),
    ("dark_coat_warm", "standing_woman_dark.jpg", 275, "warm", 0.76, 1.12, 4.0, (36, 0), "cctv"),
    ("shorts_tee_cool", "seated_tshirt_shorts.jpg", 240, "blue", 0.90, 1.02, 3.0, (-28, 10), "mild"),
    ("shorts_tee_warm", "seated_tshirt_shorts.jpg", 255, "warm", 0.76, 1.12, 4.2, (28, 8), "cctv"),
    ("grey_hoodie_cool", "seated_laptop_front34.jpg", 145, "blue", 0.74, 1.18, 4.4, (-70, 20), "cctv"),
    ("grey_hoodie_warm", "seated_laptop_front34.jpg", 220, "warm", 0.78, 1.10, 3.8, (80, 16), "cctv"),
)


def _degrade_mild(canvas, cast, exposure, gamma, noise_std, seed):
    """Mild CCTV blur/noise for tiny hard side profiles (still no camera:
    the source is the CC0 photo, with blur, JPEG, night cast, noise and text)."""
    rng = np.random.default_rng(seed)
    im = cv2.GaussianBlur(canvas.astype(np.float32), (0, 0), 0.4)
    im8 = np.clip(im + 0.5, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", im8, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
    if ok:
        im8 = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    im = im8.astype(np.float32) / 255.0
    im = np.clip(im, 0.0, 1.0) ** float(gamma) * float(exposure) * 255.0
    if cast == "blue":
        im[..., 0] += 22.0
        im[..., 2] -= 14.0
    elif cast == "warm":
        im[..., 2] += 20.0
        im[..., 1] += 5.0
        im[..., 0] -= 14.0
    im += rng.normal(0.0, float(noise_std), im.shape).astype(np.float32)
    im8 = np.clip(im + 0.5, 0, 255).astype(np.uint8)
    return cv2.flip(im8, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    src_names = sorted({c[1] for c in CASES})
    paths = [TESTIMG / n for n in src_names]
    poses = mcs.get_source_poses(paths, force=args.force)
    for idx, (cname, sname, target_h, cast, exposure, gamma, noise_std, offset, preset) in enumerate(CASES):
        out_path = OUTDIR / f"{cname}.png"
        if out_path.exists() and not args.force:
            print(f"skip existing {out_path.name}")
            continue
        sphoto = TESTIMG / sname
        photo = cv2.imread(str(sphoto))
        dets, _ms = poses.get(sphoto.name, ([], 0.0))
        det = dets[0] if dets else None
        if photo is None or det is None:
            print(f"skip {cname}: missing photo/pose")
            continue
        seed = 19007 * (idx + 1) + 131
        canvas = mcs.make_background(photo, seed + 1, det=det)
        canvas = mcs.place_person(canvas, photo, det, target_h, 0, 0, offset=offset)
        canvas = np.clip(canvas, 0, 255).astype(np.uint8)
        canvas = mcs.barrel_distort(canvas, k=0.040)
        if preset == "mild":
            out = _degrade_mild(canvas, cast, exposure, gamma, noise_std, seed + 7)
        else:
            out = mcs.degrade(canvas, cname, cast, exposure, gamma, noise_std, seed + 7)
        cv2.imwrite(str(out_path), out)
        print(f"wrote {out_path.name} source={sname} person_h={target_h}px cast={cast} "
              f"noise={noise_std} preset={preset}", flush=True)
    # 5- and 6-person wide room frames: reuse the CC0 r5 composites (already
    # built from the same CC0 photos) as the wide-room part of the round-9 set.
    for src, dst in ((TESTIMG / "r5" / "wide_room_5p.png", OUTDIR / "wide_room_5p.png"),
                     (TESTIMG / "r5" / "wide_room_6p.png", OUTDIR / "wide_room_6p.png")):
        if src.exists() and (args.force or not dst.exists()):
            shutil.copyfile(src, dst)
            print(f"copied {dst.name} from {src.relative_to(ROOT)}")
    print("done")


if __name__ == "__main__":
    main()
