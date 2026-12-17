"""Render recolor / sticker previews on the CC0 test photos.

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/recolor_eval.py
        [--only name1,name2] [--styles recolor,sticker] [--use-cache] [--debug-dir DIR]

Outputs preview/recolor_<name>.png and preview/sticker_<name>.png (before | after).
Photos and licence notes live in testimg/ (SOURCES.md).
"""
import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import outfit  # noqa: E402
import recolor  # noqa: E402
from track import Person  # noqa: E402

TESTIMG = ROOT / "testimg"
PREVIEW = HERE
CACHE_PATH = Path(os.environ.get("TEMP", ".")) / "opencode" / "pose_cache_v1.pkl"


def load_test_images(only=None):
    out = []
    for p in sorted(TESTIMG.iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        if p.name == "couch_laptop_source.jpg":
            # used only as the source of cctv_small_person.png
            continue
        if only and p.stem not in only:
            continue
        out.append(p)
    return out


def get_poses(images, use_cache=True):
    cache = {}
    if use_cache and CACHE_PATH.exists():
        try:
            cache = pickle.loads(CACHE_PATH.read_bytes())
        except Exception:
            cache = {}
    missing = [p for p in images if p.name not in cache]
    if missing:
        from pose import make_pose, detect
        body = make_pose("balanced")
        for p in missing:
            img = cv2.imread(str(p))
            t0 = time.perf_counter()
            dets = detect(body, img, 4)
            ms = (time.perf_counter() - t0) * 1000.0
            cache[p.name] = ([(np.asarray(b), np.asarray(k), np.asarray(s)) for b, k, s in dets], ms)
            print(f"[pose] {p.name}: n={len(dets)} {ms:.0f} ms", flush=True)
        try:
            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            CACHE_PATH.write_bytes(pickle.dumps(cache))
        except Exception:
            pass
    return cache


def make_people(dets):
    people = []
    for i, (bbox, kp, sc) in enumerate(dets):
        people.append(Person(track_id=i + 1, bbox=np.asarray(bbox, np.float32),
                             keypoints=np.asarray(kp, np.float32),
                             scores=np.asarray(sc, np.float32), last_seen=0.0))
    return people


def side_by_side(before, after, label_l="before", label_r="after", target_h=720):
    h, w = before.shape[:2]
    s = target_h / float(h) if h > target_h else 1.0
    if (s != 1.0):
        nb = cv2.resize(before, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
        na = cv2.resize(after, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    else:
        nb, na = before, after
    gap = 6
    out = np.full((nb.shape[0], nb.shape[1] * 2 + gap, 3), 245, np.uint8)
    out[:, :nb.shape[1]] = nb
    out[:, nb.shape[1] + gap:] = na
    for text, x in ((label_l, 10), (label_r, nb.shape[1] + gap + 10)):
        cv2.putText(out, text, (x + 1, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, text, (x, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def save_debug_masks(debug_dir, name, img, people, renderer, now):
    """Save the raw MediaPipe class probabilities for each person crop."""
    d = Path(debug_dir)
    d.mkdir(parents=True, exist_ok=True)
    for pi, person in enumerate(people):
        kp = np.asarray(person.keypoints, np.float32)
        sc = person.scores
        good = sc > 0.3
        pts = kp[good]
        bbox = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
        H, W = img.shape[:2]
        box = recolor._square_box(bbox, W, H, 0.15)
        rgb = recolor._crop_seg_input(img, box)
        prob = recolor._segment_crop(rgb)
        # upsample probs back to the crop square
        x0, y0, side = box
        S = 512
        vis = np.zeros((S, S, 3), np.float32)
        up = cv2.resize(prob, (S, S), interpolation=cv2.INTER_LINEAR)
        vis[..., 2] = up[..., 0]      # red = clothes
        vis[..., 1] = up[..., 1]      # green = others
        vis[..., 0] = up[..., 2]      # blue = skin
        # crop the photo square for comparison
        ix0, iy0 = int(round(x0)), int(round(y0))
        ix1, iy1 = int(round(x0 + side)), int(round(y0 + side))
        crop = np.zeros((S, S, 3), np.uint8)
        sx0, sy0 = max(ix0, 0), max(iy0, 0)
        sx1, sy1 = min(ix1, W), min(iy1, H)
        if sx1 > sx0 and sy1 > sy0:
            part = img[sy0:sy1, sx0:sx1]
            part = cv2.resize(part, (int(round((sx1 - sx0) * S / (ix1 - ix0))), int(round((sy1 - sy0) * S / (iy1 - iy0)))))
            ox = int(round((sx0 - ix0) * S / (ix1 - ix0)))
            oy = int(round((sy0 - iy0) * S / (iy1 - iy0)))
            crop[oy:oy + part.shape[0], ox:ox + part.shape[1]] = part
        vis8 = np.clip(vis * 255.0, 0, 255).astype(np.uint8)
        comb = np.hstack([crop, vis8])
        cv2.imwrite(str(d / f"{name}_p{pi}.jpg"), comb, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--styles", default="recolor,sticker")
    ap.add_argument("--use-cache", action="store_true")
    ap.add_argument("--debug-dir", default="")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    only = [s.strip() for s in args.only.split(",") if s.strip()] or None
    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    images = load_test_images(only)
    poses = get_poses(images, use_cache=args.use_cache)
    PREVIEW.mkdir(exist_ok=True)
    renderer = recolor.RecolorRenderer(workers=args.workers)
    for p in images:
        img = cv2.imread(str(p))
        dets, _pose_ms = poses[p.name]
        name = p.stem
        print(f"== {name} ({img.shape[1]}x{img.shape[0]}) people={len(dets)}", flush=True)
        if "recolor" in styles:
            people = make_people(dets)
            # warm-up frame (fade-in, asset cache, first segmentation); then steady state
            warm = img.copy()
            renderer.draw_frame(warm, people, scale=1.0, now=1.0)
            out = img.copy()
            now = 2.0
            t0 = time.perf_counter()
            stats = renderer.draw_frame(out, people, scale=1.0, now=now)
            dt = (time.perf_counter() - t0) * 1000.0
            # print per-person scene stats
            for person in people:
                kp = np.asarray(person.keypoints, np.float32)
                good = person.scores > 0.3
                pts = kp[good]
                bbox = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
                scn = recolor._person_scene(img, bbox, recolor._frame_noise(img))
                print(f"   scene bright={scn['bright']:.2f} scene_L={scn['scene_L']:.1f} "
                      f"white_L={scn['white_L']:.1f} wb={np.round(scn['wb'], 2).tolist()} "
                      f"noise={scn['noise']:.2f}")
            print(f"   recolor total={dt:.0f} ms seg={stats['seg_ms']:.0f} ms recolor={stats['recolor_ms']:.0f} ms",
                  flush=True)
            now = 2.0
            cv2.imwrite(str(PREVIEW / f"recolor_{name}.png"), side_by_side(img, out))
            if args.debug_dir:
                save_debug_masks(args.debug_dir, name, img, people, renderer, now)
        if "sticker" in styles:
            people = make_people(dets)
            warm = img.copy()
            for person in people:
                outfit.draw_outfit(warm, person, scale=1.0, now=1.0)
            out = img.copy()
            t0 = time.perf_counter()
            for person in people:
                outfit.draw_outfit(out, person, scale=1.0, now=2.0)
            dt = (time.perf_counter() - t0) * 1000.0
            print(f"   sticker total={dt:.0f} ms", flush=True)
            cv2.imwrite(str(PREVIEW / f"sticker_{name}.png"), side_by_side(img, out))
    renderer.close()


if __name__ == "__main__":
    main()
