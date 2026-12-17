"""Run the full live main.py pipeline on the CCTV-like test set.

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/cctv_eval.py
        [--only name1,name2] [--variants v1,v2,v3] [--skip-previews]
        [--skip-temporal] [--temporal-frames 30]

For each testimg/cctv/<name>__<variant>.png:
  - feeds the mirrored frame through main.LivePipeline (pose on 640x360 downscale,
    tracker, display 1280x720, recolor segmentation from the full-res source frame,
    sticker draw_outfit) for both styles;
  - writes preview/cctv_<name>_<variant>.png = original | sticker | recolor at
    1280x720 panels (no zoom);
  - collects the acceptance row (changed pixels outside garment+hat, red on
    skin/face, halo, mean-L / chroma checks, fur/belt pixel counts);
  - optionally runs 30 jittered temporal frames per image (keypoints +/-2 px,
    crop shift +/-3 px, noise redrawn) for garment-mask IoU and fur/belt flicker.

Writes preview/cctv_contact.png (12 representative triples), preview/cctv_table.txt.
No camera, no private data.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
if "--debug-stderr" not in sys.argv:
    # main.py redirects OS stderr to devnull unless --debug-stderr is present;
    # keep tracebacks visible in this headless test harness.
    sys.argv.append("--debug-stderr")

import main as live_main  # noqa: E402
import recolor  # noqa: E402
from pose import make_pose, pose_provider  # noqa: E402
from track import Tracker  # noqa: E402

CCTV_DIR = ROOT / "testimg" / "cctv"
PREVIEW = HERE
VIDEO_W, VIDEO_H = 1280, 720
VARIANTS = ("v1_blue_250", "v2_warm_320", "v3_dim_400")
SOURCE_ORDER = (
    "cctv_small_person", "dim_bus_stop", "holding_jars_white_tee",
    "holding_phone_white_blouse", "profile_woman_white",
    "seated_laptop_back34", "seated_laptop_front34", "seated_tshirt_shorts",
    "side_desk_laptop", "standing_back_tshirt_shorts",
    "standing_man_hoodie", "standing_woman_dark",
)


def parse_cctv_name(path):
    stem = path.stem
    if "__" in stem:
        name, variant = stem.split("__", 1)
        return name, variant
    return stem, ""


def list_cctv(only=None, variants=None):
    out = []
    for p in sorted(CCTV_DIR.glob("*.png")):
        name, variant = parse_cctv_name(p)
        if not variant:
            continue
        if only and name not in only:
            continue
        if variants and not any(variant.startswith(v) for v in variants):
            continue
        out.append(p)
    out.sort(key=lambda p: (SOURCE_ORDER.index(parse_cctv_name(p)[0])
                            if parse_cctv_name(p)[0] in SOURCE_ORDER else 99,
                            VARIANTS.index(parse_cctv_name(p)[1])
                            if parse_cctv_name(p)[1] in VARIANTS else 99))
    return out


def run_live_still(body, renderer, saved_img, style, frames=4):
    """Run the full live pipeline for `frames` frames on the saved (already
    mirrored) CCTV image.  main.py mirrors camera input before pose, so feed the
    un-mirrored copy; the output comes back in the saved image's orientation."""
    raw = cv2.flip(saved_img, 1)
    tracker = Tracker()
    processor = live_main.LivePipeline(
        body, tracker, style=style,
        recolor_mod=(renderer if style == "recolor" else None),
        mode="main", display_width=VIDEO_W, pose_w=640, pose_h=360,
        mirror=True, rotate=0, max_people=6, masks=None,
    )
    disp = None
    info = None
    people = []
    for i in range(frames):
        now = 10.0 + 0.05 * i
        disp, info = processor.process_frame(raw, now, t_cap=now)
        people = info["people"]
    dbgs = []
    for person in people:
        st = getattr(person, "recolor_state", None)
        dbgs.append(dict(getattr(st, "debug", {}) or {}) if st is not None else {})
    dbg = dbgs[0] if dbgs else {}
    dbg = dict(dbg)
    if dbgs:
        dbg["red_on_skin"] = sum(int(d.get("red_on_skin", 0)) for d in dbgs)
        dbg["red_on_face"] = sum(int(d.get("red_on_face", 0)) for d in dbgs)
        dbg["soft_lt06_changed"] = sum(int(d.get("soft_lt06_changed", 0)) for d in dbgs)
        dbg["n_people"] = len(dbgs)
    info = info or {}
    return disp, people, info, dbg


def build_mask_from_debug(people, shape, include_hat=True):
    allowed = np.zeros(shape[:2], dtype=bool)
    for person in people:
        st = getattr(person, "recolor_state", None)
        dbg = getattr(st, "debug", {}) if st is not None else {}
        gm = dbg.get("garment_mask")
        if gm is not None:
            gx, gy, gmask = gm
            gh, gw = gmask.shape[:2]
            if gx < shape[1] and gy < shape[0]:
                x1 = min(shape[1], gx + gw)
                y1 = min(shape[0], gy + gh)
                allowed[gy:y1, gx:x1] |= gmask[:y1 - gy, :x1 - gx]
        hm = dbg.get("hat_mask")
        if include_hat and hm is not None:
            x1h, y1h, x2h, y2h, hbool = hm
            allowed[y1h:y2h, x1h:x2h] |= hbool
    return allowed


def add_label(img, text):
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 0.62, 2)
    cv2.rectangle(out, (6, 6), (14 + tw, 14 + th), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 10 + th), font, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def make_triple(orig, sticker, recolor_out, labels=("original", "sticker style", "recolor style")):
    gap = 2
    h, w = orig.shape[:2]
    out = np.full((h, w * 3 + gap * 2, 3), 240, dtype=np.uint8)
    for i, (im, lab) in enumerate(zip((orig, sticker, recolor_out), labels)):
        x = i * (w + gap)
        out[:, x:x + w] = add_label(im, lab)
    return out


class JitterBody:
    """Wrap the pose model: add +/-2 px keypoint jitter per frame (same pipeline
    path, pose still runs on the 640x360 downscale)."""

    def __init__(self, body, rng):
        self.body = body
        self.rng = rng

    def __call__(self, frame):
        keypoints, scores = self.body(frame)
        if keypoints is None:
            return keypoints, scores
        kp = np.asarray(keypoints, dtype=np.float32).copy()
        jitter = self.rng.uniform(-2.0, 2.0, size=kp.shape).astype(np.float32)
        kp = kp + jitter
        return kp, scores


def temporal_check(body, renderer, saved_img, frames=30, seed=1234):
    """30 jittered frames through the live pipeline: keypoints +/-2 px, crop
    shifted +/-3 px, sensor noise redrawn.  Returns garment-mask IoU median and
    fur/belt pixel-count variation percentages."""
    rng = np.random.default_rng(seed)
    h, w = saved_img.shape[:2]
    raw0 = cv2.flip(saved_img, 1)
    tracker = Tracker()
    processor = live_main.LivePipeline(
        JitterBody(body, rng), tracker, style="recolor", recolor_mod=renderer,
        mode="main", display_width=w, pose_w=640, pose_h=360,
        mirror=True, rotate=0, max_people=6, masks=None,
    )
    # Four clean warm-up frames settle tracker/OneEuro, torso scale and renderer
    # fade-in so the 30 measured jittered frames report steady-state flicker.
    for wi in range(4):
        processor.process_frame(raw0, 0.80 + 0.05 * wi, t_cap=0.80 + 0.05 * wi)
    prev_mask = None
    ious = []
    fur_counts = []
    belt_counts = []
    for f in range(frames):
        dx = float(rng.uniform(-3.0, 3.0))
        dy = float(rng.uniform(-3.0, 3.0))
        M = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
        shifted = cv2.warpAffine(raw0, M, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
        noise = rng.normal(0.0, 2.0, shifted.shape).astype(np.float32)
        noisy = np.clip(shifted.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        now = 1.0 + 0.05 * f
        disp, info = processor.process_frame(noisy, now, t_cap=now)
        people = info["people"]
        if not people:
            continue
        # Garment mask only (hat is a separate overlay) for the temporal IoU.
        mask = build_mask_from_debug(people, (h, w), include_hat=False)
        if prev_mask is not None:
            union = int((mask | prev_mask).sum())
            if union >= 50:   # ignore frames where no garment exists at all
                inter = int((mask & prev_mask).sum())
                ious.append(inter / float(union))
        prev_mask = mask if int(mask.sum()) >= 50 else None
        st = getattr(people[0], "recolor_state", None)
        dbg = getattr(st, "debug", {}) if st is not None else {}
        if dbg:
            fur_counts.append(int(dbg.get("fur_pixels", 0)))
            belt_counts.append(int(dbg.get("belt_pixels", 0)))

    def variation(vals):
        if not vals:
            return 0.0, 0, 0
        a = np.asarray(vals, dtype=np.float64)
        mean = float(a.mean())
        if mean <= 1e-9:
            return 0.0, int(a.min()), int(a.max())
        return float((a.max() - a.min()) / mean * 100.0), int(a.min()), int(a.max())

    iou_med = float(np.median(ious)) if ious else float("nan")
    fur_var, fur_min, fur_max = variation(fur_counts)
    belt_var, belt_min, belt_max = variation(belt_counts)
    return {
        "iou_med": iou_med, "iou_min": float(np.min(ious)) if ious else float("nan"),
        "iou_n": len(ious),
        "fur_var": fur_var, "fur_min": fur_min, "fur_max": fur_max,
        "belt_var": belt_var, "belt_min": belt_min, "belt_max": belt_max,
        "frames_seen": len(fur_counts),
    }


def make_contact_sheet(paths, out_path):
    chosen = []
    by_name = {}
    for p in paths:
        name, variant = parse_cctv_name(p)
        by_name.setdefault(name, {})[variant] = p
    for idx, name in enumerate(SOURCE_ORDER):
        if name not in by_name:
            continue
        variant = VARIANTS[idx % len(VARIANTS)]
        tp = PREVIEW / f"cctv_{name}_{variant}.png"
        if not tp.exists():
            # fall back to whatever variant exists for this name
            for vv in VARIANTS:
                alt = PREVIEW / f"cctv_{name}_{vv}.png"
                if alt.exists():
                    tp, variant = alt, vv
                    break
        if tp.exists():
            chosen.append((name, variant, tp))
        if len(chosen) >= 12:
            break
    if not chosen:
        return
    panel_w, panel_h = 320, 180
    triple_w = panel_w * 3 + 4
    caption_h = 24
    cols = 2
    rows = int(math.ceil(len(chosen) / float(cols)))
    pad = 10
    sheet = np.full((rows * (panel_h + caption_h + pad) + pad,
                     cols * (triple_w + pad) + pad, 3), (24, 26, 30), dtype=np.uint8)
    for i, (name, variant, tp) in enumerate(chosen):
        t = cv2.imread(str(tp))
        if t is None:
            continue
        small = cv2.resize(t, (triple_w, panel_h), interpolation=cv2.INTER_AREA)
        cx = pad + (i % cols) * (triple_w + pad)
        cy = pad + (i // cols) * (panel_h + caption_h + pad)
        cv2.putText(sheet, f"{name}  [{variant}]  original | sticker | recolor",
                    (cx + 2, cy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
        sheet[cy + caption_h:cy + caption_h + panel_h, cx:cx + triple_w] = small
    cv2.imwrite(str(out_path), sheet)
    print(f"wrote {out_path} {sheet.shape}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--variants", default="")
    ap.add_argument("--skip-previews", action="store_true")
    ap.add_argument("--skip-temporal", action="store_true")
    ap.add_argument("--skip-still", action="store_true")
    ap.add_argument("--temporal-frames", type=int, default=30)
    ap.add_argument("--debug-stderr", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    only = [s.strip() for s in args.only.split(",") if s.strip()] or None
    variants = [s.strip() for s in args.variants.split(",") if s.strip()] or None
    paths = list_cctv(only=only, variants=variants)
    if not paths:
        raise SystemExit("no CCTV images found; run preview/make_cctv_set.py first")
    recolor.DEBUG_STATS = True
    body = make_pose("balanced")
    provider = pose_provider(body)
    renderer = recolor.RecolorRenderer(workers=0)
    print(f"pose provider: {provider}")
    print(f"segmentation backend: MediaPipe Image Segmenter selfie_multiclass_256x256 (CPU/XNNPACK)")

    rows = []
    table_lines = []
    header = ("name                             variant       det out_chg red_sk red_fc halo  "
              "origL newL   dL  ringL L_ok chp95 chmax chcap ch_ok  iouMed  fur%  belt%")
    print(header, flush=True)
    table_lines.append(header)

    for pi, p in enumerate(paths):
        name, variant = parse_cctv_name(p)
        saved = cv2.imread(str(p))
        row = {"name": name, "variant": variant}
        if not args.skip_still:
            # sticker style through the same live pipeline
            sticker_out, _sp, _sinfo, _sdbg = run_live_still(body, renderer, saved, "sticker")
            # recolor style through the same live pipeline
            rec_out, rec_people, rec_info, dbg = run_live_still(body, renderer, saved, "recolor")
            if sticker_out is None or rec_out is None:
                print(f"{name:32s} {variant:13s} NO FRAME OUTPUT")
                continue
            # acceptance: changed pixels outside garment+hat (recolor only)
            allowed = build_mask_from_debug(rec_people, saved.shape)
            changed = np.any(rec_out != saved, axis=2)
            outside = int((changed & ~allowed).sum())
            row["det"] = len(rec_people)
            row["outside_changed"] = outside
            row["changed_total"] = int(changed.sum())
            if not rec_people or "orig_mean_L" not in dbg:
                # Pose found no person (or a detected track produced no garment
                # mask) at this CCTV scale; nothing may be painted.
                row.update({
                    "red_skin": 0, "red_face": 0, "halo": 0,
                    "origL": 0.0, "newL": 0.0, "dL": 0.0, "ringL": 0.0,
                    "L_ok": True, "ch_p95": 0.0, "ch_max": 0.0, "ch_cap": 0.0,
                    "ch_ok": True, "fur_pixels": 0, "belt_pixels": 0,
                    "collar_added": 0, "pose_gate": False, "back_view": False,
                    "placket": False, "belt": False, "no_det": not rec_people,
                    "no_paint": True,
                })
            else:
                row["red_skin"] = int(dbg.get("red_on_skin", -1))
                row["red_face"] = int(dbg.get("red_on_face", -1))
                row["halo"] = int(dbg.get("soft_lt06_changed", -1))
                origL = float(dbg.get("orig_mean_L", 0.0))
                newL = float(dbg.get("new_mean_L", 0.0))
                dL = newL - origL
                ringL = float(dbg.get("ring_mean_L", 0.0))
                dark = bool(dbg.get("dark", False))
                if dark:
                    L_ok = (dL <= 12.0) and (newL <= ringL + 0.25)
                else:
                    L_ok = newL <= ringL + 0.25
                if origL == 0.0 and newL == 0.0 and "orig_mean_L" not in dbg:
                    L_ok = False
                ch_p95 = float(dbg.get("new_chroma_p95", 0.0))
                ch_max = float(dbg.get("new_chroma_max", 0.0))
                ch_cap = float(dbg.get("scene_chroma_cap", 0.0))
                ch_ok = (ch_max <= ch_cap + 1.0) if "new_chroma_max" in dbg else False
                row.update({
                    "origL": origL, "newL": newL, "dL": dL, "ringL": ringL,
                    "L_ok": L_ok, "ch_p95": ch_p95, "ch_max": ch_max, "ch_cap": ch_cap,
                    "ch_ok": ch_ok, "fur_pixels": int(dbg.get("fur_pixels", 0)),
                    "belt_pixels": int(dbg.get("belt_pixels", 0)),
                    "collar_added": int(dbg.get("collar_added", 0)),
                    "pose_gate": bool(dbg.get("pose_gate", False)),
                    "back_view": bool(dbg.get("back_view", False)),
                    "placket": bool(dbg.get("placket_drawn", False)),
                    "belt": bool(dbg.get("belt_drawn", False)),
                    "no_det": False,
                })
            if not args.skip_previews:
                triple = make_triple(saved, sticker_out, rec_out)
                out_png = PREVIEW / f"cctv_{name}_{variant}.png"
                cv2.imwrite(str(out_png), triple)
                row["triple"] = str(out_png)
        # temporal per image (one variant at a time for speed / clarity)
        if not args.skip_temporal:
            t0 = time.perf_counter()
            temp = temporal_check(body, renderer, saved, frames=args.temporal_frames,
                                  seed=7001 + 97 * pi)
            row.update(temp)
            row["temporal_s"] = time.perf_counter() - t0
            iou_txt = f"{temp['iou_med']:.3f}" if temp["iou_n"] > 0 else "n/a"
            print(f"[temporal] {name} {variant}: iou_med={iou_txt} (n={temp['iou_n']}) "
                  f"fur={temp['fur_var']:.1f}% ({temp['fur_min']}-{temp['fur_max']}) "
                  f"belt={temp['belt_var']:.1f}% ({temp['belt_min']}-{temp['belt_max']}) "
                  f"{row['temporal_s']:.1f}s", flush=True)
        rows.append(row)
        if not args.skip_still:
            line = (f"{name:32s} {variant:13s} {row.get('det', 0):3d} {row.get('outside_changed', -1):7d} "
                    f"{row.get('red_skin', -1):6d} {row.get('red_face', -1):6d} {row.get('halo', -1):4d} "
                    f"{row.get('origL', 0):5.1f} {row.get('newL', 0):5.1f} {row.get('dL', 0):5.1f} "
                    f"{row.get('ringL', 0):5.1f}  {'Y' if row.get('L_ok') else 'N':4s} "
                    f"{row.get('ch_p95', 0):5.1f} {row.get('ch_max', 0):5.1f} {row.get('ch_cap', 0):5.1f} "
                    f" {'Y' if row.get('ch_ok') else 'N':4s} "
                    f"{row.get('iou_med', float('nan')):7.3f} "
                    f"{row.get('fur_var', float('nan')):5.1f} {row.get('belt_var', float('nan')):6.1f}")
            print(line, flush=True)
            table_lines.append(line)

    # summary
    failures = []
    if not args.skip_still:
        for r in rows:
            if "outside_changed" not in r:
                continue
            if (r["outside_changed"] != 0 or r["red_skin"] != 0 or r["red_face"] != 0
                    or r["halo"] != 0 or not r["L_ok"] or not r["ch_ok"]):
                failures.append((r["name"], r["variant"],
                                 f"outside={r['outside_changed']} red={r['red_skin']}/{r['red_face']} "
                                 f"halo={r['halo']} L_ok={r['L_ok']} ch_ok={r['ch_ok']} "
                                 f"ch={r['ch_max']:.1f}/{r['ch_cap']:.1f}"))
    if not args.skip_temporal:
        for r in rows:
            if "iou_med" not in r:
                continue
            iou_bad = (not math.isnan(r["iou_med"])) and (r["iou_med"] <= 0.90)
            if iou_bad or r["fur_var"] >= 15.0 or r["belt_var"] >= 15.0:
                iou_s = "n/a" if math.isnan(r["iou_med"]) else f"{r['iou_med']:.3f}"
                failures.append((r["name"], r["variant"],
                                 f"iou={iou_s} fur={r['fur_var']:.1f}% belt={r['belt_var']:.1f}%"))
    if not args.skip_still:
        print("\nsummary: " + ("ALL PASS" if not failures else f"{len(failures)} FAILURES"))
    for f in failures:
        print("  FAIL", *f)
    table_lines.append("")
    table_lines.append("summary: " + ("ALL PASS" if not failures else f"{len(failures)} FAILURES"))
    for f in failures:
        table_lines.append("FAIL " + " ".join(str(x) for x in f))
    if not args.skip_still:
        (PREVIEW / "cctv_table.txt").write_text("\n".join(table_lines) + "\n", encoding="utf-8")
        if not args.skip_previews:
            make_contact_sheet(paths, PREVIEW / "cctv_contact.png")
    renderer.close()
    try:
        recolor._close_segmenter()
    except Exception:
        pass


if __name__ == "__main__":
    main()
