"""Whole-frame speed of the live main.py pipeline at CCTV size (no camera).

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/cctv_speed.py
        [--frames 50] [--style recolor|sticker|both] [--profile]

Measures main.LivePipeline.process_frame (detector tiled on the 1280-wide
detection frame, RTMPose crops from the full-res source, tracker, display
1280x720, per-person crop segmentation on the full-res source, main thread
draw) for 1, 2 and 5 people in 1280x720 CCTV-like frames.  Both styles use the
live background segmentation workers (2) and the same pose / segmentation
schedule.
"""
import argparse
import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
if "--debug-stderr" not in sys.argv:
    sys.argv.append("--debug-stderr")

import main as live_main  # noqa: E402
import recolor  # noqa: E402
import make_cctv_set as mcs  # noqa: E402
from pose import make_pose, pose_provider  # noqa: E402
from track import Tracker  # noqa: E402

CCTV = ROOT / "testimg" / "cctv"


def build_two_person_frame():
    """A CCTV-like 1280x720 frame with two people using the CC0 source photos."""
    p1 = ROOT / "testimg" / "seated_laptop_front34.jpg"
    p2 = ROOT / "testimg" / "standing_woman_dark.jpg"
    poses = mcs.get_source_poses([p1, p2], force=False)
    im1, im2 = cv2.imread(str(p1)), cv2.imread(str(p2))
    d1, d2 = poses[p1.name][0][0], poses[p2.name][0][0]
    canvas = mcs.make_background(im1, 4242, det=d1)
    canvas = mcs.place_person(canvas, im1, d1, 300, 0, 0, offset=(-280, 0))
    canvas = mcs.place_person(canvas, im2, d2, 320, 0, 0, offset=(260, 6))
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    canvas = mcs.barrel_distort(canvas, k=0.045)
    out = mcs.degrade(canvas, "warm", "warm", 0.72, 1.15, 5.0, 9001)
    return out


def build_five_person_frame():
    """CCTV-like 1280x720 frame with 5 people (wide room composite, generated
    by preview/make_r5_set.py) fed un-mirrored so the pipeline's mirror lands
    on the saved orientation."""
    pth = ROOT / "testimg" / "r5" / "wide_room_5p.png"
    if not pth.exists():
        import make_r5_set as mrs
        from pathlib import Path as _P
        OUT = ROOT / "testimg" / "r5"
        OUT.mkdir(parents=True, exist_ok=True)
        img, _meta = mrs.build_variant(5, 5101, "blue")
        cv2.imwrite(str(pth), img)
    saved = cv2.imread(str(pth))
    return cv2.flip(saved, 1)


def build_six_person_frame():
    """CCTV-like 1280x720 frame with 6 people (wide-room composite from
    preview/make_r5_set.py), fed un-mirrored so the pipeline's mirror lands on
    the saved orientation."""
    pth = ROOT / "testimg" / "r5" / "wide_room_6p.png"
    if not pth.exists():
        import make_r5_set as mrs
        OUT = ROOT / "testimg" / "r5"
        OUT.mkdir(parents=True, exist_ok=True)
        img, _meta = mrs.build_variant(6, 6203, "warm")
        cv2.imwrite(str(pth), img)
    saved = cv2.imread(str(pth))
    return cv2.flip(saved, 1)


def stats(vals):
    a = np.asarray(vals, dtype=np.float64)
    return (f"n={len(a)} min={a.min():.1f} median={np.median(a):.1f} "
            f"p95={np.percentile(a, 95):.1f} max={a.max():.1f} ms")


def bench(body, frame, label, style="recolor", frames=50, seed=1, profile=False, no_suit=False):
    h, w = frame.shape[:2]
    recolor_mod = None
    fit_mod = None
    mascot_mod = None
    if style == "recolor":
        renderer = recolor.RecolorRenderer(workers=recolor.DEFAULT_WORKERS)
        recolor_mod = renderer
        closer = renderer.close
    elif style in ("mascot", "mascot_nosuit"):
        import mascot as mascot_import
        use_suit = (style == "mascot") and (not no_suit)
        renderer = mascot_import.MascotRenderer(workers=recolor.DEFAULT_WORKERS, dressing=True,
                                                suit=use_suit)
        mascot_mod = renderer
        closer = renderer.close
    elif style == "mascot+recolor":
        import mascot as mascot_import
        rec_renderer = recolor.RecolorRenderer(workers=recolor.DEFAULT_WORKERS)
        mascot_renderer = mascot_import.MascotRenderer(engine=rec_renderer, dressing=True,
                                                       suit=not no_suit)
        recolor_mod = rec_renderer
        mascot_mod = mascot_renderer

        def closer():
            mascot_renderer.close()
            rec_renderer.close()
    else:
        import fit as fit_mod_import
        renderer = fit_mod_import.FittedRenderer(workers=recolor.DEFAULT_WORKERS)
        fit_mod = renderer
        closer = renderer.close
    # Round 10: startup warm-up before the 12 warm-up frames (matches main.py:
    # every mascot asset view/collar/dressing layer + worker models warmed).
    try:
        if mascot_mod is not None and hasattr(mascot_mod, "warmup"):
            mascot_mod.warmup(w, h)
        elif recolor_mod is not None and hasattr(recolor_mod, "warmup"):
            recolor_mod.warmup()
        elif fit_mod is not None and hasattr(fit_mod, "warmup"):
            fit_mod.warmup()
    except Exception:
        pass
    tracker = Tracker()
    proc = live_main.LivePipeline(
        body, tracker, style=style, recolor_mod=recolor_mod, fit_mod=fit_mod,
        mascot_mod=mascot_mod,
        mode="main", display_width=w, pose_w=640, pose_h=360,
        mirror=True, rotate=0, max_people=6, masks=None,
    )
    rng = np.random.default_rng(seed)
    # warm-up: model, workers, tracker, grid
    now = 100.0
    for i in range(12):
        noisy = np.clip(frame.astype(np.float32) +
                        rng.normal(0, 1.5, frame.shape), 0, 255).astype(np.uint8)
        now += 0.05
        proc.process_frame(noisy, now, t_cap=now)
    whole, pose, draw, seg = [], [], [], []
    counts = []
    frames_in = []
    for i in range(frames):
        noisy = np.clip(frame.astype(np.float32) +
                        rng.normal(0, 1.5, frame.shape), 0, 255).astype(np.uint8)
        frames_in.append(noisy)
    pr = cProfile.Profile() if profile else None
    if pr is not None:
        pr.enable()
    t_start = time.perf_counter()
    for i in range(frames):
        noisy = frames_in[i]
        now += 0.05
        t0 = time.perf_counter()
        _disp, info = proc.process_frame(noisy, now, t_cap=now)
        t1 = time.perf_counter()
        whole.append((t1 - t0) * 1000.0)
        pose.append(info["pose_ms"])
        draw.append(info["draw_ms"])
        people = info["people"]
        counts.append(len(people))
        for p in people:
            if style == "recolor":
                st = getattr(p, "recolor_state", None)
            elif style == "sticker":
                st = getattr(p, "fit_state", None)
            elif style == "mascot+recolor":
                st = getattr(p, "recolor_state", None)
            else:
                st = getattr(p, "mascot_state", None)
            if st is not None and st.last_seg_ms:
                seg.append(float(st.last_seg_ms))
    wall = time.perf_counter() - t_start
    if pr is not None:
        pr.disable()
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(25)
        (HERE / f"profile_{style}_{label.split()[0]}.txt").write_text(s.getvalue(), encoding="utf-8")
    closer()
    print(f"\n[{label}] style={style} frame={w}x{h}, people detected median={np.median(counts):.1f} "
          f"max={max(counts)}, wall={wall / frames * 1000:.1f} ms/frame")
    print("  whole_frame :", stats(whole))
    print("  pose_ms     :", stats(pose))
    print("  draw_ms     :", stats(draw))
    if seg:
        print("  worker_seg_ms (per person, observed):", stats(seg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--style", choices=["recolor", "sticker", "mascot", "mascot_nosuit", "mascot+recolor",
                                        "both", "all"], default="both")
    ap.add_argument("--no-suit", action="store_true", help="mascot styles: real clothes instead of body costume")
    ap.add_argument("--profile", action="store_true", help="cProfile the measured frames")
    ap.add_argument("--debug-stderr", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    # Same live-loop tuning as main.py (fast GIL switching for background
    # workers, no cyclic-GC pause during measured frames).
    try:
        sys.setswitchinterval(0.0005)
    except Exception:
        pass
    try:
        import gc
        gc.collect()
        gc.freeze()
        gc.disable()
    except Exception:
        pass
    body = make_pose("balanced")
    provider = pose_provider(body)
    print(f"pose provider: {provider}")
    print("segmentation backend: MediaPipe Image Segmenter selfie_multiclass_256x256 "
          "(CPU / XNNPACK, 1 thread per segmenter; 2 background workers in live mode)")
    if args.style == "both":
        styles = ["recolor", "sticker"]
    elif args.style == "all":
        styles = ["recolor", "sticker", "mascot", "mascot_nosuit", "mascot+recolor"]
    else:
        styles = [args.style]
    for style in styles:
        no_suit = bool(args.no_suit) or style == "mascot_nosuit"
        print(f"\n=== style {style} (workers: {recolor.DEFAULT_WORKERS}"
              f"{', no-suit' if no_suit else ''}) ===")
        one = cv2.imread(str(CCTV / "standing_woman_dark__v2_warm_320.png"))
        if one is None:
            raise SystemExit("missing CCTV test image; run preview/make_cctv_set.py first")
        bench(body, one, "1 person (standing_woman_dark v2_warm_320)", style=style,
              frames=args.frames, seed=11, profile=args.profile, no_suit=no_suit)
        two = build_two_person_frame()
        out_two = HERE / "_speed_two_person.png"
        cv2.imwrite(str(out_two), two)
        bench(body, two, "2 people (synthetic CCTV frame)", style=style,
              frames=args.frames, seed=22, profile=args.profile, no_suit=no_suit)
        if style in ("mascot", "mascot_nosuit", "mascot+recolor"):
            six = build_six_person_frame()
            bench(body, six, "6 people (wide-room CCTV frame)", style=style,
                  frames=args.frames, seed=33, profile=args.profile, no_suit=no_suit)
        else:
            five = build_five_person_frame()
            bench(body, five, "5 people (wide-room CCTV frame)", style=style,
                  frames=args.frames, seed=33, profile=args.profile, no_suit=no_suit)
    try:
        recolor._close_segmenter()
    except Exception:
        pass


if __name__ == "__main__":
    main()
