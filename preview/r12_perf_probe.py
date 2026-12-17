"""Round-12 slow-frame attribution probe (preview tooling only).

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/r12_perf_probe.py
        [--frames 60] [--counts 1,2,6] [--threshold 60] [--log preview/r12_perf_probe.log]

Enables mascot._PERF (per-person stage timings: prep/trace, region, solve,
full render, hand, occlusion, composite, snapshot, fast check/pick/comp) and
reports every frame whose whole draw_ms exceeds --threshold with the existing
_ff_log / _miss_log reasons, per-person draw_ms / fast_hit / ROI / stage times.
Aggregate stage medians by fast/full/cache branch are reported too.  Reported
r12_speed.py timing runs never enable _PERF.
"""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import main as live_main  # noqa: E402
import recolor  # noqa: E402
from pose import make_pose  # noqa: E402
from track import Tracker  # noqa: E402
import cctv_speed as cs  # noqa: E402
import mascot as mascot_import  # noqa: E402

try:
    sys.setswitchinterval(0.0005)
except Exception:
    pass


def _stage_summary(rows):
    keys = ("pre_ms", "vp_face_ms", "vp_back_ms", "vp_centre_ms", "vp_cat_ms", "vp_tail_ms",
            "trace_ms", "prep_ms", "fast_check_ms", "fast_pick_ms", "fast_comp_ms",
            "fast_prof_snap_ms", "fast_total_ms", "region_ms", "cover_ms", "solve_ms", "lcz_ms",
            "solve_lcz_ms", "render_ms", "rigid_ms", "hand_ms", "warp_ms", "headgrade_ms",
            "collar_ms", "shadow_ms", "overlay_ms", "occ_ms", "comp_ms", "prof_ms", "snap_ms", "total_ms")
    out = {}
    for k in keys:
        vals = [float(p[k]) for p in rows if k in p]
        if vals:
            out[k] = {"n": len(vals), "med": round(float(np.median(vals)), 3),
                      "min": round(min(vals), 3), "max": round(max(vals), 2),
                      "sum": round(sum(vals), 1)}
    return out


def run_bench(body, frame, label, nframes, threshold, seed, log):
    h, w = frame.shape[:2]
    mascot_import._PERF = {}
    t_w0 = time.perf_counter()
    renderer = mascot_import.MascotRenderer(workers=recolor.DEFAULT_WORKERS, dressing=True, suit=True)
    try:
        renderer.warmup(w, h)
    except Exception:
        pass
    warm_ms = (time.perf_counter() - t_w0) * 1000.0
    tracker = Tracker()
    proc = live_main.LivePipeline(
        body, tracker, style="mascot", recolor_mod=None, fit_mod=None,
        mascot_mod=renderer, mode="main", display_width=w, pose_w=640, pose_h=360,
        mirror=True, rotate=0, max_people=6, masks=None)
    rng = np.random.default_rng(seed)
    errors = 0
    now = 100.0
    for i in range(12):
        noisy = np.clip(frame.astype(np.float32) + rng.normal(0, 1.5, frame.shape), 0, 255).astype(np.uint8)
        now += 0.05
        try:
            proc.process_frame(noisy, now, t_cap=now)
        except Exception:
            errors += 1
    frames_in = [np.clip(frame.astype(np.float32) + rng.normal(0, 1.5, frame.shape), 0, 255).astype(np.uint8)
                 for _ in range(nframes)]
    log(f"== {label} {w}x{h} frames={nframes} threshold={threshold}ms warm={warm_ms:.0f}ms ==")
    slows = []
    all_pf = []
    fast_pf = []
    full_pf = []
    whole = []
    draws = []
    fast_n = 0
    full_n = 0
    for i in range(nframes):
        noisy = frames_in[i]
        now += 0.05
        t0 = time.perf_counter()
        try:
            _disp, info = proc.process_frame(noisy, now, t_cap=now)
        except Exception as ex:
            errors += 1
            log(f"  frame {i}: ERROR {type(ex).__name__}: {ex}")
            continue
        t1 = time.perf_counter()
        wms = (t1 - t0) * 1000.0
        dms = float(info.get("draw_ms", 0.0))
        whole.append(wms)
        draws.append(dms)
        people = info.get("people") or []
        p_rows = []
        for p in people:
            prof = getattr(p, "mascot_prof", None) or {}
            pf = prof.get("perf") or {}
            if pf:
                all_pf.append(pf)
                if pf.get("fast"):
                    fast_pf.append(pf)
                    fast_n += 1
                else:
                    full_pf.append(pf)
                    full_n += 1
            p_rows.append({
                "tid": int(getattr(p, "track_id", 0)),
                "draw_ms": round(float(prof.get("draw_ms", 0.0) or 0.0), 1),
                "fast_hit": bool(prof.get("fast_hit")),
                "box": prof.get("box"),
                "center": prof.get("center"),
                "alpha": round(float(prof.get("alpha", 0.0) or 0.0), 2),
                "char": prof.get("char"),
                "views": prof.get("views"),
                "blend": prof.get("view_blend"),
                "src": prof.get("tracer_src"),
                "lcz": pf.get("lcz"),
                "pf": {k: round(float(v), 2) for k, v in pf.items()
                       if isinstance(v, (int, float)) and not k.startswith("_")},
            })
        if wms > threshold:
            sl = {
                "frame": i, "whole_ms": round(wms, 1), "draw_ms": round(dms, 1),
                "pose_ms": round(float(info.get("pose_ms", 0.0)), 1),
                "renderer_t_heads": round(float(getattr(renderer, "_t_heads", 0.0) or 0.0), 1),
                "renderer_t_recolor": round(float(getattr(renderer, "_t_recolor", 0.0) or 0.0), 1),
                "ff_log": list(getattr(renderer, "_ff_log", []) or []),
                "miss_log": list(getattr(renderer, "_miss_log", []) or []),
                "cnt": dict(getattr(renderer, "_cnt", {}) or {}),
                "people": p_rows,
            }
            slows.append(sl)
            log(f"  SLOW f{ i }: whole={sl['whole_ms']} draw={sl['draw_ms']} pose={sl['pose_ms']} "
                f"t_heads={sl['renderer_t_heads']} t_recolor={sl['renderer_t_recolor']} "
                f"cnt={sl['cnt']} ff={sl['ff_log'][:4]} miss={sl['miss_log'][:4]}")
            for pr in p_rows:
                log(f"      p{pr['tid']} draw={pr['draw_ms']} fast={pr['fast_hit']} lcz={pr['lcz']} "
                    f"box={pr['box']} src={pr['src']} views={pr['views']} pf={pr['pf']}")
    try:
        renderer.close()
    except Exception:
        pass
    mascot_import._PERF = None
    res = {"label": label, "frames": nframes, "errors": errors,
           "whole_median": round(float(np.median(whole)), 2) if whole else 0.0,
           "whole_max": round(max(whole), 1) if whole else 0.0,
           "draw_median": round(float(np.median(draws)), 2) if draws else 0.0,
           "draw_p95": round(float(np.percentile(draws, 95)), 2) if draws else 0.0,
           "draw_max": round(max(draws), 1) if draws else 0.0,
           "draw_over60": int(sum(1 for d_ in draws if d_ > threshold)),
           "fast_person_frames": fast_n, "full_person_frames": full_n,
           "slow_frames": len(slows), "slows": slows,
           "fast_stage": _stage_summary(fast_pf),
           "full_stage": _stage_summary(full_pf),
           "all_stage": _stage_summary(all_pf)}
    log(f"  summary whole median={res['whole_median']} max={res['whole_max']} "
        f"draw median={res['draw_median']} p95={res['draw_p95']} max={res['draw_max']} "
        f"draw>thr={res['draw_over60']} fast_p={fast_n} full_p={full_n} slow={res['slow_frames']}")
    log(f"  fast stages: {json.dumps(res['fast_stage'])}")
    log(f"  full stages: {json.dumps(res['full_stage'])}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--counts", default="1,2,6")
    ap.add_argument("--threshold", type=float, default=60.0)
    ap.add_argument("--log", default="")
    args, _unk = ap.parse_known_args()
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(str(s))

    try:
        gc.collect()
        gc.freeze()
        gc.disable()
    except Exception:
        pass
    body = make_pose("balanced")
    counts = [int(x) for x in args.counts.split(",") if x.strip()]
    out = {"benches": []}
    frames_by = {}
    if 1 in counts:
        one = cv2.imread(os.path.join(str(ROOT), "testimg", "cctv",
                                      "standing_woman_dark__v2_warm_320.png"))
        frames_by[1] = (one, "stand_woman_v2_warm_320")
    if 2 in counts:
        frames_by[2] = (cs.build_two_person_frame(), "two_person")
    if 6 in counts:
        frames_by[6] = (cs.build_six_person_frame(), "six_person")
    for cnt in counts:
        if cnt not in frames_by:
            continue
        fr, lb = frames_by[cnt]
        seed = {1: 11, 2: 22, 6: 33}.get(cnt, 17)
        r = run_bench(body, fr, lb, args.frames, args.threshold, seed, log)
        r["people"] = cnt
        out["benches"].append(r)
    if args.log:
        Path(args.log).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
