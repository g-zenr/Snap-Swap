"""Interleaved same-frame speed comparison: archived round 10 vs round 12.

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/r12_speed.py
        [--frames 40] [--rounds 2] [--counts 1,2,6] [--log preview/r12_speed.log]

Each measurement runs in a fresh subprocess against the target prototype tree
(preview/r12_r10/prototype for round 10, the current prototype root for round
12).  The driver alternates A/B/A/B (round 10, round 12, round 10, ...) and
reports 1 / 2 / 6 person draw_ms and whole-frame ms median / p95 / max, startup
(interpreter launch -> warmed renderer), first-frame draw_ms, detected people
counts, fast-path hits and errors.  No camera is used; frames come from the
same CCTV / synthetic CC0 frames that preview/cctv_speed.py uses.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
R10_DIR = HERE / "r12_r10" / "prototype"

WORKER = r'''
import json, os, sys, time, traceback
proto, frames_s, out_path, counts_s = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
frames = int(frames_s)
counts = [int(x) for x in counts_s.split(",") if x.strip()]
sys.path.insert(0, os.path.join(proto, "preview"))
sys.path.insert(0, proto)
os.chdir(proto)
if "--debug-stderr" not in sys.argv:
    sys.argv.append("--debug-stderr")
import cv2
import numpy as np
t_imp0 = time.perf_counter()
import main as live_main
import recolor
from pose import make_pose
from track import Tracker
import cctv_speed as cs
try:
    sys.setswitchinterval(0.0005)
except Exception:
    pass
try:
    import gc
    gc.collect(); gc.freeze(); gc.disable()
except Exception:
    pass


def stats(vals):
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "min": float(a.min()), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max())}


def run_bench(body, frame, label, style="mascot", nframes=40, seed=1):
    h, w = frame.shape[:2]
    import mascot as mascot_import
    t_w0 = time.perf_counter()
    renderer = mascot_import.MascotRenderer(workers=recolor.DEFAULT_WORKERS, dressing=True,
                                            suit=(style == "mascot"))
    mascot_mod = renderer
    try:
        if hasattr(mascot_mod, "warmup"):
            mascot_mod.warmup(w, h)
    except Exception:
        pass
    warm_ms = (time.perf_counter() - t_w0) * 1000.0
    tracker = Tracker()
    proc = live_main.LivePipeline(
        body, tracker, style=style, recolor_mod=None, fit_mod=None,
        mascot_mod=mascot_mod, mode="main", display_width=w, pose_w=640, pose_h=360,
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
            traceback.print_exc()
    frames_in = [np.clip(frame.astype(np.float32) + rng.normal(0, 1.5, frame.shape), 0, 255).astype(np.uint8)
                 for _ in range(nframes)]
    whole, draw, pose, counts, fast, suit_yes = [], [], [], [], 0, 0
    first_draw = None
    t_start = time.perf_counter()
    for i in range(nframes):
        noisy = frames_in[i]
        now += 0.05
        t0 = time.perf_counter()
        try:
            _disp, info = proc.process_frame(noisy, now, t_cap=now)
        except Exception:
            errors += 1
            traceback.print_exc()
            continue
        t1 = time.perf_counter()
        whole.append((t1 - t0) * 1000.0)
        pose.append(float(info.get("pose_ms", 0.0)))
        d = float(info.get("draw_ms", 0.0))
        draw.append(d)
        if first_draw is None:
            first_draw = d
        people = info.get("people") or []
        counts.append(len(people))
        for p in people:
            prof = getattr(p, "mascot_prof", None) or {}
            if prof.get("fast_hit"):
                fast += 1
            rs = getattr(p, "recolor_state", None)
            if rs is not None and getattr(rs, "suit_drawn", False):
                suit_yes += 1
    wall = time.perf_counter() - t_start
    try:
        renderer.close()
    except Exception:
        pass
    return {"label": label, "size": [w, h], "warm_ms": warm_ms, "errors": errors,
            "frames": nframes, "wall_ms_per_frame": wall / max(1, nframes) * 1000.0,
            "whole": stats(whole), "draw": stats(draw), "pose": stats(pose),
            "people_median": float(np.median(counts)) if counts else 0.0,
            "people_max": int(max(counts)) if counts else 0,
            "fast_hits": int(fast), "suit_draws": int(suit_yes),
            "first_draw_ms": float(first_draw) if first_draw is not None else 0.0}


result = {"proto": proto, "ok": False, "benches": [], "startup": {}}
try:
    t_pose0 = time.perf_counter()
    body = make_pose("balanced")
    pose_ms = (time.perf_counter() - t_pose0) * 1000.0
    # startup proxy matching main.py: renderer construction + warm-up (mascot style)
    import mascot as mascot_import
    import facetrace as _ftr_mod
    _tim = {"construct_ms": 0.0, "seg_workers_ms": 0.0, "asset_ms": 0.0,
            "engine_warm_ms": 0.0, "tracer_thread_ms": 0.0, "close_ms": 0.0}

    def _wrap_timed(obj, name, key):
        orig = getattr(obj, name)

        def fn(*a, **k):
            t0_ = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                _tim[key] = _tim[key] + (time.perf_counter() - t0_) * 1000.0
        setattr(obj, name, fn)

    _wrap_timed(mascot_import, "warmup_assets", "asset_ms")
    _wrap_timed(recolor.RecolorRenderer, "warmup", "engine_warm_ms")
    _wrap_timed(recolor.RecolorRenderer, "_start_workers", "seg_workers_ms")
    _wrap_timed(_ftr_mod.FaceTracer, "warmup", "tracer_thread_ms")
    t_w0 = time.perf_counter()
    r0 = mascot_import.MascotRenderer(workers=recolor.DEFAULT_WORKERS, dressing=True, suit=True)
    _tim["construct_ms"] = (time.perf_counter() - t_w0) * 1000.0
    try:
        r0.warmup(1280, 720)
    except Exception:
        pass
    t_c0 = time.perf_counter()
    try:
        r0.close()
    except Exception:
        pass
    _tim["close_ms"] = (time.perf_counter() - t_c0) * 1000.0
    startup_ms = (time.perf_counter() - t_w0) * 1000.0
    imp_ms = (t_pose0 - t_imp0) * 1000.0
    result["startup"] = {"import_ms": imp_ms, "pose_ms": pose_ms, "mascot_warmup_ms": startup_ms,
                         "total_ms": imp_ms + pose_ms + startup_ms,
                         "construct_ms": _tim["construct_ms"], "seg_workers_ms": _tim["seg_workers_ms"],
                         "asset_ms": _tim["asset_ms"], "engine_warm_ms": _tim["engine_warm_ms"],
                         "tracer_thread_ms": _tim["tracer_thread_ms"], "close_ms": _tim["close_ms"]}
    print("R12SPEED_READY " + json.dumps(result["startup"]), flush=True)
    frames_by = {}
    if 1 in counts:
        one = cv2.imread(os.path.join(proto, "testimg", "cctv",
                                      "standing_woman_dark__v2_warm_320.png"))
        if one is None:
            raise RuntimeError("missing CCTV test image")
        frames_by[1] = (one, "1 person (standing_woman_dark v2_warm_320)")
    if 2 in counts:
        frames_by[2] = (cs.build_two_person_frame(), "2 people (synthetic CCTV frame)")
    if 6 in counts:
        frames_by[6] = (cs.build_six_person_frame(), "6 people (wide-room CCTV frame)")
    for cnt in counts:
        if cnt not in frames_by:
            continue
        fr, lb = frames_by[cnt]
        seed = {1: 11, 2: 22, 6: 33}.get(cnt, 17)
        b = run_bench(body, fr, lb, style="mascot", nframes=frames, seed=seed)
        b["people"] = cnt
        result["benches"].append(b)
        print("R12SPEED_BENCH " + json.dumps(b), flush=True)
    result["ok"] = True
except Exception as ex:
    result["error"] = f"{type(ex).__name__}: {ex}"
    traceback.print_exc()
try:
    result["recolor_pid_close"] = True
except Exception:
    pass
try:
    Path = __import__("pathlib").Path
    Path(out_path).write_text(json.dumps(result), encoding="utf-8")
except Exception:
    pass
print("R12SPEED_DONE", flush=True)
'''


def _run_one(tag, proto_dir, frames, counts, tmp_dir, idx):
    tmp = Path(tmp_dir)
    worker = tmp / "r12_speed_worker.py"
    if not worker.exists():
        worker.write_text(WORKER, encoding="utf-8")
    out = tmp / f"r12_speed_{tag}_{idx}.json"
    if out.exists():
        try:
            out.unlink()
        except Exception:
            pass
    t0 = time.perf_counter()
    proc = subprocess.Popen([sys.executable, "-u", str(worker), str(proto_dir), str(frames),
                             str(out), ",".join(str(c) for c in counts)],
                            cwd=str(proto_dir), stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True, bufsize=1)
    ready_wall = None
    result = None
    lines = []
    try:
        while True:
            line = proc.stdout.readline() if proc.stdout is not None else ""
            if not line:
                if proc.poll() is not None:
                    break
                continue
            line = line.rstrip()
            lines.append(line)
            if line.startswith("R12SPEED_READY") and ready_wall is None:
                ready_wall = (time.perf_counter() - t0) * 1000.0
            if line.startswith("R12SPEED_BENCH"):
                # keep streaming output visible
                print(f"  [{tag}] " + line[len("R12SPEED_BENCH "):][:240], flush=True)
    finally:
        try:
            proc.wait(timeout=30.0)
        except Exception:
            proc.kill()
    total_wall = (time.perf_counter() - t0) * 1000.0
    try:
        result = json.loads(out.read_text(encoding="utf-8"))
    except Exception:
        result = {"ok": False, "error": "no_result", "proto": str(proto_dir)}
    result["launch_wall_ms"] = ready_wall
    result["total_wall_ms"] = total_wall
    result["rc"] = proc.returncode
    return result


def _fmt_st(name, st):
    if not st or not st.get("n"):
        return f"{name}=n/a"
    return (f"{name} median={st['median']:.1f} p95={st['p95']:.1f} "
            f"max={st['max']:.1f} min={st['min']:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=2, help="A/B rounds (2 => A/B/A/B)")
    ap.add_argument("--counts", default="1,2,6")
    ap.add_argument("--a-dir", default=str(R10_DIR))
    ap.add_argument("--b-dir", default=str(ROOT))
    ap.add_argument("--log", default="")
    args = ap.parse_args()
    counts = [int(x) for x in args.counts.split(",") if x.strip()]
    tmp_dir = Path.home() / "AppData" / "Local" / "Temp" / "opencode"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    a_dir = Path(args.a_dir)
    b_dir = Path(args.b_dir)
    if not (a_dir / "mascot.py").exists():
        raise SystemExit(f"round-10 archive missing at {a_dir}")
    if not (b_dir / "mascot.py").exists():
        raise SystemExit(f"round-12 prototype missing at {b_dir}")
    out_lines = []

    def log(s=""):
        print(s, flush=True)
        out_lines.append(str(s))

    log(f"r12_speed: frames={args.frames} rounds={args.rounds} counts={counts}")
    log(f"  A (round 10) = {a_dir}")
    log(f"  B (round 12) = {b_dir}")
    results = {"A": [], "B": []}
    idx = 0
    for r in range(args.rounds):
        order = [("A", a_dir), ("B", b_dir)] if r % 2 == 0 else [("B", b_dir), ("A", a_dir)]
        for tag, d in order:
            idx += 1
            log(f"-- run {idx}: {tag} round={r + 1}")
            res = _run_one(tag, d, args.frames, counts, tmp_dir, idx)
            results[tag].append(res)
            if not res.get("ok"):
                log(f"   ERROR {tag}: {res.get('error')} rc={res.get('rc')}")
            else:
                st = res.get("startup") or {}
                log(f"   startup: launch->ready={res.get('launch_wall_ms')} ms "
                    f"(import={st.get('import_ms', 0):.0f} pose={st.get('pose_ms', 0):.0f} "
                    f"mascot_warmup={st.get('mascot_warmup_ms', 0):.0f} "
                    f"[construct={st.get('construct_ms', 0):.0f} "
                    f"seg_workers={st.get('seg_workers_ms', 0):.0f} "
                    f"assets={st.get('asset_ms', 0):.0f} "
                    f"engine_warm={st.get('engine_warm_ms', 0):.0f} "
                    f"tracer_load={st.get('tracer_thread_ms', 0):.0f} "
                    f"close={st.get('close_ms', 0):.0f}])")
                for b in res.get("benches") or []:
                    log(f"   [{b['people']}p] whole: {_fmt_st('whole', b['whole'])}")
                    log(f"        draw: {_fmt_st('draw', b['draw'])}  pose: {_fmt_st('pose', b['pose'])}")
                    log(f"        people_med={b.get('people_median')} people_max={b.get('people_max')} "
                        f"fast_hits={b.get('fast_hits')} suit_draws={b.get('suit_draws')} "
                        f"errors={b.get('errors')} first_draw={b.get('first_draw_ms', 0):.1f} ms")
    # summary: median across repeated runs for each tag/count
    log("")
    log("SUMMARY (median over repeated runs of each variant)")
    for cnt in counts:
        for tag in ("A", "B"):
            runs = results[tag]
            draws = []
            wholes = []
            firsts = []
            fasts = []
            errs = 0
            for res in runs:
                if not res.get("ok"):
                    errs += 1
                    continue
                for b in res.get("benches") or []:
                    if int(b.get("people", 0)) == cnt:
                        draws.append(b["draw"])
                        wholes.append(b["whole"])
                        firsts.append(float(b.get("first_draw_ms", 0.0)))
                        fasts.append(int(b.get("fast_hits", 0)))
                        errs += int(b.get("errors", 0))
            if not draws:
                log(f"  {cnt}p {tag}: no data (errors={errs})")
                continue
            dm = float(__import__("numpy").median([d["median"] for d in draws]))
            dp = float(__import__("numpy").median([d["p95"] for d in draws]))
            dx = float(max(d["max"] for d in draws))
            wm = float(__import__("numpy").median([w["median"] for w in wholes]))
            wp = float(__import__("numpy").median([w["p95"] for w in wholes]))
            wx = float(max(w["max"] for w in wholes))
            log(f"  {cnt}p {tag}: draw median={dm:.1f} p95={dp:.1f} max={dx:.1f} ms | "
                f"whole median={wm:.1f} p95={wp:.1f} max={wx:.1f} ms | "
                f"fast_hits median={int(__import__('numpy').median(fasts))} errors={errs}")
    log("")
    for tag, name in (("A", "round 10"), ("B", "round 12")):
        starts = [r.get("launch_wall_ms") for r in results[tag] if r.get("ok") and r.get("launch_wall_ms")]
        firsts = [b.get("first_draw_ms", 0.0) for r in results[tag] if r.get("ok")
                  for b in (r.get("benches") or [])]
        if starts:
            log(f"  {name}: startup launch->ready median={float(__import__('numpy').median(starts)):.0f} ms "
                f"max={max(starts):.0f} ms; first-frame draw max={max(firsts) if firsts else 0:.1f} ms")
    if args.log:
        try:
            Path(args.log).write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        except Exception as ex:
            print(f"could not write log: {ex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
