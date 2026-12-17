import sys, time, cProfile, pstats, io, traceback
sys.argv.append("--debug-stderr")
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import mascot, recolor, outfit, facetrace, wornmask, r10_eval
cache = r10_eval.load_pose_cache()
img = cv2.imread(str(ROOT / "testimg" / "r9" / "wide_room_6p.png"))
dets = r10_eval.dets_for(ROOT / "testimg" / "r9" / "wide_room_6p.png", cache)
ps = [r10_eval.person_from_det(d, 3) for d in dets[:2]]
H, W = img.shape[:2]
mr = mascot.MascotRenderer(workers=0, dressing=False, suit=False)
mr.engine.segment_person = lambda *a, **k: (0.0, 0)
mr.engine._accept_pending = lambda *a, **k: None
try:
    mr.warmup(W, H)
except Exception:
    mascot.warmup_assets(W, H)
mascot.DEBUG_MASCOT = True
now = 1.0
for i in range(4):
    out = img.copy()
    mr.draw_frame(out, ps, scale=1.0, now=now, dressing=False, suit=False, src_img=img)
    now += 0.05
for p in ps:
    pr = p.mascot_prof or {}
    dw = (pr.get("debug") or {}).get("worn") or {}
    print("person", p.track_id, "worn?", "worn" in pr.get("debug", {}), "err", pr.get("_worn_error"), "view", pr.get("view"), "src", pr.get("tracer_src"),
          "scale", round(float(pr.get("scale", 0) or 0), 3), "margins", [round(x, 3) for x in dw.get("face_margins_hw", [])], "in", dw.get("face_inside_n"), "/", dw.get("face_visible_n"),
          "hw", round(float(pr.get("hw", 0) or 0), 1), "box", pr.get("box"), "cover_over", dw.get("cover_over"))
# timed
N = 12
t0 = time.perf_counter()
for i in range(N):
    out = img.copy()
    mr.draw_frame(out, ps, scale=1.0, now=now, dressing=False, suit=False, src_img=img)
    now += 0.05
dt = (time.perf_counter() - t0) / N * 1000
print("draw_frame 2p mean ms", round(dt, 1))
# profile 3 frames
pr = cProfile.Profile()
pr.enable()
for i in range(3):
    out = img.copy()
    mr.draw_frame(out, ps, scale=1.0, now=now, dressing=False, suit=False, src_img=img)
    now += 0.05
pr.disable()
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(38)
print(s.getvalue())
mr.close()
