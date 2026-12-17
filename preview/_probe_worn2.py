import sys, time, traceback
sys.argv.append("--debug-stderr")
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import mascot, recolor, outfit, facetrace, wornmask, r10_eval
cache = r10_eval.load_pose_cache()
name = "shorts_tee_warm.png"
img = cv2.imread(str(ROOT / "testimg" / "r9" / name))
det = r10_eval.dets_for(ROOT / "testimg" / "r9" / name, cache)[0]
p = r10_eval.person_from_det(det, 3)
# emulate preamble
H, W = img.shape[:2]
now = 1.0
st = outfit._OutfitState(); p.outfit_state = st
sx, sy = outfit._scales(1.0)
kp = np.asarray(p.keypoints, np.float32) * np.array([sx, sy], np.float32)
sc = np.asarray(p.scores, np.float32)
obs = outfit._extract_and_smooth(kp, sc, p, st, sx, sy, 0.05)
frame = recolor._torso_frame(st.params)
print("frame keys", None if frame is None else list(frame.keys())[:10])
hw_cur = float(st.params.get("head_w", 40.0))
print("hw", hw_cur, "head_present", obs.get("head_present"))
# use actual via draw? directly tracer
tr = facetrace.FaceTracer(workers=0)
tr.warmup()
bbox = recolor._keypoint_bbox(kp, sc, p, sx, sy)
print("bbox", bbox)
try:
    import facetrace as _ft
    for fn in ("_lm_detect", "_yunet_detect", "_analyse_job", "_analyse_sync"):
        pass
    _ol = _ft._lm_detect; _oy = _ft._yunet_detect
    def wl(p, S=256):
        print("lm_detect in", None if p is None else p.shape, flush=True)
        r = _ol(p, S)
        print("lm_detect out", None if r is None else (len(r[0]), r[1].get("jawOpen"), r[1].get("eyeBlinkLeft")), flush=True)
        if r is not None:
            try:
                pts_n, bs, M = r
                pts = pts_n[:, :2].copy()
                print("calling trace_from_landmarks", flush=True)
                ttt = _ft.trace_from_landmarks(pts, bs, M, 1.0)
                print("trace_from_landmarks ok", ttt.src, ttt.eye_mid, ttt.fw, ttt.yaw, ttt.pitch, ttt.mouth_open, flush=True)
            except BaseException:
                traceback.print_exc()
        return r
    def wy(p):
        print("yunet in", None if p is None else p.shape, flush=True)
        r = _oy(p)
        print("yunet out", None if r is None else float(r[14]), flush=True)
        return r
    _ft._lm_detect = wl; _ft._yunet_detect = wy
    trace = tr.get_trace(3, img, (1.0,1.0), kp, sc, bbox, hw_cur, np.array([kp[0,0], kp[0,1]]), np.array([1.,0.]), np.array([0.,1.]), 0.0, 0.48, False, False, [], chain_ctx={"W":W,"H":H}, now=now)
    print("trace src", trace.src, trace.eye_mid, trace.fw, trace.chin, trace.mouth_open, "fast", trace.fast, flush=True)
except BaseException:
    traceback.print_exc(); sys.exit(1)
# Try render_worn with minimal
mr = mascot.MascotRenderer(workers=0, dressing=False, suit=False)
mr.engine.segment_person = lambda *a, **k: (0.0, 0)
mr.engine._accept_pending = lambda *a, **k: None
# call draw to inspect _worn_error inside prof before old path overwrites? Monkeypatch render_worn print result
orig = wornmask.render_worn
def wrap(*a, **k):
    try:
        res = orig(*a, **k)
        print("render_worn ->", res, "VIEW", a[5], "trace", a[13].src)
        return res
    except Exception:
        traceback.print_exc(); raise
wornmask.render_worn = wrap
out = img.copy()
mascot.DEBUG_MASCOT = True
try:
    mr.draw_frame(out, [p], scale=1.0, now=now, dressing=False, suit=False, src_img=img)
except Exception:
    traceback.print_exc()
print("prof scale", p.mascot_prof.get("scale"), "err", p.mascot_prof.get("_worn_error"))
mr.close()
