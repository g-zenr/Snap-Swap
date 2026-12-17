import sys, traceback
sys.argv.append("--debug-stderr")
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import facetrace as ft, r10_eval, outfit
cache = r10_eval.load_pose_cache()
name = "shorts_tee_warm.png"
img = cv2.imread(str(ROOT / "testimg" / "r9" / name))
det = r10_eval.dets_for(ROOT / "testimg" / "r9" / name, cache)[0]
p = r10_eval.person_from_det(det, 3)
st = outfit._OutfitState(); p.outfit_state = st
sx, sy = outfit._scales(1.0)
kp = np.asarray(p.keypoints, np.float64) * np.array([sx, sy], np.float64)
sc = np.asarray(p.scores, np.float64)
obs = outfit._extract_and_smooth(kp, sc, p, st, sx, sy, 0.05)
hw = float(st.params.get("head_w", 40.0))
print("hw", hw, "kp[:5]", kp[:5], "sc", sc[:5])
print("kpc disp", ft._kp_face_centre(kp, sc))
H, W = img.shape[:2]
Hh, Ww = img.shape[:2]
kpc = ft._kp_face_centre(kp, sc)
side_big = int(min(max(3.6 * hw * 1.35, 96.0), min(H, W) * 0.92))
px0 = int(round(kpc[0] - side_big * 0.5)); py0 = int(round(kpc[1] - side_big * 0.5))
xa, ya = max(0, px0), max(0, py0); xb, yb = min(W, px0 + side_big), min(H, py0 + side_big)
patch = np.ascontiguousarray(img[ya:yb, xa:xb])
bbox = r10_eval.recolor._keypoint_bbox(kp, sc, p, 1.0, 1.0)
cands = ft.FaceTracer._crop_candidates(kp, sc, bbox, hw)
print("side_big", side_big, "px0 py0", px0, py0, "bbox", bbox, "cands", cands)
ft._load_landmarker(); ft._load_yunet()
for (cx_s, cy_s, side_s) in cands:
    q, x0, y0 = ft._crop_square(patch, cx_s - px0, cy_s - py0, side_s)
    print("cand", cx_s, cy_s, side_s, "crop", None if q is None else q.shape, "x0y0", x0, y0)
    if q is None or min(q.shape[:2]) < 16: continue
    r = ft._lm_detect(q, 256)
    print("  lm", None if r is None else len(r[0]))
    if r is None: continue
    pts_n, bs, M = r
    pts_src = np.empty((len(pts_n), 2)); pts_src[:,0] = (x0 + pts_n[:,0]*side_s) + px0; pts_src[:,1] = (y0 + pts_n[:,1]*side_s) + py0
    tr = ft.trace_from_landmarks(pts_src, bs, M, 1.0)
    c = tr.eye_mid; bx0,by0,bx1,by1 = bbox; bw,bh = bx1-bx0, by1-by0
    print("  eye_mid", c, "fw", tr.fw, "chin", tr.chin, "yaw/pitch/roll", tr.yaw, tr.pitch, tr.roll)
    print("  bbox", bbox, "dk", np.hypot(c[0]-kpc[0], c[1]-kpc[1]), "limits fw[0.35hw,2.05hw]=[%.1f,%.1f] dk<=%.1f"%(0.35*hw,2.05*hw,max(0.95*hw,0.58*tr.fw,10)))
    print("  in bbox cond", bx0-0.22*bw-12 <= c[0] <= bx1+0.22*bw+12, by0-0.20*bh-12 <= c[1] <= by1+0.20*bh+12)
