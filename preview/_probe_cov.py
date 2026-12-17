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

orig_fm = wornmask._face_margins
def fm(am_bool, kp, sc, x0, y0, hw_cur):
    n, m = orig_fm(am_bool, kp, sc, x0, y0, hw_cur)
    ys, xs = np.nonzero(am_bool)
    print("FM inside", n, "margins", [round(x, 3) for x in m], "am bbox x", (x0 + xs.min(), x0 + xs.max()), "y", (y0 + ys.min(), y0 + ys.max()))
    for i in range(min(5, len(kp))):
        print("   kp", i, np.round(kp[i], 1), "sc", round(float(sc[i]), 3))
    return n, m
wornmask._face_margins = fm

orig_rf = wornmask._render_front
def rf(r, img, scene_ref, st, char, views, grid, F, gstate, trace, across, down_u,
       hw_cur, sw_meas, torso_len, scale, now, noise_sigma, kp, sc, P_visible,
       other_heads, others, sx, sy, seg_h, view_infos):
    print("RF enter char", char, "views", views, "E", np.round(trace.eye_mid, 1), "fw", round(float(trace.fw), 1),
          "hw", round(hw_cur, 2), "sw", round(sw_meas, 2), "torso", round(torso_len, 2),
          "src", trace.src, "mouth", round(float(trace.mouth_open), 2))
    for kk in wornmask._KEY_NAMES:
        print("   tr", kk, np.round(getattr(trace, kk), 1))
    o = orig_rf(r, img, scene_ref, st, char, views, grid, F, gstate, trace, across, down_u,
                hw_cur, sw_meas, torso_len, scale, now, noise_sigma, kp, sc, P_visible,
                other_heads, others, sx, sy, seg_h, view_infos)
    if o is not None:
        print("RF out k", round(o["k"], 4), "k_start", round(o["k_start"], 4), "D", round(o["D"], 2), "att", o["attempts"],
              "in", o["face_inside_n"], "minm", round(o["min_margin"], 3), "rendh", round(o["rendered_h"], 1),
              "box", (o["x0"], o["y0"], o["rw"], o["rh"]), "cover_over", o["cover_over"], "aerr", round(o["anchor_err"], 4))
    return o
wornmask._render_front = rf

mr = mascot.MascotRenderer(workers=0, dressing=False, suit=False)
mr.engine.segment_person = lambda *a, **k: (0.0, 0)
mr.engine._accept_pending = lambda *a, **k: None
out = img.copy()
mascot.DEBUG_MASCOT = True
try:
    mr.draw_frame(out, [p], scale=1.0, now=1.0, dressing=False, suit=False, src_img=img)
except Exception:
    traceback.print_exc()
prof = p.mascot_prof or {}
print("prof keys worn?", "worn" in prof, "scale", prof.get("scale"), "err", prof.get("_worn_error"))
if "debug" in prof:
    print("debug worn", prof["debug"].get("worn"))
cv2.imwrite(str(HERE / "_probe_cov_out.png"), out)
mr.close()
