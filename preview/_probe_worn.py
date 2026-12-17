import sys, time, json
sys.argv.append("--debug-stderr")
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import mascot, recolor, r10_eval
cache = r10_eval.load_pose_cache()
def run(name, tid=3, char=None, frames=6):
    img = cv2.imread(str(ROOT / "testimg" / "r9" / name))
    det = r10_eval.dets_for(ROOT / "testimg" / "r9" / name, cache)[0]
    p = r10_eval.person_from_det(det, tid)
    if char is not None: p.mascot_char = char
    mascot.DEBUG_MASCOT = True
    mr = mascot.MascotRenderer(workers=0, dressing=False, suit=False)
    mr.engine.segment_person = lambda *a, **k: (0.0, 0)
    mr.engine._accept_pending = lambda *a, **k: None
    try: mr.warmup(img.shape[1], img.shape[0])
    except Exception as e: print("warmup err", e)
    now = 1.0
    out = img
    for i in range(frames):
        out = img.copy()
        t = time.perf_counter()
        mr.draw_frame(out, [p], scale=1.0, now=now, dressing=False, suit=False, src_img=img)
        dt = (time.perf_counter()-t)*1000
        now += 0.05
    prof = p.mascot_prof or {}
    keys = ["view","view_cat","yaw","back","char","hw","scale","face_w_px","mascot_h","face_visible","face_inside","face_min_margin","cover_over","grain_std","fast_hit","tracer_src","anchor_err","mouth_open","pose_yaw","pose_pitch","pose_roll_deg","head_out_frac","seg_h","sw_meas","torso_len","_worn_error"]
    print(name, "last draw_ms=%.1f"%dt)
    print({k: prof.get(k) for k in keys if k in prof})
    dbg = prof.get("debug") or {}
    print("debug keys", list(dbg.keys()))
    if "alpha_mask" in dbg:
        x0,y0,m = dbg["alpha_mask"]; print("alpha_mask", x0,y0,m.shape, int(m.sum()))
    cv2.imwrite(str(HERE/("_probe_worn_"+name)), out)
    mr.close()
if __name__ == "__main__":
    for nm in [a for a in (sys.argv[1:] or ["shorts_tee_warm.png"]) if not str(a).startswith("--")]:
        run(nm)
