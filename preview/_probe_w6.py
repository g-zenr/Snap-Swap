import sys
sys.argv.append("--debug-stderr")
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import r10_eval, outfit, recolor, facetrace
cache = r10_eval.load_pose_cache()
dets = r10_eval.dets_for(ROOT / "testimg" / "r9" / "wide_room_6p.png", cache)
for i, d in enumerate(dets):
    kp = np.asarray(d["keypoints"], float); sc = np.asarray(d["scores"], float)
    print("det", i, "bbox", np.round(d["bbox"], 1), "sc[:5]", np.round(sc[:5], 3), "kp[:5]", np.round(kp[:5], 1).tolist())
    print("   shoulders", np.round(kp[5:7], 1).tolist(), "hips", np.round(kp[11:13], 1).tolist(), "hw?", "sh dist", round(float(np.hypot(*(kp[5]-kp[6]))), 1))
