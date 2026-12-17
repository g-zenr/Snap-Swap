"""Build round-10 reference panels for the round-11 test cases.

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/make_r11_refs.py

Renders each r11 case (same synthetic/CC0 images + detections as r11_eval)
with the archived round-10 code from C:/dev/ar-mirror/snapshots/r10-live.tar
(extracted read-only into a temporary folder) and writes
preview/r11_ref/<name>_r10.png.
"""
import pickle
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import r11_eval  # noqa: E402
from pose import make_pose  # noqa: E402

REFS = HERE / "r11_ref"
R10_TAR = ROOT.parent / "snapshots" / "r10-live.tar"


def main():
    REFS.mkdir(parents=True, exist_ok=True)
    body = make_pose("balanced")
    cases = r11_eval.build_cases(body)
    tmp = Path(tempfile.gettempdir()) / "opencode"
    tmp.mkdir(parents=True, exist_ok=True)
    code_dir = tmp / "r10_ref_code"
    if not (code_dir / "prototype" / "mascot.py").exists():
        code_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(str(R10_TAR), "r") as tf:
            for m in tf.getmembers():
                if m.name.startswith("prototype") or m.name == "prototype":
                    tf.extract(m, str(code_dir))
    img_dir = tmp / "r11_case_imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    dets_by_name = {}
    for c in cases:
        cv2.imwrite(str(img_dir / (c["name"] + ".png")), c["img"])
        dets_by_name[c["name"]] = c["dets"]
    det_file = tmp / "r11_case_dets.pkl"
    det_file.write_bytes(pickle.dumps(dets_by_name))
    sub_py = tmp / "r10_ref_render.py"
    sub_py.write_text(r'''
import pickle, sys
from pathlib import Path
code = Path(sys.argv[1]); det_file = Path(sys.argv[2]); refs = Path(sys.argv[3]); img_dir = Path(sys.argv[4])
sys.path.insert(0, str(code / "prototype"))
import cv2, numpy as np
import mascot
from track import Person
dets = pickle.loads(det_file.read_bytes())
mr = mascot.MascotRenderer(workers=0, dressing=False, suit=True)
for name, dd in dets.items():
    img = cv2.imread(str(img_dir / (name + ".png")))
    if img is None:
        continue
    H, W = img.shape[:2]
    mr.warmup(W, H)
    ppl = []
    for i, d in enumerate(dd):
        ppl.append(Person(track_id=9101 + i, bbox=np.asarray(d["bbox"], dtype=np.float32),
                          keypoints=np.asarray(d["keypoints"], dtype=np.float32),
                          scores=np.asarray(d["scores"], dtype=np.float32), last_seen=0.0))
    out = img.copy(); mr.draw_frame(out, ppl, scale=1.0, now=1.0, dressing=False, suit=True, src_img=img)
    out = img.copy(); mr.draw_frame(out, ppl, scale=1.0, now=2.0, dressing=False, suit=True, src_img=img)
    cv2.imwrite(str(refs / (name + "_r10.png")), out)
    print("r10 ref", name, flush=True)
mr.close()
try:
    import recolor; recolor._close_segmenter()
except Exception:
    pass
''', encoding="utf-8")
    subprocess.run([sys.executable, str(sub_py), str(code_dir), str(det_file), str(REFS),
                    str(img_dir)], check=True)
    print("round-10 refs written to", REFS)


if __name__ == "__main__":
    main()
