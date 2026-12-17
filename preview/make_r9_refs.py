"""Build round-6 / round-8 reference panels for the new round-9 test cases.

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/make_r9_refs.py

- round-8 reference: rendered with the archived round-8 code from
  snapshots/r8-fixed.tar (extracted read-only into a temporary folder).
- round-6 reference: the archived round-6 renderer itself is not in the
  snapshots, so for the new r9 cases this rebuilds round-6 placement with the
  current assets (head-only face ball, 1.45 x keypoint head width, no suit or
  collar, same view/back rules as round 6) from the same detections.  The
  existing wide_room_5p / wide_room_6p rows use the archived round-6 panels.

Writes preview/r9_ref/<name>_r6.png and preview/r9_ref/<name>_r8.png.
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

import mascot  # noqa: E402
import outfit  # noqa: E402
import recolor  # noqa: E402
from pose import make_pose  # noqa: E402
import r9_eval  # noqa: E402

REFS = HERE / "r9_ref"
R8_TAR = ROOT.parent / "snapshots" / "r8-fixed.tar"


def make_r6_reference(img, ppl):
    """Approximate round-6 head placement with current assets (head only)."""
    out = img.copy()
    H, W = out.shape[:2]
    for p in ppl:
        kp = np.asarray(p.keypoints, dtype=np.float64)
        sc = np.asarray(p.scores, dtype=np.float64)
        try:
            hi = outfit._head_info(kp, sc, p, 1.0, 1.0)
        except Exception:
            hi = None
        if hi is None:
            continue
        cx, cy, hw, ang = [float(v) for v in hi]
        # body frame: up = hip_mid -> shoulder_mid, fallback upright
        k = kp
        if len(sc) > 12 and min(sc[11], sc[12]) > 0.2 and min(sc[5], sc[6]) > 0.2:
            sh = 0.5 * (k[5] + k[6])
            hip = 0.5 * (k[11] + k[12])
            up = sh - hip
            n = float(np.hypot(up[0], up[1]))
            up = up / n if n > 1e-3 else np.array([0.0, -1.0])
        else:
            up = np.array([0.0, -1.0])
        down = -up
        across = np.array([-down[1], down[0]])
        if across[0] < 0:
            across = -across
        # yaw from nose vs eyes/ears midpoint
        face_pts = [k[i] for i in range(5) if sc[i] > 0.3]
        nose = k[0] if sc[0] > 0.3 else None
        eyes = [k[i] for i in (1, 2) if sc[i] > 0.3]
        ears = [k[i] for i in (3, 4) if sc[i] > 0.3]
        centre = np.mean(face_pts, axis=0) if face_pts else np.array([cx, cy])
        if eyes:
            centre = 0.5 * centre + 0.5 * np.mean(eyes, axis=0)
        yaw = 0.0
        if nose is not None and ears:
            ref = np.mean(ears, axis=0)
            off = float(np.dot(nose - ref, across))
            yaw = float(np.clip(off / max(0.35 * hw, 4.0) * 52.0, -72.0, 72.0))
        back = bool(recolor._is_back_view(kp.astype(np.float32), sc.astype(np.float32), None, hw * 2.4)) if False else False
        view = "front"
        if abs(yaw) >= 29.0:
            view = "r34" if yaw > 0 else "l34"
        D = max(6.0, 1.45 * hw)
        try:
            info = mascot._asset_info("santa", view)
        except Exception:
            continue
        sx = D / max(1.0, info.face_w)
        ux = across * sx
        vy = down * sx
        tx = centre[0] - ux[0] * info.fcx - vy[0] * info.fcy
        ty = centre[1] - ux[1] * info.fcx - vy[1] * info.fcy
        ox, oy = info.bx0, info.by0
        tcx = tx + ux[0] * ox + vy[0] * oy
        tcy = ty + ux[1] * ox + vy[1] * oy
        M = np.array([[ux[0], vy[0], tcx], [ux[1], vy[1], tcy]], dtype=np.float64)
        warp = cv2.warpAffine(info.pm, M, (W, H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        a = warp[..., 3:4].astype(np.float32) / 255.0
        out = (warp[..., :3].astype(np.float32) + out.astype(np.float32) * (1.0 - a)).astype(np.uint8)
    return out


def main():
    REFS.mkdir(parents=True, exist_ok=True)
    paths = [p for p in r9_eval.list_r9() if not p.stem.startswith("wide_room_")]
    body = make_pose("balanced")
    poses = r9_eval.get_r9_poses(paths, body)
    # save detections for the archived round-8 subprocess
    dets_by_name = {}
    for pth in paths:
        dets_by_name[pth.stem] = poses.get(pth.name, [])
    td = Path(tempfile.gettempdir()) / "opencode" / "r8_ref_code"
    if not (td / "prototype" / "mascot.py").exists():
        td.mkdir(parents=True, exist_ok=True)
        with tarfile.open(str(R8_TAR), "r") as tf:
            for m in tf.getmembers():
                # only extract under prototype/ (read-only archive, temp target)
                if m.name.startswith("prototype") or m.name == "prototype":
                    tf.extract(m, str(td))
    det_file = Path(tempfile.gettempdir()) / "opencode" / "r8_r9_dets.pkl"
    det_file.write_bytes(pickle.dumps(dets_by_name))
    sub_py = Path(tempfile.gettempdir()) / "opencode" / "r8_ref_render.py"
    sub_py.write_text(r'''
import pickle, sys
from pathlib import Path
td = Path(sys.argv[1]); det_file = Path(sys.argv[2]); refs = Path(sys.argv[3]); r9dir = Path(sys.argv[4])
sys.path.insert(0, str(td / "prototype"))
import cv2, numpy as np
import mascot
from track import Person
dets = pickle.loads(det_file.read_bytes())
mr = mascot.MascotRenderer(workers=0, dressing=False, suit=True)
for name, dd in dets.items():
    img = cv2.imread(str(r9dir / (name + ".png")))
    if img is None:
        continue
    ppl = []
    for i, d in enumerate(dd):
        ppl.append(Person(track_id=8101 + i, bbox=np.asarray(d["bbox"], dtype=np.float32),
                          keypoints=np.asarray(d["keypoints"], dtype=np.float32),
                          scores=np.asarray(d["scores"], dtype=np.float32), last_seen=0.0))
    out = img.copy(); mr.draw_frame(out, ppl, scale=1.0, now=1.0, dressing=False, suit=True)
    out = img.copy(); mr.draw_frame(out, ppl, scale=1.0, now=2.0, dressing=False, suit=True)
    cv2.imwrite(str(refs / (name + "_r8.png")), out)
mr.close()
try:
    import recolor; recolor._close_segmenter()
except Exception:
    pass
''', encoding="utf-8")
    subprocess.run([sys.executable, str(sub_py), str(td), str(det_file), str(REFS),
                    str(r9_eval.R9_DIR)], check=True)
    print("round-8 refs written")
    for pth in paths:
        img = cv2.imread(str(pth))
        dets = poses.get(pth.name, [])
        ppl = r9_eval.make_people_from_cache(dets)
        r6 = make_r6_reference(img, ppl)
        cv2.imwrite(str(REFS / f"{pth.stem}_r6.png"), r6)
        print("r6 ref", pth.stem)


if __name__ == "__main__":
    main()
