import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from track import Person

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
PRIVATE_DIR = BASE_DIR / "private"
FACES_NPZ = PRIVATE_DIR / "faces.npz"

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)
YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"

MATCH_THRESHOLD = 0.363
DET_SCORE = 0.7
KP_SCORE = 0.3


def _ensure_model(path, url):
    if path.exists() and path.stat().st_size > 0:
        return path
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}", flush=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(path)
    return path


def ensure_models():
    return _ensure_model(YUNET_PATH, YUNET_URL), _ensure_model(SFACE_PATH, SFACE_URL)


def load_faces(path=FACES_NPZ):
    path = Path(path)
    if not path.exists():
        return [], np.zeros((0, 128), dtype=np.float32)
    try:
        data = np.load(path, allow_pickle=False)
        names = [str(n) for n in data["names"].tolist()] if "names" in data.files else []
        feats = np.asarray(data["feats"], dtype=np.float32) if "feats" in data.files else np.zeros((0, 128), np.float32)
    except Exception:
        return [], np.zeros((0, 128), dtype=np.float32)
    if feats.size == 0:
        feats = np.zeros((0, 128), dtype=np.float32)
    else:
        feats = feats.reshape(-1, 128)
    n = min(len(names), len(feats))
    return names[:n], feats[:n]


def save_faces(names, feats, path=FACES_NPZ):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    feats = np.asarray(feats, dtype=np.float32)
    if feats.size == 0:
        feats = np.zeros((0, 128), dtype=np.float32)
    else:
        feats = feats.reshape(len(names), 128)
    np.savez(path, names=np.array(names, dtype=str), feats=feats)


def _normalize(v):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class FaceEngine:
    def __init__(self, threshold=MATCH_THRESHOLD, load_templates=True):
        self.threshold = threshold
        yunet, sface = ensure_models()
        self.yunet_path = str(yunet)
        self.detector = cv2.FaceDetectorYN.create(self.yunet_path, "", (320, 320), DET_SCORE)
        self.recognizer = cv2.FaceRecognizerSF.create(str(sface), "")
        self.names = []
        self.feats = np.zeros((0, 128), dtype=np.float32)
        if load_templates:
            self.reload()
        self.attempts = 0
        self.matches = 0

    def reload(self):
        names, feats = load_faces()
        self.names = names
        if feats.size:
            self.feats = np.stack([_normalize(f) for f in feats]).astype(np.float32)
        else:
            self.feats = np.zeros((0, 128), dtype=np.float32)

    def detect_faces(self, img):
        if img is None:
            return None
        h, w = img.shape[:2]
        if h <= 0 or w <= 0:
            return None
        self.detector.setInputSize((w, h))
        try:
            res = self.detector.detect(img)
        except Exception:
            return None
        faces = res[1] if isinstance(res, tuple) else res
        if faces is None or len(faces) == 0:
            return np.zeros((0, 15), dtype=np.float32)
        return np.asarray(faces, dtype=np.float32)

    def detect_largest(self, img):
        faces = self.detect_faces(img)
        if faces is None or len(faces) == 0:
            return None
        areas = faces[:, 2] * faces[:, 3]
        return faces[int(np.argmax(areas))]

    def embed(self, img, face):
        aligned = self.recognizer.alignCrop(img, face)
        feat = self.recognizer.feature(aligned)
        return _normalize(feat)

    def best_match(self, feat):
        if not self.names or self.feats.size == 0:
            return None, 0.0
        sims = self.feats @ feat
        idx = int(np.argmax(sims))
        return self.names[idx], float(sims[idx])


def _head_side_sub(kp, sc):
    if float(sc[3]) > KP_SCORE and float(sc[4]) > KP_SCORE:
        d = float(np.linalg.norm(kp[3] - kp[4]))
        if d > 1.0:
            return d, "ears"
    if float(sc[1]) > KP_SCORE and float(sc[2]) > KP_SCORE:
        d = float(np.linalg.norm(kp[1] - kp[2])) * 2.2
        if d > 1.0:
            return d, "eyes"
    if float(sc[5]) > KP_SCORE and float(sc[6]) > KP_SCORE:
        d = float(np.linalg.norm(kp[5] - kp[6])) * 0.6
        if d > 1.0:
            return d, "shoulders"
    return None, None


_ENGINE = None
_ENGINE_LOCK = threading.Lock()
_DEBUG_SIZES_PRINTED = False
_DEBUG_SKIP_AT = {}
_DEBUG_LOCK = threading.Lock()


def get_engine():
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = FaceEngine()
        return _ENGINE


def _debug_skip(track_id, reason, now):
    key = int(track_id)
    with _DEBUG_LOCK:
        last = _DEBUG_SKIP_AT.get(key)
        if last is not None and now - last < 1.0:
            return
        _DEBUG_SKIP_AT[key] = now
    print(f"[face] track={key} skip={reason}", flush=True)


def _face_diag(faces):
    if faces is None or len(faces) == 0:
        return 0, 0.0, 0.0
    areas = faces[:, 2] * faces[:, 3]
    largest = faces[int(np.argmax(areas))]
    score = float(largest[14]) if faces.shape[1] > 14 else 0.0
    return int(len(faces)), float(largest[2]), score


def label_people(main_frame, people, sub_size, now, engine=None, debug=False):
    """Try to name each person from a crop of the main-stream frame.

    Mutates the given Person objects (name, match_score, last_match_t, last_face_try_t).
    """
    global _DEBUG_SIZES_PRINTED
    if main_frame is None:
        return people
    mh, mw = main_frame.shape[:2]
    sw, sh = float(sub_size[0]), float(sub_size[1])
    if sw <= 0 or sh <= 0 or mw <= 0 or mh <= 0:
        return people
    if debug and not _DEBUG_SIZES_PRINTED:
        with _DEBUG_LOCK:
            if not _DEBUG_SIZES_PRINTED:
                _DEBUG_SIZES_PRINTED = True
                print(f"[face] sizes sub={int(sub_size[0])}x{int(sub_size[1])} main={mw}x{mh}", flush=True)
    if not people:
        return people
    if engine is None:
        engine = get_engine()
    sx = mw / sw
    sy = mh / sh
    scale = 0.5 * (sx + sy)
    for p in people:
        kp = p.keypoints
        sc = p.scores
        tid = int(p.track_id)
        if float(sc[0]) <= KP_SCORE:
            if debug:
                _debug_skip(tid, "nose_low", now)
            continue
        if now - p.last_face_try_t < 1.0:
            if debug:
                _debug_skip(tid, "too_soon", now)
            continue
        side_sub, side_src = _head_side_sub(kp, sc)
        if side_sub is None:
            if debug:
                _debug_skip(tid, "no_side", now)
            continue
        p.last_face_try_t = now
        engine.attempts += 1
        nx = float(kp[0][0]) * sx
        ny = float(kp[0][1]) * sy
        side = 3.0 * side_sub * scale
        half = side / 2.0
        x1 = max(0, int(round(nx - half)))
        y1 = max(0, int(round(ny - half)))
        x2 = min(mw, int(round(nx + half)))
        y2 = min(mh, int(round(ny + half)))
        if x2 - x1 < 8 or y2 - y1 < 8:
            p.match_score = 0.0
            if debug:
                print(
                    f"[face] track={tid} nose_sub=({float(kp[0][0]):.1f},{float(kp[0][1]):.1f})"
                    f" nose_score={float(sc[0]):.3f} side_sub={side_sub:.2f} side_src={side_src}"
                    f" crop=({x1},{y1},{x2},{y2}) crop_wh={x2 - x1}x{y2 - y1} main_wh={mw}x{mh}"
                    f" faces_found=0 largest_w=0.0 det_score=0.000 retry2x_faces=0 retry2x_w=0.0"
                    f" match=0.000 result=tiny",
                    flush=True,
                )
            continue
        crop = main_frame[y1:y2, x1:x2]
        faces = engine.detect_faces(crop)
        faces_found, largest_w, det_score = _face_diag(faces)
        face = None
        if faces is not None and len(faces) > 0:
            areas = faces[:, 2] * faces[:, 3]
            face = faces[int(np.argmax(areas))]
        retry_faces = 0
        retry_w = 0.0
        if face is None and debug:
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            rx1 = max(0, int(round(cx - (x2 - x1))))
            ry1 = max(0, int(round(cy - (y2 - y1))))
            rx2 = min(mw, int(round(cx + (x2 - x1))))
            ry2 = min(mh, int(round(cy + (y2 - y1))))
            if rx2 > rx1 and ry2 > ry1:
                retry_faces, retry_w, _retry_score = _face_diag(engine.detect_faces(main_frame[ry1:ry2, rx1:rx2]))
        if face is None:
            p.match_score = 0.0
            if debug:
                print(
                    f"[face] track={tid} nose_sub=({float(kp[0][0]):.1f},{float(kp[0][1]):.1f})"
                    f" nose_score={float(sc[0]):.3f} side_sub={side_sub:.2f} side_src={side_src}"
                    f" crop=({x1},{y1},{x2},{y2}) crop_wh={x2 - x1}x{y2 - y1} main_wh={mw}x{mh}"
                    f" faces_found={faces_found} largest_w={largest_w:.1f} det_score={det_score:.3f}"
                    f" retry2x_faces={retry_faces} retry2x_w={retry_w:.1f}"
                    f" match=0.000 result=noface",
                    flush=True,
                )
            continue
        try:
            feat = engine.embed(crop, face)
        except Exception:
            p.match_score = 0.0
            if debug:
                print(
                    f"[face] track={tid} nose_sub=({float(kp[0][0]):.1f},{float(kp[0][1]):.1f})"
                    f" nose_score={float(sc[0]):.3f} side_sub={side_sub:.2f} side_src={side_src}"
                    f" crop=({x1},{y1},{x2},{y2}) crop_wh={x2 - x1}x{y2 - y1} main_wh={mw}x{mh}"
                    f" faces_found={faces_found} largest_w={largest_w:.1f} det_score={det_score:.3f}"
                    f" retry2x_faces={retry_faces} retry2x_w={retry_w:.1f}"
                    f" match=0.000 result=noface",
                    flush=True,
                )
            continue
        name, score = engine.best_match(feat)
        p.match_score = float(score)
        matched = name is not None and score >= engine.threshold
        if matched:
            p.name = name
            p.last_match_t = now
            engine.matches += 1
        if debug:
            print(
                f"[face] track={tid} nose_sub=({float(kp[0][0]):.1f},{float(kp[0][1]):.1f})"
                f" nose_score={float(sc[0]):.3f} side_sub={side_sub:.2f} side_src={side_src}"
                f" crop=({x1},{y1},{x2},{y2}) crop_wh={x2 - x1}x{y2 - y1} main_wh={mw}x{mh}"
                f" faces_found={faces_found} largest_w={largest_w:.1f} det_score={det_score:.3f}"
                f" retry2x_faces={retry_faces} retry2x_w={retry_w:.1f}"
                f" match={float(score):.3f} result={'matched' if matched else 'below'}",
                flush=True,
            )
    return people


def _copy_person(p):
    return Person(
        track_id=int(p.track_id),
        bbox=np.array(p.bbox, dtype=np.float32, copy=True),
        keypoints=np.array(p.keypoints, dtype=np.float32, copy=True),
        scores=np.array(p.scores, dtype=np.float32, copy=True),
        last_seen=float(p.last_seen),
        name=p.name,
        match_score=float(p.match_score),
        last_match_t=float(p.last_match_t),
        last_face_try_t=float(p.last_face_try_t),
    )


class FaceWorker(threading.Thread):
    """Background face-labeling worker. Keeps at most one in-flight job."""

    def __init__(self, engine=None, debug=False):
        super().__init__(daemon=True)
        self._engine = engine
        self.debug = bool(debug)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._job = None
        self._busy = False
        self._results = []
        self._stopped = False
        self.attempts = 0
        self.matches = 0

    def submit(self, main_frame, people, sub_size, now):
        with self._lock:
            if self._stopped or self._busy or self._job is not None:
                return False
            job = (
                main_frame.copy(),
                [_copy_person(p) for p in people],
                (int(sub_size[0]), int(sub_size[1])),
                float(now),
            )
            self._job = job
            self._cond.notify()
            return True

    def busy(self):
        with self._lock:
            return self._busy or self._job is not None

    def drain(self):
        with self._lock:
            out = self._results
            self._results = []
            return out

    def stop(self):
        with self._lock:
            self._stopped = True
            self._cond.notify_all()

    def run(self):
        try:
            engine = self._engine if self._engine is not None else FaceEngine()
        except Exception:
            return
        while True:
            with self._lock:
                while self._job is None and not self._stopped:
                    self._cond.wait()
                if self._job is None and self._stopped:
                    return
                job = self._job
                self._job = None
                self._busy = True
            main_frame, people, sub_size, now = job
            try:
                label_people(main_frame, people, sub_size, now, engine=engine, debug=self.debug)
            except Exception:
                pass
            results = [
                (
                    int(p.track_id),
                    p.name,
                    float(p.match_score),
                    float(p.last_match_t),
                    float(p.last_face_try_t),
                )
                for p in people
            ]
            with self._lock:
                self._results.extend(results)
                self.attempts = int(engine.attempts)
                self.matches = int(engine.matches)
                self._busy = False
