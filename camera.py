import threading
import time
import urllib.parse
from dataclasses import dataclass

import cv2
from dotenv import dotenv_values


@dataclass
class FrameSlot:
    frame: object = None
    t: float = 0.0
    seq: int = 0


def rtsp_target(env_file, stream):
    """Build (url, safe_label) from an env file without touching os.environ."""
    label = f"host=unknown stream={stream}"
    try:
        vals = dotenv_values(env_file)
    except Exception:
        raise RuntimeError(f"camera {label}: cannot read env file")
    host = vals.get("CAMERA_HOST") or "unknown"
    label = f"host={host} stream={stream}"
    path_key = "CAMERA_SUB_PATH" if stream == "sub" else "CAMERA_MAIN_PATH"
    missing = [k for k in ("CAMERA_HOST", "CAMERA_USER", "CAMERA_PASS", path_key) if not vals.get(k)]
    if missing:
        raise RuntimeError(f"camera {label}: missing env vars {', '.join(missing)}")
    port = vals.get("CAMERA_PORT") or "554"
    user = urllib.parse.quote(str(vals["CAMERA_USER"]), safe="")
    password = urllib.parse.quote(str(vals["CAMERA_PASS"]), safe="")
    path = str(vals[path_key]).lstrip("/")
    url = f"rtsp://{user}:{password}@{host}:{port}/{path}"
    return url, label


class LatestFrameReader(threading.Thread):
    """Reader thread that keeps only the newest frame in a FrameSlot.

    Accepts an RTSP url (url=..., safe_label=...) or a test source
    (source=<webcam index or video file path>).
    """

    def __init__(self, url=None, safe_label="", source=None):
        super().__init__(daemon=True)
        self.url = url
        self.safe_label = safe_label
        self.source = source
        self.slot = FrameSlot()
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()

    def get(self):
        with self._lock:
            return self.slot.frame, self.slot.t, self.slot.seq

    def stop(self):
        self._stop_ev.set()

    def _publish(self, frame):
        with self._lock:
            self.slot.frame = frame
            self.slot.t = time.perf_counter()
            self.slot.seq += 1

    def _open_source(self):
        src = self.source
        if isinstance(src, str):
            try:
                src = int(src)
            except ValueError:
                pass
        if isinstance(src, int):
            return cv2.VideoCapture(src), False, 0.0
        cap = cv2.VideoCapture(src)
        fps = 0.0
        if cap.isOpened():
            try:
                fps = float(cap.get(cv2.CAP_PROP_FPS))
            except Exception:
                fps = 0.0
        if not (fps > 0) or fps != fps:
            fps = 20.0
        return cap, True, fps

    def _run_source(self):
        cap, is_file, fps = self._open_source()
        if not cap.isOpened():
            print(f"[camera] {self.safe_label}: cannot open source", flush=True)
            return
        period = 1.0 / fps if is_file else 0.0
        next_t = time.perf_counter()
        try:
            while not self._stop_ev.is_set():
                try:
                    ok, frame = cap.read()
                except Exception:
                    ok, frame = False, None
                if (not ok or frame is None) and is_file:
                    try:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    except Exception:
                        pass
                    next_t = time.perf_counter()
                    ok, frame = cap.read()
                if not ok or frame is None:
                    break
                self._publish(frame)
                if is_file:
                    next_t += period
                    delay = next_t - time.perf_counter()
                    if delay > 0:
                        self._stop_ev.wait(delay)
                    elif delay < -period * 5:
                        next_t = time.perf_counter()
        except Exception:
            pass
        finally:
            try:
                cap.release()
            except Exception:
                pass

    def _run_rtsp(self):
        backoff = 1
        while not self._stop_ev.is_set():
            cap = None
            opened = False
            try:
                cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
                opened = bool(cap.isOpened())
            except Exception:
                opened = False
            if opened:
                try:
                    while not self._stop_ev.is_set():
                        try:
                            ok, frame = cap.read()
                        except Exception:
                            ok, frame = False, None
                        if not ok or frame is None:
                            break
                        backoff = 1
                        self._publish(frame)
                except Exception:
                    pass
                try:
                    cap.release()
                except Exception:
                    pass
            delay = backoff
            if not self._stop_ev.is_set():
                print(f"[camera] {self.safe_label}: reconnecting in {delay}s", flush=True)
                self._stop_ev.wait(delay)
            backoff = min(backoff * 2, 10)

    def run(self):
        try:
            if self.url is not None:
                self._run_rtsp()
            else:
                self._run_source()
        except Exception:
            if self.url is not None:
                print(f"[camera] {self.safe_label}: reader stopped", flush=True)
