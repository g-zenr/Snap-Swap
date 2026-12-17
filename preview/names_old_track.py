from dataclasses import dataclass

import numpy as np

IOU_KEEP = 0.3
DROP_AFTER = 1.0
NAME_TTL = 3.0

# One Euro filter parameters (keypoints, per track).
ONE_EURO_MIN_CUTOFF = 0.55
ONE_EURO_BETA = 0.006
ONE_EURO_D_CUTOFF = 1.0


def _smoothing_alpha(cutoff, dt):
    tau = 1.0 / (2.0 * np.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Element-wise One Euro filter for a fixed-shape float array (e.g. 17x2 keypoints)."""

    def __init__(self, min_cutoff=ONE_EURO_MIN_CUTOFF, beta=ONE_EURO_BETA, d_cutoff=ONE_EURO_D_CUTOFF):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_hat = None
        self.dx_hat = None
        self.prev_x = None
        self.prev_t = None

    def reset(self, x, t):
        x = np.asarray(x, dtype=np.float64)
        self.x_hat = x.copy()
        self.dx_hat = np.zeros_like(x)
        self.prev_x = x.copy()
        self.prev_t = float(t)
        return self.x_hat.astype(np.float32)

    def __call__(self, x, t):
        x = np.asarray(x, dtype=np.float64)
        t = float(t)
        if self.prev_x is None or x.shape != self.prev_x.shape:
            return self.reset(x, t)
        dt = t - self.prev_t
        if dt <= 0.0 or dt > 0.5:
            return self.reset(x, t)
        dx = (x - self.prev_x) / dt
        a_d = _smoothing_alpha(self.d_cutoff, dt)
        self.dx_hat = a_d * dx + (1.0 - a_d) * self.dx_hat
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx_hat)
        tau = 1.0 / (2.0 * np.pi * cutoff)
        a = 1.0 / (1.0 + tau / dt)
        self.x_hat = a * x + (1.0 - a) * self.x_hat
        self.prev_x = x.copy()
        self.prev_t = t
        return self.x_hat.astype(np.float32)


@dataclass
class Person:
    track_id: int
    bbox: np.ndarray
    keypoints: np.ndarray
    scores: np.ndarray
    last_seen: float
    name: str | None = None
    match_score: float = 0.0
    last_match_t: float = 0.0
    last_face_try_t: float = 0.0
    outfit_state: object | None = None


def iou(a, b):
    ax1, ay1, ax2, ay2 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class Tracker:
    def __init__(self, iou_thresh=IOU_KEEP, drop_after=DROP_AFTER, name_ttl=NAME_TTL):
        self.iou_thresh = iou_thresh
        self.drop_after = drop_after
        self.name_ttl = name_ttl
        self.tracks: list[Person] = []
        self.next_id = 1
        self._filters: dict[int, OneEuroFilter] = {}

    def get(self, track_id):
        for p in self.tracks:
            if p.track_id == track_id:
                return p
        return None

    def update(self, detections, now):
        pairs = []
        for ti, p in enumerate(self.tracks):
            for di, (bbox, _kp, _sc) in enumerate(detections):
                v = iou(p.bbox, bbox)
                if v > self.iou_thresh:
                    pairs.append((v, ti, di))
        pairs.sort(key=lambda x: x[0], reverse=True)
        used_t, used_d = set(), set()
        assigned = {}
        for _v, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            assigned[di] = ti
        for di, (bbox, kp, sc) in enumerate(detections):
            raw_kp = np.asarray(kp, dtype=np.float32)
            if di in assigned:
                p = self.tracks[assigned[di]]
                p.bbox = np.asarray(bbox, dtype=np.float32)
                filt = self._filters.get(p.track_id)
                if filt is None:
                    filt = OneEuroFilter()
                    self._filters[p.track_id] = filt
                    p.keypoints = filt.reset(raw_kp, now)
                else:
                    p.keypoints = filt(raw_kp, now)
                p.scores = np.asarray(sc, dtype=np.float32)
                p.last_seen = now
            else:
                tid = self.next_id
                filt = OneEuroFilter()
                self._filters[tid] = filt
                smoothed = filt.reset(raw_kp, now)
                self.tracks.append(
                    Person(
                        track_id=tid,
                        bbox=np.asarray(bbox, dtype=np.float32),
                        keypoints=smoothed,
                        scores=np.asarray(sc, dtype=np.float32),
                        last_seen=now,
                    )
                )
                self.next_id += 1
        self.tracks = [p for p in self.tracks if now - p.last_seen <= self.drop_after]
        live_ids = {p.track_id for p in self.tracks}
        for tid in list(self._filters.keys()):
            if tid not in live_ids:
                del self._filters[tid]
        for p in self.tracks:
            if p.name is not None and p.last_match_t > 0.0 and now - p.last_match_t > self.name_ttl:
                p.name = None
        return list(self.tracks)
