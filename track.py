from dataclasses import dataclass

import numpy as np

IOU_KEEP = 0.3
DROP_AFTER = 1.0
NAME_TTL = 3.0

# Name-tag safety rules shared with faces.py.
MATCH_THRESHOLD = 0.363
NAME_CLEAR_MARGIN = 0.05
NAME_CLEAR_BELOW = MATCH_THRESHOLD - NAME_CLEAR_MARGIN
# faces.py stores this in match_score when there was no usable face to check
# (turned away, tiny crop, detector miss) so the TTL hold is kept.
NO_FACE_SCORE = -2.0
IOU_OVERLAP_CLEAR = 0.3
OVERLAP_FRESH = 1.5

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
    # Round 5 race guard: latest time this track's name was cleared and the
    # start of its current/last overlap.  main.py's face_hook refuses a drained
    # FaceWorker match whose last_match_t is older than either timestamp.
    name_clear_t: float = 0.0
    overlap_since: float = 0.0
    outfit_state: object | None = None
    # Set by faces.label_people for the FaceWorker result: a name to show,
    # "" to clear, or None when this pass made no name change.
    name_update: str | None = None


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
        self._overlap_since: dict[int, float] = {}
        self._overlap_vec: dict[tuple[int, int], np.ndarray] = {}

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
        for tid in list(self._overlap_since.keys()):
            if tid not in live_ids:
                del self._overlap_since[tid]

        def clear_name(p, t=None):
            t = now if t is None else float(t)
            p.name = None
            p.last_match_t = 0.0
            if t > p.name_clear_t:
                p.name_clear_t = t

        for p in self.tracks:
            if not p.name:
                p.name = None

        # 3 s hold only while there was simply no face to check (turned away).
        for p in self.tracks:
            if p.name is not None and p.last_match_t > 0.0 and now - p.last_match_t > self.name_ttl:
                clear_name(p)

        # A real face check with a score clearly below threshold clears at once.
        for p in self.tracks:
            if p.name is not None and p.match_score > -1.5 and p.match_score < NAME_CLEAR_BELOW:
                clear_name(p)

        # Overlapping boxes can swap IoU ids. A name only survives overlap when
        # this track was freshly confirmed during the overlap.
        overlapping = set()
        pairs = []
        for i in range(len(self.tracks)):
            for j in range(i + 1, len(self.tracks)):
                a, b = self.tracks[i], self.tracks[j]
                if iou(a.bbox, b.bbox) > IOU_OVERLAP_CLEAR:
                    overlapping.add(a.track_id)
                    overlapping.add(b.track_id)
                    pairs.append((a, b))
        for tid in list(self._overlap_since.keys()):
            if tid not in overlapping:
                del self._overlap_since[tid]
        live_pairs = {
            (min(a.track_id, b.track_id), max(a.track_id, b.track_id))
            for a, b in pairs
        }
        for key in list(self._overlap_vec.keys()):
            if key not in live_pairs:
                del self._overlap_vec[key]
        for a, b in pairs:
            key = (min(a.track_id, b.track_id), max(a.track_id, b.track_id))
            ca = 0.5 * (a.bbox[0] + a.bbox[2]), 0.5 * (a.bbox[1] + a.bbox[3])
            cb = 0.5 * (b.bbox[0] + b.bbox[2]), 0.5 * (b.bbox[1] + b.bbox[3])
            if a.track_id < b.track_id:
                vec = np.array([ca[0] - cb[0], ca[1] - cb[1]], dtype=np.float64)
            else:
                vec = np.array([cb[0] - ca[0], cb[1] - ca[1]], dtype=np.float64)
            prev = self._overlap_vec.get(key)
            if (
                prev is not None
                and float(np.linalg.norm(prev)) > 1e-3
                and float(np.linalg.norm(vec)) > 1e-3
                and float(prev @ vec) < 0.0
            ):
                # The two overlapping tracks reversed order: an IoU id swap.
                self._overlap_since[a.track_id] = now
                self._overlap_since[b.track_id] = now
                if a.name is not None:
                    clear_name(a)
                if b.name is not None:
                    clear_name(b)
            if float(np.linalg.norm(vec)) > 1e-3:
                self._overlap_vec[key] = vec
        for p in self.tracks:
            if p.track_id not in overlapping:
                continue
            since = self._overlap_since.setdefault(p.track_id, now)
            if since > p.overlap_since:
                p.overlap_since = float(since)
            if p.name is not None:
                fresh = (
                    p.last_match_t >= since
                    and now - p.last_match_t <= OVERLAP_FRESH
                )
                if not fresh:
                    clear_name(p)

        # One identity can be on at most one track at a time.
        by_name = {}
        for p in self.tracks:
            if p.name is not None:
                by_name.setdefault(p.name, []).append(p)
        for name, group in by_name.items():
            if len(group) <= 1:
                continue
            winner = max(group, key=lambda p: (p.last_match_t, p.match_score))
            for p in group:
                if p is not winner:
                    clear_name(p)
        return list(self.tracks)
