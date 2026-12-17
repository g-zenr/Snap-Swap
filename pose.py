import onnxruntime as ort

ort.preload_dlls()

import numpy as np
from rtmlib import Body

SCORE_MIN = 0.3
DET_INTERVAL_S = 0.30      # full person detection at most this often (live tracking in between)
DET_MAX_FRAMES = 6         # ... or every 6th frame, whichever comes first
# When the tracked people are stable (same count on two detections in a row,
# every tracked pose valid), stretch the tiled detector interval: the 3-tile
# YOLOX pass (~150 ms) is skipped on those frames.
DET_INTERVAL_STABLE_S = 0.60
DET_MAX_FRAMES_STABLE = 12

# Round 5: YOLOX's default score_thr 0.7 missed small/partly occluded seated
# people.  Lower it here; false positives are pruned by the pose keypoint
# filter below.  The ONNX detector input is fixed 640x640, so on the 1280-wide
# detection frame we run three overlapping tiles (720x720 -> 640x640 = 1.78x
# the effective scale of one full-frame pass).
DET_SCORE_THR = 0.35
DET_TILE_EDGE = 720        # tile width on the 1280-wide detection frame
DET_TILE_MIN_W = 900       # below this a single full frame pass is used
DEFAULT_MAX_PEOPLE = 6


def make_pose(mode="balanced"):
    cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    device = "cuda" if cuda else "cpu"
    body = Body(mode=mode, to_openpose=False, backend="onnxruntime", device=device)
    det_prov = body.det_model.session.get_providers()
    pose_prov = body.pose_model.session.get_providers()
    try:
        body.det_model.score_thr = DET_SCORE_THR
    except Exception:
        pass
    print(
        f"[pose] mode={mode} device={device} det providers={det_prov} pose providers={pose_prov}",
        flush=True,
    )
    return body


def warmup_pose(body):
    """Run the detector and pose model once on dummy inputs so the first live
    frame does not pay the lazy ONNX/CUDA first-inference cost (~4 s here)."""
    try:
        import numpy as _np
        dummy = _np.zeros((720, 1280, 3), dtype=_np.uint8)
        try:
            _detect_tile_boxes(body, dummy)
        except Exception:
            pass
        try:
            _pose_on_boxes(body, dummy, None,
                           _np.asarray([[120, 120, 360, 600]], dtype=_np.float32))
        except Exception:
            # fall back to a tiny generic call
            try:
                body(dummy[:640, :640])
            except Exception:
                pass
        return True
    except Exception:
        return False


def pose_provider(body):
    try:
        provs = body.pose_model.session.get_providers()
        if provs:
            return str(provs[0])
        provs = body.det_model.session.get_providers()
        if provs:
            return str(provs[0])
    except Exception:
        pass
    return "unknown"


def _pose_batch(body, frame, bboxes):
    """Run RTMPose for all bboxes in one batched ONNX call (same preprocessing
    and postprocessing as rtmlib RTMPose.__call__).  Cuts per-call GPU overhead
    roughly in half for 2+ people; falls back to the per-box call on any error."""
    pm = body.pose_model
    nb = len(bboxes)
    if nb <= 1:
        return pm(frame, bboxes=bboxes)
    if getattr(pm, "backend", "onnxruntime") != "onnxruntime":
        return pm(frame, bboxes=bboxes)
    try:
        xs = []
        meta = []
        for bbox in bboxes:
            img, center, scale = pm.preprocess(frame, bbox)
            xs.append(np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32))
            meta.append((center, scale))
        batch = np.stack(xs, axis=0)
        sess = pm.session
        iname = sess.get_inputs()[0].name
        onames = [o.name for o in sess.get_outputs()]
        outs = sess.run(onames, {iname: batch})
        kps = []
        scs = []
        for i, (center, scale) in enumerate(meta):
            out_i = [o[i:i + 1] for o in outs]
            k, s = pm.postprocess(out_i, center, scale)
            kps.append(k)
            scs.append(s)
        return np.concatenate(kps, axis=0), np.concatenate(scs, axis=0)
    except Exception:
        return pm(frame, bboxes=bboxes)


def _pose_on_boxes(body, frame, pose_src, bboxes):
    """Pose on `bboxes` (frame coords) cropped from `pose_src` (full-res frame
    in the same orientation), returning keypoints back in `frame` coords."""
    bboxes = np.asarray(bboxes, dtype=np.float32)
    if bboxes.size == 0:
        return None, None
    if pose_src is None or pose_src.shape[:2] == frame.shape[:2]:
        return _pose_batch(body, frame, bboxes)
    sh, sw = pose_src.shape[:2]
    fh, fw = frame.shape[:2]
    rx = float(sw) / max(1.0, float(fw))
    ry = float(sh) / max(1.0, float(fh))
    pb = bboxes.copy()
    pb[:, [0, 2]] *= rx
    pb[:, [1, 3]] *= ry
    kps, scs = _pose_batch(body, pose_src, pb)
    if kps is None:
        return kps, scs
    k = np.asarray(kps, dtype=np.float32).copy()
    if k.ndim == 3:
        k[..., 0] /= rx
        k[..., 1] /= ry
    elif k.ndim == 2 and k.shape[-1] == 2:
        k[:, 0] /= rx
        k[:, 1] /= ry
    return k, scs


def _pose_ok(sc):
    """Junk-detection filter.  Standard people need many confident keypoints;
    upper-body-only people (seated behind a desk/monitor) are accepted when
    the head and at least one shoulder are visible."""
    sc = np.asarray(sc, dtype=np.float32).reshape(-1)
    if sc.size < 17:
        return False
    good = sc > SCORE_MIN
    if int(good.sum()) < 4:
        return False
    if int((sc > 0.5).sum()) >= 5:
        return True
    head = sc[:5]
    sh = sc[5:7]
    if int((head > 0.5).sum()) >= 2 and int((head > 0.45).sum()) >= 3:
        if (float(sh.max()) > 0.30
                and (float(sc[0]) > 0.45 or max(float(sc[1]), float(sc[2])) > 0.5)
                and max(float(sc[3]), float(sc[4])) > 0.4):
            return True
    return False


def _det_from_pose(kp, sc):
    kp = np.asarray(kp, dtype=np.float32).reshape(17, 2)
    sc = np.asarray(sc, dtype=np.float32).reshape(-1)[:17]
    good = sc > SCORE_MIN
    if int(good.sum()) < 2:
        return None
    pts = kp[good]
    bbox = np.array(
        [float(pts[:, 0].min()), float(pts[:, 1].min()),
         float(pts[:, 0].max()), float(pts[:, 1].max())], dtype=np.float32)
    return bbox, kp.copy(), sc.copy()


def _box_iou(a, b):
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(1.0, float((a[2] - a[0]) * (a[3] - a[1])))
    ab = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
    return inter / (aa + ab - inter)


def _nms_raw_boxes(boxes, iou_thr=0.55):
    """Merge duplicate boxes from overlapping detector tiles (largest first).
    A smaller box mostly contained inside a larger kept box (e.g. a person cut
    at an interior tile edge while the neighbouring tile has the full box) is
    dropped; boxes near a tile edge that no other tile found are kept."""
    if len(boxes) <= 1:
        return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    boxes = np.asarray(boxes, dtype=np.float32)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.argsort(-areas)
    kept = []
    for idx in order:
        b = boxes[idx]
        dup = False
        for kb in kept:
            if _box_iou(b, kb) > iou_thr:
                dup = True
                break
            ix1, iy1 = max(float(b[0]), float(kb[0])), max(float(b[1]), float(kb[1]))
            ix2, iy2 = min(float(b[2]), float(kb[2])), min(float(b[3]), float(kb[3]))
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            amin = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
            if inter / amin > 0.78:
                dup = True
                break
        if not dup:
            kept.append(b)
    return np.asarray(kept, dtype=np.float32).reshape(-1, 4)


def _detect_tile_boxes(body, frame):
    """Run YOLOX on overlapping tiles of the detection frame.

    The ONNX detector input is fixed 640x640.  On a 1280x720 frame one pass is
    resized to 640x360 (0.5x); 720x720 tiles resized to 640x640 give 0.89x
    effective scale (1.78x better) and overlapping tiles guarantee any person
    narrower than 440 px at 1280 is fully inside at least one tile.  Duplicate
    or truncated boxes from neighbouring tiles are merged with NMS/containment."""
    h, w = frame.shape[:2]
    if w < DET_TILE_MIN_W:
        tiles = [(0, 0, w, h, False, False)]
    else:
        tw = min(w, DET_TILE_EDGE)
        x_mid = (w - tw) // 2
        starts = [0, x_mid, w - tw]
        seen = []
        for sx in starts:
            if sx not in seen:
                seen.append(sx)
        tiles = [(sx, 0, sx + tw, h, sx > 0, sx + tw < w) for sx in seen]
    full_boxes = []
    trunc_boxes = []
    for (x0, y0, x1, y1, cut_l, cut_r) in tiles:
        crop = frame[y0:y1, x0:x1]
        try:
            boxes = body.det_model(crop)
        except Exception:
            boxes = None
        if boxes is None or len(boxes) == 0:
            continue
        b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
        b[:, [0, 2]] += x0
        b[:, [1, 3]] += y0
        if len(b):
            trunc = np.zeros(len(b), dtype=bool)
            if cut_l:
                trunc |= b[:, 0] <= x0 + 3.0
            if cut_r:
                trunc |= b[:, 2] >= x1 - 3.0
            if (~trunc).any():
                full_boxes.append(b[~trunc])
            if trunc.any():
                trunc_boxes.append(b[trunc])
    if not full_boxes and not trunc_boxes:
        return np.zeros((0, 4), dtype=np.float32)
    kept = _nms_raw_boxes(np.concatenate(full_boxes, axis=0)) if full_boxes else np.zeros((0, 4), np.float32)
    # A box cut by an interior tile edge is dropped when a full (non-cut) box
    # overlaps it; if no other tile saw that person, keep it (e.g. a small
    # partly hidden person near the boundary that only one tile detected).
    extra = []
    for b in (np.concatenate(trunc_boxes, axis=0) if trunc_boxes else np.zeros((0, 4), np.float32)):
        area_b = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
        covered = False
        for kb in kept:
            ix1, iy1 = max(float(b[0]), float(kb[0])), max(float(b[1]), float(kb[1]))
            ix2, iy2 = min(float(b[2]), float(kb[2])), min(float(b[3]), float(kb[3]))
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter / area_b > 0.20 or _box_iou(b, kb) > 0.35:
                covered = True
                break
        if not covered:
            extra.append(b)
    if extra:
        merged = np.concatenate([kept, np.asarray(extra, dtype=np.float32)], axis=0) if len(kept) else np.asarray(extra, dtype=np.float32)
        return _nms_raw_boxes(merged)
    return kept


def _match_raw_box(raw_boxes, det_bbox):
    """Best raw detector box for an accepted pose detection (None if unrelated)."""
    if raw_boxes is None or len(raw_boxes) == 0:
        return None
    cx = 0.5 * (float(det_bbox[0]) + float(det_bbox[2]))
    cy = 0.5 * (float(det_bbox[1]) + float(det_bbox[3]))
    best = None
    best_score = 0.0
    for r in raw_boxes:
        iou = _box_iou(r, det_bbox)
        contains = (float(r[0]) - 3.0 <= cx <= float(r[2]) + 3.0
                    and float(r[1]) - 3.0 <= cy <= float(r[3]) + 3.0)
        score = iou + (0.25 if contains else 0.0)
        if score > best_score:
            best_score = score
            best = r
    return best


def _pad_box(bb, frac=0.08):
    bb = np.asarray(bb, dtype=np.float32).copy()
    w = bb[2] - bb[0]
    h = bb[3] - bb[1]
    bb[0] -= frac * w
    bb[1] -= frac * h
    bb[2] += frac * w
    bb[3] += frac * h
    return bb


def _postprocess(kps, scs, max_people=DEFAULT_MAX_PEOPLE):
    """Same filtering/NMS/sorting as detect(), from raw model output."""
    if kps is None or scs is None:
        return []
    kps = np.asarray(kps, dtype=np.float32)
    scs = np.asarray(scs, dtype=np.float32)
    if kps.size == 0 or scs.size == 0:
        return []
    if kps.ndim == 2:
        kps = kps[None, ...]
    if scs.ndim == 3:
        scs = scs[..., 0]
    if scs.ndim == 1:
        scs = scs[None, ...]
    out = []
    n = min(len(kps), len(scs))
    for i in range(n):
        kp = kps[i]
        if kp.shape != (17, 2) and kp.size != 34:
            continue
        kp = kp.reshape(17, 2)
        sc = scs[i].reshape(-1)
        if sc.size < 17:
            continue
        sc = sc[:17]
        if not _pose_ok(sc):
            continue
        good = sc > SCORE_MIN
        pts = kp[good]
        bbox = np.array(
            [float(pts[:, 0].min()), float(pts[:, 1].min()),
             float(pts[:, 0].max()), float(pts[:, 1].max())],
            dtype=np.float32,
        )
        out.append((bbox, kp.copy(), sc.copy()))
    out.sort(key=lambda t: float((t[0][2] - t[0][0]) * (t[0][3] - t[0][1])), reverse=True)
    # Drop near-duplicate boxes for the same person (IoU > 0.6, keep the larger).
    kept = []
    for det in out:
        b = det[0]
        dup = False
        for kb in (k[0] for k in kept):
            ix1, iy1 = max(float(b[0]), float(kb[0])), max(float(b[1]), float(kb[1]))
            ix2, iy2 = min(float(b[2]), float(kb[2])), min(float(b[3]), float(kb[3]))
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            aa = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
            ab = max(1.0, float((kb[2] - kb[0]) * (kb[3] - kb[1])))
            if inter / (aa + ab - inter) > 0.6:
                dup = True
                break
        if not dup:
            kept.append(det)
    return kept[: int(max_people)]


def detect(body, frame, max_people=DEFAULT_MAX_PEOPLE):
    """Return list of (bbox, keypoints, scores), largest first, at most max_people."""
    try:
        keypoints, scores = body(frame)
    except Exception:
        return []
    return _postprocess(keypoints, scores, max_people)


class LivePose:
    """Pose detector with detection caching for the live path.

    YOLOX detection is run on overlapping tiles of the 1280-wide detection
    frame every DET_INTERVAL_S / DET_MAX_FRAMES; RTMPose crops for each box
    come from the full-resolution source frame (passed as `pose_src`) and are
    mapped back into detection-frame coordinates.  Between detections RTMPose
    runs on the tracked boxes shifted by the previous keypoint displacement.
    Anything without det_model/pose_model (test wrappers, other backends) falls
    back to detect() every frame.
    """

    def __init__(self, body, max_people=DEFAULT_MAX_PEOPLE, det_interval=DET_INTERVAL_S, det_frames=DET_MAX_FRAMES):
        self.body = body
        self.max_people = int(max_people)
        self.det_interval = float(det_interval)
        self.det_frames = int(det_frames)
        self.frame_idx = 0
        self.last_det_t = None
        self.last_det_fi = -999
        self.last_dets = []
        self.track_boxes = []   # [bbox ndarray, prev centre ndarray]
        self.shape = None
        self.enabled = bool(hasattr(body, "det_model") and hasattr(body, "pose_model"))
        # stable-track detection stretching (round 6)
        self.stable = False
        self._last_det_n = None
        self._tracks_ok = True
        # round 10: spread the 3-tile YOLOX pass over consecutive frames
        # (one tile per frame) so no single live frame waits ~140-230 ms for
        # full detection; initial detection stays synchronous.  After the first
        # full detection, routine refreshes use one full-frame detector pass
        # (~30-50 ms) and periodically (or when a track is lost) a tiled pass
        # catches small/edge people.
        self._det_prog = None
        self._ever_detected = False
        self._det_seq = 0
        self._force_tiles = False

    @staticmethod
    def _merge_raw_boxes(full_boxes, trunc_boxes):
        if not full_boxes and not trunc_boxes:
            return np.zeros((0, 4), dtype=np.float32)
        kept = (_nms_raw_boxes(np.concatenate(full_boxes, axis=0)) if full_boxes
                else np.zeros((0, 4), np.float32))
        extra = []
        for b in (np.concatenate(trunc_boxes, axis=0) if trunc_boxes
                  else np.zeros((0, 4), np.float32)):
            area_b = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
            covered = False
            for kb in kept:
                ix1, iy1 = max(float(b[0]), float(kb[0])), max(float(b[1]), float(kb[1]))
                ix2, iy2 = min(float(b[2]), float(kb[2])), min(float(b[3]), float(kb[3]))
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter / area_b > 0.20 or _box_iou(b, kb) > 0.35:
                    covered = True
                    break
            if not covered:
                extra.append(b)
        if extra:
            merged = (np.concatenate([kept, np.asarray(extra, dtype=np.float32)], axis=0)
                      if len(kept) else np.asarray(extra, dtype=np.float32))
            return _nms_raw_boxes(merged)
        return kept

    def _start_detection(self, frame, pose_src, quick=False):
        h, w = frame.shape[:2]
        if quick:
            tiles = [(0, 0, w, h, False, False)]
        elif w < DET_TILE_MIN_W:
            tiles = [(0, 0, w, h, False, False)]
        else:
            tw = min(w, DET_TILE_EDGE)
            x_mid = (w - tw) // 2
            seen = []
            for sx in (0, x_mid, w - tw):
                if sx not in seen:
                    seen.append(sx)
            tiles = [(sx, 0, sx + tw, h, sx > 0, sx + tw < w) for sx in seen]
        self._det_prog = {"tiles": tiles, "idx": 0, "full": [], "trunc": [],
                          "pose_src": pose_src, "quick": bool(quick)}

    def _step_detection(self, frame, now, fi, max_people, pose_src):
        prog = self._det_prog
        if prog is None:
            return True, []
        tiles = prog["tiles"]
        idx = int(prog["idx"])
        x0, y0, x1, y1, cut_l, cut_r = tiles[idx]
        crop = frame[y0:y1, x0:x1]
        try:
            boxes = self.body.det_model(crop)
        except Exception:
            boxes = None
        if boxes is not None and len(boxes) > 0:
            b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
            b[:, [0, 2]] += x0
            b[:, [1, 3]] += y0
            trunc = np.zeros(len(b), dtype=bool)
            if cut_l:
                trunc |= b[:, 0] <= x0 + 3.0
            if cut_r:
                trunc |= b[:, 2] >= x1 - 3.0
            if (~trunc).any():
                prog["full"].append(b[~trunc])
            if trunc.any():
                prog["trunc"].append(b[trunc])
        prog["idx"] = idx + 1
        prog["pose_src"] = pose_src
        if prog["idx"] < len(tiles):
            return False, None
        was_quick = bool(prog.get("quick", False))
        prev_n = int(self._last_det_n or 0)
        raw_boxes = self._merge_raw_boxes(prog["full"], prog["trunc"])
        self._det_prog = None
        self.last_det_t = now
        self.last_det_fi = fi
        self.shape = frame.shape[:2]
        if len(raw_boxes) == 0:
            self.track_boxes = []
            self.last_dets = []
            self.stable = False
            self._last_det_n = 0
            self._tracks_ok = True
            return True, []
        kps, scs = _pose_on_boxes(self.body, frame, pose_src, raw_boxes)
        dets = _postprocess(kps, scs, max_people)
        self.last_dets = dets
        self.track_boxes = []
        for det in dets:
            rb = _match_raw_box(raw_boxes, det[0])
            bb = _pad_box(rb if rb is not None else det[0], 0.08 if rb is not None else 0.12)
            self.track_boxes.append([bb, np.array([0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])],
                                                  dtype=np.float32)])
        n = len(dets)
        self.stable = bool(n > 0 and self._last_det_n == n and self._tracks_ok)
        self._last_det_n = n
        self._tracks_ok = True
        self._det_seq = int(getattr(self, "_det_seq", 0)) + 1
        if was_quick and n < prev_n:
            self._force_tiles = True
        if not was_quick:
            self._force_tiles = False
        return True, dets

    def _full_detect(self, frame, now, fi, pose_src=None):
        self._det_prog = None
        self._ever_detected = True
        try:
            self.body.det_model.score_thr = DET_SCORE_THR
        except Exception:
            pass
        raw_boxes = _detect_tile_boxes(self.body, frame)
        self.last_det_t = now
        self.last_det_fi = fi
        self.shape = frame.shape[:2]
        if len(raw_boxes) == 0:
            self.track_boxes = []
            self.last_dets = []
            self.stable = False
            self._last_det_n = 0
            self._tracks_ok = True
            return []
        kps, scs = _pose_on_boxes(self.body, frame, pose_src, raw_boxes)
        dets = _postprocess(kps, scs, self.max_people)
        self.last_dets = dets
        self.track_boxes = []
        for det in dets:
            rb = _match_raw_box(raw_boxes, det[0])
            bb = _pad_box(rb if rb is not None else det[0], 0.08 if rb is not None else 0.12)
            self.track_boxes.append([bb, np.array([0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])], dtype=np.float32)])
        n = len(dets)
        self.stable = bool(n > 0 and self._last_det_n == n and self._tracks_ok)
        self._last_det_n = n
        self._tracks_ok = True
        return dets

    def _track_cached(self, frame, now, fi, max_people, pose_src, allow_fallback=True):
        if not self.track_boxes:
            return self._full_detect(frame, now, fi, pose_src=pose_src) if allow_fallback else (self.last_dets or [])
        bboxes = np.asarray([tb[0] for tb in self.track_boxes], dtype=np.float32)
        kps, scs = _pose_on_boxes(self.body, frame, pose_src, bboxes)
        if kps is None or scs is None:
            return self._full_detect(frame, now, fi, pose_src=pose_src) if allow_fallback else (self.last_dets or [])
        kps_a = np.asarray(kps, dtype=np.float32)
        scs_a = np.asarray(scs, dtype=np.float32)
        if kps_a.ndim == 2:
            kps_a = kps_a[None]
        if scs_a.ndim == 3:
            scs_a = scs_a[..., 0]
        if scs_a.ndim == 1:
            scs_a = scs_a[None]
        good = []
        valid_k = []
        valid_s = []
        for i, tb in enumerate(self.track_boxes):
            if i >= len(kps_a) or i >= len(scs_a):
                continue
            kp = kps_a[i].reshape(-1, 2)
            sc = scs_a[i].reshape(-1)
            if sc.size < 17:
                continue
            sc = sc[:17]
            if not _pose_ok(sc):
                # detection confidence collapsed -> force a fresh detector pass next frame
                self.last_det_t = None
                self._tracks_ok = False
                continue
            sel = sc > SCORE_MIN
            if int(sel.sum()) < 2:
                self.last_det_t = None
                self._tracks_ok = False
                continue
            c = np.asarray(kp[:17][sel].mean(axis=0), dtype=np.float32)
            d = c - tb[1]
            tb[0][[0, 2]] += float(d[0])
            tb[0][[1, 3]] += float(d[1])
            tb[1] = c
            good.append(tb)
            valid_k.append(kp[:17])
            valid_s.append(sc)
        self.track_boxes = good
        dets = _postprocess(np.asarray(valid_k, dtype=np.float32),
                            np.asarray(valid_s, dtype=np.float32), max_people)
        if not dets:
            return self._full_detect(frame, now, fi, pose_src=pose_src) if allow_fallback else (self.last_dets or [])
        self.last_dets = dets
        return dets

    def __call__(self, frame, now, max_people=DEFAULT_MAX_PEOPLE, frame_idx=None, pose_src=None):
        fi = self.frame_idx if frame_idx is None else int(frame_idx)
        self.frame_idx = fi
        if not self.enabled:
            return detect(self.body, frame, max_people)
        try:
            # round 10: in-progress incremental detection (one YOLOX tile/frame)
            if self._det_prog is not None:
                done, dets = self._step_detection(frame, now, fi, max_people, pose_src)
                if done:
                    return dets
                return self._track_cached(frame, now, fi, max_people, pose_src, allow_fallback=False)
            det_iv = DET_INTERVAL_STABLE_S if self.stable else self.det_interval
            det_fr = DET_MAX_FRAMES_STABLE if self.stable else self.det_frames
            need = (
                self.last_det_t is None
                or self.shape != frame.shape[:2]
                or now < self.last_det_t
                or now - self.last_det_t >= det_iv
                or fi - self.last_det_fi >= det_fr
                or not self.last_dets
            )
            if need:
                # first-ever detection stays synchronous so the first live frame
                # has people; later periodic detections use a quick single
                # full-frame detector pass with periodic/fallback tiled passes
                if (not self._ever_detected) and self.last_det_t is None and not self.last_dets:
                    return self._full_detect(frame, now, fi, pose_src=pose_src)
                quick = bool(
                    self._ever_detected and self.last_dets and not self._force_tiles
                    and (int(getattr(self, "_det_seq", 0)) % 4 != 0))
                self._start_detection(frame, pose_src, quick=quick)
                done, dets = self._step_detection(frame, now, fi, max_people, pose_src)
                if done:
                    return dets
                return self._track_cached(frame, now, fi, max_people, pose_src, allow_fallback=False)
            return self._track_cached(frame, now, fi, max_people, pose_src, allow_fallback=True)
        except Exception:
            return detect(self.body, frame, max_people)
