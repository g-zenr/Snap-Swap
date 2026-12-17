"""Round 11: face / head tracing for the worn mascot costume.

Traces each tracked person's real face on the clean full-resolution source
frame in a background worker (at most every 2nd frame per person):

  1. MediaPipe Face Landmarker (``models/face_landmarker.task``, Apache-2.0)
     on a square crop around the pose face keypoints -> 478 landmarks, 52
     blendshapes (jawOpen, eyeBlinkLeft/Right), 4x4 pose matrix (yaw/pitch/roll).
  2. YuNet (``models/face_detection_yunet_2023mar.onnx``, MIT) 5-point fallback
     -> eyes, nose, mouth corners + bbox (synthesised face outline).
  3. Pose-keypoint fallback (eyes / ears / nose / shoulders + body axis) when
     both models miss (profiles, hard side views, tiny dark faces).
  4. Back-view fallback is handled by the renderer from ears + shoulders +
     body axis (``src='back'``).

All outputs are in *display* coordinates.  A One Euro filter (low lag, resting
jitter removed) smooths the face centre, width, pose angles and mouth/blink
values while the landmark shape is smoothed in normalised face coordinates.
Cached traces are re-anchored to the current pose keypoints (translation) and
the pose-based yaw delta is added on top of the landmarker yaw, so a stale
trace never pops when the next worker result arrives.
"""
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
LM_MODEL = MODELS / "face_landmarker.task"
YUNET_MODEL = MODELS / "face_detection_yunet_2023mar.onnx"

# FaceMesh landmark indices (canonical 468/478 layout).
LM_EYE_R_OUTER = 33        # person's right eye = image-left when facing camera
LM_EYE_L_OUTER = 263       # person's left eye  = image-right when facing camera
LM_IRIS_R = 468
LM_IRIS_L = 473
LM_EYE_R_RING = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
LM_EYE_L_RING = (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466)
LM_NOSE_TIP = 4
LM_NOSE_BASE = 1
LM_MOUTH_R = 61            # person's right mouth corner (image-left frontal)
LM_MOUTH_L = 291           # person's left mouth corner (image-right frontal)
LM_MOUTH_TOP = 13          # inner lip top centre
LM_MOUTH_BOT = 14          # inner lip bottom centre
LM_LIP_LOW = 17            # lower lip bottom centre
LM_CHIN = 152
LM_FOREHEAD = 10
LM_FACE_R = 234            # right cheek/face side (image-left frontal)
LM_FACE_L = 454            # left cheek/face side (image-right frontal)
LM_JAW_R = 172
LM_JAW_L = 397
LM_OUTLINE = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
              379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
              234, 127, 162, 21, 54, 103, 67, 109)

# Shape points packed as a fixed-order vector for smoothing (name, landmark idx or
# special code).  Values are offsets from the eye midpoint in face-frame units.
_SHAPE_KEYS = (
    "eye_R", "eye_L", "nose", "mouth_R", "mouth_L", "mouth_top", "mouth_bot",
    "lip_low", "chin", "forehead", "face_R", "face_L", "jaw_R", "jaw_L",
)
_KEY_IDX = {
    "eye_R": LM_IRIS_R, "eye_L": LM_IRIS_L, "nose": LM_NOSE_TIP,
    "mouth_R": LM_MOUTH_R, "mouth_L": LM_MOUTH_L, "mouth_top": LM_MOUTH_TOP,
    "mouth_bot": LM_MOUTH_BOT, "lip_low": LM_LIP_LOW, "chin": LM_CHIN,
    "forehead": LM_FOREHEAD, "face_R": LM_FACE_R, "face_L": LM_FACE_L,
    "jaw_R": LM_JAW_R, "jaw_L": LM_JAW_L,
}


def _rot(roll):
    c, s = math.cos(roll), math.sin(roll)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.hypot(v[0], v[1]))
    if n < 1e-9:
        return None
    return v / n


@dataclass
class Trace:
    """One person's traced face/head in display coordinates."""
    src: str = "pose"
    t: float = 0.0
    eye_R: np.ndarray = field(default_factory=lambda: np.array([-0.2, -0.1], dtype=np.float64))
    eye_L: np.ndarray = field(default_factory=lambda: np.array([0.2, -0.1], dtype=np.float64))
    nose: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.06], dtype=np.float64))
    mouth_R: np.ndarray = field(default_factory=lambda: np.array([-0.13, 0.24], dtype=np.float64))
    mouth_L: np.ndarray = field(default_factory=lambda: np.array([0.13, 0.24], dtype=np.float64))
    mouth_top: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.21], dtype=np.float64))
    mouth_bot: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.27], dtype=np.float64))
    lip_low: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.29], dtype=np.float64))
    chin: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.5], dtype=np.float64))
    forehead: np.ndarray = field(default_factory=lambda: np.array([0.0, -0.52], dtype=np.float64))
    face_R: np.ndarray = field(default_factory=lambda: np.array([-0.48, 0.02], dtype=np.float64))
    face_L: np.ndarray = field(default_factory=lambda: np.array([0.48, 0.02], dtype=np.float64))
    jaw_R: np.ndarray = field(default_factory=lambda: np.array([-0.33, 0.36], dtype=np.float64))
    jaw_L: np.ndarray = field(default_factory=lambda: np.array([0.33, 0.36], dtype=np.float64))
    outline: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float64))
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0          # radians, image-space rotation of the face frame
    mouth_open: float = 0.0
    blink_L: float = 0.0
    blink_R: float = 0.0
    conf: float = 1.0
    fast: bool = False

    # ---- derived geometry
    @property
    def eye_mid(self):
        return 0.5 * (self.eye_R + self.eye_L)

    @property
    def cx(self):
        return float(self.eye_mid[0])

    @property
    def cy(self):
        return float(self.eye_mid[1])

    @property
    def fw(self):
        return float(max(1.0, np.hypot(*(self.face_L - self.face_R))))

    @property
    def mouth_c(self):
        return 0.5 * (self.mouth_R + self.mouth_L)

    def pts(self):
        """Named points array (N,2) in a stable order."""
        arr = [np.asarray(getattr(self, k), dtype=np.float64) for k in _SHAPE_KEYS]
        return np.stack(arr, axis=0)

    def with_points(self, arr, roll=None, yaw=None):
        arr = np.asarray(arr, dtype=np.float64)
        out = replace(self)
        for i, k in enumerate(_SHAPE_KEYS):
            setattr(out, k, arr[i].copy())
        if roll is not None:
            out.roll = float(roll)
        if yaw is not None:
            out.yaw = float(yaw)
        return out

    def map_points(self, fn):
        out = replace(self)
        for k in _SHAPE_KEYS:
            setattr(out, k, np.asarray(fn(np.asarray(getattr(self, k), dtype=np.float64)), dtype=np.float64))
        if self.outline is not None and len(self.outline):
            out.outline = np.asarray([fn(p) for p in np.asarray(self.outline, dtype=np.float64)], dtype=np.float64)
        return out

    def transform_about(self, origin, scale=1.0, shift=(0.0, 0.0)):
        """Scale all points about origin and translate (vectorised)."""
        origin = np.asarray(origin, dtype=np.float64)
        shift = np.asarray(shift, dtype=np.float64)
        sc_ = float(scale)
        out = replace(self)
        arr = origin + (self.pts() - origin) * sc_ + shift
        for i, k in enumerate(_SHAPE_KEYS):
            setattr(out, k, arr[i])
        if self.outline is not None and len(self.outline):
            out.outline = origin + (np.asarray(self.outline, dtype=np.float64) - origin) * sc_ + shift
        else:
            out.outline = np.asarray(self.outline, dtype=np.float64).copy() if self.outline is not None else self.outline
        return out

    def copy(self):
        out = replace(self)
        for k in _SHAPE_KEYS:
            setattr(out, k, np.asarray(getattr(self, k), dtype=np.float64).copy())
        out.outline = np.asarray(self.outline, dtype=np.float64).copy()
        return out


# --------------------------------------------------------------------------- One Euro filter
class OneEuro:
    """One Euro low-pass filter (Casiez et al.).  Scalar or vector values."""
    __slots__ = ("min_cutoff", "beta", "d_cutoff", "x_prev", "dx_prev", "t_prev")

    def __init__(self, min_cutoff=1.0, beta=0.02, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-3))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self, x, t):
        self.x_prev = np.asarray(x, dtype=np.float64).copy()
        self.dx_prev = np.zeros_like(self.x_prev)
        self.t_prev = float(t)

    def filter(self, x, t):
        x = np.asarray(x, dtype=np.float64)
        if self.x_prev is None or self.t_prev is None:
            self.reset(x, t)
            return x.copy()
        dt = float(t) - float(self.t_prev)
        if dt <= 1e-4:
            dt = 1e-3
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_s = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = np.maximum(self.min_cutoff + self.beta * np.abs(dx_s), 1e-3)
        a = 1.0 / (1.0 + (1.0 / (2.0 * np.pi * cutoff)) / max(dt, 1e-4))
        x_s = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_s
        self.dx_prev = dx_s
        self.t_prev = float(t)
        return x_s


# --------------------------------------------------------------------------- landmarks → Trace
def _lm_points(pts, nlm):
    """Pick eye centres (iris when available, else eye-ring mean)."""
    out = {}
    if nlm >= 478:
        eR = pts[LM_IRIS_R, :2]
        eL = pts[LM_IRIS_L, :2]
    else:
        eR = pts[list(LM_EYE_R_RING), :2].mean(axis=0)
        eL = pts[list(LM_EYE_L_RING), :2].mean(axis=0)
    out["eye_R"] = np.asarray(eR, dtype=np.float64)
    out["eye_L"] = np.asarray(eL, dtype=np.float64)
    for k, idx in _KEY_IDX.items():
        if k in ("eye_R", "eye_L"):
            continue
        if idx < nlm:
            out[k] = np.asarray(pts[idx, :2], dtype=np.float64)
    outline = np.asarray([pts[i, :2] for i in LM_OUTLINE if i < nlm], dtype=np.float64)
    return out, outline


def trace_from_landmarks(pts_px, blendshapes, matrix, t):
    """Build a Trace from FaceMesh pixel landmarks + blendshapes + pose matrix."""
    nlm = len(pts_px)
    P, outline = _lm_points(pts_px, nlm)
    eR, eL = P["eye_R"], P["eye_L"]
    eye_vec = eL - eR
    roll_eye = math.atan2(float(eye_vec[1]), float(eye_vec[0]))
    eye_mid = 0.5 * (eR + eL)
    fw = float(np.hypot(*(P["face_L"] - P["face_R"])))
    eye_d = float(np.hypot(*eye_vec))
    if fw < max(6.0, 1.15 * eye_d):
        # profile: face-side landmarks foreshorten; use eye distance as floor
        fw = max(fw, 1.75 * eye_d, 8.0)
    # Geometric yaw from nose offset along the face horizontal axis: positive
    # when the nose moves toward image-right (the 'r34' art side), matching the
    # renderer's yaw -> view convention.
    across = eye_vec / max(eye_d, 1e-6)
    up_v = np.array([across[1], -across[0]], dtype=np.float64)
    nose_u = float(np.dot(P["nose"] - eye_mid, across)) / max(fw, 1e-6)
    nose_v = float(np.dot(P["nose"] - eye_mid, up_v)) / max(fw, 1e-6)
    yaw_geo = float(np.clip(math.degrees(math.asin(max(-0.95, min(0.95, nose_u * 2.2)))), -78.0, 78.0))
    pitch_geo = float(np.clip(math.degrees(math.asin(max(-0.95, min(0.95, -nose_v * 2.0)))), -32.0, 32.0))
    yaw = yaw_geo
    pitch = pitch_geo
    roll = roll_eye
    if matrix is not None:
        M = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
        R = M[:3, :3]
        try:
            ym = math.degrees(math.atan2(-float(R[2, 0]), float(R[2, 2])))
            pm = math.degrees(math.asin(max(-1.0, min(1.0, float(R[2, 1])))))
            # trust the 3D matrix magnitude, but take its sign from the visible
            # nose direction (MediaPipe flips the sign on mirrored/side faces).
            if abs(nose_u) > 0.04 and (ym * nose_u) < 0.0:
                ym = -ym
            if abs(nose_u) > 0.04:
                yaw = 0.45 * ym + 0.55 * yaw_geo
            else:
                yaw = ym
            pitch = pm if abs(pm) > 2.0 else pitch_geo
        except Exception:
            pass
    yaw = float(np.clip(yaw, -80.0, 80.0))
    pitch = float(np.clip(pitch, -35.0, 35.0))
    bs = blendshapes or {}
    jaw = float(bs.get("jawOpen", 0.0))
    blink_l = float(bs.get("eyeBlinkLeft", 0.0))     # person's left eye = eye_L
    blink_r = float(bs.get("eyeBlinkRight", 0.0))    # person's right eye = eye_R
    # lip opening measured in the face frame (down axis perpendicular to eye line)
    down = _rot(roll_eye) @ np.array([0.0, 1.0])
    lip_gap = float(np.dot(P["mouth_bot"] - P["mouth_top"], down))
    mouth_open = float(np.clip(max(jaw, (lip_gap / max(fw, 1.0) - 0.018) / 0.105), 0.0, 1.0))
    tr = Trace(src="landmarker", t=float(t), outline=outline,
               yaw=yaw, pitch=pitch, roll=roll,
               mouth_open=mouth_open,
               blink_L=float(np.clip(blink_l, 0.0, 1.0)),
               blink_R=float(np.clip(blink_r, 0.0, 1.0)),
               conf=1.0)
    for k, v in P.items():
        setattr(tr, k, np.asarray(v, dtype=np.float64))
    return tr


def trace_from_yunet(f, box, t, crop_scale, offset, disp_fac):
    """Build a Trace from a YuNet face row ``f`` (x,y,w,h, 5 pts, score).

    ``box=(xa, ya, side)`` is the crop in *source* pixels, ``disp_fac=(fx,fy)``
    maps source → display coordinates."""
    x, y, w, h = float(f[0]), float(f[1]), float(f[2]), float(f[3])
    pts = np.asarray(f[4:14], dtype=np.float64).reshape(5, 2)
    sc = float(f[14])
    reye, leye, nose, mr, ml = pts[0], pts[1], pts[2], pts[3], pts[4]
    # YuNet points are in 320x320 crop space
    s = float(box[2]) / 320.0
    def to_src(p):
        return np.array([box[0] + p[0] * s, box[1] + p[1] * s], dtype=np.float64)
    def to_disp(p):
        q = to_src(p)
        return np.array([q[0] * disp_fac[0], q[1] * disp_fac[1]], dtype=np.float64)
    reye_d, leye_d, nose_d, mr_d, ml_d = [to_disp(p) for p in (reye, leye, nose, mr, ml)]
    bc = to_disp(np.array([x + 0.5 * w, y + 0.5 * h]))
    bw = w * s * disp_fac[0]
    bh = h * s * disp_fac[1]
    # ensure the YuNet face is near the person's pose keypoints (rectify crop bias)
    eye_vec = leye_d - reye_d
    eye_d = float(np.hypot(*eye_vec))
    roll = math.atan2(float(eye_vec[1]), float(eye_vec[0]))
    eye_mid = 0.5 * (reye_d + leye_d)
    up_d = np.array([-math.sin(roll), math.cos(roll)])
    across = np.array([math.cos(roll), math.sin(roll)])
    # face width from bbox width minus a margin; YuNet bbox includes hair/forehead
    fw = max(0.72 * bw, 1.8 * eye_d, 10.0)
    # non-uniform source aspect correction applied to vertical offsets
    fcx, fcy = float(eye_mid[0]), float(eye_mid[1] + 0.16 * bh)
    down = np.array([-math.sin(roll), math.cos(roll)])
    def P(u, v):
        return np.array([fcx + across[0] * u * fw + down[0] * v * fw,
                         fcy + across[1] * u * fw + down[1] * v * fw], dtype=np.float64)
    tr = Trace(src="yunet", t=float(t), conf=float(sc))
    tr.eye_R = reye_d
    tr.eye_L = leye_d
    tr.nose = nose_d
    tr.mouth_R = mr_d
    tr.mouth_L = ml_d
    mc = 0.5 * (mr_d + ml_d)
    tr.mouth_top = mc + down * (0.01 * fw)
    tr.mouth_bot = mc + down * (0.03 * fw)
    tr.lip_low = mc + down * (0.06 * fw)
    tr.chin = np.array([bc[0], bc[1] + 0.36 * bh])
    tr.forehead = np.array([bc[0], bc[1] - 0.42 * bh])
    tr.face_R = eye_mid - across * (0.5 * fw) + down * (0.05 * fw)
    tr.face_L = eye_mid + across * (0.5 * fw) + down * (0.05 * fw)
    tr.jaw_R = np.array([tr.chin[0], tr.chin[1]]) - across * (0.32 * fw) - down * (0.14 * fw)
    tr.jaw_L = np.array([tr.chin[0], tr.chin[1]]) + across * (0.32 * fw) - down * (0.14 * fw)
    ring = []
    for ang in np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False):
        ring.append(P(0.5 * math.cos(ang), 0.05 + 0.56 * math.sin(ang)))
    tr.outline = np.asarray(ring, dtype=np.float64)
    tr.roll = roll
    # yaw from nose position relative to eye midpoint
    tr.yaw = float(np.clip(np.dot(nose_d - eye_mid, across) / max(0.5 * fw, 1.0) * 75.0, -75.0, 75.0))
    tr.pitch = 0.0
    tr.mouth_open = 0.0
    tr.blink_L = 0.0
    tr.blink_R = 0.0
    return tr


_POSE_RING = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
_POSE_RING_COS = np.array([math.cos(float(a)) for a in _POSE_RING], dtype=np.float64)
_POSE_RING_SIN = np.array([math.sin(float(a)) for a in _POSE_RING], dtype=np.float64)


def pose_trace_from_keypoints(centre, across, down_u, hw, yaw_deg, pitch_deg,
                              kp=None, t=0.0, src="pose", sc=None):
    """Fallback trace from pose keypoints / body frame (no face model hit)."""
    centre = np.asarray(centre, dtype=np.float64)
    _ac = _unit(across)
    across = np.array([1.0, 0.0]) if _ac is None else _ac
    _dn = _unit(down_u)
    down = np.array([0.0, 1.0]) if _dn is None else _dn
    if float(dot2(across, down)) < 0.0:
        down = -down
    fw = float(max(6.0, 1.04 * float(hw)))
    yr = math.radians(float(np.clip(yaw_deg, -80.0, 80.0)))
    cs = 1.0                                # keep full face-outline width
    ys = math.sin(yr)
    # face centre sits a little below the mascot ball centre used in old rounds
    origin = centre + down * (0.06 * fw)
    # centre horizontally on the actual visible pose face keypoints (ears /
    # eyes / nose) and widen only if their span would leave a keypoint outside
    # the art silhouette; keeps the synthetic anchors aligned with the person.
    if kp is not None:
        try:
            kp_a = np.asarray(kp, dtype=np.float64)
            n = min(5, len(kp_a))
            if sc is not None:
                s_a = np.asarray(sc, dtype=np.float64)
                idx = [i for i in range(n) if i < len(s_a) and float(s_a[i]) > 0.25]
            else:
                idx = list(range(n))
            if idx:
                # robust keypoint centre (median, so one stray keypoint such as
                # a low-score nose above the hair cannot drag the head centre),
                # while the synthetic outline still widens to contain every
                # visible keypoint with margin.
                pts_k = kp_a[idx]
                uu = pts_k @ across
                vv = pts_k @ down
                med_u = float(np.median(uu))
                med_v = float(np.median(vv))
                origin = origin + across * (med_u - float(origin @ across))
                origin = origin + down * (med_v - float(origin @ down))
                du_max = float(np.abs(uu - med_u).max())
                dv_max = float(np.abs(vv - med_v).max())
                need_u = (du_max + 0.26 * float(hw)) / 0.68
                need_v = (dv_max + 0.28 * float(hw)) / 0.72
                need_fw = max(need_u, need_v)
                fw = float(min(1.14 * float(hw), max(fw, need_fw)))
        except Exception:
            pass

    tr = Trace(src=str(src), t=float(t), conf=0.25)
    mc_u = 0.26 * ys
    # canonical pose fallback shape (u, v) in face-width units, one vectorised
    # placement per canonical point instead of 14 scalar P() calls
    u_pts = np.array([
        -0.215 * cs + 0.045 * ys, 0.215 * cs + 0.045 * ys,
        0.36 * ys,
        mc_u - 0.145 * cs, mc_u + 0.145 * cs, mc_u, mc_u, mc_u,
        0.12 * ys, 0.05 * ys,
        -0.48 * cs + 0.04 * ys, 0.48 * cs + 0.04 * ys,
        -0.32 * cs + 0.08 * ys, 0.32 * cs + 0.08 * ys,
    ], dtype=np.float64)
    v_pts = np.array([
        -0.09, -0.09, 0.07, 0.235, 0.235, 0.205, 0.265, 0.285,
        0.50, -0.53, 0.03, 0.03, 0.37, 0.37,
    ], dtype=np.float64)
    pts = (origin[None, :] + across[None, :] * (u_pts * fw)[:, None]
           + down[None, :] * (v_pts * fw)[:, None])
    for i, k in enumerate(_SHAPE_KEYS):
        setattr(tr, k, pts[i])
    u_ring = (0.50 * cs) * _POSE_RING_COS + (0.07 * ys) * (1.0 + _POSE_RING_SIN * 0.5)
    v_ring = 0.02 + 0.55 * _POSE_RING_SIN
    tr.outline = (origin[None, :] + across[None, :] * (u_ring * fw)[:, None]
                  + down[None, :] * (v_ring * fw)[:, None])
    tr.roll = math.atan2(float(across[1]), float(across[0]))
    tr.yaw = float(np.clip(yaw_deg, -80.0, 80.0))
    tr.pitch = float(np.clip(pitch_deg, -35.0, 35.0))
    tr.mouth_open = 0.0
    tr.blink_L = 0.0
    tr.blink_R = 0.0
    return tr


def dot2(a, b):
    return float(a[0]) * float(b[0]) + float(a[1]) * float(b[1])


# --------------------------------------------------------------------------- model wrappers
_LM_SINGLETON = None
_YUNET_SINGLETON = None
_MODEL_LOCK = threading.Lock()


def _load_landmarker():
    global _LM_SINGLETON
    with _MODEL_LOCK:
        if _LM_SINGLETON is not None:
            return _LM_SINGLETON
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mpp
            from mediapipe.tasks.python import vision as mpv
            if not LM_MODEL.exists():
                return None
            opts = mpv.FaceLandmarkerOptions(
                base_options=mpp.BaseOptions(model_asset_path=str(LM_MODEL)),
                running_mode=mpv.RunningMode.IMAGE, num_faces=1,
                min_face_detection_confidence=0.05,
                min_face_presence_confidence=0.05,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True)
            _LM_SINGLETON = mpv.FaceLandmarker.create_from_options(opts)
        except Exception:
            _LM_SINGLETON = None
        return _LM_SINGLETON


def _load_yunet():
    global _YUNET_SINGLETON
    with _MODEL_LOCK:
        if _YUNET_SINGLETON is not None:
            return _YUNET_SINGLETON
        try:
            if not YUNET_MODEL.exists():
                return None
            _YUNET_SINGLETON = cv2.FaceDetectorYN.create(
                str(YUNET_MODEL), "", (320, 320), 0.35, 0.3, 50)
        except Exception:
            _YUNET_SINGLETON = None
        return _YUNET_SINGLETON


def _crop_square(img, cx, cy, side):
    """Square crop centred at (cx, cy) in image coords, replicate-padded at
    the frame border.  Returns (patch, x0, y0) with patch side×side."""
    H, W = img.shape[:2]
    side = int(max(8, round(float(side))))
    x0 = int(round(float(cx) - side * 0.5))
    y0 = int(round(float(cy) - side * 0.5))
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(W, x0 + side), min(H, y0 + side)
    if xb <= xa or yb <= ya:
        return None, x0, y0
    patch = img[ya:yb, xa:xb]
    pl, pt = xa - x0, ya - y0
    pr, pb = side - (xb - x0), side - (yb - y0)
    if pl or pt or pr or pb:
        patch = cv2.copyMakeBorder(patch, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    return patch, x0, y0


def _lm_detect(patch, S=256):
    global _LM_SINGLETON
    lm = _load_landmarker()
    if lm is None or patch is None or patch.size == 0:
        return None
    try:
        import mediapipe as mp
        rgb = cv2.cvtColor(cv2.resize(patch, (S, S), interpolation=cv2.INTER_LINEAR),
                           cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        with _MODEL_LOCK:
            res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res or not res.face_landmarks:
            return None
        L = res.face_landmarks[0]
        n_l = len(L)
        # extract only the FaceMesh landmarks the trace actually uses (iris /
        # eye rings, _KEY_IDX points and the outline): converting all 478
        # ctypes landmarks/blendshapes each detection dominated worker GIL time
        need = set()
        for _i in (LM_IRIS_R, LM_IRIS_L):
            if 0 <= int(_i) < n_l:
                need.add(int(_i))
        try:
            for _i in LM_EYE_R_RING:
                if 0 <= int(_i) < n_l:
                    need.add(int(_i))
            for _i in LM_EYE_L_RING:
                if 0 <= int(_i) < n_l:
                    need.add(int(_i))
            for _i in _KEY_IDX.values():
                if 0 <= int(_i) < n_l:
                    need.add(int(_i))
            for _i in LM_OUTLINE:
                if 0 <= int(_i) < n_l:
                    need.add(int(_i))
        except Exception:
            need = set(range(n_l))
        pts = np.zeros((n_l, 3), dtype=np.float64)
        for i in need:
            q = L[i]
            pts[i, 0] = q.x
            pts[i, 1] = q.y
            pts[i, 2] = q.z
        bs = {}
        if res.face_blendshapes:
            _wanted = ("jawOpen", "eyeBlinkLeft", "eyeBlinkRight")
            for c in res.face_blendshapes[0]:
                nm_ = str(c.category_name)
                if nm_ in _wanted:
                    bs[nm_] = float(c.score)
        M = None
        if res.facial_transformation_matrixes:
            M = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
        return pts, bs, M
    except Exception:
        return None


def _yunet_detect(patch):
    global _YUNET_SINGLETON
    yn = _load_yunet()
    if yn is None or patch is None or patch.size == 0:
        return None
    try:
        S = 320
        img = cv2.resize(patch, (S, S), interpolation=cv2.INTER_LINEAR)
        with _MODEL_LOCK:
            yn.setInputSize((S, S))
            _ok, faces = yn.detect(img)
        if faces is None or len(faces) == 0:
            return None
        f = faces[int(np.argmax(faces[:, 14]))]
        return np.asarray(f, dtype=np.float64)
    except Exception:
        return None


def _grid_sample(grid, F, pts, ch):
    """Sample one probability channel of the canonical seg grid at display pts."""
    if grid is None or F is None or grid.ndim != 3 or grid.shape[2] <= ch:
        return None
    try:
        A = np.asarray(F, dtype=np.float64)[:, :2]
        t = np.asarray(F, dtype=np.float64)[:, 2]
        Ai = np.linalg.inv(A)
        out = []
        gh, gw = grid.shape[:2]
        for p in pts:
            g = Ai @ (np.asarray(p, dtype=np.float64) - t)
            x = int(round(float(g[0])))
            y = int(round(float(g[1])))
            if 0 <= x < gw and 0 <= y < gh:
                out.append(float(grid[y, x, ch]))
            else:
                out.append(0.0)
        return out
    except Exception:
        return None


def grid_face_plausible(grid, F, tr, min_pts=2, min_max=0.22):
    """True when the traced face lands on segmenter face-skin (rejects
    landmarker hallucinations on arms/clothes/background).  Returns None when
    no segmentation grid is available (geometry-only validation)."""
    if grid is None or F is None:
        return None
    trk = []
    for k in ("eye_R", "eye_L", "nose", "mouth_R", "mouth_L", "chin", "face_R",
              "face_L", "jaw_R", "jaw_L", "forehead"):
        trk.append(getattr(tr, k))
    face = _grid_sample(grid, F, trk, 4)
    if face is None:
        return None
    n_ok = sum(1 for v in face if v > 0.20)
    mx = max(face) if face else 0.0
    return bool(n_ok >= min_pts and mx >= min_max)


# --------------------------------------------------------------------------- multi-frame state
class _TrackState:
    __slots__ = ("f_c", "f_fw", "f_yaw", "f_pitch", "f_roll", "f_open",
                 "f_blink_l", "f_blink_r", "uv", "raw_ref", "kp_ref",
                 "pose_yaw_ref", "last_raw_t", "last_t", "src", "last_submit_t",
                 "last_submit_frame", "pending", "frames", "last_seen", "override",
                 "cand_pos", "last_job_t", "kp0", "img_shape", "epoch",
                 "last_done_t", "last_ok_t", "neg_count", "next_retry_t",
                 "last_out", "out_kp_ref", "out_pose_yaw",
                 "last_patch", "last_patch_t", "pending_patch", "last_patch_chk_t")

    def __init__(self):
        self.f_c = OneEuro(2.2, 0.060, 1.0)
        self.f_fw = OneEuro(1.0, 0.012, 1.0)
        self.f_yaw = OneEuro(1.6, 0.022, 1.0)
        self.f_pitch = OneEuro(1.0, 0.012, 1.0)
        self.f_roll = OneEuro(1.4, 0.018, 1.0)
        self.f_open = OneEuro(3.2, 0.012, 1.0)
        self.f_blink_l = OneEuro(4.0, 0.012, 1.0)
        self.f_blink_r = OneEuro(4.0, 0.012, 1.0)
        self.uv = None
        self.raw_ref = None        # raw Trace anchor (unshifted)
        self.kp_ref = None         # pose anchor at raw capture
        self.pose_yaw_ref = None
        self.last_raw_t = -1e9
        self.last_t = -1e9
        self.src = "pose"
        self.last_submit_t = -1e9
        self.last_submit_frame = -100
        self.pending = False
        self.frames = 0
        self.last_seen = None
        self.override = None
        self.cand_pos = 0
        self.last_job_t = -1e9
        self.kp0 = None
        self.img_shape = None
        self.epoch = 0
        self.last_done_t = -1e9
        self.last_ok_t = -1e9
        self.neg_count = 0
        self.next_retry_t = -1e9
        self.last_out = None
        self.out_kp_ref = None
        self.out_pose_yaw = None
        self.last_patch = None
        self.last_patch_t = None
        self.pending_patch = None
        self.last_patch_chk_t = -1e9


class FaceTracer:
    """Background face tracer + main-thread smoother/fallback."""

    def __init__(self, workers=0):
        self.workers = int(workers)
        self._lock = threading.Lock()
        self._cv = threading.Condition()
        self._jobs = {}            # tid -> job dict (latest wins)
        self._results = {}         # tid -> (raw_trace, kp_anchor, t)
        self._states = {}
        self._stopped = False
        self._thread = None
        self._frame_no = 0
        self._job_seq = 0
        if self.workers > 0:
            self._thread = threading.Thread(target=self._run, name="face-tracer", daemon=True)
            self._thread.start()

    # ---- lifecycle
    def warmup(self):
        _load_yunet()
        _load_landmarker()
        return True

    def close(self):
        with self._cv:
            self._stopped = True
            self._cv.notify_all()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=1.5)
        self._thread = None

    def _run(self):
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadPriority(
                ctypes.windll.kernel32.GetCurrentThread(), -1)
        except Exception:
            pass
        # load models once in this worker during startup so the first tracked
        # frames already use model traces (workers=0 warmup stays synchronous)
        self.warmup()
        while True:
            with self._cv:
                while not self._jobs and not self._stopped:
                    self._cv.wait(timeout=0.5)
                if self._stopped:
                    return
                tid, job = next(iter(self._jobs.items()))
                job["running"] = True
                del self._jobs[tid]
            try:
                raw = self._analyse_job(job)
            except Exception:
                raw = None
            with self._cv:
                st = self._states.get(tid)
                if st is not None:
                    st.pending = False
                    st.last_done_t = float(job.get("t", 0.0))
                    if raw is not None:
                        st.last_ok_t = float(job.get("t", 0.0))
                        st.neg_count = 0
                        st.next_retry_t = -1e9
                    else:
                        st.neg_count = int(getattr(st, "neg_count", 0) or 0) + 1
                        delay = min(0.50, max(0.25, 0.28 + 0.09 * (st.neg_count - 1)))
                        st.next_retry_t = float(job.get("t", 0.0)) + delay
                if raw is not None:
                    self._results[tid] = (raw, job["anchor"], job["t"],
                                          job.get("pose_yaw"), int(job.get("epoch", 0)))
                job["done"] = True

    def _prune(self, now):
        if len(self._states) > 80:
            dead = [k for k, s in self._states.items()
                    if s.last_seen is not None and now - s.last_seen > 8.0]
            for k in dead:
                self._states.pop(k, None)
                self._results.pop(k, None)

    def _state(self, tid):
        st = self._states.get(tid)
        if st is None:
            st = _TrackState()
            self._states[tid] = st
        return st

    def set_override(self, tid, trace):
        """Test hook: force the trace returned for ``tid`` (no smoothing)."""
        st = self._state(int(tid))
        st.override = trace

    def clear_override(self, tid):
        st = self._states.get(int(tid))
        if st is not None:
            st.override = None

    def reset_track(self, tid):
        old = self._states.pop(int(tid), None)
        self._results.pop(int(tid), None)
        with self._cv:
            self._jobs.pop(int(tid), None)
        ep = (int(getattr(old, "epoch", 0)) + 1) if old is not None else 1
        st = _TrackState()
        st.epoch = ep
        self._states[int(tid)] = st

    def model_face_recent(self, tid, now, max_age=0.9):
        """True when this track has a recent positive face-model detection
        (landmarker / YuNet).  Used as model evidence by the back-view guard:
        pose keypoint scores alone must not suppress back indefinitely, but a
        genuine face the model just saw keeps the head facing front."""
        st = self._states.get(int(tid))
        if st is None or st.raw_ref is None:
            return False
        if str(getattr(st.raw_ref, "src", "")) not in ("landmarker", "yunet"):
            return False
        return (float(now) - float(st.last_raw_t)) <= float(max_age)

    def model_face_attempted_negative(self, tid, now, max_age=0.9):
        """True when a face-model attempt completed recently with no face."""
        st = self._states.get(int(tid))
        if st is None:
            return False
        return (float(st.last_done_t) >= float(st.last_raw_t) - 1e-9
                and (float(now) - float(st.last_done_t)) <= float(max_age)
                and int(getattr(st, "neg_count", 0) or 0) > 0)

    # ---- worker: crop analysis (landmarker -> YuNet)
    def _analyse_job(self, job):
        patch = job["patch"]           # already cropped (source coords, square)
        side = float(job["side"])
        px0, py0 = float(job["px0"]), float(job["py0"])   # patch top-left (src coords)
        fxy = job["fxy"]
        cands = job["cands"]           # list of (cx_src, cy_src, side_src)
        bbox_src = job["bbox_src"]
        kp_src = job["kp_src"]
        sc = job["sc"]
        if cands is None:
            fac_ = max(1e-3, 0.5 * (float(fxy[0]) + float(fxy[1])))
            cands = self._crop_candidates(kp_src, sc, bbox_src,
                                          float(job.get("hw_src", 0.0) or 0.0))
            lk_eye = job.get("locked_eye")
            if lk_eye is not None:
                cands.insert(0, lk_eye)
        t = job["t"]
        other_pts = job["other_pts"]
        hw_src = float(job.get("hw_src", 0.0) or 0.0)
        grid_j = job.get("grid")
        F_j = job.get("F")
        Hp, Wp = patch.shape[:2]

        bx0, by0, bx1, by1 = bbox_src
        bw, bh = bx1 - bx0, by1 - by0
        pred_heads = _pred_head_centres(kp_src, sc, bbox_src, hw_src)
        sw_src = _shoulder_span(kp_src, sc)

        def valid_trace(tr):
            # plausibility: eye centre near this person's predicted head region
            # (bbox top, shoulder-up axis, or the pose face-keypoint cluster)
            # and sane face width; reject neighbour faces / false faces.
            c = tr.eye_mid
            mx = 0.22 * bw + 12.0
            my = 0.24 * bh + 12.0
            if not (bx0 - mx <= c[0] <= bx1 + mx and by0 - my <= c[1] <= by1 + my):
                return False
            fw = tr.fw
            if fw < 8.0 or fw > 1.6 * max(bw, bh):
                return False
            if hw_src > 1.0 and (fw < 0.42 * hw_src or fw > 2.35 * hw_src):
                return False
            dmin = float(np.hypot(c[0] - pred_heads[0][0], c[1] - pred_heads[0][1]))
            for ph in pred_heads[1:]:
                dmin = min(dmin, float(np.hypot(c[0] - ph[0], c[1] - ph[1])))
            # when the pose face keypoints are visible the trace must stay close
            # to their cluster (rejects landmarks hallucinated on hands/phone)
            face_centres = [ph for ph in pred_heads if ph[2] == 1]
            if face_centres:
                dp = min(float(np.hypot(c[0] - ph[0], c[1] - ph[1])) for ph in face_centres)
                tol_p = max((1.05 * hw_src if hw_src > 1.0 else 0.0), 0.55 * fw, 14.0)
                if dp > tol_p:
                    return False
                dmin = dp
            else:
                tol = max((0.62 * sw_src if sw_src > 1.0 else 0.0),
                          (0.88 * hw_src if hw_src > 1.0 else 0.0),
                          0.55 * fw, 14.0)
                if dmin > tol:
                    return False
            # reject a neighbour's face: must not be clearly closer to another
            # person's head point than to any of our own predicted head points
            if other_pts:
                for op in other_pts:
                    d_o = float(np.hypot(c[0] - op[0], c[1] - op[1]))
                    if d_o + 4.0 < dmin * 0.88:
                        return False
            return True

        # landmarker crops: try up to max_tries per job, starting at the
        # cursor so acquisition cycles through all candidates across jobs
        if cands:
            start = int(job.get("cand_pos", 0)) % len(cands)
            order = cands[start:] + cands[:start]
        else:
            order = []
        max_tries = int(job.get("max_tries", 5))
        tries = 0
        for (cx_s, cy_s, side_s) in order:
            if tries >= max_tries:
                break
            p, x0, y0 = _crop_square(patch, cx_s - px0, cy_s - py0, side_s)
            if p is None or min(p.shape[:2]) < 16:
                continue
            tries += 1
            r = _lm_detect(p, 256)
            if r is None:
                continue
            pts_n, bs, M = r
            pts_src = np.empty((len(pts_n), 2), dtype=np.float64)
            pts_src[:, 0] = (x0 + pts_n[:, 0] * side_s) + px0
            pts_src[:, 1] = (y0 + pts_n[:, 1] * side_s) + py0
            disp_pts = pts_src * np.array(fxy, dtype=np.float64)[None, :]
            tr = trace_from_landmarks(disp_pts, bs, M, t)
            if valid_trace(tr):
                ok_f = grid_face_plausible(grid_j, F_j, tr)
                if ok_f is None or ok_f:
                    return tr
        # ---- YuNet fallback
        kpc_src = _kp_face_centre(kp_src, job["sc"])
        y_base = float(np.clip(3.6 * hw_src if hw_src > 1.0 else job["yunet_side"], 110.0, 300.0))
        if job.get("locked_eye") is not None:
            # tracked face: one fallback crop around the previous estimate
            lk = job["locked_eye"]
            y_cands = [(float(lk[0]), float(lk[1]), min(300.0, float(lk[2]) * 0.85))]
        else:
            y_cands = [(kpc_src[0], kpc_src[1] + 0.05 * y_base, y_base)]
            bx_c = 0.5 * (bbox_src[0] + bbox_src[2])
            bh_c = bbox_src[3] - bbox_src[1]
            y_cands.append((bx_c, bbox_src[1] + 0.27 * bh_c, min(340.0, y_base * 1.15)))
            y_cands.append((bx_c, bbox_src[1] + 0.20 * bh_c, min(340.0, y_base * 1.45)))
        for (cx_s, cy_s, side_s) in y_cands:
            p, x0, y0 = _crop_square(patch, cx_s - px0, cy_s - py0, side_s)
            if p is None or min(p.shape[:2]) < 24:
                continue
            f = _yunet_detect(p)
            if f is None:
                continue
            # face row coords stay in the 320x320 resized crop space; the crop
            # box carries the scale back to source pixels
            f = np.asarray(f, dtype=np.float64).copy()
            box = (x0 + px0, y0 + py0, side_s)
            tr = trace_from_yunet(f, box, t, 1.0, (0.0, 0.0), fxy)
            # guard: reject YuNet hits far from the person's head / too big/small
            c = tr.eye_mid
            dmin = float(np.hypot(c[0] - pred_heads[0][0], c[1] - pred_heads[0][1]))
            for ph in pred_heads[1:]:
                dmin = min(dmin, float(np.hypot(c[0] - ph[0], c[1] - ph[1])))
            near = (dmin <= max((0.65 * sw_src if sw_src > 1.0 else 0.0),
                                (0.95 * hw_src if hw_src > 1.0 else 12.0),
                                0.58 * tr.fw, 14.0))
            size_ok = ((0.50 * hw_src <= tr.fw <= 2.35 * hw_src) if hw_src > 1.0
                       else (8.0 <= tr.fw <= 1.6 * max(bw, bh)))
            other_ok = True
            if other_pts:
                for op in other_pts:
                    if float(np.hypot(c[0] - op[0], c[1] - op[1])) + 4.0 < dmin * 0.88:
                        other_ok = False
                        break
            if (near and size_ok and other_ok
                    and bx0 - 0.30 * bw - 10 <= c[0] <= bx1 + 0.30 * bw + 10
                    and by0 - 0.30 * bh - 10 <= c[1] <= by1 + 0.30 * bh + 10):
                ok_f = grid_face_plausible(grid_j, F_j, tr)
                if ok_f is None or ok_f:
                    return tr
        return None

    @staticmethod
    def _face_patch_sig(img_src, fxy, kp, sc, fw_disp, center_disp=None):
        """Small 16x16 grayscale face-patch signature (direct image slice, no
        border-pad work) for positive-track change detection."""
        try:
            if img_src is None:
                return None
            if center_disp is not None:
                c = center_disp
            else:
                kp = np.asarray(kp, dtype=np.float64)
                sc = np.asarray(sc, dtype=np.float64)
                pts = [kp[i] for i in range(min(5, len(kp), len(sc))) if float(sc[i]) > 0.20]
                if not pts:
                    return None
                c = np.mean(np.asarray(pts, dtype=np.float64), axis=0)
            fx, fy = float(fxy[0]), float(fxy[1])
            if fx <= 1e-6 or fy <= 1e-6:
                return None
            fac = 0.5 * (fx + fy)
            side = float(np.clip(2.3 * max(float(fw_disp), 8.0) / fac, 24.0, 200.0))
            cx, cy = float(c[0]) / fx, float(c[1]) / fy
            H, W = img_src.shape[:2]
            x0 = int(round(cx - side * 0.5))
            y0 = int(round(cy - side * 0.5))
            xa, ya = max(0, x0), max(0, y0)
            xb, yb = min(W, x0 + int(round(side))), min(H, y0 + int(round(side)))
            if xb - xa < 12 or yb - ya < 12:
                return None
            patch = img_src[ya:yb, xa:xb]
            ph, pw = patch.shape[:2]
            if ph < 12 or pw < 12:
                return None
            iy = np.linspace(0, ph - 1, 12).astype(np.int32)
            ix = np.linspace(0, pw - 1, 12).astype(np.int32)
            small = patch[iy[:, None], ix[None, :]].astype(np.float32)
            return small.mean(axis=2)
        except Exception:
            return None

    # ---- main thread: get / smooth / fallback
    def get_trace(self, tid, img_src, fxy, kp_disp, sc, bbox_disp, hw, centre,
                  across, down_u, pose_yaw_raw, pitch_s, profile_like, back_view,
                  other_head_pts, chain_ctx=None, now=None, frame_idx=0,
                  grid=None, F=None):
        """Return a smoothed ``Trace`` in display coordinates (never None)."""
        if now is None:
            now = time.perf_counter()
        tid = int(tid)
        st = self._state(tid)
        st.last_seen = float(now)
        if st.override is not None:
            tr = st.override.copy()
            tr.t = float(now)
            tr.fast = True
            tr.override = True      # test override: traced yaw/pitch/roll used directly
            return tr
        self._frame_no += 1
        st.frames += 1
        frame_no = int(frame_idx) if frame_idx else int(st.frames)
        # ultra-fast cached positive path (live workers>0): between fresh model
        # results and with an unchanged face patch, skip reset/scene checks and
        # the OneEuro filters, returning the cached trace re-anchored to pose.
        if (self.workers > 0 and not back_view
                and st.raw_ref is not None and st.raw_ref.src in ("landmarker", "yunet")
                and st.last_out is not None and not st.pending
                and img_src is not None and st.img_shape is not None
                and tuple(img_src.shape[:2]) == tuple(st.img_shape)):
            _new_res = None
            with self._cv:
                _new_res = self._results.get(tid)
            _has_new = bool(_new_res is not None and len(_new_res) > 4
                            and float(_new_res[2]) > st.last_raw_t + 1e-9
                            and int(_new_res[4]) == int(st.epoch))
            _force_age = bool(st.last_patch_t is not None and (float(now) - float(st.last_patch_t)) >= 3.0)
            if not _has_new and not _force_age and st.last_patch is not None:
                _unchanged = True
                if float(now) - float(getattr(st, "last_patch_chk_t", -1e9)) >= 0.20:
                    st.last_patch_chk_t = float(now)
                    _sig_f = self._face_patch_sig(img_src, fxy, kp_disp, sc,
                                                  float(getattr(st.raw_ref, "fw", 0.0) or 0.0),
                                                  center_disp=getattr(st.raw_ref, "eye_mid", None))
                    if _sig_f is None or _sig_f.shape != st.last_patch.shape:
                        _unchanged = False
                    else:
                        _dif_f = np.abs(_sig_f - st.last_patch)
                        if float((_dif_f > 12.0).mean()) > 0.01 or float(_dif_f.mean()) >= 3.0:
                            _unchanged = False
                if _unchanged:
                    tr_f = replace(st.last_out)
                    try:
                        _anch_f = _kp_anchor(kp_disp, sc)
                        if st.out_kp_ref is not None and _anch_f is not None:
                            _d_f = _anch_f - np.asarray(st.out_kp_ref, dtype=np.float64)
                            _dn_f = float(np.hypot(_d_f[0], _d_f[1]))
                            if _dn_f > 0.30:
                                _lim_f = 0.55 * max(float(tr_f.fw), 8.0)
                                if _dn_f > _lim_f:
                                    _d_f = _d_f * (_lim_f / _dn_f)
                                tr_f = tr_f.transform_about(tr_f.eye_mid, 1.0, _d_f)
                                st.last_out = tr_f
                                st.out_kp_ref = np.asarray(st.out_kp_ref, dtype=np.float64) + _d_f
                    except Exception:
                        pass
                    tr_f.t = float(now)
                    tr_f.fast = True
                    tr_f.src = str(st.raw_ref.src)
                    return tr_f
        fxy = np.asarray(fxy if fxy is not None else (1.0, 1.0), dtype=np.float64)
        kp = np.asarray(kp_disp, dtype=np.float64)
        sc = np.asarray(sc, dtype=np.float64)
        # scene / subject switch detection (re-used track ids across clips)
        cur_face = _kp_face_centre(kp, sc)
        anchor = _kp_anchor(kp, sc)
        try:
            shape_now = None if img_src is None else tuple(img_src.shape[:2])
            reset = False
            if st.last_t > float(now) + 1e-4:
                reset = True
            elif shape_now is not None and st.img_shape is not None and shape_now != st.img_shape:
                reset = True
            elif st.kp0 is not None and len(cur_face) == 2:
                jump = float(np.hypot(cur_face[0] - st.kp0[0], cur_face[1] - st.kp0[1]))
                if jump > max(3.0 * float(hw), 90.0):
                    reset = True
            if st.raw_ref is not None and st.raw_ref.src in ("landmarker", "yunet") and len(cur_face) == 2:
                eye_old = st.raw_ref.eye_mid
                if st.kp_ref is not None:
                    eye_old = eye_old + (_kp_anchor(kp, sc) - st.kp_ref)
                if float(np.hypot(cur_face[0] - eye_old[0], cur_face[1] - eye_old[1])) > max(1.9 * float(hw), 60.0):
                    reset = True
            if reset:
                self.reset_track(tid)
                st = self._state(tid)
            st.img_shape = shape_now
            if len(cur_face) == 2:
                st.kp0 = cur_face.copy()
        except Exception:
            pass

        if back_view:
            tr = pose_trace_from_keypoints(centre, across, down_u, hw, 0.0,
                                           float(pitch_s or 0.0) * 10.0, kp, now, src="back",
                                           sc=sc)
            st.src = "back"
            tr.fast = False
            # no smoothing for back view fallback (renderer uses region geometry)
            return tr

        pose_yaw_now = None if pose_yaw_raw is None else float(pose_yaw_raw)
        material_now = False
        if self.workers > 0:
            # consume each worker result once
            with self._cv:
                res = self._results.get(tid)
            if res is not None and len(res) > 4 and int(res[4]) != int(st.epoch):
                res = None
            got_new = False
            if res is not None and float(res[2]) > st.last_raw_t + 1e-9:
                raw_new, raw_anchor, raw_t = res[0], res[1], res[2]
                ok_new = True
                if raw_new.src in ("landmarker", "yunet") and grid is not None:
                    gv = grid_face_plausible(grid, F, raw_new)
                    if gv is False:
                        ok_new = False
                if ok_new:
                    st.raw_ref = raw_new.copy()
                    st.kp_ref = None if raw_anchor is None else np.asarray(raw_anchor, dtype=np.float64).copy()
                    st.pose_yaw_ref = res[3] if len(res) > 3 else pose_yaw_now
                    if st.uv is None or st.src not in ("landmarker", "yunet") or st.src != raw_new.src:
                        st.uv = _shape_uv(raw_new)
                    st.src = raw_new.src
                    st.last_raw_t = float(raw_t)
                    st.cand_pos = 0
                    material_now = True
                    got_new = True
                    try:
                        st.last_patch = self._face_patch_sig(
                            img_src, fxy, kp, sc,
                            float(getattr(raw_new, "fw", raw_new.fw) if raw_new is not None else 0.0),
                            center_disp=getattr(raw_new, "eye_mid", None))
                        st.last_patch_t = float(now)
                        st.pending_patch = None
                    except Exception:
                        st.last_patch = None
                        st.last_patch_t = None
                    if st.last_t < -1e8:
                        st.f_c.reset(raw_new.eye_mid, now)
                        st.f_fw.reset(raw_new.fw, now)
                        st.f_yaw.reset(raw_new.yaw, now)
                        st.f_pitch.reset(raw_new.pitch, now)
                        st.f_roll.reset(raw_new.roll, now)
                        st.f_open.reset(raw_new.mouth_open, now)
                        st.f_blink_l.reset(raw_new.blink_L, now)
                        st.f_blink_r.reset(raw_new.blink_R, now)
                else:
                    # hallucinated face: drop it, keep the last good trace (if
                    # any), advance the search cursor and back off retries
                    st.cand_pos += 5
                    st.neg_count = int(getattr(st, "neg_count", 0) or 0) + 1
                    delay = min(0.50, max(0.25, 0.28 + 0.09 * (st.neg_count - 1)))
                    st.next_retry_t = float(now) + delay
                    with self._cv:
                        self._results.pop(tid, None)
            # submit when due.  Positive tracks stay responsive (every 4th
            # frame / 0.22 s, re-anchored from pose each frame); failed or
            # tiny-face tracks (unlocked) back off to a bounded 0.25-0.5 s
            # retry instead of re-running the models every frame.
            locked = (st.raw_ref is not None and st.raw_ref.src in ("landmarker", "yunet")
                      and (now - st.last_raw_t) < 1.5)
            tiny = (st.raw_ref is not None
                    and float(getattr(st.raw_ref, "fw", 0.0) or 0.0) < 16.0)
            if st.pending:
                due = False
            elif locked and not tiny:
                due = ((st.frames - st.last_submit_frame >= 4)
                       or (now - st.last_submit_t >= 0.22))
                if due:
                    # positive-track appearance cache: a visually unchanged
                    # face (e.g. static noisy CCTV frame) reuses the last
                    # model result; a real blink/mouth/pose change or the
                    # bounded 0.75 s refresh sends a fresh job immediately.
                    _sig = None
                    _skip_ok = bool(
                        st.last_patch is not None and st.last_patch_t is not None
                        and int(getattr(st, "neg_count", 0) or 0) == 0
                        and float(st.last_ok_t) >= float(st.last_done_t) - 1e-9
                        and (float(now) - float(st.last_patch_t)) < 3.00)
                    if _skip_ok:
                        if float(now) - float(getattr(st, "last_patch_chk_t", -1e9)) >= 0.20:
                            st.last_patch_chk_t = float(now)
                            _sig = self._face_patch_sig(img_src, fxy, kp, sc,
                                                        float(getattr(st.raw_ref, "fw", 0.0) or 0.0),
                                                        center_disp=getattr(st.raw_ref, "eye_mid", None))
                            if _sig is not None and st.last_patch is not None and _sig.shape == st.last_patch.shape:
                                _dif = np.abs(_sig - st.last_patch)
                                if float((_dif > 12.0).mean()) <= 0.01 and float(_dif.mean()) < 3.0:
                                    due = False
                        else:
                            due = False
                    if due:
                        pass
            else:
                # negative-result backoff (0.25-0.5 s), never more than once
                # per 0.25 s even before the first result
                min_gap = 0.35 if (locked or tiny) else 0.25
                next_t = float(getattr(st, "next_retry_t", -1e9))
                due = (now >= next_t
                       and (st.last_submit_t < -1e8 or (now - st.last_submit_t) >= min_gap))
            if due and img_src is not None and chain_ctx is not None:
                self._submit(tid, img_src, fxy, kp, sc, bbox_disp, hw, centre,
                             across, down_u, other_head_pts, now, int(st.frames), st, pose_yaw_now,
                             grid=grid, F=F, locked=locked)
        else:
            # synchronous (tests / workers=0): retry on alternate frames at
            # most, and back off 0.25-0.5 s after a negative result
            allow_sync = (frame_no % 2 == 0
                          and (now >= float(getattr(st, "next_retry_t", -1e9))
                               or (st.raw_ref is not None
                                   and st.raw_ref.src in ("landmarker", "yunet"))))
            raw_new = self._analyse_sync(img_src, fxy, kp, sc, bbox_disp, hw, centre,
                                         across, down_u, other_head_pts, now,
                                         allow_sync, st, grid=grid, F=F)
            if raw_new is not None:
                if st.raw_ref is None or st.src not in ("landmarker", "yunet") or st.src != raw_new.src:
                    st.uv = _shape_uv(raw_new)
                st.raw_ref = raw_new.copy()
                st.kp_ref = anchor.copy() if anchor is not None else None
                st.pose_yaw_ref = pose_yaw_now
                st.src = raw_new.src
                st.last_raw_t = float(now)
                st.last_done_t = float(now)
                st.last_ok_t = float(now)
                st.neg_count = 0
                st.next_retry_t = -1e9
                material_now = True
                if st.last_t < -1e8:
                    st.f_c.reset(raw_new.eye_mid, now)
                    st.f_fw.reset(raw_new.fw, now)
                    st.f_yaw.reset(raw_new.yaw, now)
                    st.f_pitch.reset(raw_new.pitch, now)
                    st.f_roll.reset(raw_new.roll, now)
                    st.f_open.reset(raw_new.mouth_open, now)
                    st.f_blink_l.reset(raw_new.blink_L, now)
                    st.f_blink_r.reset(raw_new.blink_R, now)
            elif allow_sync and img_src is not None:
                st.neg_count = int(getattr(st, "neg_count", 0) or 0) + 1
                delay = min(0.50, max(0.25, 0.28 + 0.09 * (st.neg_count - 1)))
                st.last_done_t = float(now)
                st.next_retry_t = float(now) + delay

        if (self.workers > 0 and not material_now
                and st.raw_ref is not None and st.raw_ref.src in ("landmarker", "yunet")
                and st.last_out is not None):
            # no fresh model result this frame: reuse the last smoothed output
            # and re-anchor it from pose (translation + pose yaw delta) instead
            # of running all OneEuro filters again on the unchanged model trace.
            tr_c = replace(st.last_out)
            if st.out_kp_ref is not None and anchor is not None:
                d_c = anchor - np.asarray(st.out_kp_ref, dtype=np.float64)
                dn_c = float(np.hypot(d_c[0], d_c[1]))
                if dn_c > 0.30:
                    lim_c = 0.55 * max(float(tr_c.fw), 8.0)
                    if dn_c > lim_c:
                        d_c = d_c * (lim_c / dn_c)
                    tr_c = tr_c.transform_about(tr_c.eye_mid, 1.0, d_c)
                    st.last_out = tr_c
                    if st.out_kp_ref is not None:
                        st.out_kp_ref = np.asarray(st.out_kp_ref, dtype=np.float64) + d_c
            if pose_yaw_now is not None and st.out_pose_yaw is not None:
                dy_c = float(np.clip(pose_yaw_now - float(st.out_pose_yaw), -45.0, 45.0))
                tr_c.yaw = float(np.clip(tr_c.yaw + dy_c, -82.0, 82.0))
            tr_c.t = float(now)
            tr_c.fast = True
            tr_c.src = str(st.raw_ref.src)
            return tr_c
        if st.raw_ref is not None and st.raw_ref.src in ("landmarker", "yunet"):
            # keep the last model trace; it is re-anchored below every frame
            raw = st.raw_ref
            src = raw.src
        else:
            # no model hit yet -> pose-keypoint fallback (refreshed each frame)
            yaw_fb = float(pose_yaw_now if pose_yaw_now is not None else 0.0)
            raw = pose_trace_from_keypoints(centre, across, down_u, hw, yaw_fb,
                                            float(pitch_s or 0.48) * 18.0, kp, now,
                                            src="pose", sc=sc)
            src = "pose"
            # this pose trace is freshly built and never mutated in place below:
            # keep it (and its shape UV) shared in the state, re-anchoring by
            # transform_about creates a new trace when keypoints moved.
            _pose_uv = _shape_uv(raw)
            st.raw_ref = raw
            st.kp_ref = anchor.copy() if anchor is not None else None
            st.pose_yaw_ref = pose_yaw_now
            st.uv = _pose_uv
            st.src = "pose"

        # ---- re-anchor cached raw trace to current keypoints (translation + pose yaw delta)
        if src == "pose":
            tr = raw
            _tr_reanchored = False
        else:
            tr = raw.copy()
            _tr_reanchored = True
        if st.kp_ref is not None and anchor is not None:
            d = anchor - st.kp_ref
            dn = float(np.hypot(d[0], d[1]))
            if dn > 0.05:
                lim = 0.55 * max(tr.fw, 8.0)
                if dn > lim:
                    d = d * (lim / dn)
                tr = tr.transform_about(tr.eye_mid, 1.0, d)
                _tr_reanchored = True
        if src != "pose" and pose_yaw_now is not None and st.pose_yaw_ref is not None:
            dy = float(np.clip(pose_yaw_now - st.pose_yaw_ref, -45.0, 45.0))
            tr.yaw = float(np.clip(tr.yaw + dy, -82.0, 82.0))

        # ---- One Euro smoothing
        t = float(now)
        eye_m = np.asarray(st.f_c.filter(tr.eye_mid, t), dtype=np.float64)
        fw_s = float(np.asarray(st.f_fw.filter(tr.fw, t)))
        yaw_s = float(np.asarray(st.f_yaw.filter(tr.yaw, t)))
        pitch_s2 = float(np.asarray(st.f_pitch.filter(tr.pitch, t)))
        roll_s = float(np.asarray(st.f_roll.filter(tr.roll, t)))
        open_s = float(np.clip(np.asarray(st.f_open.filter(tr.mouth_open, t)), 0.0, 1.0))
        bl_s = float(np.clip(np.asarray(st.f_blink_l.filter(tr.blink_L, t)), 0.0, 1.0))
        br_s = float(np.clip(np.asarray(st.f_blink_r.filter(tr.blink_R, t)), 0.0, 1.0))
        fw_s = max(4.0, fw_s)

        uv_now = _pose_uv if (src == "pose" and not _tr_reanchored) else _shape_uv(tr)
        if st.uv is None or st.src != src:
            st.uv = uv_now
        else:
            dt = max(1e-3, min(0.25, t - st.last_t)) if st.last_t > -1e8 else 0.05
            a_uv = 1.0 - math.exp(-dt / 0.11)
            st.uv = _uv_lerp(st.uv, uv_now, a_uv)
        st.last_t = t
        st.src = src

        out = _trace_from_uv(tr, st.uv, eye_m, fw_s, roll_s)
        out.yaw = yaw_s
        out.pitch = pitch_s2
        out.mouth_open = open_s
        out.blink_L = bl_s
        out.blink_R = br_s
        out.src = src
        out.t = t
        out.conf = float(tr.conf)
        out.fast = bool(raw is not None and src != "pose" and not material_now)
        if str(getattr(out, "src", "")) in ("landmarker", "yunet"):
            try:
                st.last_out = out.copy()
                st.out_kp_ref = None if anchor is None else np.asarray(anchor, dtype=np.float64).copy()
                st.out_pose_yaw = None if pose_yaw_now is None else float(pose_yaw_now)
            except Exception:
                pass
        return out

    # ---- helpers for job submission
    def _submit(self, tid, img_src, fxy, kp, sc, bbox_disp, hw, centre, across,
                down_u, other_pts, now, frame_no, st, pose_yaw=None, grid=None, F=None,
                locked=False):
        try:
            bbox_src = np.asarray(bbox_disp, dtype=np.float64) / np.array(
                [fxy[0], fxy[1], fxy[0], fxy[1]], dtype=np.float64)
            kp_src = np.asarray(kp, dtype=np.float64) / np.array([fxy[0], fxy[1]], dtype=np.float64)
            kpc = _kp_face_centre(kp_src, sc)
            H, W = img_src.shape[:2]
            side_big = int(min(max(3.6 * hw / max(1e-3, 0.5 * (fxy[0] + fxy[1])) * 1.35, 96.0),
                               min(H, W) * 0.92))
            # patch centred on kpc (source coords)
            px0 = int(round(kpc[0] - side_big * 0.5))
            py0 = int(round(kpc[1] - side_big * 0.5))
            xa, ya = max(0, px0), max(0, py0)
            xb, yb = min(W, px0 + side_big), min(H, py0 + side_big)
            if xb - xa < 24 or yb - ya < 24:
                return
            # view into this frame's (freshly created) image; the job keeps the
            # base array alive until the worker finishes, so no copy is needed
            patch = img_src[ya:yb, xa:xb]
            fac = max(1e-3, 0.5 * (float(fxy[0]) + float(fxy[1])))
            # candidate crop list is built in the worker (main thread only
            # passes the tracked-eye seed; keeps the live frame loop cheap)
            locked_eye = None
            if locked and st.raw_ref is not None:
                try:
                    eye = st.raw_ref.eye_mid
                    locked_eye = (float(eye[0] / fxy[0]), float(eye[1] / fxy[1]),
                                  float(np.clip(4.0 * st.raw_ref.fw / fac, 90.0, 240.0)))
                except Exception:
                    locked_eye = None
            other_src = [(float(p[0]) / fxy[0], float(p[1]) / fxy[1]) for p in (other_pts or [])]
            # pose anchor in source space: nearest shoulders/hips visible else face mean
            a_src = _kp_anchor(kp_src, sc)
            job = {"patch": patch, "side": float(side_big), "px0": float(xa), "py0": float(ya),
                   "fxy": (float(fxy[0]), float(fxy[1])), "cands": None,
                   "locked_eye": locked_eye,
                   "bbox_src": bbox_src, "kp_src": kp_src, "sc": sc, "t": float(now),
                   "other_pts": other_src, "anchor": a_src,
                   "hw_src": float(hw) / fac, "grid": grid, "F": F,
                   "cand_pos": 0 if locked else int(getattr(st, "cand_pos", 0)),
                   "max_tries": 1 if locked else 3,
                   "yunet_side": float(np.clip(2.9 * hw / fac, 90.0, 300.0)),
                   "pose_yaw": pose_yaw, "epoch": int(getattr(st, "epoch", 0))}
            with self._cv:
                if not st.pending:
                    self._jobs[tid] = job
                    st.pending = True
                    st.last_submit_t = float(now)
                    st.last_submit_frame = int(frame_no)
                    self._cv.notify()
        except Exception:
            pass

    def _analyse_sync(self, img_src, fxy, kp, sc, bbox_disp, hw, centre, across,
                      down_u, other_pts, now, allow, st, grid=None, F=None):
        if img_src is None:
            return None
        # at most every 2nd frame: reuse previous model result on skipped frames;
        # a pose-only track retries the face models every 2nd frame as well and
        # rebuilds the cheap pose fallback trace each frame in get_trace.
        if not allow:
            if st.raw_ref is not None and st.raw_ref.src != "pose":
                return st.raw_ref
            return None
        try:
            bbox_src = np.asarray(bbox_disp, dtype=np.float64) / np.array(
                [fxy[0], fxy[1], fxy[0], fxy[1]], dtype=np.float64)
            kp_src = np.asarray(kp, dtype=np.float64) / np.array([fxy[0], fxy[1]], dtype=np.float64)
            kpc = _kp_face_centre(kp_src, sc)
            H, W = img_src.shape[:2]
            fac = max(1e-3, 0.5 * (fxy[0] + fxy[1]))
            side_big = int(min(max(3.6 * hw / fac * 1.35, 96.0), min(H, W) * 0.92))
            xa = int(max(0, round(kpc[0] - side_big * 0.5)))
            ya = int(max(0, round(kpc[1] - side_big * 0.5)))
            xb, yb = min(W, xa + side_big), min(H, ya + side_big)
            if xb - xa < 24 or yb - ya < 24:
                return None
            patch = img_src[ya:yb, xa:xb]
            cands = self._crop_candidates(kp_src, sc, bbox_src, hw / fac)
            other_src = [(float(p[0]) / fxy[0], float(p[1]) / fxy[1]) for p in (other_pts or [])]
            a_src = _kp_anchor(kp_src, sc)
            if st.raw_ref is not None and st.raw_ref.src in ("landmarker", "yunet"):
                try:
                    eye = st.raw_ref.eye_mid
                    cands.insert(0, (float(eye[0] / fxy[0]), float(eye[1] / fxy[1]),
                                     float(np.clip(4.0 * st.raw_ref.fw / fac, 90.0, 240.0))))
                except Exception:
                    pass
            job = {"patch": patch, "side": float(side_big), "px0": float(xa), "py0": float(ya),
                   "fxy": (float(fxy[0]), float(fxy[1])), "cands": cands,
                   "bbox_src": bbox_src, "kp_src": kp_src, "sc": sc, "t": float(now),
                   "other_pts": other_src, "anchor": a_src,
                   "hw_src": float(hw) / fac, "grid": grid, "F": F,
                   "cand_pos": 0, "max_tries": 5,
                   "yunet_side": float(np.clip(2.9 * hw / fac, 90.0, 300.0))}
            return self._analyse_job(job)
        except Exception:
            return None

    @staticmethod
    def _crop_candidates(kp_src, sc, bbox_src, hw_src):
        """Ordered square crops (centre_x, centre_y, side) in source pixels.

        The pose face keypoints are unreliable on tiny blurred CCTV faces, so
        candidates are generated from the person box top, the shoulder-up body
        axis and the keypoint cluster, at several face-filling crop sizes."""
        kp = np.asarray(kp_src, dtype=np.float64)
        sca = np.asarray(sc, dtype=np.float64)
        kpc = _kp_face_centre(kp, sc)
        x1, y1, x2, y2 = [float(v) for v in bbox_src]
        bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
        cxb = 0.5 * (x1 + x2)
        sw = _shoulder_span(kp, sca)
        if sw < 8.0:
            sw = max(2.0 * float(hw_src), 20.0)
        sh = None
        up = np.array([0.0, -1.0], dtype=np.float64)
        if len(kp) > 6 and len(sca) > 6 and sca[5] > 0.2 and sca[6] > 0.2:
            sh = 0.5 * (kp[5] + kp[6])
            if len(kp) > 12 and len(sca) > 12 and sca[11] > 0.2 and sca[12] > 0.2:
                hip = 0.5 * (kp[11] + kp[12])
                v = sh - hip
                n = float(np.hypot(v[0], v[1]))
                if n > 1e-6:
                    up = v / n
        face_sc = np.max(sca[:min(5, len(sca))]) if len(sca) else 0.0
        face_ok = bool(face_sc > 0.45 and sca[0] > 0.40)
        centers = []
        if face_ok:
            centers.append((float(kpc[0]), float(kpc[1])))
        centers += [
            (cxb, y1 + 0.30 * bh),
            (cxb, y1 + 0.24 * bh),
            (cxb, y1 + 0.36 * bh),
            (cxb - 0.15 * sw, y1 + 0.30 * bh),
            (cxb + 0.15 * sw, y1 + 0.30 * bh),
        ]
        if sh is not None:
            centers.append((float(sh[0] + up[0] * 0.55 * sw), float(sh[1] + up[1] * 0.55 * sw)))
            centers.append((float(sh[0] + up[0] * 0.68 * sw), float(sh[1] + up[1] * 0.68 * sw)))
        if not face_ok:
            centers.append((float(kpc[0]), float(kpc[1])))
        centers.append((cxb, y1 + 0.16 * bh))
        sides = []
        if face_ok:
            s0 = float(np.clip(2.6 * float(hw_src), 90.0, 240.0))
            sides.append(s0)
        for f in (1.55, 1.9, 1.3, 2.3):
            s = float(np.clip(f * sw, 90.0, 250.0))
            if all(abs(s - o) > 6.0 for o in sides):
                sides.append(s)
        s_hw = float(np.clip(3.0 * float(hw_src), 90.0, 250.0))
        if all(abs(s_hw - o) > 6.0 for o in sides):
            sides.append(s_hw)
        out = []
        seen = set()
        for c in centers:
            cx_, cy_ = float(c[0]), float(c[1])
            for side in sides:
                key = (int(round(cx_ / 6.0)), int(round(cy_ / 6.0)), int(round(side / 6.0)))
                if key in seen:
                    continue
                seen.add(key)
                out.append((cx_, cy_, float(side)))
        return out


# --------------------------------------------------------------------------- trace math helpers
def _kp_face_centre(kp, sc):
    """Robust face centre from pose keypoints (nose/eyes weighted)."""
    kp = np.asarray(kp, dtype=np.float64)
    sc = np.asarray(sc, dtype=np.float64)
    n = min(5, len(kp), len(sc))
    pts = []
    wts = []
    for i in range(n):
        s = float(sc[i])
        if i == 0:
            w = max(0.0, s - 0.15) * 0.9
        else:
            w = max(0.0, s - 0.15)
        if w > 0.0:
            pts.append(kp[i])
            wts.append(w)
    if not pts:
        return kp[0].copy() if len(kp) else np.array([0.0, 0.0])
    return np.average(np.asarray(pts), axis=0, weights=np.asarray(wts))


def _shoulder_span(kp, sc):
    kp = np.asarray(kp, dtype=np.float64)
    sc = np.asarray(sc, dtype=np.float64)
    if len(kp) > 6 and len(sc) > 6 and sc[5] > 0.25 and sc[6] > 0.25:
        d = float(np.hypot(*(kp[5] - kp[6])))
        if d > 4.0:
            return d
    return 0.0


def _pred_head_centres(kp, sc, bbox_src, hw_src):
    """Plausible head-centre points (source coords) for this person: pose face
    keypoint cluster, bbox top-centre, and shoulder-mid pushed along body-up."""
    kp = np.asarray(kp, dtype=np.float64)
    sc = np.asarray(sc, dtype=np.float64)
    bx0, by0, bx1, by1 = [float(v) for v in bbox_src]
    bw, bh = max(8.0, bx1 - bx0), max(8.0, by1 - by0)
    out = []
    # 1) pose face keypoints with decent scores (tag 1 = pose face cluster)
    face = _kp_face_centre(kp, sc)
    nvis = int(np.sum(sc[:min(5, len(sc))] > 0.25)) if len(sc) else 0
    if len(face) == 2 and np.all(np.isfinite(face)) and nvis > 0:
        out.append((float(face[0]), float(face[1]), 1))
    # 2) shoulder midpoint pushed along body-up by ~0.5 shoulder widths
    if len(kp) > 6 and len(sc) > 6 and sc[5] > 0.25 and sc[6] > 0.25:
        sh = 0.5 * (kp[5] + kp[6])
        sw = float(np.hypot(*(kp[5] - kp[6])))
        if len(kp) > 12 and len(sc) > 12 and sc[11] > 0.25 and sc[12] > 0.25 and sw > 4.0:
            hip = 0.5 * (kp[11] + kp[12])
            upv = sh - hip
            n = float(np.hypot(*upv))
            if n > 1e-6:
                upv = upv / n
                out.append((float(sh[0] + upv[0] * 0.52 * sw),
                            float(sh[1] + upv[1] * 0.52 * sw), 2))
        if sw > 4.0:
            out.append((float(sh[0]), float(sh[1] - 0.52 * sw), 2))
    # 3) bbox top-centre (upper 30% of the body box)
    out.append((0.5 * (bx0 + bx1), by0 + 0.16 * bh, 3))
    if not out:
        out.append((0.5 * (bx0 + bx1), by0 + 0.16 * bh, 3))
    return out


def _kp_anchor(kp, sc):
    """Body translation anchor: mean visible shoulders + hips (like _worn_anchor)."""
    kp = np.asarray(kp, dtype=np.float64)
    sc = np.asarray(sc, dtype=np.float64)
    idx = [i for i in (5, 6, 11, 12) if i < len(kp) and i < len(sc) and float(sc[i]) > 0.25]
    if not idx:
        idx = [i for i in range(min(5, len(kp), len(sc))) if float(sc[i]) > 0.25]
    if not idx:
        return None
    return np.mean(kp[idx], axis=0)


def _shape_uv(tr, origin=None, fw=None, roll=None):
    """All shape points in face-frame units (origin at eye mid, rotated by -roll,
    scaled by face width)."""
    o = tr.eye_mid if origin is None else np.asarray(origin, dtype=np.float64)
    f = float(tr.fw if fw is None else fw)
    r = float(tr.roll if roll is None else roll)
    Rm = _rot(-r)
    pts = tr.pts()                                   # (14,2)
    uv = (pts - o[None, :]) @ Rm.T / max(f, 1e-6)
    # outline is stored separately: pack uv of outline into a fixed array too
    out_uv = None
    if tr.outline is not None and len(tr.outline):
        out_uv = (np.asarray(tr.outline, dtype=np.float64) - o[None, :]) @ Rm.T / max(f, 1e-6)
    return {"pts": uv, "outline": out_uv}


def _shape_uv_array(st_uv):
    if st_uv is None:
        return None
    return st_uv


def _uv_lerp(old, new, a):
    """Interpolate smoothed shape-uv dicts (pts + optional outline)."""
    a = float(np.clip(a, 0.0, 1.0))
    out = {"pts": old["pts"] + a * (new["pts"] - old["pts"]), "outline": None}
    oo, no = old.get("outline"), new.get("outline")
    if oo is not None and no is not None and len(oo) == len(no):
        out["outline"] = oo + a * (no - oo)
    else:
        out["outline"] = no if no is not None else oo
    return out


def _trace_from_uv(template, uv, eye_mid, fw, roll):
    """Rebuild a Trace: smoothed origin/fw/roll + smoothed face-frame shape."""
    Rm = _rot(roll)
    pts = np.asarray(eye_mid, dtype=np.float64)[None, :] + (uv["pts"] * fw) @ Rm.T
    out = template.with_points(pts, roll=roll)
    if uv.get("outline") is not None and len(uv["outline"]):
        out.outline = np.asarray(eye_mid, dtype=np.float64)[None, :] + (uv["outline"] * fw) @ Rm.T
    else:
        out.outline = template.outline
    return out


def _material_change(old, new):
    """True when a fresh raw trace differs materially from the reference."""
    if old is None or new is None:
        return True
    if old.src != new.src:
        return True
    fw = max(old.fw, new.fw, 8.0)
    dc = float(np.hypot(*(old.eye_mid - new.eye_mid)))
    if dc > 0.22 * fw:
        return True
    if abs(old.fw - new.fw) > 0.12 * fw:
        return True
    if abs(old.yaw - new.yaw) > 4.0 or abs(old.pitch - new.pitch) > 5.0:
        return True
    if abs(math.degrees(old.roll - new.roll)) > 6.0:
        return True
    return False
