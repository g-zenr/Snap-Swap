"""Generate synthetic previews, asset sheet, stability check and timing (no camera).

Run from anywhere:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/make_previews.py

Writes:
  preview/a.png .. preview/h.png   (full-body synthetic people; f sitting, g side-on
                                    seated, h 3/4 view; synthetic test canvases only)
  preview/assets_sheet.png         (every asset with its anchors)
  preview/stability.png            (contact sheet of 8 frames from a 60-frame noisy sequence)
Prints face-changed pixel counts per preview (must be 0), per-frame hat/jacket width
coefficient of variation before vs after temporal smoothing, and the draw_outfit
timing for 4 people on a 1280x720 frame (median of 50).
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from outfit import (  # noqa: E402
    HAT_BRIM_WIDTH,
    JACKET_WIDEN,
    _face_ellipse,
    _head_info,
    draw_outfit,
    name_tag,
)
from track import Person  # noqa: E402

W, HH = 1280, 720


def make_person(kp, track_id=1, name="Guest", scores=None):
    kp = np.asarray(kp, dtype=np.float32)
    sc = np.full(17, 0.95, dtype=np.float32) if scores is None else np.asarray(scores, dtype=np.float32)
    valid = kp[sc > 0.3]
    bbox = np.array([valid[:, 0].min(), valid[:, 1].min(), valid[:, 0].max(), valid[:, 1].max()], dtype=np.float32)
    p = Person(track_id=track_id, bbox=bbox, keypoints=kp, scores=sc, last_seen=0.0)
    p.name = name
    return p


def grey_gradient():
    top = np.array([168, 170, 172], dtype=np.float32)
    bot = np.array([92, 94, 98], dtype=np.float32)
    t = np.linspace(0.0, 1.0, HH, dtype=np.float32)[:, None, None]
    img = top[None, None, :] * (1.0 - t) + bot[None, None, :] * t
    img = np.broadcast_to(img, (HH, W, 3)).astype(np.float32)
    # faint vignette so the grey gradient is not completely flat
    yy, xx = np.mgrid[0:HH, 0:W].astype(np.float32)
    r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - HH / 2) / (HH / 2)) ** 2
    img *= (1.0 - 0.10 * np.clip(r2, 0, 2))[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


# COCO-17 order: 0 nose, 1 L eye, 2 R eye, 3 L ear, 4 R ear, 5 L sh, 6 R sh,
# 7 L el, 8 R el, 9 L wr, 10 R wr, 11 L hip, 12 R hip, 13 L knee, 14 R knee,
# 15 L ankle, 16 R ankle. Facing the camera, the wearer's LEFT is image RIGHT.
KP_A = [
    (640, 166),            # nose
    (665, 148), (615, 148),  # eyes (L eye image-right)
    (702, 160), (578, 160),  # ears
    (760, 260), (520, 260),  # shoulders
    (780, 400), (500, 400),  # elbows
    (778, 522), (502, 522),  # wrists
    (720, 478), (560, 478),  # hips
    (735, 600), (545, 600),  # knees
    (738, 692), (542, 692),  # ankles
]

KP_B = [
    (640, 178),
    (666, 160), (614, 160),
    (704, 172), (576, 172),
    (766, 272), (514, 272),
    (838, 392), (438, 208),   # L elbow (image right, down/out), R elbow (image left, raised)
    (676, 334), (452, 92),    # L wrist across chest, R wrist raised
    (722, 482), (558, 482),
    (736, 602), (544, 602),
    (740, 692), (540, 692),
]

ang = np.deg2rad(15.0)
# head tilted ~15 degrees (clockwise on screen: top of head leans image-right)
eye_c = np.array([646.0, 156.0])
d = np.array([np.cos(ang), np.sin(ang)])
n = np.array([-np.sin(ang), np.cos(ang)])
KP_C = [
    tuple(eye_c + n * 17.0),                              # nose
    tuple(eye_c + d * 27.0), tuple(eye_c - d * 27.0),     # eyes
    tuple(eye_c + n * 6.0 + d * 64.0), tuple(eye_c + n * 6.0 - d * 64.0),  # ears
    (748, 268), (546, 278),   # shoulders (body turned slightly)
    (770, 404), (518, 402),   # elbows
    (758, 520), (530, 514),   # wrists
    (708, 484), (570, 478),   # hips
    (724, 602), (556, 600),   # knees
    (728, 692), (552, 692),   # ankles
]


def place(kp, scale, nose_target):
    """Scale keypoints around their nose and move the nose to nose_target."""
    kp = np.asarray(kp, dtype=np.float32)
    nose = kp[0].copy()
    out = nose_target + (kp - nose) * float(scale)
    return out


def rotate_kp(kp, deg, center, offset=(0.0, 0.0), scale=1.0):
    """Rotate/scale COCO keypoints around center then translate by offset.
    Positive deg rotates clockwise on screen (image y is down)."""
    arr = np.asarray(kp, dtype=np.float64)
    c = np.asarray(center, dtype=np.float64)
    th = math.radians(float(deg))
    cs, sn = math.cos(th), math.sin(th)
    R = np.array([[cs, -sn], [sn, cs]], dtype=np.float64)
    out = (arr - c) @ R.T * float(scale) + c + np.asarray(offset, dtype=np.float64)
    return out.astype(np.float32)


def core_face_ellipse(kp, sc, head):
    """Independent, slightly smaller face oval drawn as skin in the synthetic
    previews: rolled with the visible eye line + nose direction, padded only 5%.
    The renderer's protection ellipse (padded 35%) must keep this entire oval
    unchanged for any head rotation."""
    if head is None:
        return None
    vis = [i for i in range(5) if float(sc[i]) > 0.3]
    if not vis:
        return None
    pts = {i: np.asarray(kp[i], dtype=np.float64) for i in vis}
    if 1 in pts and 2 in pts:
        d = pts[1] - pts[2]
        u = d / max(1e-6, float(np.hypot(d[0], d[1])))
    elif 3 in pts and 4 in pts:
        d = pts[3] - pts[4]
        u = d / max(1e-6, float(np.hypot(d[0], d[1])))
    else:
        u = np.array([1.0, 0.0], dtype=np.float64)
    v = np.array([-u[1], u[0]], dtype=np.float64)
    eye_c = None
    if 1 in pts and 2 in pts:
        eye_c = 0.5 * (pts[1] + pts[2])
    elif 3 in pts and 4 in pts:
        eye_c = 0.5 * (pts[3] + pts[4])
    if 0 in pts and eye_c is not None:
        if float(np.dot(pts[0] - eye_c, v)) < 0.0:
            v = -v
    elif v[1] < 0.0:
        v = -v
    c0 = eye_c if eye_c is not None else np.mean(np.array(list(pts.values())), axis=0)
    if 0 in pts and eye_c is not None:
        c0 = 0.5 * (c0 + pts[0])
    hw = max(8.0, float(head[2]))
    c = c0 + v * (0.12 * hw)
    rel = np.array([p - c for p in pts.values()], dtype=np.float64)
    pu = rel @ u
    pv = rel @ v
    a = max(0.42 * hw, float(np.abs(pu).max()), 4.0) * 1.05
    b = max(0.60 * hw, float(np.abs(pv).max()), 4.0) * 1.05
    return float(c[0]), float(c[1]), float(a), float(b), math.atan2(float(u[1]), float(u[0]))


# Case d: small far person (CCTV scale), head width ~25 px.
_s_d = 25.0 / 155.0
KP_A_SHIFT = [(x, y + 12) for x, y in KP_A]
KP_D = [(400.0 + (x - 640.0) * _s_d, 660.0 + (y - 704.0) * _s_d) for x, y in KP_A_SHIFT]

# Case e: head turned, only the image-right eye and ear are visible.
SC_E = np.full(17, 0.95, dtype=np.float32)
SC_E[2] = 0.08
SC_E[4] = 0.08
KP_E_RAW = list(KP_A_SHIFT)
KP_E_RAW[0] = (654.0, 180.0)   # nose
KP_E_RAW[1] = (672.0, 160.0)   # visible eye (COCO L eye, image-right)
KP_E_RAW[2] = (612.0, 158.0)   # hidden eye
KP_E_RAW[3] = (722.0, 172.0)   # visible ear (COCO L ear, image-right)
KP_E_RAW[4] = (570.0, 170.0)   # hidden ear

SKIN_BGR = (150, 190, 232)


def person_face(person):
    kp = np.asarray(person.keypoints, dtype=np.float32)
    sc = person.scores
    bbox = np.asarray(person.bbox, dtype=np.float32)

    class _P:
        pass

    p = _P()
    p.bbox = bbox
    p.keypoints = kp
    p.scores = sc
    head = _head_info(kp, sc, p, 1.0, 1.0)
    core = core_face_ellipse(kp, sc, head)
    prot = _face_ellipse(kp, sc, head)
    return kp, sc, core, prot


def draw_synthetic_head(img, person, ellipse):
    """Simple skin-tone face ellipse at the keypoint-derived face position,
    with eye dots and a mouth line, drawn BEFORE the outfit."""
    if ellipse is None:
        return
    cx, cy, a, b, ang_ = ellipse
    hw = 2.0 * a
    r = np.array([math.cos(ang_), math.sin(ang_)], dtype=np.float64)
    down = np.array([-r[1], r[0]], dtype=np.float64)
    c = np.array([cx, cy], dtype=np.float64)
    th = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
    pts = c[None, :] + r[None, :] * (a * np.cos(th))[:, None] + down[None, :] * (b * np.sin(th))[:, None]
    cv2.fillPoly(img, [np.round(pts).astype(np.int32)], SKIN_BGR, cv2.LINE_AA)

    kp, sc, _, _ = person_face(person)
    eye_rad = max(1.0, 0.045 * hw)
    for i in (1, 2):
        if float(sc[i]) > 0.3:
            p = (int(round(float(kp[i, 0]))), int(round(float(kp[i, 1]))))
            cv2.circle(img, p, max(1, int(round(eye_rad))), (35, 30, 45), -1, cv2.LINE_AA)
    mouth_c = c + down * (0.22 * hw)
    half = 0.22 * hw
    p1 = mouth_c - r * half
    p2 = mouth_c + r * half
    thick = max(1, int(round(0.03 * hw)))
    cv2.line(img, (int(round(p1[0])), int(round(p1[1]))),
             (int(round(p2[0])), int(round(p2[1]))), (60, 55, 170), thick, cv2.LINE_AA)


def face_changed_pixels(pre, post, ellipse):
    if ellipse is None:
        return 0
    cx, cy, a, b, ang_ = ellipse
    H, W_ = pre.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W_].astype(np.float32)
    x = xx - float(cx)
    y = yy - float(cy)
    ca, sn = math.cos(ang_), math.sin(ang_)
    u = x * ca + y * sn
    v = -x * sn + y * ca
    inside = ((u / a) ** 2 + (v / b) ** 2) <= 1.0
    diff = np.max(np.abs(post.astype(np.int16) - pre.astype(np.int16)), axis=2) > 2
    return int(np.count_nonzero(inside & diff))


def warm_person(person, start=0.0, frames=6, dt=0.05):
    """Advance a person's outfit state through its fade-in on a scratch canvas."""
    scratch = np.zeros((HH, W, 3), dtype=np.uint8)
    t = float(start)
    for _ in range(frames):
        draw_outfit(scratch, person, scale=1.0, now=t)
        t += dt
    return t


def draw_scene(base, person, out_path, draw_tag=True):
    img = base.copy()
    _kp, _sc, core, prot = person_face(person)
    draw_synthetic_head(img, person, core)
    t_draw = warm_person(person)
    pre = img.copy()
    draw_outfit(img, person, scale=1.0, now=t_draw)
    if draw_tag:
        name_tag(img, person, "Guest", scale=1.0)
    # Check the independently drawn face oval (core) and the protection ellipse.
    changed = max(face_changed_pixels(pre, img, core), face_changed_pixels(pre, img, prot))
    cv2.imwrite(str(out_path), img)
    return img, changed


def asset_sheet():
    anchors = json.loads((ROOT / "assets" / "anchors.json").read_text(encoding="utf-8"))
    panel_w, panel_h = 700, 440
    rows = 3
    sheet = np.full((panel_h * rows + 80, panel_w * 2 + 30, 3), (34, 36, 40), dtype=np.uint8)
    cv2.putText(sheet, "AR Christmas mirror: CC0 / procedural assets and anchors (pixel coordinates)", (20, 38),
                cv2.FONT_HERSHEY_DUPLEX, 0.85, (240, 240, 240), 2, cv2.LINE_AA)
    order = ["hat.png", "scarf.png", "jacket.png", "sleeve.png", "leg.png", "boot.png"]
    for idx, name in enumerate(order):
        im = cv2.imread(str(ROOT / "assets" / name), cv2.IMREAD_UNCHANGED)
        if im is None:
            continue
        h, w = im.shape[:2]
        px = 20 + (idx % 2) * (panel_w + 10)
        py = 60 + (idx // 2) * (panel_h + 10)
        panel = np.full((panel_h, panel_w, 3), (58, 62, 68), dtype=np.uint8)
        yy, xx = np.mgrid[0:panel_h, 0:panel_w]
        chk = (((xx // 20) + (yy // 20)) % 2) * 14 + 58
        panel[:] = chk[..., None]
        cv2.putText(panel, f"{name}  {w}x{h}", (14, 30), cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        # fit inside panel with margin (leave room for labels)
        avail_w, avail_h = panel_w - 40, panel_h - 70
        s = min(avail_w / w, avail_h / h, 1.6)
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
        rgba = cv2.resize(im, (nw, nh), interpolation=interp)
        ox = (panel_w - nw) // 2
        oy = 45 + (avail_h - nh) // 2
        a = (rgba[..., 3:4].astype(np.float32) / 255.0) * 0.94
        region = panel[oy:oy + nh, ox:ox + nw].astype(np.float32)
        region = rgba[..., :3].astype(np.float32) * a + region * (1.0 - a)
        panel[oy:oy + nh, ox:ox + nw] = region.astype(np.uint8)
        # anchor markers
        anc = anchors.get(name, {}).get("anchors", {})
        for key, val in anc.items():
            if not (isinstance(val, list) and len(val) == 2):
                continue
            x = ox + val[0] * (nw / float(w))
            y = oy + val[1] * (nh / float(h))
            p = (int(round(x)), int(round(y)))
            cv2.drawMarker(panel, p, (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.circle(panel, p, 6, (255, 60, 255), 2, cv2.LINE_AA)
            (lw, lh), _ = cv2.getTextSize(key, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            lx = min(max(4, p[0] + 9), panel_w - lw - 6)
            ly = max(22, min(panel_h - 8, p[1] - 9))
            cv2.putText(panel, key, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(panel, key, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        pts_txt = ",  ".join(f"{k}=({v[0]:.1f},{v[1]:.1f})" for k, v in anc.items() if isinstance(v, list) and len(v) == 2)
        num_txt = ",  ".join(f"{k}={v}" for k, v in anc.items() if not isinstance(v, list))
        cv2.putText(panel, pts_txt[:110], (14, panel_h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 224, 230), 1, cv2.LINE_AA)
        if len(pts_txt) > 110:
            cv2.putText(panel, pts_txt[110:][:110], (14, panel_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 224, 230), 1, cv2.LINE_AA)
        elif num_txt:
            cv2.putText(panel, num_txt[:130], (14, panel_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 224, 230), 1, cv2.LINE_AA)
        sheet[py:py + panel_h, px:px + panel_w] = panel
    out = HERE / "assets_sheet.png"
    cv2.imwrite(str(out), sheet)
    print("wrote", out, sheet.shape)


# --------------------------------------------------------------------------- stability check
def _old_head_info_hw(kp, sc):
    """Head width exactly as the old renderer computed it: 2.6 x eye-to-eye, overridden
    by 1.25 x ear-to-ear whenever both ears pass the score threshold."""
    eye = ear = None
    if float(sc[1]) > 0.3 and float(sc[2]) > 0.3:
        a, b = sorted([tuple(map(float, kp[1])), tuple(map(float, kp[2]))], key=lambda p: p[0])
        if math.hypot(a[0] - b[0], a[1] - b[1]) > 4.0:
            eye = (a, b)
    if float(sc[3]) > 0.3 and float(sc[4]) > 0.3:
        a, b = sorted([tuple(map(float, kp[3])), tuple(map(float, kp[4]))], key=lambda p: p[0])
        if math.hypot(a[0] - b[0], a[1] - b[1]) > 4.0:
            ear = (a, b)
    if eye is not None:
        hw = 2.6 * math.hypot(eye[0][0] - eye[1][0], eye[0][1] - eye[1][1])
        if ear is not None:
            hw = 1.25 * math.hypot(ear[0][0] - ear[1][0], ear[0][1] - ear[1][1])
        return hw
    if ear is not None:
        return 1.25 * math.hypot(ear[0][0] - ear[1][0], ear[0][1] - ear[1][1])
    return None


def _cv(vals):
    a = np.asarray(vals, dtype=np.float64)
    return float(np.std(a) / max(1e-9, np.mean(a)))


def stability_check(base):
    """60-frame synthetic sequence: one person, noisy keypoints, ears dropping below
    0.3 every few frames (and collapsing when visible), leaning forward. Reports
    per-frame hat/jacket width CV before (old formulas) vs after (smoothed renderer)."""
    rng = np.random.default_rng(4242)
    seq_base = place(KP_A, 0.72, (640.0, 268.0))
    bbox = np.array([380.0, 30.0, 900.0, 715.0], dtype=np.float32)
    p = Person(track_id=99, bbox=bbox, keypoints=seq_base.copy(),
               scores=np.full(17, 0.95, dtype=np.float32), last_seen=0.0)
    p.name = "Guest"
    before_hat, after_hat = [], []
    before_jacket, after_jacket = [], []
    frames = []
    crop = (400, 20, 880, 720)  # x1, y1, x2, y2
    sheet_idx = [4, 9, 13, 21, 27, 33, 41, 51]
    for f in range(60):
        t = f * 0.05
        lean = 0.5 - 0.5 * math.cos(2.0 * math.pi * f / 20.0)   # 0 -> 1 -> 0, 3 cycles
        kp = seq_base.copy()
        # lean forward: shoulders drop, torso shortens, head drops a little
        kp[5, 1] += 15.0 * lean
        kp[6, 1] += 15.0 * lean
        for idx in (0, 1, 2, 3, 4):
            kp[idx, 1] += 6.0 * lean
        # noisy keypoints, plus a per-frame shoulder width glitch every few frames
        noise = rng.normal(0.0, 2.5, size=(17, 2))
        noise[5:7] += rng.normal(0.0, 4.0, size=(2, 2))
        noise[11:13] += rng.normal(0.0, 3.0, size=(2, 2))
        if f % 4 == 2:
            sgn = 1.0 if (f // 4) % 2 == 0 else -1.0
            noise[5, 0] += sgn * 50.0
        kp = kp + noise.astype(np.float32)
        sc = np.full(17, 0.95, dtype=np.float32)
        # ears: drop below threshold every 5 frames (2 frames), and collapse in between
        if f % 5 in (2, 3):
            sc[3] = sc[4] = 0.08
            ear_mid = 0.5 * (kp[3] + kp[4])
            kp[3] = ear_mid + (-1.0, 0.0)
            kp[4] = ear_mid + (1.0, 0.0)
        elif f % 6 in (0, 1):
            ear_mid = 0.5 * (kp[3] + kp[4])
            half = 0.5 * 0.18 * float(np.linalg.norm(seq_base[3] - seq_base[4]))
            kp[3] = ear_mid + (-half, 0.0)
            kp[4] = ear_mid + (half, 0.0)
        kp = kp.astype(np.float32)
        p.keypoints = kp
        p.scores = sc
        p.last_seen = t
        # before: the old renderer's per-frame formulas on the same keypoints
        old_hw = _old_head_info_hw(kp, sc)
        before_hat.append(HAT_BRIM_WIDTH * old_hw)
        sw_raw = float(np.linalg.norm(kp[5] - kp[6]))
        before_jacket.append(JACKET_WIDEN * sw_raw)

        img = base.copy()
        _kp, _sc, core, _prot = person_face(p)
        draw_synthetic_head(img, p, core)
        draw_outfit(img, p, scale=1.0, now=t)
        name_tag(img, p, "Guest", scale=1.0)
        params = p.outfit_state.params
        after_hat.append(HAT_BRIM_WIDTH * float(params["head_w"]))
        after_jacket.append(JACKET_WIDEN * float(params["sw"]))
        if f in sheet_idx:
            x1, y1, x2, y2 = crop
            frames.append((f, img[y1:y2, x1:x2].copy()))

    cv_bh, cv_ah = _cv(before_hat), _cv(after_hat)
    cv_bj, cv_aj = _cv(before_jacket), _cv(after_jacket)
    print("stability (60-frame noisy sequence, hat width = brim width in px):")
    print(f"  before: CV={cv_bh:.3f}  min={min(before_hat):.1f} max={max(before_hat):.1f}")
    print(f"  after : CV={cv_ah:.3f}  min={min(after_hat):.1f} max={max(after_hat):.1f}  (drop {cv_bh / max(cv_ah, 1e-9):.1f}x)")
    print("stability (60-frame noisy sequence, jacket width = top width in px):")
    print(f"  before: CV={cv_bj:.3f}  min={min(before_jacket):.1f} max={max(before_jacket):.1f}")
    print(f"  after : CV={cv_aj:.3f}  min={min(after_jacket):.1f} max={max(after_jacket):.1f}  (drop {cv_bj / max(cv_aj, 1e-9):.1f}x)")

    # Contact sheet of 8 frames (4 x 2).
    ph, pw, cap_h, head_h = 408, 280, 22, 44
    cols = 4
    rows_n = 2
    sheet = np.full((head_h + rows_n * (ph + cap_h), cols * pw, 3), (26, 28, 32), dtype=np.uint8)
    cv2.putText(sheet, "Stability: 60-frame noisy synthetic sequence (ears drop/collapse, forward lean) - 8 frames after smoothing",
                (14, 28), cv2.FONT_HERSHEY_DUPLEX, 0.56, (238, 238, 238), 1, cv2.LINE_AA)
    for i, (f, crop_img) in enumerate(frames):
        panel = cv2.resize(crop_img, (pw, ph), interpolation=cv2.INTER_AREA)
        px = (i % cols) * pw
        py = head_h + (i // cols) * (ph + cap_h)
        cv2.rectangle(sheet, (px, py), (px + pw - 1, py + cap_h - 1), (18, 20, 24), -1)
        cv2.putText(sheet, f"f={f:02d} hat={after_hat[f]:.1f}px jacket={after_jacket[f]:.1f}px",
                    (px + 5, py + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 235, 160), 1, cv2.LINE_AA)
        sheet[py + cap_h:py + cap_h + ph, px:px + pw] = panel
    out = HERE / "stability.png"
    cv2.imwrite(str(out), sheet)
    print("wrote", out, sheet.shape)


# --------------------------------------------------------------------------- scene cases
def build_cases():
    # a..e: full-body synthetic people, legs and boots visible.
    pa = make_person(place(KP_A, 0.72, (640.0, 265.0)), track_id=1)
    pb = make_person(place(KP_B, 0.72, (640.0, 272.0)), track_id=2)
    pc = make_person(place(KP_C, 0.72, (640.0, 268.0)), track_id=3)
    pd = make_person(KP_D, track_id=4)
    pe = make_person(place(KP_E_RAW, 0.72, (640.0, 270.0)), track_id=5, scores=SC_E)
    return pa, pb, pc, pd, pe


def person_f():
    """Sitting person: knees bent and visible, ankles hidden under a desk."""
    kp = place(KP_A, 0.78, (640.0, 265.0))
    # hips ~ (702,508) and (578,508); thighs bent forward, ankles hidden
    kp[11] = (700.0, 505.0)
    kp[12] = (580.0, 505.0)
    kp[13] = (772.0, 516.0)
    kp[14] = (508.0, 516.0)
    kp[15] = (776.0, 610.0)
    kp[16] = (504.0, 610.0)
    kp[7] = (748.0, 408.0)
    kp[8] = (532.0, 408.0)
    kp[9] = (700.0, 480.0)
    kp[10] = (580.0, 480.0)
    sc = np.full(17, 0.95, dtype=np.float32)
    sc[15] = sc[16] = 0.08
    return make_person(kp, track_id=6, scores=sc)


def person_g():
    """Side-on seated person facing image-right: shoulders 15 px apart, torso 90 px,
    one shoulder low score, far arm elbow low score, ankles hidden."""
    kp = np.zeros((17, 2), dtype=np.float32)
    sc = np.full(17, 0.95, dtype=np.float32)
    # torso: shoulder midpoint (640,300) -> hip midpoint (640,390) = 90 px
    kp[5] = (647.5, 300.0)    # L shoulder, low score
    kp[6] = (632.5, 300.0)
    sc[5] = 0.12
    kp[11] = (652.0, 390.0)
    kp[12] = (628.0, 390.0)
    # head facing image-right (nose on the right)
    kp[0] = (665.0, 270.0)
    kp[1] = (650.0, 266.0)
    kp[2] = (632.0, 266.0)
    kp[3] = (620.0, 274.0)
    kp[4] = (620.0, 275.0)
    sc[4] = 0.08
    # near arm = wearer's right (COCO 6,8,10)
    kp[6] = (632.5, 300.0)
    kp[8] = (670.0, 338.0)
    kp[10] = (700.0, 372.0)
    # far arm = wearer's left, elbow low score
    kp[5] = (647.5, 300.0)
    kp[7] = (660.0, 345.0)
    kp[9] = (685.0, 380.0)
    sc[7] = 0.38
    # seated legs: thighs forward, ankles hidden (score 0.08)
    kp[13] = (712.0, 394.0)
    kp[14] = (696.0, 398.0)
    kp[15] = (706.0, 456.0)
    kp[16] = (694.0, 460.0)
    sc[15] = sc[16] = 0.08
    return make_person(kp, track_id=7, scores=sc)


def person_h():
    """3/4 view standing person (ratio ~0.48, blends frontal and profile jacket)."""
    kp = np.zeros((17, 2), dtype=np.float32)
    sc = np.full(17, 0.95, dtype=np.float32)
    kp[0] = (676.0, 203.0)      # nose, turned image-right
    kp[1] = (666.0, 201.0)      # L eye (image right)
    kp[2] = (626.0, 199.0)      # R eye
    kp[3] = (700.0, 207.0)      # L ear
    kp[4] = (564.0, 207.0)      # R ear hidden
    sc[4] = 0.08
    kp[5] = (690.0, 235.0)      # L shoulder
    kp[6] = (590.0, 237.0)      # R shoulder  (width 100, torso ~210)
    kp[7] = (726.0, 323.0)      # L elbow
    kp[8] = (556.0, 325.0)      # R elbow
    kp[9] = (718.0, 407.0)      # L wrist
    kp[10] = (572.0, 410.0)     # R wrist
    kp[11] = (682.0, 445.0)     # L hip
    kp[12] = (588.0, 449.0)     # R hip
    kp[13] = (694.0, 559.0)     # L knee
    kp[14] = (582.0, 561.0)     # R knee
    kp[15] = (696.0, 647.0)     # L ankle
    kp[16] = (580.0, 649.0)     # R ankle
    return make_person(kp, track_id=8, scores=sc)


def person_lying_head_left():
    """Lying roughly horizontal, head on the left, legs toward the right, one arm
    raised. Knees/ankles are low score (<0.5) so a non-upright pose must not draw
    pants or boots, leaving a clean partial outfit (hat + jacket + sleeves)."""
    hip = (640.0, 478.0)
    kp = rotate_kp(KP_A, -90.0, hip, offset=(0.0, -100.0))
    # Upper arm (image-left shoulder) raised up from the chest.
    kp[7] = (kp[5][0] - 8.0, kp[5][1] - 72.0)
    kp[9] = (kp[7][0] + 38.0, kp[7][1] - 52.0)
    sc = np.full(17, 0.95, dtype=np.float32)
    sc[13] = sc[14] = sc[15] = sc[16] = 0.35
    return make_person(kp, track_id=10, scores=sc)


def person_lying_head_right():
    """Lying horizontal, head on the right, legs toward the left; one knee is
    confident but its ankle is not, so that leg still gets no pants/boots."""
    hip = (640.0, 478.0)
    kp = rotate_kp(KP_A, 90.0, hip, offset=(0.0, -100.0))
    kp[8] = (kp[6][0] + 10.0, kp[6][1] - 70.0)
    kp[10] = (kp[8][0] - 36.0, kp[8][1] - 50.0)
    sc = np.full(17, 0.95, dtype=np.float32)
    sc[13] = 0.90
    sc[15] = 0.30
    sc[14] = sc[16] = 0.35
    return make_person(kp, track_id=11, scores=sc)


def person_reclining_45_arm_raised():
    """Reclining 45 degrees from image-up, one arm raised, all limbs consistent
    (upright gate not tripped): every part follows the rotated body frame."""
    hip = (640.0, 478.0)
    kp = rotate_kp(KP_A, -45.0, hip, offset=(100.0, 22.0), scale=0.72)
    # Raise the upper/left arm.
    kp[8] = (kp[6][0] - 32.0, kp[6][1] - 62.0)
    kp[10] = (kp[8][0] + 34.0, kp[8][1] - 66.0)
    return make_person(kp, track_id=12)


def person_sitting_slumped():
    """Seated and slumped sideways/forward, knees forward, ankles hidden."""
    kp = place(KP_A, 0.75, (650.0, 300.0))
    # Slumped torso: shoulders tilted and shifted over the right hip.
    kp[5] = (760.0, 360.0)
    kp[6] = (580.0, 390.0)
    kp[11] = (700.0, 510.0)
    kp[12] = (540.0, 490.0)
    # Dropped/tilted head.
    kp[0] = (690.0, 335.0)
    kp[1] = (704.0, 300.0)
    kp[2] = (668.0, 305.0)
    kp[3] = (724.0, 312.0)
    kp[4] = (650.0, 318.0)
    # Arms resting on the lap/desk, knees forward, ankles hidden under a desk.
    kp[7] = (792.0, 450.0)
    kp[8] = (558.0, 462.0)
    kp[9] = (758.0, 502.0)
    kp[10] = (590.0, 508.0)
    kp[13] = (762.0, 522.0)
    kp[14] = (520.0, 528.0)
    kp[15] = (770.0, 600.0)
    kp[16] = (515.0, 605.0)
    sc = np.full(17, 0.95, dtype=np.float32)
    sc[15] = sc[16] = 0.20
    return make_person(kp, track_id=13, scores=sc)


def person_face_rotated(deg):
    """Upright body with the whole face keypoint set rolled `deg` degrees around
    the face centre: tests the orientation-free covering face ellipse."""
    kp = place(KP_A, 0.72, (640.0, 265.0))
    c = np.asarray(kp[:5], dtype=np.float64).mean(axis=0)
    kp[:5] = rotate_kp(kp[:5], float(deg), c)
    return make_person(kp, track_id=14 + int(deg) // 90, scores=np.full(17, 0.95, dtype=np.float32))


def main():
    os.makedirs(HERE, exist_ok=True)
    base = grey_gradient()
    cases = {}
    for tag, person in zip(("a", "b", "c", "d", "e"), build_cases()):
        cases[tag] = person
    cases["f"] = person_f()
    cases["g"] = person_g()
    cases["h"] = person_h()
    cases["i"] = person_lying_head_left()
    cases["j"] = person_lying_head_right()
    cases["k"] = person_reclining_45_arm_raised()
    cases["l"] = person_sitting_slumped()
    cases["m"] = person_face_rotated(90)
    cases["n"] = person_face_rotated(180)
    labels = {
        "i": "lying_head_left", "j": "lying_head_right",
        "k": "reclining45_arm_raised", "l": "sitting_slumped",
        "m": "face_rot90", "n": "face_rot180",
    }
    tags = ("a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n")

    counts = {}
    for tag in tags:
        label = labels.get(tag)
        out = HERE / (f"{tag}_{label}.png" if label else f"{tag}.png")
        _img, changed = draw_scene(base, cases[tag], out)
        counts[tag] = changed
        print("wrote", out)
        if label:
            # Keep the short tag name too, matching a..h.
            cv2.imwrite(str(HERE / f"{tag}.png"), _img)
    print("face-changed pixels inside the independently drawn face oval (must be 0):")
    for tag in tags:
        suffix = f" ({labels[tag]})" if tag in labels else ""
        print(f"  {tag}{suffix}: {counts[tag]}")
    if any(v != 0 for v in counts.values()):
        raise SystemExit("FAIL: outfit changed pixels inside a face ellipse")
    asset_sheet()

    stability_check(base)

    # Timing: 4 people on one 1280x720 frame, median over 50 runs.
    people = [
        make_person(KP_A, track_id=1),
        make_person(KP_B, track_id=2),
        make_person(KP_C, track_id=3),
        make_person([(x + 430, y) for x, y in KP_A], track_id=4),
    ]
    kp4 = np.array(people[3].keypoints, dtype=np.float32)
    kp4[:, 0] = np.clip(kp4[:, 0], 0, W - 1)
    kp4[:, 1] = np.clip(kp4[:, 1], 0, HH - 1)
    people[3].keypoints = kp4
    t_end = 0.0
    for p in people:
        t_end = max(t_end, warm_person(p, start=0.0))
    for p in people:
        draw_outfit(base.copy(), p, scale=1.0, now=t_end + 0.05)
    times = []
    for _ in range(50):
        frame = base.copy()
        t0 = time.perf_counter()
        for p in people:
            draw_outfit(frame, p, scale=1.0, now=t_end + 0.05)
        times.append((time.perf_counter() - t0) * 1000.0)
    times_sorted = sorted(times)
    med = float(np.median(times))
    print(
        f"draw_outfit 4 people 1280x720: median={med:.2f} ms "
        f"(min={times_sorted[0]:.2f}, p95={times_sorted[int(0.95 * (len(times) - 1))]:.2f}, n=50)"
    )


if __name__ == "__main__":
    main()
