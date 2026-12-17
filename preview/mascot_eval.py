"""Mascot / worn-costume test harness (no camera, CC0 testimg photos only).

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/mascot_eval.py
        [--only name1,name2] [--skip-previews] [--skip-cctv] [--skip-temporal]

Round 6 checks kept (yaw view selection, lying/reclining, close heads, hand
over face, temporal jitter, character persistence, name tag, dressing,
argparse) plus round-7 worn-mascot checks:
  * real-head coverage: independent high-resolution segmenter hair + face-skin
    pixels around the real head must be < 1% uncovered outside the mascot;
  * every detected body gets a head (no-head count = 0);
  * collar/neck piece present per character and 0 uncovered gap pixels
    between mascot chin/head bottom and the shoulder/shirt line;
  * suit spill outside each person's own clothes mask < 2%, cross-person
    spill = 0, skin/face recoloured = 0 (including the 6-person frame);
  * size consistency: mascot height / torso length ratio spread < 20% across
    people in the same frame;
  * lighting match: local scene-ring mean-L / a-b gap reduced before -> after,
    head stays readable (not muddy);
  * occlusion: hand over face restored on top, back person clipped by a front
    person;
  * motion: low-lag translation following + roll follows the real head,
    temporal jitter size CV < 5% / pos p95 < 8 px;
  * no-suit toggle leaves real clothes unchanged; --no-suit argparse.

Writes preview/worn_<name>.png (original | round-6 mascot | worn mascot),
preview/worn_cctv_<name>_<variant>.png, preview/worn_contact.png,
preview/worn_table.txt and preview/mascot_contact.png.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
if "--debug-stderr" not in sys.argv:
    sys.argv.append("--debug-stderr")

import main as live_main  # noqa: E402
import mascot  # noqa: E402
import outfit  # noqa: E402
import recolor  # noqa: E402
from pose import DEFAULT_MAX_PEOPLE, make_pose  # noqa: E402
from track import Person, Tracker  # noqa: E402
from recolor_eval import get_poses, load_test_images, make_people  # noqa: E402
from cctv_eval import list_cctv, parse_cctv_name  # noqa: E402

PREVIEW = HERE
mascot.DEBUG_MASCOT = True
recolor.DEBUG_STATS = True


# --------------------------------------------------------------------------- helpers
def copy_people(people, seed=1000):
    out = []
    for i, p in enumerate(people):
        q = Person(track_id=seed + i + 1, bbox=np.array(p.bbox, dtype=np.float32, copy=True),
                   keypoints=np.array(p.keypoints, dtype=np.float32, copy=True),
                   scores=np.array(p.scores, dtype=np.float32, copy=True), last_seen=0.0)
        out.append(q)
    return out


def add_label(img, text):
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 0.62, 2)
    cv2.rectangle(out, (6, 6), (14 + tw, 14 + th), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 10 + th), font, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def strip3(orig, masc, combo, height=480, labels=("original", "mascot", "mascot+recolor")):
    panels = []
    for im, lab in zip((orig, masc, combo), labels):
        h, w = im.shape[:2]
        s = height / float(h)
        nw, nh = max(2, int(round(w * s))), int(height)
        p = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if s > 1 else cv2.INTER_LINEAR)
        panels.append(add_label(p, lab))
    gap = 3
    W = sum(p.shape[1] for p in panels) + gap * (len(panels) - 1)
    out = np.full((height, W, 3), 240, dtype=np.uint8)
    x = 0
    for p in panels:
        out[:, x:x + p.shape[1]] = p
        x += p.shape[1] + gap
    return out


def worn_strip(orig, r6_panel_path, worn, height=480):
    h, w = orig.shape[:2]
    s = height / float(h)
    p0 = cv2.resize(orig, (max(2, int(round(w * s))), height),
                    interpolation=cv2.INTER_AREA if s > 1 else cv2.INTER_LINEAR)
    p0 = add_label(p0, "original")
    if r6_panel_path is not None and Path(r6_panel_path).exists():
        r6 = cv2.imread(str(r6_panel_path))
        # panel already contains a label; replace top-left label
        r6 = cv2.resize(r6, (p0.shape[1], height), interpolation=cv2.INTER_AREA)
        r6 = add_label(r6, "round-6 mascot")
    else:
        r6 = add_label(np.zeros_like(p0), "round-6 mascot (n/a)")
    p2 = cv2.resize(worn, (p0.shape[1], height),
                    interpolation=cv2.INTER_AREA if s > 1 else cv2.INTER_LINEAR)
    p2 = add_label(p2, "worn mascot")
    gap = 3
    out = np.full((height, p0.shape[1] * 3 + gap * 2, 3), 240, dtype=np.uint8)
    out[:, :p0.shape[1]] = p0
    out[:, p0.shape[1] + gap:p0.shape[1] * 2 + gap] = r6
    out[:, p0.shape[1] * 2 + gap * 2:] = p2
    return out


def letterbox(im, w, h):
    ih, iw = im.shape[:2]
    s = min(w / float(iw), h / float(ih))
    nw, nh = max(2, int(round(iw * s))), max(2, int(round(ih * s)))
    r = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), (18, 20, 24), dtype=np.uint8)
    x0 = (w - nw) // 2
    y0 = (h - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out


def make_contact(items, out_path, cols=2, cell_w=280, cell_h=158):
    gap = 6
    cap_h = 22
    pw = cell_w * 3 + 4 * 2
    cells = []
    for cap, strip in items:
        small = letterbox(strip, pw, cell_h)
        cell = np.full((cell_h + cap_h, pw, 3), (24, 26, 30), dtype=np.uint8)
        cell[cap_h:, :] = small
        cv2.putText(cell, cap, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
        cells.append(cell)
    rows = int(math.ceil(len(cells) / float(cols)))
    ch, cw = cells[0].shape[:2]
    sheet = np.full((rows * (ch + gap) + gap, cols * (cw + gap) + gap, 3), (18, 20, 24), dtype=np.uint8)
    for i, c in enumerate(cells):
        cx = gap + (i % cols) * (cw + gap)
        cy = gap + (i // cols) * (ch + gap)
        sheet[cy:cy + ch, cx:cx + cw] = c
    cv2.imwrite(str(out_path), sheet)
    print(f"wrote {out_path} {sheet.shape}", flush=True)


def _field_mask(field, H, W):
    """Convert a debug (x0,y0,mask) field to a full-frame bool mask."""
    out = np.zeros((H, W), dtype=bool)
    if not field:
        return out
    try:
        x0, y0, m = field
        m = np.asarray(m, dtype=bool)
        h, w = m.shape[:2]
        x0, y0 = int(x0), int(y0)
        xa, ya = max(0, x0), max(0, y0)
        xb, yb = min(W, x0 + w), min(H, y0 + h)
        if xb > xa and yb > ya:
            out[ya:yb, xa:xb] = m[ya - y0:yb - y0, xa - x0:xb - x0]
    except Exception:
        pass
    return out


def real_head_region_highres(img, C, hw, D6):
    """Independent high-resolution segmenter hair + face-skin region around the
    real head (connected to the round-6 head centre) plus the round-6 ball."""
    H, W = img.shape[:2]
    side = float(np.clip(max(5.5 * hw, 2.8 * D6, 0.92 * min(H, W)), 120.0, min(H, W) - 2.0))
    x0 = float(np.clip(C[0] - side * 0.5, 0.0, max(0.0, W - side)))
    y0 = float(np.clip(C[1] - side * 0.5, 0.0, max(0.0, H - side)))
    rgb, canvas = recolor._crop_seg_pair(img, (x0, y0, side))
    prob = recolor._segment_crop(rgb)
    stride = 2 if side >= 220 else 1
    cw = max(2, int(round(side / stride)))
    ch = cw
    hair = cv2.resize(prob[..., 3], (cw, ch), interpolation=cv2.INTER_LINEAR)
    face = cv2.resize(prob[..., 4], (cw, ch), interpolation=cv2.INTER_LINEAR)
    hm = (hair > 0.50) | (face > 0.50)
    xs_w = x0 + stride * (np.arange(cw, dtype=np.float32) + 0.5)
    ys_w = y0 + stride * (np.arange(ch, dtype=np.float32) + 0.5)
    cx = (C[0] - x0) / stride - 0.5
    cy = (C[1] - y0) / stride - 0.5
    n_lab, labels, stats_c, cent = cv2.connectedComponentsWithStats(hm.astype(np.uint8), 8)
    best, best_sc = 0, -1.0
    min_area = max(6, int(0.0004 * cw * ch))
    for k in range(1, n_lab):
        area = int(stats_c[k, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        d = math.hypot(float(cent[k, 0]) - cx, float(cent[k, 1]) - cy)
        if d * stride > max(1.35 * hw, 1.05 * D6, 20.0):
            continue
        sc = area * math.exp(-(d * stride / max(0.9 * hw, 8.0)) ** 2)
        if sc > best_sc:
            best_sc = sc
            best = k
    if best:
        sel = (labels == best)
        bsx, bsy = float(cent[best, 0]), float(cent[best, 1])
        for k in range(1, n_lab):
            if k == best or int(stats_c[k, cv2.CC_STAT_AREA]) < min_area:
                continue
            d1 = math.hypot(float(cent[k, 0]) - bsx, float(cent[k, 1]) - bsy) * stride
            d2 = math.hypot(float(cent[k, 0]) - cx, float(cent[k, 1]) - cy) * stride
            if d1 <= max(0.55 * hw, 0.28 * D6, 5.0) and d2 <= 1.8 * hw:
                sel |= (labels == k)
    else:
        sel = None
    ys_, xs_ = np.nonzero(sel) if sel is not None else ([], [])
    seg_pts = None
    if len(xs_):
        wx = xs_w[xs_]
        wy = ys_w[ys_]
        ok = (wx >= 0) & (wx < W) & (wy >= 0) & (wy < H)
        if int(ok.sum()) >= 16:
            seg_pts = (np.clip(wy[ok].astype(np.int32), 0, H - 1),
                       np.clip(wx[ok].astype(np.int32), 0, W - 1))
    # round-6 ball sample points (ring)
    ang = np.linspace(0, 2 * math.pi, 96, endpoint=False)
    rr = 0.5 * float(D6) * np.sqrt(np.linspace(0.01, 1.0, 5))
    bxs = (C[0] + np.outer(np.cos(ang), rr)).ravel()
    bys = (C[1] + np.outer(np.sin(ang), rr)).ravel()
    okb = (bxs >= 0) & (bxs < W) & (bys >= 0) & (bys < H)
    ball_pts = (np.clip(bys[okb].astype(np.int32), 0, H - 1),
                np.clip(bxs[okb].astype(np.int32), 0, W - 1))
    if seg_pts is None:
        seg_pts = ball_pts
    return seg_pts, ball_pts


def collar_gap_px(prof, H, W):
    dbg = prof.get("debug") or {}
    worn = dbg.get("worn") or {}
    hx = _field_mask(dbg.get("alpha_mask"), H, W)
    if bool(hx.any()):
        hx = cv2.dilate(hx.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    cx = _field_mask(worn.get("collar_mask"), H, W)
    C = prof.get("center")
    if C is None or not bool(hx.any()):
        return -1
    D = float(worn.get("face_w", prof.get("face_w_px", 40.0)))
    sh = worn.get("sh_mid")
    if sh is None:
        return 0
    y_sh = float(sh[1])
    sw = float(worn.get("sw") or 0.0)
    half = max(3, int(round(min(0.22 * D, 0.20 * sw) if sw > 4.0 else 0.22 * D)))
    xc = int(round(float(sh[0])))
    xa, xb = max(0, xc - half), min(W, xc + half + 1)
    if xb <= xa:
        return 0
    ys = np.where(hx[:, xa:xb].any(axis=1))[0]
    if not len(ys):
        return 0
    y_bot = int(ys.max())
    if y_bot >= y_sh - 2 or y_bot + 1 >= H:
        return 0
    y_end = min(H - 1, int(round(y_sh)))
    if y_end <= y_bot:
        return 0
    band_h = hx[y_bot + 1:y_end, xa:xb]
    band_c = cx[y_bot + 1:y_end, xa:xb]
    return int((~(band_h | band_c)).sum())


def person_metrics(img, p, cov_union=None, coverage_cache=None):
    prof = getattr(p, "mascot_prof", None) or {}
    dbg = prof.get("debug", {}) or {}
    H, W = img.shape[:2]
    res = {
        "has_prof": bool(prof), "char": prof.get("char", ""), "view": prof.get("view", ""),
        "views": prof.get("views", []), "yaw": float(prof.get("yaw", 0.0)),
        "back": bool(prof.get("back", False)),
        "no_head": True, "uncov": 0.0, "region_px": 0, "gap": 0, "visible_px": 0,
        "light_ok": True, "light_before": None, "light_after": None,
        "ratio": float("nan"), "hw": float(prof.get("hw", 0.0)),
        "center": tuple(prof.get("center", (0.0, 0.0))), "roll": float(prof.get("roll_deg", 0.0)),
        "hand_px": int(prof.get("hand_px", 0)), "fallback": bool(prof.get("fallback", False)),
        "profile_override": bool(prof.get("profile_override", False)),
        "occluded_px": int((dbg.get("worn") or {}).get("occluded_px", 0)),
        "height_ratio": float(prof.get("height_ratio", float("nan"))),
        "debug": dbg, "prof": prof,
    }
    if not prof or not dbg:
        return res
    alpha_mask = _field_mask(dbg.get("alpha_mask"), H, W)
    res["visible_px"] = int(alpha_mask.sum())
    res["no_head"] = res["visible_px"] < 12
    worn = dbg.get("worn") or {}
    D6 = float(worn.get("D_r6", 1.45 * res["hw"]))
    C6 = worn.get("C_r6", prof.get("center", (0.0, 0.0)))
    hw = float(res["hw"])
    if hw >= 3.0 and 0 <= C6[0] < W and 0 <= C6[1] < H:
        key = (int(p.track_id) if hasattr(p, "track_id") else id(p))
        seg_pts, ball_pts = real_head_region_highres(img, np.asarray(C6, dtype=np.float64), hw, D6)
        cov = cov_union if cov_union is not None else alpha_mask
        if seg_pts is not None and len(seg_pts[0]) >= 16:
            ys, xs = seg_pts
            res["region_px"] = int(len(xs))
            res["uncov"] = float((~cov[ys, xs]).mean())
        else:
            ys, xs = ball_pts
            if len(xs):
                res["region_px"] = int(len(xs))
                res["uncov"] = float((~cov[ys, xs]).mean())
        res["gap"] = collar_gap_px(prof, H, W)
    lt = worn.get("light")
    if lt:
        b, a = lt.get("before") or {}, lt.get("after") or {}
        res["light_before"], res["light_after"] = b, a
        res["light_ok"] = bool(
            a and b and a.get("dL", 1e9) <= b.get("dL", -1) * 0.92 + 1.5
            and a.get("dab", 1e9) <= b.get("dab", -1) * 0.92 + 0.2
            and 15.0 <= float(a.get("L", 0.0)) <= 92.0
        )
    # old eye-line opaque width ratio (kept for reference)
    T = prof.get("center")
    aroi = dbg.get("alpha_roi")
    am = dbg.get("alpha_mask")
    ratio = float("nan")
    if T is not None and aroi is not None and am is not None:
        x0r, y0r, _ = am
        h_r, w_r = aroi.shape
        th = math.radians(float(prof.get("roll_deg", 0.0)))
        ca, sn = math.cos(th), math.sin(th)
        xs = np.arange(w_r, dtype=np.float32) + x0r + 0.5 - T[0]
        ys = np.arange(h_r, dtype=np.float32) + y0r + 0.5 - T[1]
        u_r = xs[None, :] * ca + ys[:, None] * sn
        v_r = -xs[None, :] * sn + ys[:, None] * ca
        band = (aroi > 0.5) & (np.abs(v_r) <= max(1.5, 0.04 * hw))
        if bool(band.any()):
            us = u_r[band]
            ratio = float((us.max() - us.min()) / max(hw, 1e-3))
    res["ratio"] = ratio
    return res


def mascot_union_mask(people, H, W):
    full = np.zeros((H, W), bool)
    for p in people:
        dbg = (getattr(p, "mascot_prof", None) or {}).get("debug", {})
        if "alpha_mask" in dbg:
            x0, y0, am = dbg["alpha_mask"]
            h, w = am.shape
            x1, y1 = min(W, x0 + w), min(H, y0 + h)
            if x1 > x0 and y1 > y0:
                full[y0:y1, x0:x1] |= am[:y1 - y0, :x1 - x0]
    return full


def suit_spill_metrics(img, people):
    """Per-person suit spill using recolor DEBUG_STATS masks from the last
    render: changed suit pixels outside own garment mask, cross-person spill
    (a person's changed pixels inside another person's garment mask), and
    changed pixels on skin."""
    H, W = img.shape[:2]
    cfgs = []
    for p in people:
        rs = getattr(p, "recolor_state", None)
        dbg = getattr(rs, "debug", None) if rs is not None else None
        if not isinstance(dbg, dict) or "changed_mask" not in dbg:
            continue
        ch_mask = _field_mask(dbg["changed_mask"], H, W)
        gm = _field_mask(dbg.get("garment_mask"), H, W)
        sk = _field_mask(dbg.get("skin_mask"), H, W)
        cfgs.append({"tid": int(getattr(p, "track_id", 0)), "changed": ch_mask,
                     "garment": gm, "skin": sk,
                     "own_out": int((ch_mask & ~gm).sum()),
                     "skin_changed": int((ch_mask & sk).sum()),
                     "changed_px": int(ch_mask.sum())})
    cross = 0
    for i in range(len(cfgs)):
        for j in range(len(cfgs)):
            if i == j:
                continue
            cross += int((cfgs[i]["changed"] & cfgs[j]["garment"]).sum())
    changed_out = sum(c["own_out"] for c in cfgs)
    skin_ch = sum(c["skin_changed"] for c in cfgs)
    total_ch = sum(c["changed_px"] for c in cfgs)
    return {"total_px": total_ch, "own_out": changed_out, "cross": int(cross), "skin": int(skin_ch)}


# --------------------------------------------------------------------------- renderers
class Suite:
    def __init__(self):
        self.rec_r = recolor.RecolorRenderer(workers=0)
        self.masc_r = mascot.MascotRenderer(workers=0, dressing=False, suit=True)
        self.nosuit_r = mascot.MascotRenderer(workers=0, dressing=False, suit=False)
        self.combo_r = mascot.MascotRenderer(engine=self.rec_r, dressing=False, suit=True)

    def close(self):
        self.masc_r.close()
        self.nosuit_r.close()
        self.combo_r.close()
        self.rec_r.close()

    def render_mascot(self, img, people, scale=1.0, dressing=False, suit=True):
        fp = copy_people(people, 8100)
        r = mascot.MascotRenderer(workers=0, dressing=dressing, suit=suit) if dressing else (
            self.masc_r if suit else self.nosuit_r)
        out = img.copy()
        r.draw_frame(out, fp, scale=scale, now=1.0, dressing=dressing)
        out = img.copy()
        r.draw_frame(out, fp, scale=scale, now=2.0, dressing=dressing)
        if dressing:
            r.close()
        return out, fp

    def render_combo(self, img, people, scale=1.0):
        cp = copy_people(people, 8200)
        out = img.copy()
        self.combo_r.draw_frame(out, cp, scale=scale, now=1.0, dressing=False)
        out = img.copy()
        self.combo_r.draw_frame(out, cp, scale=scale, now=2.0, dressing=False)
        return out, cp


# --------------------------------------------------------------------------- synthetic cases
def rotated_case(photo_path, angle_deg, track_id=201, max_dim=1180):
    img = cv2.imread(str(photo_path))
    poses = get_poses([Path(photo_path)], use_cache=True)
    dets, _ = poses[Path(photo_path).name]
    if not dets:
        return None, None
    bb, kp, sc = dets[0]
    kp = np.asarray(kp, dtype=np.float32)
    sc = np.asarray(sc, dtype=np.float32)
    good = sc > 0.3
    c = np.mean(kp[good], axis=0).astype(np.float32)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), float(angle_deg), 1.0)
    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], dtype=np.float64) @ M.T
    minx, miny = float(corners[:, 0].min()), float(corners[:, 1].min())
    maxx, maxy = float(corners[:, 0].max()), float(corners[:, 1].max())
    M[:, 2] -= np.array([minx, miny])
    Wr, Hr = int(math.ceil(maxx - minx)), int(math.ceil(maxy - miny))
    s = min(1.0, float(max_dim) / max(Wr, Hr))
    if s < 1.0:
        M[:2, :] *= s
        Wr, Hr = max(2, int(round(Wr * s))), max(2, int(round(Hr * s)))
    canvas = cv2.warpAffine(img, M, (Wr, Hr), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    kp2 = kp @ M[:, :2].T + M[:, 2]
    good2 = sc > 0.3
    pts = kp2[good2]
    bbox = np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()], dtype=np.float32)
    person = Person(track_id=track_id, bbox=bbox, keypoints=kp2.astype(np.float32),
                    scores=sc.copy(), last_seen=0.0)
    return canvas, [person]


def yaw_case(photo_path, target_ratio):
    img = cv2.imread(str(photo_path))
    poses = get_poses([Path(photo_path)], use_cache=True)
    dets, _ = poses[Path(photo_path).name]
    ppl = make_people(dets)
    if not ppl:
        return None, None
    p = ppl[0]
    kp = np.asarray(p.keypoints, dtype=np.float32).copy()
    sc = np.asarray(p.scores, dtype=np.float32).copy()
    d = kp[2] - kp[1]
    across = d / max(1e-6, float(np.hypot(d[0], d[1])))
    if across[0] < 0:
        across = -across
    ear_c = 0.5 * (kp[3] + kp[4])
    ear_span = float(np.hypot(*(kp[4] - kp[3])))
    off = float(np.dot(kp[0] - ear_c, across))
    kp[0] = kp[0] + across * (target_ratio * 0.5 * ear_span - off)
    p.keypoints = kp
    p.scores = sc
    return img, [p]


def back_case(photo_path):
    img = cv2.imread(str(photo_path))
    poses = get_poses([Path(photo_path)], use_cache=True)
    dets, _ = poses[Path(photo_path).name]
    ppl = make_people(dets)
    p = ppl[0]
    sc = np.asarray(p.scores, dtype=np.float32).copy()
    sc[0] = min(sc[0], 0.12)
    sc[1] = min(sc[1], 0.15)
    sc[2] = min(sc[2], 0.15)
    sc[3] = max(sc[3], 0.85)
    sc[4] = max(sc[4], 0.85)
    p.scores = sc
    return img, [p]


def pair_close_case(photo_path, track_ids=(301, 302)):
    img = cv2.imread(str(photo_path))
    poses = get_poses([Path(photo_path)], use_cache=True)
    dets, _ = poses[Path(photo_path).name]
    p0 = make_people(dets)[0]
    kp = np.asarray(p0.keypoints, dtype=np.float32)
    sc = np.asarray(p0.scores, dtype=np.float32)
    hw = float(outfit._head_info(kp, sc, p0, 1.0, 1.0)[2])
    shift = -0.85 * hw
    kp_b = kp.copy()
    kp_b[:, 0] += shift
    bb_b = np.asarray(p0.bbox, dtype=np.float32).copy()
    bb_b[[0, 2]] += shift
    a = Person(track_id=track_ids[0], bbox=np.array(p0.bbox, dtype=np.float32),
               keypoints=kp.copy(), scores=sc.copy(), last_seen=0.0)
    b = Person(track_id=track_ids[1], bbox=bb_b, keypoints=kp_b.astype(np.float32),
               scores=sc.copy(), last_seen=0.0)
    return img.copy(), [a, b], abs(shift) / max(hw, 1.0)


def hand_over_face_case(base_photo):
    img = cv2.imread(str(base_photo))
    poses = get_poses([Path(base_photo)], use_cache=True)
    dets, _ = poses[Path(base_photo).name]
    ppl = make_people(dets)
    p = ppl[0]
    kp0 = np.asarray(p.keypoints, dtype=np.float32).copy()
    wx, wy = kp0[10]
    r = 55
    x0, y0, x1, y1 = int(wx - r), int(wy - r), int(wx + r), int(wy + r)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    patch = img[y0:y1, x0:x1]
    ph, pw = patch.shape[:2]
    seg_in = cv2.resize(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB), (256, 256), interpolation=cv2.INTER_AREA)
    prob = recolor._segment_crop(np.ascontiguousarray(seg_in))
    body = cv2.resize(prob[..., 5], (pw, ph), interpolation=cv2.INTER_LINEAR)
    skin = np.clip((body - 0.35) / 0.35, 0, 1)
    ys, xs = np.where(skin > 0.5)
    bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    hs = patch[by0:by1, bx0:bx1]
    ha = (skin[by0:by1, bx0:bx1] * 255).astype(np.uint8)
    nh = 105
    sc_ = nh / max(1, hs.shape[0])
    nw = max(8, int(hs.shape[1] * sc_))
    hs2 = cv2.resize(hs, (nw, nh), interpolation=cv2.INTER_AREA)
    ha2 = cv2.resize(ha, (nw, nh), interpolation=cv2.INTER_AREA)
    fc = 0.5 * (kp0[1] + kp0[2])
    fx, fy = int(fc[0] - nw // 2), int(fc[1] - nh // 2 + 20)
    roi = img[fy:fy + nh, fx:fx + nw].astype(np.float32)
    a = (ha2.astype(np.float32) / 255.0)[..., None]
    syn = img.copy()
    syn[fy:fy + nh, fx:fx + nw] = (hs2.astype(np.float32) * a + roi * (1 - a)).astype(np.uint8)
    p.keypoints = kp0.copy()
    p.keypoints[10] = fc + np.array([0, 10], dtype=np.float32)
    hand_full = np.zeros(img.shape[:2], dtype=np.float32)
    hand_full[fy:fy + nh, fx:fx + nw] = ha2.astype(np.float32) / 255.0
    return syn, [p], hand_full > 0.5


# --------------------------------------------------------------------------- unit checks
def test_characters_and_argparse():
    r = mascot.MascotRenderer(workers=0, dressing=False)
    kp = np.zeros((17, 2), dtype=np.float32)
    sc = np.full(17, 0.9, dtype=np.float32)
    ppl = [Person(track_id=10 + i, bbox=np.array([i * 10, 0, i * 10 + 50, 100], dtype=np.float32),
                  keypoints=kp, scores=sc, last_seen=0.0) for i in range(5)]
    r._assign_characters(ppl)
    chars1 = [p.mascot_char for p in ppl]
    distinct5 = len(set(chars1)) == 5 and all(0 <= c < len(mascot.CHARACTERS) for c in chars1)
    r._assign_characters(ppl)
    persist = [p.mascot_char for p in ppl] == chars1
    p6 = Person(track_id=99, bbox=np.array([500, 0, 550, 100], dtype=np.float32), keypoints=kp,
                scores=sc, last_seen=0.0)
    r._assign_characters(ppl + [p6])
    six_ok = [p.mascot_char for p in ppl] == chars1 and 0 <= p6.mascot_char < len(mascot.CHARACTERS)
    ppl2 = [Person(track_id=200 + i, bbox=np.array([i * 10, 0, i * 10 + 50, 100], dtype=np.float32),
                   keypoints=kp, scores=sc, last_seen=0.0) for i in range(2)]
    r._assign_characters(ppl2)
    distinct2 = ppl2[0].mascot_char != ppl2[1].mascot_char
    r.close()
    anchors = json.loads((ROOT / "assets" / "anchors.json").read_text(encoding="utf-8"))
    assets_ok = len(mascot.CHARACTERS) >= 4
    for ch in mascot.CHARACTERS:
        for v in mascot.VIEWS:
            pth = ROOT / "assets" / f"mascot_{ch}_{v}.png"
            im = cv2.imread(str(pth), cv2.IMREAD_UNCHANGED)
            an = anchors.get(f"mascot_{ch}_{v}.png", {}).get("anchors", {})
            ok = (im is not None and im.shape == (768, 768, 4) and
                  all(k in an for k in ("eye_line", "chin_point", "neck_width", "crown", "face_width")))
            assets_ok = assets_ok and ok
        c_asset = mascot._collar_asset(ch)
        assets_ok = assets_ok and c_asset is not None and int((c_asset[..., 3] > 40).sum()) > 500
    old_argv = list(sys.argv)
    try:
        sys.argv = ["main.py", "--source", "x", "--style", "mascot", "--debug-stderr"]
        a1 = live_main.parse_args()
        sys.argv = ["main.py", "--source", "x", "--style", "mascot+recolor", "--no-frame", "--debug-stderr"]
        a2 = live_main.parse_args()
        sys.argv = ["main.py", "--source", "x", "--debug-stderr"]
        a0 = live_main.parse_args()
        sys.argv = ["main.py", "--source", "x", "--style", "mascot", "--no-suit", "--debug-stderr"]
        a3 = live_main.parse_args()
    finally:
        sys.argv = old_argv
    args_ok = (a1.style == "mascot" and not a1.no_frame and not a1.no_suit
               and a2.style == "mascot+recolor" and a2.no_frame
               and a0.style == "recolor" and a0.max_people == 6
               and a3.style == "mascot" and a3.no_suit)
    ok = distinct5 and persist and six_ok and distinct2 and assets_ok and args_ok
    return ok, {"distinct5": distinct5, "persist": persist, "six_ok": six_ok, "distinct2": distinct2,
                "assets_anchors_collars": assets_ok, "argparse": args_ok}


def test_tag_and_dressing(suite, img_path):
    img = cv2.imread(str(img_path))
    poses = get_poses([Path(img_path)], use_cache=True)
    dets, _ = poses[Path(img_path).name]
    ppl = make_people(dets)
    if not ppl:
        return False, {}
    out, fp = suite.render_mascot(img, ppl, dressing=False)
    p = fp[0]
    prof = getattr(p, "mascot_prof", {})
    tag = (prof.get("debug") or {}).get("tag")
    if tag is None:
        return False, {"tag": None}
    p.name = "Guest"
    before = out.copy()
    outfit.name_tag(out, p, "Guest", scale=1.0)
    changed = np.any(out != before, axis=2)
    ys, xs = np.where(changed)
    H, W = out.shape[:2]
    cx, top_y, hw = tag
    above = bool(len(ys) and ys.max() <= top_y + 4)
    near_x = bool(len(xs) and abs(0.5 * (xs.min() + xs.max()) - cx) < max(20.0, 0.5 * W))
    tag_ok = bool(changed.sum() > 150 and above and near_x)
    out_on, _ = suite.render_mascot(img, ppl, dressing=True)
    top_h = max(40, int(img.shape[0] * 0.10))
    diff_on = np.any(out_on[:top_h] != img[:top_h], axis=2)
    diff_off = np.any(out[:top_h] != img[:top_h], axis=2)
    dress_ok = int(diff_on.sum()) > 5000 and int(diff_off.sum()) < 0.15 * int(diff_on.sum()) + 200
    return bool(tag_ok and dress_ok), {"tag_ok": tag_ok, "tag_above_px": int(top_y - (ys.max() if len(ys) else 0)),
                                        "dress_on_px": int(diff_on.sum()), "off_top_px": int(diff_off.sum()),
                                        "dress_ok": dress_ok}


def test_temporal_jitter(img_path, frames=30):
    img = cv2.imread(str(img_path))
    poses = get_poses([Path(img_path)], use_cache=True)
    dets, _ = poses[Path(img_path).name]
    base_people = make_people(dets)
    if not base_people:
        return False, {}
    kp0 = np.asarray(base_people[0].keypoints, dtype=np.float32)
    sc0 = np.asarray(base_people[0].scores, dtype=np.float32)
    bb0 = np.asarray(base_people[0].bbox, dtype=np.float32)
    tr = Tracker()
    mr = mascot.MascotRenderer(workers=0, dressing=False, suit=False)
    rng = np.random.default_rng(4242)
    H, W = img.shape[:2]
    sizes, cxs, cys, dxs, dys, chars = [], [], [], [], [], []
    warm = 4
    now = 0.0
    for fi in range(warm + frames):
        dx, dy = int(rng.integers(-3, 4)), int(rng.integers(-3, 4))
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        frame = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        frame = np.clip(frame.astype(np.float32) + rng.normal(0, 2.0, frame.shape), 0, 255).astype(np.uint8)
        kp = kp0 + np.array([dx, dy], dtype=np.float32) + rng.uniform(-2.0, 2.0, kp0.shape).astype(np.float32)
        sc = sc0.copy()
        bb = bb0 + np.array([dx, dy, dx, dy], dtype=np.float32)
        tracks = tr.update([(bb, kp, sc)], now)
        mr.draw_frame(frame, tracks, scale=1.0, now=now, dressing=False, suit=False)
        now += 0.05
        if fi >= warm:
            p = tracks[0]
            prof = getattr(p, "mascot_prof", {})
            if not prof:
                continue
            sizes.append(float(prof["face_w_px"]))
            cxs.append(float(prof["center"][0]))
            cys.append(float(prof["center"][1]))
            dxs.append(cxs[-1] - dx)
            dys.append(cys[-1] - dy)
            chars.append(prof.get("char"))
    mr.close()
    sizes = np.asarray(sizes, dtype=np.float64)
    if len(sizes) < 10:
        return False, {"n": len(sizes)}
    cv_size = float(sizes.std() / max(1e-6, sizes.mean()) * 100.0)
    px = np.asarray(cxs) - np.mean(cxs)
    py = np.asarray(cys) - np.mean(cys)
    pos_std = float(math.sqrt(float(np.mean(px * px + py * py))))
    pos_p95 = float(np.percentile(np.hypot(px, py), 95))
    same_char = len(set(chars)) == 1
    ok = cv_size < 5.0 and pos_p95 < 8.0 and same_char
    return ok, {"n": len(sizes), "size_cv_pct": cv_size, "pos_std_px": pos_std,
                "pos_p95_px": pos_p95, "same_char": same_char, "char": chars[0]}


def test_motion_lag_roll(img_path):
    """Linear translation -> reported head centre follows with low lag; a real
    eye-line roll tilt produces a matching mascot roll."""
    img = cv2.imread(str(img_path))
    poses = get_poses([Path(img_path)], use_cache=True)
    dets, _ = poses[Path(img_path).name]
    ppl0 = make_people(dets)
    if not ppl0:
        return False, {"reason": "no person"}
    p0 = ppl0[0]
    kp0 = np.asarray(p0.keypoints, dtype=np.float64)
    sc0 = np.asarray(p0.scores, dtype=np.float64)
    bb0 = np.asarray(p0.bbox, dtype=np.float64)
    H, W = img.shape[:2]
    mr = mascot.MascotRenderer(workers=0, dressing=False, suit=False)
    tr = Tracker()
    step = 4.0
    lags = []
    cx_base = None
    dx_base = 0.0
    for fi in range(26):
        dx = step * fi
        M = np.float32([[1, 0, dx], [0, 1, 0]])
        frame = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        bb = (bb0 + np.array([dx, 0, dx, 0])).astype(np.float32)
        kp = (kp0 + np.array([dx, 0])).astype(np.float32)
        tracks = tr.update([(bb, kp, sc0.astype(np.float32))], fi * 0.05)
        mr.draw_frame(frame, tracks, scale=1.0, now=fi * 0.05, dressing=False, suit=False)
        p = tracks[0]
        if fi == 12:
            cx_base = float(p.mascot_prof["center"][0])
            dx_base = dx
        if fi >= 16 and cx_base is not None:
            cx = float(p.mascot_prof["center"][0])
            lags.append((dx - dx_base) - (cx - cx_base))
    flag_track = getattr(mr, "_frame_R_key", None)
    mr.close()
    # roll test: tilt the eye line keypoints by ~10 deg on a fresh person
    p_a = make_people(dets)[0]
    mr2 = mascot.MascotRenderer(workers=0, dressing=False, suit=False)
    f_a = img.copy()
    mr2.draw_frame(f_a, [p_a], scale=1.0, now=1.0, dressing=False, suit=False)
    roll0 = float(p_a.mascot_prof.get("roll_deg", 0.0))
    mr2.close()
    p_b = make_people(dets)[0]
    kp = np.asarray(p_b.keypoints, dtype=np.float32).copy()
    sc = np.asarray(p_b.scores, dtype=np.float32).copy()
    eye_c = 0.5 * (kp[1] + kp[2])
    d = kp[2] - kp[1]
    half = 0.5 * float(np.hypot(d[0], d[1]))
    ang = math.radians(11.0)
    ax = d / max(1e-6, float(np.hypot(d[0], d[1])))
    perp = np.array([-ax[1], ax[0]], dtype=np.float32)
    kp[1] = eye_c - ax * half + perp * half * math.tan(ang)
    kp[2] = eye_c + ax * half - perp * half * math.tan(ang)
    p_b.keypoints = kp
    p_b.scores = sc
    mr3 = mascot.MascotRenderer(workers=0, dressing=False, suit=False)
    f_b = img.copy()
    mr3.draw_frame(f_b, [p_b], scale=1.0, now=1.0, dressing=False, suit=False)
    roll1 = float(p_b.mascot_prof.get("roll_deg", 0.0))
    mr3.close()
    droll = ((roll1 - roll0 + 180.0) % 360.0) - 180.0
    lag_med = float(np.median(np.abs(lags))) if lags else 999.0
    lag_p95 = float(np.percentile(np.abs(lags), 95)) if lags else 999.0
    ok = bool(lags and lag_med <= 0.6 * step and lag_p95 <= 1.5 * step and abs(abs(droll) - 11.0) <= 4.0)
    return ok, {"lag_med_px": lag_med, "lag_p95_px": lag_p95, "step_px": step,
                "roll0": roll0, "roll1": roll1, "droll": droll}


def test_no_suit_toggle(suite, img_path):
    img = cv2.imread(str(img_path))
    poses = get_poses([Path(img_path)], use_cache=True)
    dets, _ = poses[Path(img_path).name]
    ppl = make_people(dets)
    if not ppl:
        return False, {}
    out_ns, fp_ns = suite.render_mascot(img, ppl, dressing=False, suit=False)
    prof = getattr(fp_ns[0], "mascot_prof", {}) or {}
    debug = prof.get("debug") or {}
    alpha = _field_mask(debug.get("alpha_mask"), img.shape[0], img.shape[1])
    collar = _field_mask((debug.get("worn") or {}).get("collar_mask"), img.shape[0], img.shape[1])
    allowed = cv2.dilate((alpha | collar).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    changed = np.any(out_ns != img, axis=2)
    diff_ns = out_ns.astype(np.int16) - img.astype(np.int16)
    darken_only = (diff_ns.max(axis=2) <= 3) & (diff_ns.min(axis=2) < 0)
    # body stays real clothes: no hue/colour change outside head/collar/shadow
    outside = int((changed & ~allowed & ~darken_only).sum())
    # compare with suit-on render: suit changes the torso clothes region
    out_s, fp_s = suite.render_mascot(img, ppl, dressing=False, suit=True)
    changed_s = np.any(out_s != img, axis=2)
    torso_ok = int((changed_s & ~allowed).sum()) > int((changed & ~allowed).sum()) + 300
    rs = getattr(fp_s[0], "recolor_state", None)
    dbg = getattr(rs, "debug", None) if rs is not None else None
    suit_drawn = bool(isinstance(dbg, dict) and dbg.get("changed_mask") is not None and int(dbg["changed_mask"][2].sum()) > 50)
    ok = bool(outside <= max(60, 0.002 * changed.sum() + 20) and torso_ok and suit_drawn)
    return ok, {"ns_outside_px": outside, "changed_ns": int(changed.sum()),
                "changed_suit_outside": int((changed_s & ~allowed).sum()), "suit_drawn": suit_drawn}


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-previews", action="store_true")
    ap.add_argument("--skip-cctv", action="store_true")
    ap.add_argument("--skip-temporal", action="store_true")
    ap.add_argument("--debug-stderr", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    only = [s.strip() for s in args.only.split(",") if s.strip()] or None
    t_start = time.perf_counter()
    suite = Suite()
    body = make_pose("balanced")
    lines = []
    contact_items = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    header = ("name                             kind       det  uncov%  nohead gap collarP  suitSp% cross skin  "
              "ratio  spread  light  view         char         extra")
    log(header)
    rows = []

    def record(name, kind, img, people, out, extra="", preview=True, baseline=None, cctv=False):
        H, W = img.shape[:2]
        union = mascot_union_mask(people, H, W)
        pms = []
        for p in people:
            m = person_metrics(img, p, cov_union=union)
            if m is not None:
                pms.append(m)
        if not pms:
            uncov = 0.0; nohead = len(people); gaps = 0; collars = 0; ratio = float("nan")
            spread = 1.0; light_ok = True; views = ""; chars = ""; vis = 0
            spill = {"total_px": 0, "own_out": 0, "cross": 0, "skin": 0}
            occl = 0
        else:
            uncov = max(m["uncov"] for m in pms)
            nohead = sum(1 for m in pms if m["no_head"])
            gaps = sum(max(0, m["gap"]) for m in pms)
            collars = sum(1 for m in pms if ((m["debug"].get("worn") or {}).get("collar_px", 0) > 30))
            ratios = [m["height_ratio"] for m in pms if np.isfinite(m["height_ratio"]) and m["height_ratio"] > 0]
            ratio = float(np.median(ratios)) if ratios else float("nan")
            spread = float(max(ratios) / min(ratios)) if len(ratios) >= 2 else 1.0
            light_ok = all(m["light_ok"] for m in pms)
            views = "/".join(m["view"] for m in pms)
            chars = "+".join(m["char"] for m in pms)
            vis = min(m["visible_px"] for m in pms)
            spill = suit_spill_metrics(img, people)
            occl = sum(m["occluded_px"] for m in pms)
        spill_pct = 0.0
        if spill["total_px"] > 0:
            spill_pct = 100.0 * spill["own_out"] / spill["total_px"]
        line = (f"{name:32s} {kind:9s} {len(people):3d} {100*uncov:7.2f} {nohead:6d} {gaps:4d} {collars:4d}/{len(pms):<2d} "
                f"{spill_pct:6.2f} {spill['cross']:5d} {spill['skin']:4d} {ratio:6.2f} {spread:6.2f} "
                f"{'Y' if light_ok else 'N':5s}  {views[:13]:13s} {chars[:12]:12s} {extra}")
        log(line)
        rows.append({"name": name, "kind": kind, "det": len(people), "uncov": uncov, "nohead": nohead,
                     "gap": gaps, "collars": collars, "ratio": ratio, "spread": spread,
                     "light_ok": light_ok, "views": views, "char": chars,
                     "spill": spill, "spill_pct": spill_pct, "occl": occl,
                     "pms": pms, "visible_px": vis, "has_suit_state": bool(spill["changed_px"] if False else spill["total_px"] > 0)})
        strip = None
        if (not args.skip_previews) and preview:
            strip = worn_strip(img, baseline, out, height=480)
            out_name = f"worn_cctv_{name}.png" if cctv else f"worn_{name}.png"
            cv2.imwrite(str(PREVIEW / out_name), strip)
            contact_items.append((name, strip))
        return strip

    # ---- 1) testimg stills
    images = load_test_images(only) if not only else [p for p in load_test_images(None) if p.stem in only]
    poses = get_poses(images, use_cache=True)
    for pth in images:
        img = cv2.imread(str(pth))
        dets, _ = poses[pth.name]
        people = make_people(dets)
        out, mp = suite.render_mascot(img, people, dressing=False, suit=True)
        # combo render (mascot+recolor) for coverage/state/preview
        cout, cp = suite.render_combo(img, people)
        base = PREVIEW / "round6_panel" / f"{pth.stem}.png"
        record(pth.stem, "img", img, mp, out, preview=True, baseline=base)
        # combo spill check recorded as extra row? keep separate assertion summary
        rows[-1]["combo_spill"] = suit_spill_metrics(img, cp)

    # ---- 2) synthetic cases
    yaw_photo = ROOT / "testimg" / "holding_phone_white_blouse.jpg"
    yaw_specs = [("front", 0.10, "front"), ("blend_r", 0.42, "front+r34"), ("r34", 0.80, "r34"),
                 ("l34", -0.80, "l34"), ("profile_r", 1.35, "r34"), ("profile_l", -1.35, "l34")]
    yaw_panels = []
    yaw_ok = True
    for cname, ratio, expect in yaw_specs:
        img_y, ppl_y = yaw_case(yaw_photo, ratio)
        if img_y is None:
            continue
        mout, mp = suite.render_mascot(img_y, ppl_y, dressing=False)
        prof = mp[0].mascot_prof
        got = prof.get("view", "")
        ok_v = (got == expect)
        if expect == "front+r34":
            ok_v = (len(prof.get("debug", {}).get("views", [])) == 2 and got == expect)
        yaw_ok = yaw_ok and ok_v
        rows.append({"name": f"yaw_{cname}", "kind": "yaw", "uncov": 0.0, "ok": ok_v})
        log(f"YAW {cname:10s}: yaw={prof.get('yaw', 0.0):6.1f} view={got:12s} expected={expect:12s} "
            f"char={prof.get('char')} {'PASS' if ok_v else 'FAIL'}")
        if not args.skip_previews:
            p = cv2.resize(mout, (480, int(480 * mout.shape[0] / mout.shape[1])), interpolation=cv2.INTER_AREA)
            yaw_panels.append(add_label(p, f"{cname} yaw={prof.get('yaw', 0.0):.0f} {got}"))
    img_b, ppl_b = back_case(yaw_photo)
    mout_b, mp_b = suite.render_mascot(img_b, ppl_b, dressing=False)
    prof_b = mp_b[0].mascot_prof
    back_ok = prof_b.get("view") == "back" and bool(prof_b.get("back"))
    log(f"YAW back      : view={prof_b.get('view')} back={prof_b.get('back')} -> {'PASS' if back_ok else 'FAIL'}")
    rows.append({"name": "yaw_back", "kind": "yaw", "ok": back_ok})
    if not args.skip_previews:
        p = cv2.resize(mout_b, (480, int(480 * mout_b.shape[0] / mout_b.shape[1])), interpolation=cv2.INTER_AREA)
        yaw_panels.append(add_label(p, f"back {prof_b.get('view')}"))
    if (not args.skip_previews) and yaw_panels:
        cols = 4
        ch = max(p.shape[0] for p in yaw_panels)
        cw = max(p.shape[1] for p in yaw_panels)
        nrows = int(math.ceil(len(yaw_panels) / cols))
        sheet = np.full((nrows * ch, cols * cw, 3), (20, 22, 28), dtype=np.uint8)
        for i, p in enumerate(yaw_panels):
            r_, c_ = i // cols, i % cols
            sheet[r_ * ch:r_ * ch + p.shape[0], c_ * cw:c_ * cw + p.shape[1]] = p
        cv2.imwrite(str(PREVIEW / "mascot_yaw_cases.png"), sheet)

    for cname, photo, angle in (("synth_lying90", "standing_woman_dark.jpg", 90.0),
                                ("synth_reclining45", "seated_laptop_front34.jpg", -40.0)):
        simg, sp = rotated_case(ROOT / "testimg" / photo, angle)
        if simg is None:
            continue
        mout, mp = suite.render_mascot(simg, sp, dressing=False)
        cout, _cp = suite.render_combo(simg, sp)
        base = PREVIEW / "round6_panel" / f"{cname}.png"
        record(cname, "synth", simg, mp, mout, extra=f"angle={angle}", baseline=base)

    simg, sp, sep_hw = pair_close_case(ROOT / "testimg" / "standing_woman_dark.jpg")
    mout, mp = suite.render_mascot(simg, sp, dressing=False)
    cout_p, _cpp = suite.render_combo(simg, sp)
    chars_pair = [p.mascot_prof.get("char") for p in mp]
    both_drawn = all((p.mascot_prof.get("debug", {}).get("alpha_roi") is not None) for p in mp)
    pair_ok = bool(both_drawn and len(set(chars_pair)) == 2)
    base = PREVIEW / "round6_panel" / "pair_close_heads.png"
    st = record("pair_close_heads", "synth", simg, mp, mout,
                extra=f"sep={sep_hw:.2f}hw chars={chars_pair} {'PASS' if pair_ok else 'FAIL'}", baseline=base)
    occ_pair = rows[-1]["occl"]

    simg, sp, hand_mask = hand_over_face_case(yaw_photo)
    mout, mp = suite.render_mascot(simg, sp, dressing=False)
    cout_h, _cph = suite.render_combo(simg, sp)
    prof = mp[0].mascot_prof if mp else {}
    hand_ok = False
    restored_frac = 0.0
    mean_diff = float("nan")
    if hand_mask is not None and bool(hand_mask.any()) and mout is not None:
        diff = np.abs(mout.astype(np.int16) - simg.astype(np.int16)).max(axis=2)
        restored_frac = float((diff[hand_mask] <= 12).mean())
        mean_diff = float(np.abs(mout.astype(np.float32) - simg.astype(np.float32))[hand_mask].mean())
        hand_ok = bool(prof.get("hand_px", 0) > 200 and restored_frac >= 0.80)
    base = PREVIEW / "round6_panel" / "hand_over_face.png"
    record("hand_over_face", "synth", simg, mp, mout,
           extra=f"restored={100*restored_frac:.0f}% meanDiff={mean_diff:.1f} {'PASS' if hand_ok else 'FAIL'}",
           baseline=base)

    # leaning / bending real photo + back view + hood are part of the stills; add explicit rows aliases
    # (seated_laptop_front34 leans/bends, standing_man_hoodie is back+hood, reclining_couch leans).

    # ---- 3) multi-person wide-room frames (live pose detections)
    gt_path = ROOT / "testimg" / "r5" / "gt.json"
    multi_rows = []
    if gt_path.exists() and (not only):
        class Dummy:
            def draw_frame(self, *a, **k):
                return {"seg_ms": 0.0, "seg_n": 0, "recolor_ms": 0.0}

        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        for fn in gt:
            saved = cv2.imread(str(ROOT / "testimg" / "r5" / fn))
            raw = cv2.flip(saved, 1)
            proc = live_main.LivePipeline(
                body, Tracker(), style="recolor", recolor_mod=Dummy(), mode="main",
                display_width=1280, mirror=True, rotate=0, max_people=DEFAULT_MAX_PEOPLE)
            info = None
            for fi in range(3):
                tnow = 20.0 + 0.05 * fi
                _d, info = proc.process_frame(raw, tnow, t_cap=tnow)
            people = info["people"]
            if not people:
                continue
            mout, mp = suite.render_mascot(saved, people, dressing=False)
            cout, _cp = suite.render_combo(saved, people)
            chars_m = [p.mascot_prof.get("char") for p in mp]
            n_dist = len(set(chars_m))
            distinct = n_dist == min(len(mp), len(mascot.CHARACTERS))
            base = PREVIEW / "round6_panel" / f"{Path(fn).stem}.png"
            record(Path(fn).stem, "multi", saved, mp, mout,
                   extra=f"distinct={n_dist}/{len(mp)} ok={distinct} found={len(people)}/{len(gt[fn]['gt_boxes'])}",
                   baseline=base)
            rows[-1]["multi_ok"] = distinct
            rows[-1]["combo_spill"] = suit_spill_metrics(saved, _cp)
            multi_rows.append(rows[-1])
            # desk spill specific check for 6p
            if "6p" in fn:
                H, W = saved.shape[:2]
                # foreground desk/counter region below the centre people's table edge
                desk_zone = np.zeros((H, W), bool)
                desk_zone[555:700, 410:900] = True
                suit_ch = np.zeros((H, W), bool)
                for p in mp:
                    rs = getattr(p, "recolor_state", None)
                    dbg = getattr(rs, "debug", None) if rs is not None else None
                    if isinstance(dbg, dict) and "changed_mask" in dbg:
                        suit_ch |= _field_mask(dbg["changed_mask"], H, W)
                desk_px = int((suit_ch & desk_zone).sum())
                tot_px = max(1, int(suit_ch.sum()))
                rows[-1]["desk_spill_px"] = desk_px
                rows[-1]["desk_spill_pct"] = 100.0 * desk_px / tot_px
                log(f"MULTI {fn}: size spread={rows[-1]['spread']:.2f} desk_spill_px={desk_px} "
                    f"({100*desk_px/tot_px:.2f}%) cross={rows[-1]['spill']['cross']} "
                    f"skin={rows[-1]['spill']['skin']}")

    # ---- 4) testimg/cctv variants
    if not args.skip_cctv:
        class Dummy:
            def draw_frame(self, *a, **k):
                return {"seg_ms": 0.0, "seg_n": 0, "recolor_ms": 0.0}

        cctv_paths = list_cctv(only=only) if only else list_cctv()
        for idx, pth in enumerate(cctv_paths):
            name, variant = parse_cctv_name(pth)
            saved = cv2.imread(str(pth))
            raw = cv2.flip(saved, 1)
            proc = live_main.LivePipeline(
                body, Tracker(), style="recolor", recolor_mod=Dummy(), mode="main",
                display_width=1280, mirror=True, rotate=0, max_people=DEFAULT_MAX_PEOPLE)
            tnow = 30.0
            _d, info = proc.process_frame(raw, tnow, t_cap=tnow)
            ppl = info["people"]
            if not ppl:
                log(f"{name + ' ' + variant:32s} {'cctv':9s} {0:3d}  (no pose detection; unchanged)")
                rows.append({"name": name, "kind": "cctv", "det": 0, "uncov": 0.0, "ratio": float("nan")})
                continue
            mout, mp = suite.render_mascot(saved, ppl, dressing=False)
            cout, _cp = suite.render_combo(saved, ppl)
            tag = f"{name} {variant}"
            base = PREVIEW / "round6_cctv_panel" / f"{name}_{variant}.png"
            record(f"{tag}", "cctv", saved, mp, mout, extra=f"variant={variant}", preview=False, baseline=base, cctv=True)
            if not args.skip_previews and (variant.startswith("v2") or idx < 4):
                # also add to contact sheet
                strip = worn_strip(saved, base, mout, height=360)
                contact_items.append((f"{name} {variant}", strip))
                cv2.imwrite(str(PREVIEW / f"worn_cctv_{name}_{variant}.png"), strip)
            elif not args.skip_previews:
                strip = worn_strip(saved, base, mout, height=360)
                cv2.imwrite(str(PREVIEW / f"worn_cctv_{name}_{variant}.png"), strip)

    # ---- 5) unit checks
    chars_ok, chars_info = test_characters_and_argparse()
    tag_ok, tag_info = test_tag_and_dressing(suite, ROOT / "testimg" / "standing_woman_dark.jpg")
    if not args.skip_temporal:
        temp_ok, temp_info = test_temporal_jitter(ROOT / "testimg" / "standing_woman_dark.jpg")
        motion_ok, motion_info = test_motion_lag_roll(ROOT / "testimg" / "standing_woman_dark.jpg")
    else:
        temp_ok, temp_info = True, {"skipped": True}
        motion_ok, motion_info = True, {"skipped": True}
    nosuit_ok, nosuit_info = test_no_suit_toggle(suite, ROOT / "testimg" / "standing_woman_dark.jpg")
    log(f"unit characters/args: {chars_info} -> {'PASS' if chars_ok else 'FAIL'}")
    log(f"unit tag/dressing: {tag_info} -> {'PASS' if tag_ok else 'FAIL'}")
    log(f"unit temporal: {temp_info} -> {'PASS' if temp_ok else 'FAIL'}")
    log(f"unit motion: {motion_info} -> {'PASS' if motion_ok else 'FAIL'}")
    log(f"unit no-suit: {nosuit_info} -> {'PASS' if nosuit_ok else 'FAIL'}")

    # ---- summary / assertions
    static_rows = [r for r in rows if r["kind"] in ("img", "cctv", "synth", "multi") and "uncov" in r]
    max_unc = max((r["uncov"] for r in static_rows), default=0.0)
    nohead_total = sum(r.get("nohead", 0) for r in static_rows)
    gap_total = sum(r.get("gap", 0) for r in static_rows)
    collar_missing = sum(max(0, r["det"] - r.get("collars", 0)) for r in static_rows)
    max_spill = max((r.get("spill_pct", 0.0) for r in static_rows), default=0.0)
    cross_total = sum((r.get("spill") or {}).get("cross", 0) for r in static_rows)
    skin_total = sum((r.get("spill") or {}).get("skin", 0) for r in static_rows)
    combo_cross = sum((r.get("combo_spill") or {}).get("cross", 0) for r in rows if r.get("combo_spill"))
    combo_skin = sum((r.get("combo_spill") or {}).get("skin", 0) for r in rows if r.get("combo_spill"))
    combo_spill = max((0.0 if (r.get("combo_spill") or {}).get("total_px", 0) == 0 else
                       100.0 * r["combo_spill"]["own_out"] / r["combo_spill"]["total_px"])
                      for r in rows if r.get("combo_spill"))
    multi_spread = [r["spread"] for r in rows if r["kind"] == "multi" and r.get("det", 0) >= 2]
    pair_spread = [r["spread"] for r in rows if r["name"] == "pair_close_heads"]
    spreads = multi_spread + pair_spread
    max_spread = max(spreads) if spreads else 1.0
    light_fail = sum(1 for r in static_rows for m in r.get("pms", []) if not m.get("light_ok", True))
    light_n = sum(len(r.get("pms", [])) for r in static_rows)
    ratios = [m["ratio"] for r in static_rows for m in r.get("pms", []) if np.isfinite(m.get("ratio", float("nan")))]
    med_ratio = float(np.median(ratios)) if ratios else float("nan")
    desk_rows = [r for r in rows if "desk_spill_px" in r]
    desk_spill = desk_rows[0]["desk_spill_px"] if desk_rows else 0
    unc_ok = max_unc < 0.01
    nohead_ok = nohead_total == 0
    gap_ok = gap_total == 0
    collar_ok = collar_missing == 0
    spill_ok = max_spill < 2.0 and combo_spill < 2.0 and cross_total == 0 and skin_total == 0 and combo_cross == 0 and combo_skin == 0 and desk_spill == 0
    spread_ok = max_spread <= 1.20
    light_ok_all = light_fail == 0
    occ_ok = occ_pair > 0
    summary = [
        "",
        f"Coverage: max uncovered real hair/face pixels = {100*max_unc:.2f}% (< 1% {'PASS' if unc_ok else 'FAIL'}), rows={len(static_rows)}",
        f"No head drawn for detected person: {nohead_total} (must be 0 {'PASS' if nohead_ok else 'FAIL'})",
        f"Collar gap pixels: {gap_total} (must be 0 {'PASS' if gap_ok else 'FAIL'}); persons without collar piece: {collar_missing} ({'PASS' if collar_ok else 'FAIL'})",
        f"Suit spill outside own clothes mask: mascot max={max_spill:.2f}% (<2%), combo max={combo_spill:.2f}% (<2%); "
        f"cross-person spill mascot={cross_total} combo={combo_cross} (must be 0); skin/face recoloured mascot={skin_total} combo={combo_skin} (must be 0); "
        f"6p desk spill px={desk_spill} ({'PASS' if spill_ok else 'FAIL'})",
        f"Size consistency mascot height / torso length: frame spread max={max_spread:.2f} (<1.20 = <20% {'PASS' if spread_ok else 'FAIL'}) "
        f"[{', '.join(f'{s:.2f}' for s in spreads)}]; eye-line width/hw median={med_ratio:.2f}",
        f"Lighting match (mean L, a/b gap vs local scene ring): {light_n - light_fail}/{light_n} persons improved & readable ({'PASS' if light_ok_all else 'FAIL'})",
        f"Occlusion: hand over face restored on top: {'PASS' if hand_ok else 'FAIL'} (restored={100*restored_frac:.0f}%, hand_px={prof.get('hand_px', 0)}); "
        f"back head clipped by front person px={occ_pair} ({'PASS' if occ_ok else 'FAIL'})",
        f"Synthetic yaw view selection: {'PASS' if (yaw_ok and back_ok) else 'FAIL'}; two close heads distinct: {'PASS' if pair_ok else 'FAIL'}",
        f"Temporal jitter (30 frames): size CV={temp_info.get('size_cv_pct', float('nan')):.2f}% (<5%), "
        f"pos p95={temp_info.get('pos_p95_px', float('nan')):.2f} px -> {'PASS' if temp_ok else 'FAIL'}",
        f"Unit checks: characters/args={'PASS' if chars_ok else 'FAIL'} tag/dressing={'PASS' if tag_ok else 'FAIL'} "
        f"temporal={'PASS' if temp_ok else 'FAIL'} motion={'PASS' if motion_ok else 'FAIL'} no-suit={'PASS' if nosuit_ok else 'FAIL'}",
    ]
    all_ok = (unc_ok and nohead_ok and gap_ok and collar_ok and spill_ok and spread_ok and light_ok_all
              and hand_ok and occ_ok and (yaw_ok and back_ok) and pair_ok and temp_ok and motion_ok
              and chars_ok and tag_ok and nosuit_ok)
    summary.append(f"OVERALL: {'ALL PASS' if all_ok else 'FAIL'}")
    for s in summary:
        log(s)
    (PREVIEW / "worn_table.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (PREVIEW / "mascot_table.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if not args.skip_previews and contact_items:
        make_contact(contact_items, PREVIEW / "worn_contact.png")
        make_contact(contact_items, PREVIEW / "mascot_contact.png")
    suite.close()
    try:
        recolor._close_segmenter()
    except Exception:
        pass
    print(f"done in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
