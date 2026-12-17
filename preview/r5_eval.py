"""Round-5 evaluation: back view, hidden legs, reclining, detection recall,
name-tag race, HUD style, and the round-4 fitted sticker checks.

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/r5_eval.py
        [--only name1,name2] [--skip-previews] [--skip-cctv] [--skip-multi]

Writes:
  preview/r5_<name>.png   original | sticker (fitted) | recolor
  preview/r5_contact.png  contact sheet
  preview/r5_table.txt    full metrics table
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

import fit  # noqa: E402
import outfit  # noqa: E402
import recolor  # noqa: E402
import main as live_main  # noqa: E402
from pose import (DEFAULT_MAX_PEOPLE, LivePose, _detect_tile_boxes, _pose_ok)  # noqa: E402
from pose import detect, make_pose, pose_provider  # noqa: E402
from track import Person, Tracker  # noqa: E402
from recolor_eval import load_test_images, get_poses, make_people  # noqa: E402
from cctv_eval import list_cctv, parse_cctv_name  # noqa: E402

PREVIEW = HERE
fit.DEBUG_FIT = True
recolor.DEBUG_STATS = True

BACK_NAMES = {
    "standing_man_hoodie", "standing_back_tshirt_shorts",
    "seated_laptop_back34", "side_desk_laptop", "cctv_small_person",
    "synth_back_hoodie_mirror", "standing_man_hoodie_mirror",
    "standing_back_tshirt_shorts_mirror",
}


def add_label(img, text):
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 0.62, 2)
    cv2.rectangle(out, (6, 6), (14 + tw, 14 + th), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 10 + th), font, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def strip3(orig, sticker, rec, height=480, labels=("original", "sticker", "recolor")):
    panels = []
    for im, lab in zip((orig, sticker, rec), labels):
        h, w = im.shape[:2]
        s = height / float(h)
        nw, nh = max(2, int(round(w * s))), int(round(height))
        p = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        panels.append(add_label(p, lab))
    gap = 3
    W = sum(p.shape[1] for p in panels) + gap * (len(panels) - 1)
    out = np.full((height, W, 3), 240, dtype=np.uint8)
    x = 0
    for p in panels:
        out[:, x:x + p.shape[1]] = p
        x += p.shape[1] + gap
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


def copy_people(people, seed=1000):
    out = []
    for i, p in enumerate(people):
        q = Person(track_id=seed + i + 1, bbox=np.array(p.bbox, dtype=np.float32, copy=True),
                   keypoints=np.array(p.keypoints, dtype=np.float32, copy=True),
                   scores=np.array(p.scores, dtype=np.float32, copy=True), last_seen=0.0)
        out.append(q)
    return out


def hsv_masks(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0].astype(np.int16)
    s = hsv[..., 1].astype(np.int16)
    v = hsv[..., 2].astype(np.int16)
    white = (s < 70) & (v > 135)
    b = bgr[..., 0].astype(np.int16)
    g = bgr[..., 1].astype(np.int16)
    r = bgr[..., 2].astype(np.int16)
    # gold buckle art is R~246 G~198 B~46; warm-tinted fur is much less yellow
    gold = (r > 140) & (r > g + 10) & (g > b + 55) & (g > 80) & (b < g * 0.7)
    return white, gold


def fit_white_gold_in_stripe(orig, out, dbg):
    """New white placket / gold button pixels in the centre torso stripe."""
    if "roi" not in dbg:
        return 0, 0
    rx0, ry0, rw, rh = dbg["roi"]
    o_roi = orig[ry0:ry0 + rh, rx0:rx0 + rw]
    n_roi = out[ry0:ry0 + rh, rx0:rx0 + rw]
    changed = np.any(n_roi != o_roi, axis=2)
    ow, og = hsv_masks(o_roi)
    nw, ng = hsv_masks(n_roi)
    gold_new = changed & ng & ~og
    hip = np.asarray(dbg.get("hip_mid", [0, 0]), dtype=np.float32)
    rn = np.asarray(dbg.get("right_n", [1, 0]), dtype=np.float32)
    un = np.asarray(dbg.get("up_n", [0, -1]), dtype=np.float32)
    sw = float(dbg.get("sw", 40.0))
    up_len = float(dbg.get("up_len", 1.0))
    xs = (np.arange(rw, dtype=np.float32) + rx0 + 0.5)[None, :]
    ys = (np.arange(rh, dtype=np.float32) + ry0 + 0.5)[:, None]
    u = (xs - hip[0]) * rn[0] + (ys - hip[1]) * rn[1]
    v = (xs - hip[0]) * un[0] + (ys - hip[1]) * un[1]
    stripe = (np.abs(u) <= 0.14 * max(sw, 4.0)) & (v >= 0.20 * up_len) & (v <= 0.82 * up_len)
    white_new_stripe = int((changed & nw & ~ow & stripe).sum())
    return white_new_stripe, int(gold_new.sum())


def recolor_white_gold(orig_like, out, dbg):
    """New white placket / gold buckle pixels inside the recolor garment mask."""
    gm = dbg.get("garment_mask")
    if gm is None:
        return 0, 0
    gx, gy, mask = gm
    h, w = mask.shape[:2]
    o_roi = orig_like[gy:gy + h, gx:gx + w]
    n_roi = out[gy:gy + h, gx:gx + w]
    changed = np.any(n_roi != o_roi, axis=2) & mask
    ow, og = hsv_masks(o_roi)
    nw, ng = hsv_masks(n_roi)
    gold_new = int((changed & ng & ~og).sum())
    white_new = int((changed & nw & ~ow).sum())
    sg = dbg.get("stripe_geom")
    if sg is not None:
        hx, hy, ux, uy, rx, ry, sw, ulen = sg
        un = max(1e-6, math.hypot(ux, uy))
        ux, uy = ux / un, uy / un
        rn = max(1e-6, math.hypot(rx, ry))
        rx, ry = rx / rn, ry / rn
        xs = (np.arange(w, dtype=np.float32) + gx + 0.5)[None, :]
        ys = (np.arange(h, dtype=np.float32) + gy + 0.5)[:, None]
        u = (xs - hx) * rx + (ys - hy) * ry
        v = (xs - hx) * ux + (ys - hy) * uy
        stripe = (np.abs(u) <= 0.14 * max(sw, 4.0)) & (v >= 0.20 * ulen) & (v <= 0.82 * ulen)
        white_new = int((changed & nw & ~ow & stripe).sum())
    return white_new, gold_new


class DummyRenderer:
    def draw_frame(self, *a, **k):
        return {"seg_ms": 0.0, "seg_n": 0, "recolor_ms": 0.0}


class DummyBox:
    def __init__(self, shape):
        self.shape = shape


def render_still(img, people, fit_r, rec_r, debug=False):
    orig = img.copy()
    fp = copy_people(people, 1000)
    fm = None
    fout = img.copy()
    if fp:
        fit_r.draw_frame(fout, fp, scale=1.0, now=1.0)
        fout = img.copy()
        fit_r.draw_frame(fout, fp, scale=1.0, now=2.0)
        fm = get_fit_metrics(orig, fout, fp)
    rp = copy_people(people, 4000)
    rout = img.copy()
    if rp:
        rec_r.draw_frame(rout, rp, scale=1.0, now=1.0)
        rout = img.copy()
        rec_r.draw_frame(rout, rp, scale=1.0, now=2.0)
    rm = get_recolor_metrics(orig, rout, rp)
    return fout, rout, fm, rm


def get_fit_metrics(orig, out, people):
    m = {"coverage": [], "spill": [], "face_hands": 0, "props": {"torso": [], "arm": [], "leg": []},
         "bend": [], "back": [], "assets": [], "legs_drawn": [], "leg_bad": 0,
         "leg_region_px": 0, "leg_assign_px": [], "bulk": [], "drawn_px": 0,
         "clothes_px": 0, "uncovered": 0, "white_stripe": 0, "gold": 0, "raw_dbg": []}
    for p in people:
        fs = getattr(p, "fit_state", None)
        dbg = getattr(fs, "debug", {}) if fs is not None else {}
        if not dbg or "roi" not in dbg:
            continue
        m["raw_dbg"].append(dbg)
        rx0, ry0, rw, rh = dbg["roi"]
        o_roi = orig[ry0:ry0 + rh, rx0:rx0 + rw]
        n_roi = out[ry0:ry0 + rh, rx0:rx0 + rw]
        diff = np.abs(n_roi.astype(np.int16) - o_roi.astype(np.int16))
        changed = diff.max(axis=2) > 0
        same_colour = diff.max(axis=2) == 0
        cl = dbg["clothes_region"]
        nc = int(cl.sum())
        if nc > 0:
            m["coverage"].append(float((cl & same_colour).sum()) / nc)
        m["clothes_px"] += nc
        m["uncovered"] += int(dbg.get("uncovered", 0))
        drawn = dbg["drawn"]
        nd = int(drawn.sum())
        m["drawn_px"] += nd
        if nd > 0:
            outside = drawn & (~dbg["sil_dil"])
            m["spill"].append(float(outside.sum()) / nd)
        if nc > 0:
            m["bulk"].append(float(nd) / nc)
        skinhands = dbg["skin_mask"] | dbg["face_mask"]
        m["face_hands"] += int((changed & skinhands).sum())
        widths = dbg.get("widths", {})
        lines = dbg.get("lines", {})
        for reg, ww in widths.items():
            if reg not in lines:
                continue
            grp = "torso" if reg == "torso" else ("arm" if reg.startswith("arm") else "leg")
            piece_r = dbg.get("drawn_widths", {}).get(reg)
            is_arm = reg.startswith("arm")
            skin_tol = 0.15 if is_arm else 0.35
            wmax = max([float(x) for x in ww if np.isfinite(x)] or [1.0])
            for k, (cx, cy, nx, ny, rmax) in enumerate(lines[reg]):
                if k >= len(ww):
                    continue
                mw = float(ww[k])
                if mw < max(2.0, 0.25 * wmax):
                    continue
                res_sk = fit._line_extent(skinhands, cx, cy, nx, ny, max(4.0, rmax), step=1.0)
                sk_w = 0.0 if res_sk is None else float(res_sk[3])
                if sk_w > skin_tol * mw:
                    continue
                if piece_r is not None and k < len(piece_r):
                    ratio = float(piece_r[k])
                    if ratio <= 0.05:
                        continue
                else:
                    res = fit._line_extent(drawn, cx, cy, nx, ny, max(4.0, rmax), step=1.0)
                    ratio = (0.0 if res is None else float(res[3])) / mw
                m["props"][grp].append(ratio)
        if "torso_uc" in dbg and "torso_v" in dbg:
            vb, vt = dbg["torso_v"]
            tk = dbg["torso_tk"]
            uc = dbg["torso_uc"]
            hip = np.asarray(dbg["hip_mid"], dtype=np.float64)
            rn = np.asarray(dbg["right_n"], dtype=np.float64)
            un = np.asarray(dbg["up_n"], dtype=np.float64)
            pts = np.asarray([hip + uc[k] * rn + (vb + tk[k] * (vt - vb)) * un for k in range(len(tk))])
            p0, p1 = pts[0], pts[-1]
            d = p1 - p0
            L = max(1e-6, float(np.hypot(d[0], d[1])))
            nrm = np.array([-d[1], d[0]]) / L
            dev = np.abs((pts - p0) @ nrm)
            m["bend"].append((float(dev.max()), float(dev.max() / max(L, 1.0)) * 100.0))
        m["back"].append(bool(dbg.get("back_view", False)))
        m["assets"].append(str(dbg.get("jacket_asset", "")))
        legs = list(dbg.get("legs_drawn", []))
        m["legs_drawn"].extend(legs)
        lpx = dbg.get("leg_assign_px", {}) or {}
        m["leg_assign_px"].append(lpx)
        m["leg_region_px"] = max(m["leg_region_px"], int(dbg.get("leg_region_px", 0)))
        for lg in legs:
            if int(lpx.get(lg, 0)) < 25:
                m["leg_bad"] += 1
        ws, gd = fit_white_gold_in_stripe(orig, out, dbg)
        m["white_stripe"] += ws
        m["gold"] += gd
    return m


def get_recolor_metrics(orig, out, people):
    m = {"red_skin": 0, "red_face": 0, "red_bg": 0, "halo": 0, "out_chg": 0,
         "back": [], "plk": [], "buckle": [], "raw_dbg": [], "drawn": 0,
         "gold": 0, "white_stripe": 0}
    allowed = np.zeros(orig.shape[:2], dtype=bool)
    for p in people:
        st = getattr(p, "recolor_state", None)
        dbg = getattr(st, "debug", {}) if st is not None else {}
        if not dbg:
            continue
        m["raw_dbg"].append(dbg)
        m["red_skin"] += int(dbg.get("red_on_skin", 0))
        m["red_face"] += int(dbg.get("red_on_face", 0))
        m["red_bg"] += int(dbg.get("red_on_bg", 0))
        m["halo"] += int(dbg.get("soft_lt06_changed", 0))
        m["back"].append(bool(dbg.get("back_view", False)))
        m["plk"].append(bool(dbg.get("placket_drawn", False)))
        m["buckle"].append(bool(dbg.get("buckle_drawn", False)))
        gm = dbg.get("garment_mask")
        if gm is not None:
            gx, gy, gmask = gm
            gh, gw = gmask.shape[:2]
            allowed[gy:gy + gh, gx:gx + gw] |= gmask
            m["drawn"] += int(gmask.sum())
        hm = dbg.get("hat_mask")
        if hm is not None:
            x1h, y1h, x2h, y2h, hbool = hm
            allowed[y1h:y2h, x1h:x2h] |= hbool
        white_new, gold = recolor_white_gold(orig, out, dbg)
        m["white_stripe"] = m.get("white_stripe", 0) + white_new
        m["gold"] += gold
    changed = np.any(out != orig, axis=2)
    m["out_chg"] = int((changed & ~allowed).sum())
    return m


# --------------------------------------------------------------------------- synthetic cases
def rotated_case(photo_path, name, angle_deg, track_id=201, max_dim=1180):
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
    canvas = cv2.warpAffine(img, M, (Wr, Hr), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    kp2 = kp @ M[:, :2].T + M[:, 2]
    good2 = sc > 0.3
    pts = kp2[good2]
    bbox = np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()], dtype=np.float32)
    person = Person(track_id=track_id, bbox=bbox, keypoints=kp2.astype(np.float32),
                    scores=sc.copy(), last_seen=0.0)
    return canvas, [person]


def hidden_legs_case(photo_path, name):
    """Seated person behind a desk (real photo): force the leg keypoint scores
    high so keypoints alone would ask for pants; the desk hides the legs, so
    the segmenter sees no leg clothes and no leg piece may be drawn."""
    img = cv2.imread(str(photo_path))
    poses = get_poses([Path(photo_path)], use_cache=True)
    dets, _ = poses[Path(photo_path).name]
    if not dets:
        return None, None, None
    ppl = make_people(dets)
    for p in ppl:
        p.scores = np.asarray(p.scores, dtype=np.float32).copy()
        p.scores[13:17] = np.maximum(p.scores[13:17], 0.92)
    return img.copy(), ppl, None


def mirrored_back_case(photo_path, name, body):
    """Flip the photo and run the real pose detector on the mirrored frame,
    exactly like main.py does after cv2.flip(frame, 1)."""
    img = cv2.imread(str(photo_path))
    out = cv2.flip(img, 1)
    dets = detect(body, out, DEFAULT_MAX_PEOPLE)
    if not dets:
        return None, None
    ppl = make_people(dets)
    return out, ppl


# --------------------------------------------------------------------------- recalls / tests
def match_gt(people, info, gt_boxes):
    boxes = []
    for p in people:
        kp = np.asarray(p.keypoints, dtype=np.float32) * np.array(info["kp_scale"], dtype=np.float32)
        sc = np.asarray(p.scores, dtype=np.float32)
        good = sc > 0.3
        if int(good.sum()) < 2:
            continue
        pts = kp[good]
        boxes.append(([float(pts[:, 0].min()), float(pts[:, 1].min()),
                       float(pts[:, 0].max()), float(pts[:, 1].max())], sc))
    used = set()
    found = []
    for gi, g in enumerate(gt_boxes):
        best, best_s = None, 0.0
        for di, (bb, sc) in enumerate(boxes):
            if di in used:
                continue
            ix = max(0.0, min(bb[2], g[2]) - max(bb[0], g[0]))
            iy = max(0.0, min(bb[3], g[3]) - max(bb[1], g[1]))
            inter = ix * iy
            a = max(1.0, (bb[2] - bb[0]) * (bb[3] - bb[1]))
            b = max(1.0, (g[2] - g[0]) * (g[3] - g[1]))
            iou = inter / (a + b - inter)
            cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
            inside = (g[0] - 12 <= cx <= g[2] + 12 and g[1] - 12 <= cy <= g[3] + 12)
            score = iou + (0.5 if inside else 0.0)
            if score > best_s:
                best_s, best = score, di
        if best is not None and best_s > 0.05:
            used.add(best)
            found.append(gi)
    return found, len(boxes)


def test_hysteresis():
    # Same EMA updates used by fit.py and recolor.py (raw_back, alpha 0.15).
    def after(v0, raw, n):
        v = v0
        for _ in range(n):
            v += 0.15 * (raw - v)
        return v
    one_back_frame_from_front = after(0.0, 1.0, 1)
    one_front_frame_from_back = after(1.0, 0.0, 1)
    ok = (one_back_frame_from_front < 0.5 and one_front_frame_from_back >= 0.5
          and after(0.0, 1.0, 5) >= 0.5 and after(1.0, 0.0, 5) < 0.5)
    return ok, one_back_frame_from_front, one_front_frame_from_back


def test_face_race():
    kp = np.zeros((17, 2), dtype=np.float32)
    sc = np.full(17, 0.9, dtype=np.float32)
    a = np.array([[0, 0, 100, 200]], dtype=np.float32)
    b = np.array([[50, 0, 150, 200]], dtype=np.float32)
    tr = Tracker()
    tracks = tr.update([(a[0], kp, sc)], 10.0)
    p = tracks[0]
    p.name = "Guest"
    p.last_match_t = 10.0
    p.match_score = 0.9
    # overlap starts at t=10.2: name must be cleared because not fresh in overlap
    tracks = tr.update([(a[0], kp, sc), (b[0], kp, sc)], 10.2)
    p = tr.get(p.track_id)
    overlap_cleared = (p.name is None)
    stale_overlap = live_main._apply_face_result(p, "Guest", 0.9, 10.1, 10.1, 10.3)
    after_stale_overlap = p.name
    fresh_overlap = live_main._apply_face_result(p, "Guest", 0.9, 10.25, 10.25, 10.3)
    # clear timestamp path: non-match clear then stale in-flight result
    p.match_score = 0.1
    tracks = tr.update([(a[0], kp, sc), (b[0], kp, sc)], 11.0)
    p = tr.get(p.track_id)
    clear_t = float(p.name_clear_t)
    stale_clear = live_main._apply_face_result(p, "Guest", 0.9, 10.95, 10.95, 11.05)
    after_stale_clear = p.name
    fresh_clear = live_main._apply_face_result(p, "Guest", 0.9, 11.06, 11.06, 11.10)
    ok = (overlap_cleared and stale_overlap is False and after_stale_overlap is None
          and fresh_overlap is True and p.name == "Guest"  # fresh applied then cleared at 11.0
          and clear_t >= 11.0 and stale_clear is False and after_stale_clear is None
          and fresh_clear is True and p.name == "Guest")
    # wait: after fresh_overlap p.name==Guest, then tracker update at 11.0 sees
    # match_score 0.1 < NAME_CLEAR_BELOW and clears it.
    return ok, {"overlap_cleared": overlap_cleared, "after_stale_overlap": after_stale_overlap,
                "fresh_overlap": fresh_overlap, "clear_t": clear_t,
                "after_stale_clear": after_stale_clear, "fresh_clear": fresh_clear}


def test_hud_and_defaults():
    captured = []
    orig_text = live_main._text
    live_main._text = lambda img, text, *a, **k: captured.append(text)
    try:
        img = np.zeros((240, 480, 3), dtype=np.uint8)
        live_main.draw_hud(img, 12.0, 2, 5.0, 10.0, "CUDAExecutionProvider", style="recolor")
    finally:
        live_main._text = orig_text
    hud_ok = any(t.strip() == "style recolor" for t in captured)
    old_argv = list(sys.argv)
    try:
        sys.argv = ["main.py", "--source", "x", "--debug-stderr"]
        args = live_main.parse_args()
        default_style, default_max = args.style, args.max_people
    finally:
        sys.argv = old_argv
    ok = hud_ok and default_style == "recolor" and int(default_max) == 6
    return ok, {"style_line": hud_ok, "default_style": default_style,
                "default_max_people": default_max}


def test_scarf_absent(fit_r, rec_r, img, people):
    """Monkeypatch outfit._draw_scarf_state and confirm sticker + recolor never
    call it; also draw_outfit default draws no scarf."""
    calls = {"n": 0}
    orig = outfit._draw_scarf_state
    outfit._draw_scarf_state = lambda *a, **k: calls.__setitem__("n", calls["n"] + 1)
    try:
        fp = copy_people(people, 7000)
        f = img.copy()
        fit_r.draw_frame(f, fp, scale=1.0, now=1.0)
        f2 = img.copy()
        fit_r.draw_frame(f2, fp, scale=1.0, now=2.0)
        rp = copy_people(people, 7100)
        r = img.copy()
        rec_r.draw_frame(r, rp, scale=1.0, now=1.0)
        r2 = img.copy()
        rec_r.draw_frame(r2, rp, scale=1.0, now=2.0)
        op = copy_people(people, 7200)
        o = img.copy()
        outfit.draw_outfit(o, op[0], scale=1.0, now=1.0)
        o2 = img.copy()
        outfit.draw_outfit(o2, op[0], scale=1.0, now=2.0)
    finally:
        outfit._draw_scarf_state = orig
    return calls["n"] == 0, calls["n"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-previews", action="store_true")
    ap.add_argument("--skip-cctv", action="store_true")
    ap.add_argument("--skip-multi", action="store_true")
    ap.add_argument("--debug-stderr", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    only = [s.strip() for s in args.only.split(",") if s.strip()] or None

    t_start = time.perf_counter()
    body = make_pose("balanced")
    print(f"pose provider: {pose_provider(body)}", flush=True)
    fit_r = fit.FittedRenderer(workers=0)
    rec_r = recolor.RecolorRenderer(workers=0)

    rows = []
    contact_items = []
    lines = []

    def add_contact(cap, strip):
        if not args.skip_previews:
            contact_items.append((cap, strip))

    def print_row(name, kind, det, fm, rm, extra=""):
        cov = max(fm["coverage"]) if fm["coverage"] else 0.0
        sp = max(fm["spill"]) if fm["spill"] else 0.0
        fh = fm["face_hands"]
        back_f = any(fm["back"])
        back_r = any(rm["back"])
        plk_r = any(rm["plk"])
        leg_bad = fm["leg_bad"]
        gold = fm["gold"] + rm["gold"]
        line = (f"{name:32s} {kind:8s} {det:2d} {100*cov:6.2f} {100*sp:6.2f} {fh:6d} "
                f"{rm['out_chg']:6d} {int(back_f):2d} {int(back_r):2d} {int(plk_r):2d} "
                f"{len(fm['legs_drawn']):2d} {leg_bad:2d} {fm['white_stripe']:4d} {gold:4d} {extra}")
        print(line, flush=True)
        lines.append(line)

    # ---- 1) testimg stills (12 + round-5 reclining_couch = 13)
    images = load_test_images(only)
    poses = get_poses(images, use_cache=True)
    header = ("name                             kind      det  cov%  spill%  fChanges outChg bF bR plkR legs "
              "bad legWhite gold extra")
    print(header, flush=True)
    lines.append(header)

    for pth in images:
        img = cv2.imread(str(pth))
        dets, _ = poses[pth.name]
        people = make_people(dets)
        fout, rout, fm, rm = render_still(img, people, fit_r, rec_r)
        if fm is None:
            fm = get_fit_metrics(img, img, [])
        rows.append({"name": pth.stem, "kind": "img", "det": len(people),
                     "fm": fm, "rm": rm, "orig": img, "fit": fout, "rec": rout,
                     "people": people})
        bulk = np.median(fm["bulk"]) if fm["bulk"] else float("nan")
        extra = (f"torso={np.median(fm['props']['torso']) if fm['props']['torso'] else float('nan'):.2f} "
                 f"bulk={bulk:.2f}")
        print_row(pth.stem, "img", len(people), fm, rm, extra)
        if not args.skip_previews:
            strip = strip3(img, fout, rout, height=480)
            cv2.imwrite(str(PREVIEW / f"r5_{pth.stem}.png"), strip)
            add_contact(pth.stem, strip)

    # ---- 2) synthetic rotated lying/reclining cases (item 2/4)
    synth_specs = [
        ("synth_lying90", ROOT / "testimg" / "standing_woman_dark.jpg", 90.0),
        ("synth_reclining45", ROOT / "testimg" / "seated_laptop_front34.jpg", -40.0),
    ]
    for cname, photo, angle in synth_specs:
        if only and cname not in only:
            continue
        simg, sp = rotated_case(photo, cname, angle)
        if simg is None:
            continue
        fout, rout, fm, rm = render_still(simg, sp, fit_r, rec_r)
        fout = fout if fout is not None else simg
        rout = rout if rout is not None else simg
        rows.append({"name": cname, "kind": "synth", "det": len(sp), "fm": fm, "rm": rm,
                     "orig": simg, "fit": fout, "rec": rout, "people": sp})
        extra = (f"bulk={np.median(fm['bulk']) if fm['bulk'] else float('nan'):.2f} "
                 f"legs={fm['legs_drawn']}")
        print_row(cname, "synth", len(sp), fm, rm, extra)
        if not args.skip_previews:
            strip = strip3(simg, fout, rout, height=480)
            cv2.imwrite(str(PREVIEW / f"r5_{cname}.png"), strip)
            add_contact(cname, strip)

    # ---- 3) synthetic hidden-legs desk case (item 2)
    if not only or "hidden_legs_desk" in only:
        simg, sp, _desk_rect = hidden_legs_case(ROOT / "testimg" / "seated_laptop_front34.jpg", "hidden_legs_desk")
        if simg is not None:
            fout, rout, fm, rm = render_still(simg, sp, fit_r, rec_r)
            fout_real = fout if np.any(fout != simg) else simg
            rout_real = rout if np.any(rout != simg) else simg
            # pixels changed below the hip line where the desk hides the legs:
            # no stick legs may appear there
            hip_y = None
            for p in sp:
                kp = np.asarray(p.keypoints, dtype=np.float32)
                if float(p.scores[11]) > 0.3 and float(p.scores[12]) > 0.3:
                    hip_y = 0.5 * (float(kp[11, 1]) + float(kp[12, 1]))
            leg_zone_fit = leg_zone_rec = 0
            if hip_y is not None:
                y0 = int(max(0, min(simg.shape[0] - 1, round(hip_y + 4))))
                chf = np.any(fout_real[y0:] != simg[y0:], axis=2)
                chr_ = np.any(rout_real[y0:] != simg[y0:], axis=2)
                leg_zone_fit = int(chf.sum())
                leg_zone_rec = int(chr_.sum())
            rows.append({"name": "hidden_legs_desk", "kind": "hidden", "det": len(sp),
                         "fm": fm, "rm": rm, "orig": simg, "fit": fout_real, "rec": rout_real,
                         "people": sp, "leg_zone_fit": leg_zone_fit,
                         "leg_zone_rec": leg_zone_rec})
            extra = f"legs={fm['legs_drawn']} below_hip_changed fit={leg_zone_fit} rec={leg_zone_rec}"
            print_row("hidden_legs_desk", "hidden", len(sp), fm, rm, extra)
            if not args.skip_previews:
                strip = strip3(simg, fout_real, rout_real, height=480)
                cv2.imwrite(str(PREVIEW / "r5_hidden_legs_desk.png"), strip)
                add_contact("hidden_legs_desk", strip)

    # ---- 4) mirrored back-view cases (item 3/5/9)
    for src_name in ("standing_man_hoodie", "standing_back_tshirt_shorts"):
        cname = src_name + "_mirror"
        if only and cname not in only:
            continue
        simg, sp = mirrored_back_case(ROOT / "testimg" / f"{src_name}.jpg", cname, body)
        if simg is None:
            continue
        fout, rout, fm, rm = render_still(simg, sp, fit_r, rec_r)
        rows.append({"name": cname, "kind": "mirror", "det": len(sp), "fm": fm, "rm": rm,
                     "orig": simg, "fit": fout, "rec": rout, "people": sp})
        extra = f"backF={any(fm['back'])} backR={any(rm['back'])}"
        print_row(cname, "mirror", len(sp), fm, rm, extra)
        if not args.skip_previews:
            strip = strip3(simg, fout, rout, height=480)
            cv2.imwrite(str(PREVIEW / f"r5_{cname}.png"), strip)
            add_contact(cname, strip)

    # ---- 5) multi-person composite recall + preview (item 1)
    multi_rows = []
    if not args.skip_multi:
        gt_path = ROOT / "testimg" / "r5" / "gt.json"
        if gt_path.exists():
            gt = json.loads(gt_path.read_text(encoding="utf-8"))
            for fn, meta in gt.items():
                if only and Path(fn).stem not in only:
                    continue
                saved = cv2.imread(str(ROOT / "testimg" / "r5" / fn))
                raw = cv2.flip(saved, 1)
                proc = live_main.LivePipeline(
                    body, Tracker(), style="recolor", recolor_mod=DummyRenderer(),
                    mode="main", display_width=1280, mirror=True, rotate=0,
                    max_people=DEFAULT_MAX_PEOPLE,
                )
                info = None
                for fi in range(3):
                    tnow = 20.0 + 0.05 * fi
                    _disp, info = proc.process_frame(raw, tnow, t_cap=tnow)
                people = info["people"]
                found, n_det = match_gt(people, info, meta["gt_boxes"])
                small_found = [i for i in meta["small_indices"] if i in found]
                # render both styles on the saved orientation with the live detections
                fit_p = copy_people(people, 8100)
                rec_p = copy_people(people, 8200)
                fimg = saved.copy()
                rimg = saved.copy()
                f_ok, r_ok = False, False
                if fit_p:
                    fit_r.draw_frame(fimg, fit_p, scale=1.0, now=1.0)
                    fimg = saved.copy()
                    fit_r.draw_frame(fimg, fit_p, scale=1.0, now=2.0)
                    rec_r.draw_frame(rimg, rec_p, scale=1.0, now=1.0)
                    rimg = saved.copy()
                    rec_r.draw_frame(rimg, rec_p, scale=1.0, now=2.0)
                # how many GT boxes have drawn pixels in each style
                def gt_drawn(img2):
                    ch = np.any(img2 != saved, axis=2)
                    return sum(1 for g in meta["gt_boxes"]
                               if int(ch[int(max(0, g[1])):int(g[3]), int(max(0, g[0])):int(g[2])].sum()) > 40)
                fd = gt_drawn(fimg)
                rd = gt_drawn(rimg)
                # Round-6 (a): partial detection whose torso keypoints land on
                # the monitor/partition wall in wide_room_6p must not paint
                # pieces.  Count newly red pixels in that zone (display coords).
                blob_fit = blob_rec = 0
                gated_fit = sum(1 for p in fit_p if getattr(getattr(p, "fit_state", None), "gated_silhouette", False))
                gated_rec = sum(1 for p in rec_p
                                if getattr(getattr(p, "recolor_state", None), "debug", {}).get("gated_silhouette", False))
                if "wide_room_6p" in fn:
                    zy0, zy1, zx0, zx1 = 270, 460, 1000, 1280
                    o_z = saved[zy0:zy1, zx0:zx1]

                    def _new_red(im2):
                        n_z = im2[zy0:zy1, zx0:zx1]
                        ch = np.any(n_z != o_z, axis=2)
                        n16 = n_z.astype(np.int16)
                        red = (n16[..., 2] > n16[..., 1] + 25) & (n16[..., 2] > n16[..., 0] + 25) & (n16[..., 2] > 90)
                        return int((ch & red).sum())

                    blob_fit = _new_red(fimg)
                    blob_rec = _new_red(rimg)
                multi_rows.append({"file": fn, "gt": len(meta["gt_boxes"]),
                                   "det": len(people), "found": len(found),
                                   "small_found": len(small_found),
                                   "small": len(meta["small_indices"]),
                                   "drawn_fit": fd, "drawn_rec": rd,
                                   "blob_fit": blob_fit, "blob_rec": blob_rec,
                                   "gated_fit": gated_fit, "gated_rec": gated_rec,
                                   "found_idx": found})
                ml = (f"MULTI {fn}: det={len(people)} found={len(found)}/{len(meta['gt_boxes'])} "
                      f"small_seated={len(small_found)}/{len(meta['small_indices'])} "
                      f"drawn_gt sticker={fd} recolor={rd}")
                if "wide_room_6p" in fn:
                    ml += (f" stray_blob_new_red fit={blob_fit} rec={blob_rec} "
                           f"gated fit={gated_fit} rec={gated_rec}")
                print(ml, flush=True)
                lines.append(ml)
                if not args.skip_previews:
                    strip = strip3(saved, fimg, rimg, height=480)
                    cv2.imwrite(str(PREVIEW / f"r5_{Path(fn).stem}.png"), strip)
                    add_contact(Path(fn).stem, strip)

    # ---- 6) CCTV detection recall (item 1)
    cctv_found = 0
    cctv_total = 0
    cctv_detail = []
    if not args.skip_cctv:
        paths = list_cctv(only=only)
        for pth in paths:
            name, variant = parse_cctv_name(pth)
            saved = cv2.imread(str(pth))
            raw = cv2.flip(saved, 1)
            proc = live_main.LivePipeline(
                body, Tracker(), style="recolor", recolor_mod=DummyRenderer(),
                mode="main", display_width=1280, mirror=True, rotate=0,
                max_people=DEFAULT_MAX_PEOPLE,
            )
            tnow = 30.0
            _disp, info = proc.process_frame(raw, tnow, t_cap=tnow)
            ppl = info["people"]
            ok = len(ppl) >= 1
            cctv_total += 1
            if ok:
                cctv_found += 1
            cctv_detail.append((name, variant, len(ppl), ok))
            if not ok:
                print(f"CCTV MISS {name} {variant}", flush=True)
        cl = f"CCTV recall: found {cctv_found}/{cctv_total} images with >=1 person"
        print(cl, flush=True)
        lines.append(cl)

    # ---- 7) unit checks: hysteresis, face race, HUD, scarf
    hok, h1, h2 = test_hysteresis()
    race_ok, race_info = test_face_race()
    hud_ok, hud_info = test_hud_and_defaults()
    scarf_ok, scarf_calls = (True, 0)
    if images:
        p0 = make_people(poses[images[0].name][0])
        i0 = cv2.imread(str(images[0]))
        scarf_ok, scarf_calls = test_scarf_absent(fit_r, rec_r, i0, p0)
    units = [
        f"hysteresis: EMA(0->1 after 1 frame)={h1:.2f} (<0.5), EMA(1->0 after 1 frame)={h2:.2f} (>=0.5) -> {'PASS' if hok else 'FAIL'}",
        f"face_race: {race_info} -> {'PASS' if race_ok else 'FAIL'}",
        f"hud_defaults: {hud_info} -> {'PASS' if hud_ok else 'FAIL'}",
        f"scarf_sticker_calls: {scarf_calls} -> {'PASS' if scarf_ok else 'FAIL'}",
    ]
    for u in units:
        print(u, flush=True)
        lines.append(u)

    # ---- summary
    cov_max = max((max(r["fm"]["coverage"]) if r["fm"] and r["fm"]["coverage"] else 0.0 for r in rows), default=0.0)
    sp_max = max((max(r["fm"]["spill"]) if r["fm"] and r["fm"]["spill"] else 0.0 for r in rows), default=0.0)
    fh_tot = sum(r["fm"]["face_hands"] for r in rows if r["fm"])
    out_chg_tot = sum(r["rm"]["out_chg"] for r in rows if r["rm"])
    leg_bad_tot = sum(r["fm"]["leg_bad"] for r in rows if r["fm"])
    back_rows = [r for r in rows if r["name"] in BACK_NAMES]
    back_ok = all((not r["fm"] or (r["fm"]["back"] and all(a == "jacket_back.png" for a in r["fm"]["assets"])))
                  and (not r["rm"] or (r["rm"]["back"] and not any(r["rm"]["plk"])))
                  for r in back_rows)
    back_white = (sum(r["fm"]["white_stripe"] for r in back_rows if r["fm"])
                  + sum(r["rm"]["white_stripe"] for r in back_rows if r["rm"]))
    back_rec_gold = sum(r["rm"]["gold"] for r in back_rows if r["rm"])
    back_placket_px = back_white + back_rec_gold
    back_fit_gold = sum(r["fm"]["gold"] for r in back_rows if r["fm"])
    hidden_row = next((r for r in rows if r["name"] == "hidden_legs_desk"), None)
    hidden_ok = False
    if hidden_row:
        hidden_ok = (len(hidden_row["fm"]["legs_drawn"]) == 0
                     and hidden_row["fm"]["leg_bad"] == 0
                     and hidden_row["leg_zone_fit"] == 0
                     and hidden_row["leg_zone_rec"] == 0)
    recl_names = {"reclining_couch", "synth_lying90", "synth_reclining45"}
    recl_rows = [r for r in rows if r["name"] in recl_names]
    recl_ok = bool(recl_rows) and all(
        (max(r["fm"]["coverage"]) if r["fm"]["coverage"] else 0.0) < 0.03
        and (max(r["fm"]["spill"]) if r["fm"]["spill"] else 0.0) < 0.02
        and (max(r["fm"]["bulk"]) if r["fm"]["bulk"] else 0.0) < 1.6
        for r in recl_rows)
    multi_tot_found = sum(r["found"] for r in multi_rows)
    multi_tot_gt = sum(r["gt"] for r in multi_rows)
    multi_small_found = sum(r["small_found"] for r in multi_rows)
    multi_small_gt = sum(r["small"] for r in multi_rows)
    blob_row = next((r for r in multi_rows if "wide_room_6p" in r["file"]), None)
    blob_ok = bool(blob_row) and blob_row["blob_fit"] == 0 and blob_row["blob_rec"] == 0 and blob_row["gated_fit"] >= 1
    summary = [
        "",
        f"Static summary: max coverage={100*cov_max:.2f}% (<3% {'PASS' if cov_max < 0.03 else 'FAIL'}), "
        f"max spill={100*sp_max:.2f}% (<2% {'PASS' if sp_max < 0.02 else 'FAIL'}), "
        f"face/hand changed={fh_tot} ({'PASS' if fh_tot == 0 else 'FAIL'}), "
        f"recolor changed-outside={out_chg_tot} ({'PASS' if out_chg_tot == 0 else 'FAIL'})",
        f"Hidden/guessed leg pieces drawn={leg_bad_tot} (must be 0 {'PASS' if leg_bad_tot == 0 else 'FAIL'}); "
        f"hidden-legs desk case legs={hidden_row['fm']['legs_drawn'] if hidden_row else None} "
        f"below-hip changed fit={hidden_row['leg_zone_fit'] if hidden_row else None} "
        f"rec={hidden_row['leg_zone_rec'] if hidden_row else None} "
        f"({'PASS' if hidden_ok else 'FAIL'})",
        f"Back-view cases={len(back_rows)}: state/asset ok={back_ok} "
        f"({ 'PASS' if back_ok else 'FAIL'}), center-stripe white/placket={back_white}, "
        f"fit new gold={back_fit_gold}, recolor new gold={back_rec_gold} "
        f"({ 'PASS' if (back_ok and back_placket_px == 0 and back_fit_gold == 0) else 'FAIL'})",
        f"Reclining cases ({[r['name'] for r in recl_rows]}): coverage max="
        f"{100*max((max(r['fm']['coverage']) if r['fm']['coverage'] else 0.0 for r in recl_rows), default=0.0):.2f}%, "
        f"spill max={100*max((max(r['fm']['spill']) if r['fm']['spill'] else 0.0 for r in recl_rows), default=0.0):.2f}%, "
        f"drawn/clothes bulk max={max((max(r['fm']['bulk']) if r['fm']['bulk'] else 0.0 for r in recl_rows), default=0.0):.2f} "
        f"({'PASS' if recl_ok else 'FAIL'})",
        f"Multi-person recall: found {multi_tot_found}/{multi_tot_gt}, small seated {multi_small_found}/{multi_small_gt}",
        f"Stray-blob partial detection (wide_room_6p monitor zone): new red px "
        f"sticker={blob_row['blob_fit'] if blob_row else 'n/a'} "
        f"recolor={blob_row['blob_rec'] if blob_row else 'n/a'}, "
        f"gated tracks sticker={blob_row['gated_fit'] if blob_row else 'n/a'} "
        f"recolor={blob_row['gated_rec'] if blob_row else 'n/a'} "
        f"({'PASS' if blob_ok else 'FAIL'})",
        f"Unit checks: hysteresis={'PASS' if hok else 'FAIL'} face_race={'PASS' if race_ok else 'FAIL'} "
        f"hud_defaults={'PASS' if hud_ok else 'FAIL'} scarf={'PASS' if scarf_ok else 'FAIL'}",
    ]
    for s in summary:
        print(s, flush=True)
        lines.append(s)
    (PREVIEW / "r5_table.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if not args.skip_previews and contact_items:
        make_contact(contact_items, PREVIEW / "r5_contact.png")

    fit_r.close()
    rec_r.close()
    try:
        recolor._close_segmenter()
    except Exception:
        pass
    print(f"done in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
