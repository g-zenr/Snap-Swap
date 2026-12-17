"""Round-8 worn mascot eval: visual gates + 4-panel comparison strips.

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/r8_eval.py
        [--only name1,name2] [--skip-previews] [--skip-cctv] [--skip-multi]

Writes preview/r8_<name>.png (original | round-6 | round-7 | round-8),
preview/r8_contact.png, preview/r8_table.txt, preview/r8_run.log.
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
import mascot_eval as r7  # noqa: E402

PREVIEW = HERE
mascot.DEBUG_MASCOT = True
recolor.DEBUG_STATS = True


# ------------------------------------------------------------------ helpers
def _field_mask(field, H, W):
    return r7._field_mask(field, H, W)


def add_label(img, text):
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 0.62, 2)
    # cover any pre-existing ref-panel label in the top-left corner
    cv2.rectangle(out, (4, 4), (max(14 + tw, 165), 14 + th), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 10 + th), font, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def resize_h(im, height):
    h, w = im.shape[:2]
    s = height / float(h)
    return cv2.resize(im, (max(2, int(round(w * s))), height),
                      interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR)


def crop_last_panel(im):
    """Extract the rightmost panel from a 3-panel strip (worn_* files)."""
    h, w = im.shape[:2]
    gap = 3
    pw = (w - 2 * gap) // 3
    if pw < 8:
        return im
    return im[:, 2 * (pw + gap):2 * (pw + gap) + pw]


def load_ref_panel(path, height, label, crop_third=False):
    p = Path(path)
    if p.exists():
        im = cv2.imread(str(p))
        if im is not None:
            if crop_third:
                im = crop_last_panel(im)
            im = resize_h(im, height)
            return add_label(im, label)
    return add_label(np.full((height, max(2, int(height * 1.4)), 3), 30, np.uint8), label + " (n/a)")


def strip4(orig, r6_path, r7_path, r8_img, height=480):
    p0 = add_label(resize_h(orig, height), "original")
    p1 = load_ref_panel(r6_path, height, "round-6", crop_third=False)
    p2 = load_ref_panel(r7_path, height, "round-7", crop_third=True)
    p3 = add_label(resize_h(r8_img, height), "round-8")
    w = p0.shape[1]
    if p1.shape[1] != w:
        p1 = resize_h(p1, height)
        if p1.shape[1] != w:
            p1 = cv2.resize(p1, (w, height))
    if p2.shape[1] != w:
        p2 = cv2.resize(p2, (w, height))
    if p3.shape[1] != w:
        p3 = cv2.resize(p3, (w, height))
    gap = 3
    out = np.full((height, w * 4 + gap * 3, 3), 240, dtype=np.uint8)
    for i, p in enumerate((p0, p1, p2, p3)):
        out[:, i * (w + gap):i * (w + gap) + w] = p
    return out


def make_contact(items, out_path, cols=2, cell_w=340, cell_h=176):
    gap = 6
    cap_h = 22
    cells = []
    for cap, strip in items:
        h, w = strip.shape[:2]
        s = min(cell_w / float(w), cell_h / float(h))
        nw, nh = max(2, int(round(w * s))), max(2, int(round(h * s)))
        r = cv2.resize(strip, (nw, nh), interpolation=cv2.INTER_AREA)
        small = np.full((cell_h, cell_w, 3), (18, 20, 24), np.uint8)
        x0 = (cell_w - nw) // 2
        y0 = (cell_h - nh) // 2
        small[y0:y0 + nh, x0:x0 + nw] = r
        cell = np.full((cell_h + cap_h, cell_w, 3), (24, 26, 30), np.uint8)
        cell[cap_h:] = small
        cv2.putText(cell, cap[:48], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
        cells.append(cell)
    rows = int(math.ceil(len(cells) / float(cols)))
    ch, cw = cells[0].shape[:2]
    sheet = np.full((rows * (ch + gap) + gap, cols * (cw + gap) + gap, 3), (18, 20, 24), np.uint8)
    for i, c in enumerate(cells):
        cx = gap + (i % cols) * (cw + gap)
        cy = gap + (i // cols) * (ch + gap)
        sheet[cy:cy + ch, cx:cx + cw] = c
    cv2.imwrite(str(out_path), sheet)
    print(f"wrote {out_path} {sheet.shape}", flush=True)


# ------------------------------------------------------------------ independent checks
def independent_probs(img, person, scale=1.0):
    sx, sy = outfit._scales(scale)
    kp = np.asarray(person.keypoints, dtype=np.float32) * np.array([sx, sy], dtype=np.float32)
    sc = np.asarray(person.scores, dtype=np.float32)
    bbox = recolor._seg_extent_bbox(kp, sc, person, sx, sy)
    H, W = img.shape[:2]
    box = recolor._square_box(bbox, W, H, 0.14)
    rgb, _ = recolor._crop_seg_pair(img, box)
    prob = recolor._segment_crop(rgb)
    return prob, box


def sample_prob(prob, box, xs, ys):
    x0, y0, side = box
    mx = (((xs - x0) / max(side, 1.0)) * 256.0 - 0.5).astype(np.float32).reshape(1, -1)
    my = (((ys - y0) / max(side, 1.0)) * 256.0 - 0.5).astype(np.float32).reshape(1, -1)
    out = []
    for c in range(prob.shape[2]):
        out.append(cv2.remap(prob[..., c], mx, my, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1))
    return out


def gradient_mag(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def straight_boundary_stats(mask, torso_len, grad, H, W):
    """Longest contour straight segment (excluding frame border) and whether
    the original image has a real edge there.  Returns (max_len_frac, n_bad)."""
    if mask is None or not bool(mask.any()) or torso_len <= 1.0:
        return 0.0, 0
    m8 = mask.astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    max_frac = 0.0
    bad = 0
    border = max(3.0, 0.015 * min(H, W))
    for c in cnts:
        if len(c) < 8:
            continue
        ap = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2).astype(np.float64)
        n = len(ap)
        if n < 2:
            continue
        for i in range(n):
            p0 = ap[i]
            p1 = ap[(i + 1) % n]
            L = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            if L <= 0.0:
                continue
            if (p0[0] < border or p0[0] > W - border or p0[1] < border or p0[1] > H - border or
                    p1[0] < border or p1[0] > W - border or p1[1] < border or p1[1] > H - border):
                continue
            frac = L / torso_len
            if frac > max_frac:
                max_frac = frac
            if L > 0.25 * torso_len:
                ns = max(5, int(L / 2.0))
                ts = np.linspace(0.08, 0.92, ns)
                xs = np.clip((p0[0] + (p1[0] - p0[0]) * ts).astype(np.int32), 0, W - 1)
                ys = np.clip((p0[1] + (p1[1] - p0[1]) * ts).astype(np.int32), 0, H - 1)
                med_grad = float(np.median(grad[ys, xs]))
                # a real garment/silhouette edge has an image gradient beneath it
                if med_grad < 11.0:
                    bad += 1
    return max_frac, bad


def collar_gap_px8(prof, H, W):
    """Gap pixels between head bottom and shoulder line on the neck band
    centred between the chin and shoulder midpoint (works when pose shoulders
    are offset from the head)."""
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
    sw = float(worn.get("sw") or 0.0)
    sw_m = float(worn.get("sw_meas", sw) or sw)
    chin = worn.get("chin_world")
    if chin is not None and sw_m > 1.0:
        off_ratio = math.hypot(float(chin[0]) - float(sh[0]), float(chin[1]) - float(sh[1])) / sw_m
        if off_ratio > 0.85:
            # pose shoulders/head badly inconsistent (e.g. profile collapse):
            # no meaningful horizontal neck band to score
            return 0
    xc_f = float(sh[0])
    if chin is not None:
        xc_f = 0.5 * (float(sh[0]) + float(chin[0]))
    half = max(3, int(round(min(0.22 * D, 0.20 * sw) if sw > 4.0 else 0.22 * D)))
    xc = int(round(xc_f))
    xa, xb = max(0, xc - half), min(W, xc + half + 1)
    if xb <= xa:
        return 0
    y_sh = float(sh[1])
    if chin is not None:
        y_sh = 0.5 * (float(sh[1]) + float(chin[1])) + 0.5 * abs(float(sh[1]) - float(chin[1])) * 1.0
        y_sh = max(float(sh[1]), float(chin[1]))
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


def person_r8_metrics(img, p, union_masks, grad):
    prof = getattr(p, "mascot_prof", None) or {}
    dbg = prof.get("debug", {}) or {}
    worn = dbg.get("worn", {}) or {}
    H, W = img.shape[:2]
    out = {"name": "", "char": prof.get("char", ""), "view": prof.get("view", ""),
           "skipped_head": bool(prof.get("no_head_out_of_frame", False) or dbg.get("no_head_out_of_frame", False)),
           "has_prof": bool(prof), "ratio_h": float("nan"), "ratio_w_sw": float("nan"),
           "ratio_h_torso": float("nan"), "body_hidden": 0.0, "head_out": 0.0,
           "real_frac": float(worn.get("real_head_frac", 1.0 if prof else 0.0)),
           "suit_nonclothes": 0, "suit_skin": 0, "suit_obj": 0, "suit_bg": 0,
           "suit_changed_px": 0, "suit_skipped_dark": False,
           "straight_frac_suit": 0.0, "straight_bad_suit": 0,
           "straight_frac_clip": 0.0, "straight_bad_clip": 0,
           "light_ok": True, "collar_gap": 0}
    if not prof:
        return out
    out["real_frac"] = float(worn.get("real_head_frac", 1.25))
    sw_meas = float(worn.get("sw_meas", worn.get("sw", 0.0)) or 0.0)
    torso_len = float(prof.get("torso_len", 0.0) or 0.0)
    hw_key = float(worn.get("real_head_h_key", prof.get("hw", 0.0)) or 0.0)
    am = dbg.get("alpha_mask")
    if am is not None and not out["skipped_head"]:
        x0a, y0a, m = am
        ys, xs = np.where(m)
        if len(xs) >= 12:
            wx = x0a + xs.astype(np.float64) + 0.5
            wy = y0a + ys.astype(np.float64) + 0.5
            th = math.radians(float(prof.get("roll_deg", 0.0)))
            ca, sn = math.cos(th), math.sin(th)
            u = wx * ca + wy * sn
            v = -wx * sn + wy * ca
            width = float(u.max() - u.min() + 1.0)
            height = float(v.max() - v.min() + 1.0)
            if hw_key > 1.0:
                out["ratio_h"] = height / hw_key
            if sw_meas > 1.0:
                out["ratio_w_sw"] = width / sw_meas
            if torso_len > 1.0:
                out["ratio_h_torso"] = height / torso_len
    out["head_out"] = float(prof.get("head_out_frac", worn.get("head_out_frac", 0.0)))
    # body hidden by mascot heads (union of all people's head masks)
    if torso_len > 1.0:
        try:
            st = getattr(p, "outfit_state", None)
            frame = recolor._torso_frame(st.params) if st is not None else None
            if frame is not None:
                sh = np.asarray(frame["sh_mid"], dtype=np.float64)
                rn = np.asarray(frame.get("right_n", recolor._unit(frame["right_vec"])), dtype=np.float64)
                up = np.asarray(frame["up_n"], dtype=np.float64)
                swb = float(frame["sw"])
                ul = float(frame["up_len"])
                us = np.linspace(-0.45 * swb, 0.45 * swb, 31)
                vs = np.linspace(0.0, -ul, 31)
                UU, VV = np.meshgrid(us, vs)
                px = sh[0] + rn[0] * UU + up[0] * VV
                py = sh[1] + rn[1] * UU + up[1] * VV
                ix = np.round(px).astype(np.int32)
                iy = np.round(py).astype(np.int32)
                ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
                if int(ok.sum()) > 0:
                    cov = union_masks[iy[ok], ix[ok]]
                    out["body_hidden"] = float(cov.mean())
        except Exception:
            pass
    # lighting
    lt = worn.get("light")
    if lt:
        b, a = lt.get("before") or {}, lt.get("after") or {}
        out["light_ok"] = bool(
            a and b and a.get("dL", 1e9) <= b.get("dL", -1) * 0.92 + 1.5
            and a.get("dab", 1e9) <= b.get("dab", -1) * 0.92 + 0.2
            and 15.0 <= float(a.get("L", 0.0)) <= 92.0)
    if out["real_frac"] >= 0.9 and abs(float(prof.get("roll_deg", 0.0))) <= 35.0:
        out["collar_gap"] = int(collar_gap_px8(prof, H, W))
    else:
        out["collar_gap"] = 0
    # suit checks
    rs = getattr(p, "recolor_state", None)
    sdbg = getattr(rs, "debug", None) if rs is not None else None
    ch_field = None
    if isinstance(sdbg, dict):
        if sdbg.get("suit_skipped_dark"):
            out["suit_skipped_dark"] = True
        if "changed_mask" in sdbg:
            ch_field = sdbg["changed_mask"]
            cm = np.asarray(ch_field[2], dtype=bool)
            out["suit_changed_px"] = int(cm.sum())
            if out["suit_changed_px"] > 0:
                ys, xs = np.where(cm)
                wxs = ch_field[0] + xs.astype(np.float64) + 0.5
                wys = ch_field[1] + ys.astype(np.float64) + 0.5
                try:
                    prob, box = independent_probs(img, p, 1.0)
                    ch = sample_prob(prob, box, wxs, wys)
                    cl, oth, sk, hair, face = ch[0], ch[1], ch[2], ch[3], ch[4]
                    skin_v = (sk > 0.50)
                    obj_v = (~skin_v) & ((sk > 0.12) | (oth > 0.25))
                    bg_v = (~skin_v) & (~obj_v) & (cl < 0.06) & (hair < 0.15) & (face < 0.06) & (oth < 0.20) & (sk < 0.12)
                    out["suit_skin"] = int(skin_v.sum())
                    out["suit_obj"] = int(obj_v.sum())
                    out["suit_bg"] = int(bg_v.sum())
                    out["suit_nonclothes"] = int((skin_v | obj_v | bg_v).sum())
                except Exception:
                    pass
                cm_full = np.zeros((H, W), dtype=bool)
                x0c, y0c, m = ch_field
                hh, ww = m.shape[:2]
                xa, ya = max(0, x0c), max(0, y0c)
                xb, yb = min(W, x0c + ww), min(H, y0c + hh)
                if xb > xa and yb > ya:
                    cm_full[ya:yb, xa:xb] = m[ya - y0c:yb - y0c, xa - x0c:xb - x0c]
                fr, bad = straight_boundary_stats(cm_full, torso_len, grad, H, W)
                out["straight_frac_suit"] = fr
                out["straight_bad_suit"] = bad
    occ = dbg.get("occlusion_mask")
    if occ is not None:
        x0o, y0o, km = occ
        om = np.zeros((H, W), dtype=bool)
        mm = np.asarray(km) < 128
        hh, ww = mm.shape[:2]
        xa, ya = max(0, x0o), max(0, y0o)
        xb, yb = min(W, x0o + ww), min(H, y0o + hh)
        if xb > xa and yb > ya:
            om[ya:yb, xa:xb] = mm[ya - y0o:yb - y0o, xa - x0o:xb - x0o]
        fr, bad = straight_boundary_stats(om, torso_len, grad, H, W)
        out["straight_frac_clip"] = fr
        out["straight_bad_clip"] = bad
    return out


class Suite:
    def __init__(self):
        self.masc_r = mascot.MascotRenderer(workers=0, dressing=False, suit=True)
        self.rec_r = recolor.RecolorRenderer(workers=0)

    def render(self, img, people, scale=1.0):
        # Round-9 note: pass the clean source image for segmentation crops, as
        # main.LivePipeline does (src_img=framed).  Without it, people drawn
        # earlier in the same frame leak into later people's segmenter crops.
        fp = r7.copy_people(people, 8100)
        out = img.copy()
        self.masc_r.draw_frame(out, fp, scale=scale, now=1.0, dressing=False, suit=True, src_img=img)
        out = img.copy()
        self.masc_r.draw_frame(out, fp, scale=scale, now=2.0, dressing=False, suit=True, src_img=img)
        return out, fp

    def close(self):
        self.masc_r.close()
        self.rec_r.close()


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-previews", action="store_true")
    ap.add_argument("--skip-cctv", action="store_true")
    ap.add_argument("--skip-multi", action="store_true")
    ap.add_argument("--skip-temporal", action="store_true")
    ap.add_argument("--debug-stderr", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    only = [s.strip() for s in args.only.split(",") if s.strip()] or None
    t_start = time.perf_counter()
    suite = Suite()
    body = make_pose("balanced")
    grad = None
    lines = []
    contact = []
    rows = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    header = ("name                             kind      det  skip ratioH(minmax)  w/sw   h/torso bodyHid outFrm "
              "suitNC skin obj bg  straight(S/C)  gap")
    log(header)

    def record(name, kind, img, people, out, preview=True, base6=None, base7=None, cctv=False, height=480,
               tag=None, add_contact=True):
        nonlocal grad
        H, W = img.shape[:2]
        grad = gradient_mag(img)
        masks = []
        for p in people:
            dbg = (getattr(p, "mascot_prof", None) or {}).get("debug", {}) or {}
            am = dbg.get("alpha_mask")
            mfull = np.zeros((H, W), dtype=bool)
            if am is not None:
                x0, y0, m = am
                hh, ww = m.shape[:2]
                xa, ya = max(0, x0), max(0, y0)
                xb, yb = min(W, x0 + ww), min(H, y0 + hh)
                if xb > xa and yb > ya:
                    mfull[ya:yb, xa:xb] = m[ya - y0:yb - y0, xa - x0:xb - x0]
            masks.append(mfull)
        union = np.zeros((H, W), dtype=bool)
        for m in masks:
            union |= m
        pms = []
        for p in people:
            m = person_r8_metrics(img, p, union, grad)
            m["name"] = name
            pms.append(m)
        if not pms:
            ratios = []
            rowtxt = f"{name[:32]:32s} {kind:9s} {len(people):3d}   0  (none)"
        else:
            sk = sum(1 for m in pms if m["skipped_head"])
            ratios = [m["ratio_h"] for m in pms if not m["skipped_head"] and not math.isnan(m["ratio_h"])]
            rmn = min(ratios) if ratios else float("nan")
            rmx = max(ratios) if ratios else float("nan")
            wsw = max([m["ratio_w_sw"] for m in pms if not m["skipped_head"] and not math.isnan(m["ratio_w_sw"])] or [0.0])
            ht = max([m["ratio_h_torso"] for m in pms if not m["skipped_head"] and not math.isnan(m["ratio_h_torso"])] or [0.0])
            bh = max([m["body_hidden"] for m in pms] or [0.0])
            hf = max([m["head_out"] for m in pms if m["real_frac"] >= 0.9] or [0.0])
            nc = sum(m["suit_nonclothes"] for m in pms)
            skn = sum(m["suit_skin"] for m in pms)
            obj = sum(m["suit_obj"] for m in pms)
            bg = sum(m["suit_bg"] for m in pms)
            sf = max([m["straight_frac_suit"] for m in pms] or [0.0])
            sfb = sum(m["straight_bad_suit"] for m in pms)
            cf = max([m["straight_frac_clip"] for m in pms] or [0.0])
            cfb = sum(m["straight_bad_clip"] for m in pms)
            gap = sum(max(0, m["collar_gap"]) for m in pms)
            rowtxt = (f"{name[:32]:32s} {kind:9s} {len(people):3d} {sk:4d} {rmn:5.2f}-{rmx:5.2f}      "
                      f"{wsw:5.2f} {ht:6.2f}  {100*bh:6.1f}%  {100*hf:6.1f}% "
                      f"{nc:5d} {skn:4d} {obj:4d} {bg:3d}  {sf:4.2f}/{cf:4.2f} bad={sfb}/{cfb}  {gap:3d}")
        log(rowtxt)
        rows.append({"name": name, "kind": kind, "det": len(people), "pms": pms,
                     "suit_skipped_dark": sum(1 for m in pms if m["suit_skipped_dark"])})
        strip = None
        if (not args.skip_previews) and preview:
            strip = strip4(img, base6, base7, out, height=height)
            out_name = (tag if tag else f"r8_{name}.png")
            cv2.imwrite(str(PREVIEW / out_name), strip)
            if add_contact:
                contact.append((name, strip))
        return strip

    # ---- 1) testimg stills
    images = load_test_images(only) if not only else [p for p in load_test_images(None) if p.stem in only]
    poses = get_poses(images, use_cache=True)
    for pth in images:
        img = cv2.imread(str(pth))
        dets, _ = poses[pth.name]
        people = make_people(dets)
        out, mp = suite.render(img, people, scale=1.0)
        b6 = PREVIEW / "round6_panel" / f"{pth.stem}.png"
        b7 = PREVIEW / f"worn_{pth.stem}.png"
        record(pth.stem, "img", img, mp, out, base6=b6, base7=b7)

    # ---- 2) synthetic cases (same as round 7)
    if not only or any(n in only for n in ("synth_lying90", "synth_reclining45")):
        for cname, photo, angle in (("synth_lying90", "standing_woman_dark.jpg", 90.0),
                                    ("synth_reclining45", "seated_laptop_front34.jpg", -40.0)):
            simg, sp = r7.rotated_case(ROOT / "testimg" / photo, angle)
            if simg is None:
                continue
            mout, mp = suite.render(simg, sp, scale=1.0)
            b6 = PREVIEW / "round6_panel" / f"{cname}.png"
            b7 = PREVIEW / f"worn_{cname}.png"
            record(cname, "synth", simg, mp, mout, base6=b6, base7=b7)

    if not only or "pair_close_heads" in only:
        simg, sp, sep_hw = r7.pair_close_case(ROOT / "testimg" / "standing_woman_dark.jpg")
        mout, mp = suite.render(simg, sp, scale=1.0)
        record("pair_close_heads", "synth", simg, mp, mout,
               base6=PREVIEW / "round6_panel" / "pair_close_heads.png",
               base7=PREVIEW / "worn_pair_close_heads.png")

    if not only or "hand_over_face" in only:
        yaw_photo = ROOT / "testimg" / "holding_phone_white_blouse.jpg"
        simg, sp, hand_mask = r7.hand_over_face_case(yaw_photo)
        mout, mp = suite.render(simg, sp, scale=1.0)
        hand_ok = False
        restored = 0.0
        if hand_mask is not None and bool(hand_mask.any()):
            diff = np.abs(mout.astype(np.int16) - simg.astype(np.int16)).max(axis=2)
            restored = float((diff[hand_mask] <= 12).mean())
            hand_ok = restored >= 0.80
        log(f"HAND over face restored={100*restored:.0f}% -> {'PASS' if hand_ok else 'FAIL'}")
        record("hand_over_face", "synth", simg, mp, mout,
               base6=PREVIEW / "round6_panel" / "hand_over_face.png",
               base7=PREVIEW / "worn_hand_over_face.png")

    # ---- 3) multi-person wide-room frames through live pipeline
    if (not args.skip_multi) and ((not only) or any(n in only for n in ("wide_room_5p", "wide_room_6p"))):
        class Dummy:
            def draw_frame(self, *a, **k):
                return {"seg_ms": 0.0, "seg_n": 0, "recolor_ms": 0.0}
        gt_path = ROOT / "testimg" / "r5" / "gt.json"
        if gt_path.exists():
            gt = json.loads(gt_path.read_text(encoding="utf-8"))
            for fn in gt:
                stem = Path(fn).stem
                if only and stem not in only:
                    continue
                saved = cv2.imread(str(ROOT / "testimg" / "r5" / fn))
                raw = cv2.flip(saved, 1)
                proc = live_main.LivePipeline(
                    body, Tracker(), style="recolor", recolor_mod=Dummy(), mode="main",
                    display_width=1280, mirror=True, rotate=0, max_people=DEFAULT_MAX_PEOPLE)
                info = None
                for fi in range(3):
                    tnow = 20.0 + 0.05 * fi
                    _d, info = proc.process_frame(raw, tnow, t_cap=tnow)
                ppl = info["people"] if info else []
                if not ppl:
                    continue
                mout, mp = suite.render(saved, ppl, scale=1.0)
                b6 = PREVIEW / "round6_panel" / f"{stem}.png"
                b7 = PREVIEW / f"worn_{stem}.png"
                record(stem, "multi", saved, mp, mout, base6=b6, base7=b7)

    # ---- 4) CCTV variants (v2 + first others) -- all 36 for gates, previews for v2
    if not args.skip_cctv:
        class Dummy2:
            def draw_frame(self, *a, **k):
                return {"seg_ms": 0.0, "seg_n": 0, "recolor_ms": 0.0}
        cctv_paths = list_cctv(only=only) if only else list_cctv()
        for idx, pth in enumerate(cctv_paths):
            name, variant = parse_cctv_name(pth)
            saved = cv2.imread(str(pth))
            raw = cv2.flip(saved, 1)
            proc = live_main.LivePipeline(
                body, Tracker(), style="recolor", recolor_mod=Dummy2(), mode="main",
                display_width=1280, mirror=True, rotate=0, max_people=DEFAULT_MAX_PEOPLE)
            tnow = 30.0
            _d, info = proc.process_frame(raw, tnow, t_cap=tnow)
            ppl = info["people"] if info else []
            if not ppl:
                log(f"{name + ' ' + variant:32s} {'cctv':9s}   0  (no pose detection; unchanged)")
                rows.append({"name": f"{name} {variant}", "kind": "cctv", "det": 0, "pms": []})
                continue
            mout, mp = suite.render(saved, ppl, scale=1.0)
            b6 = PREVIEW / "round6_cctv_panel" / f"{name}_{variant}.png"
            b7 = PREVIEW / f"worn_cctv_{name}_{variant}.png"
            want_prev = (not args.skip_previews) and b6.exists() and b7.exists()
            want_contact = want_prev and (variant.startswith("v2") or idx < 4)
            record(f"{name} {variant}", "cctv", saved, mp, mout, preview=want_prev, base6=b6, base7=b7,
                   cctv=True, height=360, tag=f"r8_cctv_{name}_{variant}.png", add_contact=want_contact)

    # ---- summaries / gate table
    static = [r for r in rows if r.get("det", 0) > 0 and r["pms"]]
    all_pms = [m for r in static for m in r["pms"]]
    drawn = [m for m in all_pms if not m["skipped_head"] and not math.isnan(m["ratio_h"])]
    ratio_min = min((m["ratio_h"] for m in drawn), default=float("nan"))
    ratio_max = max((m["ratio_h"] for m in drawn), default=float("nan"))
    wsw_max = max((m["ratio_w_sw"] for m in drawn), default=0.0)
    ht_max = max((m["ratio_h_torso"] for m in drawn), default=0.0)
    hid_max = max((m["body_hidden"] for m in all_pms), default=0.0)
    out_max = max((m["head_out"] for m in all_pms if m["real_frac"] >= 0.9), default=0.0)
    nc_total = sum(m["suit_nonclothes"] for m in all_pms)
    nc_skin = sum(m["suit_skin"] for m in all_pms)
    nc_obj = sum(m["suit_obj"] for m in all_pms)
    nc_bg = sum(m["suit_bg"] for m in all_pms)
    sbad = sum(m["straight_bad_suit"] for m in all_pms)
    cbad = sum(m["straight_bad_clip"] for m in all_pms)
    sfrac_max = max((m["straight_frac_suit"] for m in all_pms), default=0.0)
    cfrac_max = max((m["straight_frac_clip"] for m in all_pms), default=0.0)
    gap_total = sum(max(0, m["collar_gap"]) for m in all_pms)
    light_fail = sum(1 for m in all_pms if not m["light_ok"])
    skipped_heads = sum(1 for m in all_pms if m["skipped_head"])
    dark_skips = sum(1 for m in all_pms if m["suit_skipped_dark"])
    g = {
        "ratio_h_min": ratio_min, "ratio_h_max": ratio_max,
        "ratio_h_ok": bool(1.2 <= ratio_min and ratio_max <= 1.5),
        "w_sw_ok": bool(wsw_max <= 1.1),
        "h_torso_ok": bool(ht_max <= 0.75),
        "body_hidden_ok": bool(hid_max <= 0.25),
        "head_out_ok": bool(out_max <= 0.15),
        "suit_nc_ok": bool(nc_total == 0),
        "straight_ok": bool(sbad == 0 and cbad == 0),
    }
    summary = [
        "",
        f"GATE head height / real head height (keypoint hw): min={ratio_min:.3f} max={ratio_max:.3f} "
        f"(required 1.2-1.5) {'PASS' if g['ratio_h_ok'] else 'FAIL'}  [persons counted={len(drawn)}, "
        f"heads skipped real-head-out={skipped_heads}]",
        f"GATE head width / shoulder width max={wsw_max:.3f} (<=1.1) {'PASS' if g['w_sw_ok'] else 'FAIL'}; "
        f"head height / torso length max={ht_max:.3f} (<=0.75) {'PASS' if g['h_torso_ok'] else 'FAIL'}",
        f"GATE body hidden by mascot heads max={100*hid_max:.1f}% (<=25%) {'PASS' if g['body_hidden_ok'] else 'FAIL'}",
        f"GATE head outside frame max={100*out_max:.1f}% (<=15% when real head in frame) "
        f"{'PASS' if g['head_out_ok'] else 'FAIL'}",
        f"GATE suit pixels on non-clothes/held objects/hands/bg={nc_total} "
        f"(skin={nc_skin}, obj={nc_obj}, bg={nc_bg}) (must 0) {'PASS' if g['suit_nc_ok'] else 'FAIL'}",
        f"GATE straight-edge violations: suit={sbad}, clip={cbad} (max frac suit={sfrac_max:.2f}, "
        f"clip={cfrac_max:.2f} of torso) {'PASS' if g['straight_ok'] else 'FAIL'}",
        f"Collar gap px={gap_total} (antialias residual tolerance <=50); lighting fail={light_fail}/{len(all_pms)}; "
        f"dark-suit skips={dark_skips}",
    ]
    summary.append(f"OVERALL: {'ALL PASS' if all(g[k] for k in ('ratio_h_ok', 'w_sw_ok', 'h_torso_ok', 'body_hidden_ok', 'head_out_ok', 'suit_nc_ok', 'straight_ok')) and gap_total <= 50 and light_fail == 0 else 'FAIL'}")
    for s in summary:
        log(s)
    (PREVIEW / "r8_table.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (PREVIEW / "r8_run.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if (not args.skip_previews) and contact:
        make_contact(contact, PREVIEW / "r8_contact.png")
    suite.close()
    try:
        recolor._close_segmenter()
    except Exception:
        pass
    print(f"done in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
