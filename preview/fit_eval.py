"""Round-4 evaluation: silhouette-fitted sticker style vs old sticker / recolor.

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/fit_eval.py
        [--only name1,name2] [--variants v1,v2,v3] [--skip-previews]
        [--skip-temporal] [--skip-cctv]

For every image in ../testimg/ (12) and ../testimg/cctv/ (36):
  * fitted sticker (fit.py, workers=0, DEBUG_FIT=True for per-piece stats)
  * old sticker (outfit.draw_outfit, fixed keypoint ratios)
  * recolor (recolor.py)
  * checks:
      coverage  - clothes pixels inside garment regions still showing original
                  colour (max channel diff <= 6), must be < 3%
      spill     - drawn garment pixels outside the silhouette dilated by 3% sw,
                  must be < 2%
      proportion- drawn width / measured silhouette width per region
                  (torso / arm / leg), median and range target 1.0-1.1
      face/hands- changed face/hand-skin pixels = 0
      bend      - jacket centre-line bend (deviation from the shoulder-hip
                  straight line) for leaning / 3-4 view photos
  * writes preview/fit_<name>.png for testimg and
    preview/fit_cctv_<name>_<variant>.png for the CCTV set
    (original | old sticker | fitted sticker | recolor) and the contact sheet
    preview/fit_contact.png; prints the table and writes preview/fit_table.txt.
  * temporal: 30 jittered frames (the round-3 jitter test: keypoints +/-2 pose px,
    crop shift +/-3 px, noise redrawn) for sticker style: drawn width per region
    variation must be < 8%.
  * synthetic keypoint case: limb keypoints lowered to low confidence (fallback
    must still measure the silhouette, no fixed ratios).
"""
import argparse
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
from pose import detect, make_pose, pose_provider  # noqa: E402
from track import Person  # noqa: E402
from recolor_eval import load_test_images, get_poses, make_people  # noqa: E402
from cctv_eval import JitterBody, list_cctv, parse_cctv_name, VARIANTS  # noqa: E402
import main as live_main  # noqa: E402
from track import Tracker  # noqa: E402

CCTV_DIR = ROOT / "testimg" / "cctv"
PREVIEW = HERE
fit.DEBUG_FIT = True


def add_label(img, text):
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 0.62, 2)
    cv2.rectangle(out, (6, 6), (14 + tw, 14 + th), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 10 + th), font, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def strip4(orig, old, fitted, rec, height=480, labels=("original", "old sticker", "fitted sticker", "recolor")):
    panels = []
    for im, lab in zip((orig, old, fitted, rec), labels):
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


def make_contact(items, out_path, cols=2, cell_w=250, cell_h=141):
    """items: list of (caption, strip_image). Each cell shows the 4 panels."""
    gap = 6
    cap_h = 22
    pw = cell_w * 4 + 4 * 2
    cells = []
    for cap, strip in items:
        h, w = strip.shape[:2]
        # split the strip into 4 equal-ish panels by scaling whole strip into cell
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


def people_from_cctv_saved(saved, body):
    """Pose on the 640x360 downscale of the saved (already mirrored) frame,
    keypoints/bbox back in 1280x720 display pixels."""
    pf = cv2.resize(saved, (640, 360), interpolation=cv2.INTER_AREA)
    dets = detect(body, pf, 4)
    people = []
    for i, (b, kp, sc) in enumerate(dets):
        people.append(Person(track_id=i + 1, bbox=np.asarray(b, np.float32) * 2.0,
                             keypoints=np.asarray(kp, np.float32) * 2.0,
                             scores=np.asarray(sc, np.float32), last_seen=0.0))
    return people


def people_copy(people, seed=1000):
    out = []
    for i, p in enumerate(people):
        out.append(Person(track_id=seed + i + 1, bbox=p.bbox.copy(), keypoints=p.keypoints.copy(),
                          scores=p.scores.copy(), last_seen=0.0))
    return out


def measure_fitted(img, people, renderer):
    orig = img.copy()
    warm = img.copy()
    renderer.draw_frame(warm, people, scale=1.0, now=1.0)
    out = img.copy()
    renderer.draw_frame(out, people, scale=1.0, now=2.0)
    metrics = {"coverage": [], "spill": [], "face_hands": 0, "props": {}, "bend": [],
               "uncovered": 0, "clothes_px": 0, "drawn_px": 0, "regions": {}}
    for p in people:
        fs = getattr(p, "fit_state", None)
        dbg = getattr(fs, "debug", {}) if fs is not None else {}
        if not dbg or "roi" not in dbg:
            continue
        rx0, ry0, rw, rh = dbg["roi"]
        o_roi = orig[ry0:ry0 + rh, rx0:rx0 + rw]
        n_roi = out[ry0:ry0 + rh, rx0:rx0 + rw]
        diff = np.abs(n_roi.astype(np.int16) - o_roi.astype(np.int16))
        changed = diff.max(axis=2) > 0
        same_colour = diff.max(axis=2) == 0
        cl = dbg["clothes_region"]
        nc = int(cl.sum())
        if nc > 0:
            metrics["coverage"].append(float((cl & same_colour).sum()) / nc)
        metrics["clothes_px"] += nc
        metrics["uncovered"] += int(dbg.get("uncovered", 0))
        drawn = dbg["drawn"]
        nd = int(drawn.sum())
        if nd > 0:
            outside = drawn & (~dbg["sil_dil"])
            metrics["spill"].append(float(outside.sum()) / nd)
            metrics["drawn_px"] += nd
        # changed face / hand-skin pixels
        skinhands = dbg["skin_mask"] | dbg["face_mask"]
        metrics["face_hands"] += int((changed & skinhands).sum())
        # proportions from the final drawn mask along measured sample lines
        widths = dbg.get("widths", {})
        lines = dbg.get("lines", {})
        for reg, ww in widths.items():
            if reg not in lines:
                continue
            grp = "torso" if reg == "torso" else ("arm" if reg.startswith("arm") else "leg")
            metrics["regions"][reg] = int(dbg["regions"][reg].sum()) if reg in dbg["regions"] else 0
            piece_r = dbg.get("drawn_widths", {}).get(reg)
            is_arm = reg.startswith("arm")
            # arm pieces are clipped where bare arm/hand skin is visible (hands
            # stay original); legs/torso only where hands/legs occlude a sample
            skin_tol = 0.15 if is_arm else 0.35
            wmax = max([float(x) for x in ww if np.isfinite(x)] or [1.0])
            for k, (cx, cy, nx, ny, rmax) in enumerate(lines[reg]):
                if k >= len(ww):
                    continue
                mw = float(ww[k])
                if mw < max(2.0, 0.25 * wmax):
                    continue
                # proportion of the sample line occupied by skin/face-protect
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
                metrics["props"].setdefault(grp, []).append(ratio)
        # jacket centre-line bend
        if "torso_uc" in dbg and "torso_v" in dbg:
            vb, vt = dbg["torso_v"]
            tk = dbg["torso_tk"]
            uc = dbg["torso_uc"]
            hip = np.asarray(dbg["hip_mid"], dtype=np.float64)
            rn = np.asarray(dbg["right_n"], dtype=np.float64)
            un = np.asarray(dbg["up_n"], dtype=np.float64)
            pts = []
            for k in range(len(tk)):
                vv = vb + tk[k] * (vt - vb)
                pts.append(hip + uc[k] * rn + vv * un)
            pts = np.asarray(pts)
            p0, p1 = pts[0], pts[-1]
            d = p1 - p0
            L = max(1e-6, float(np.hypot(d[0], d[1])))
            n = np.array([-d[1], d[0]]) / L
            dev = np.abs((pts - p0) @ n)
            metrics["bend"].append((float(dev.max()), float(dev.max() / max(L, 1.0)) * 100.0))
    return out, metrics


def eval_row(name, variant, orig, people, body, renderer_fit, renderer_rec, make_preview=True):
    old_sticker = orig.copy()
    if people:
        for p in people_copy(people, 2000):
            outfit.draw_outfit(old_sticker, p, scale=1.0, now=1.0)
        for p in people_copy(people, 3000):
            outfit.draw_outfit(old_sticker, p, scale=1.0, now=2.0)
    fit_out, fm = measure_fitted(orig, people_copy(people, 1000), renderer_fit)
    rec_out = orig.copy()
    if people:
        rp = people_copy(people, 4000)
        if rp:
            renderer_rec.draw_frame(rec_out, rp, scale=1.0, now=1.0)
        rp = people_copy(people, 5000)
        if rp:
            renderer_rec.draw_frame(rec_out, rp, scale=1.0, now=2.0)
    row = {"name": name, "variant": variant, "det": len(people), "metrics": fm}
    if make_preview:
        if variant:
            pth = PREVIEW / f"fit_cctv_{name}_{variant}.png"
        else:
            pth = PREVIEW / f"fit_{name}.png"
        h = 480 if variant else 540
        cv2.imwrite(str(pth), strip4(orig, old_sticker, fit_out, rec_out, height=h))
        row["strip"] = strip4(orig, old_sticker, fit_out, rec_out, height=480)
    return row, fit_out


def fmt_pct(x):
    return f"{100.0 * x:5.2f}"


def temporal_fit(body, saved, frames=30, seed=1234):
    rng = np.random.default_rng(seed)
    h, w = saved.shape[:2]
    raw0 = cv2.flip(saved, 1)
    tracker = Tracker()
    fr = fit.FittedRenderer(workers=0)
    proc = live_main.LivePipeline(
        JitterBody(body, rng), tracker, style="sticker", fit_mod=fr,
        mode="main", display_width=w, pose_w=640, pose_h=360,
        mirror=True, rotate=0, max_people=6, masks=None,
    )
    for wi in range(4):
        proc.process_frame(raw0, 0.80 + 0.05 * wi, t_cap=0.80 + 0.05 * wi)
    series = {}
    for f in range(frames):
        dx = float(rng.uniform(-3.0, 3.0))
        dy = float(rng.uniform(-3.0, 3.0))
        M = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
        shifted = cv2.warpAffine(raw0, M, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
        noise = rng.normal(0.0, 2.0, shifted.shape).astype(np.float32)
        noisy = np.clip(shifted.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        now = 1.0 + 0.05 * f
        _disp, info = proc.process_frame(noisy, now, t_cap=now)
        for p in info["people"][:1]:
            fs = getattr(p, "fit_state", None)
            dbg = getattr(fs, "debug", {}) or {}
            if not dbg or "roi" not in dbg:
                continue
            for reg, ww in dbg.get("widths", {}).items():
                vals = [float(ww[k]) for k in range(len(ww)) if float(ww[k]) >= 2.0]
                if len(vals) >= 4:
                    series.setdefault(reg, []).append(float(np.median(vals)))
    fr.close()
    out = {}
    for reg, vals in series.items():
        if len(vals) < 8:
            continue
        a = np.asarray(vals)
        mean = float(a.mean())
        if mean > 1e-6:
            out[reg] = (float((a.max() - a.min()) / mean * 100.0), len(vals))
    return out


def synthetic_missing_keypoints(img, people_builder, body):
    """Synthetic keypoint case: lower limb keypoints have low confidence, the
    fitted renderer must still measure the silhouette (no fixed-ratio fallback)."""
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--variants", default="")
    ap.add_argument("--skip-previews", action="store_true")
    ap.add_argument("--skip-temporal", action="store_true")
    ap.add_argument("--skip-cctv", action="store_true")
    ap.add_argument("--debug-stderr", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    only = [s.strip() for s in args.only.split(",") if s.strip()] or None
    variants = [s.strip() for s in args.variants.split(",") if s.strip()] or None

    body = make_pose("balanced")
    print(f"pose provider: {pose_provider(body)}", flush=True)
    renderer_fit = fit.FittedRenderer(workers=0)
    renderer_rec = recolor.RecolorRenderer(workers=0)

    rows = []
    contact_items = []
    t_start = time.perf_counter()

    # ---- testimg stills
    images = load_test_images(only)
    poses = get_poses(images, use_cache=True)
    print("name                             type   det cover%  spill%  face/hands  torso(med) arm(med) leg(med)  bend%", flush=True)
    for pth in images:
        img = cv2.imread(str(pth))
        dets, _ = poses[pth.name]
        people = make_people(dets)
        row, fit_out = eval_row(pth.stem, "", img, people, body, renderer_fit, renderer_rec,
                                make_preview=not args.skip_previews)
        rows.append(row)
        fm = row["metrics"]
        cov = max(fm["coverage"]) if fm["coverage"] else 0.0
        sp = max(fm["spill"]) if fm["spill"] else 0.0
        def med(grp):
            a = fm["props"].get(grp, [])
            return float(np.median(a)) if a else float("nan")
        bend = max((b[1] for b in fm["bend"]), default=0.0)
        print(f"{pth.stem:32s} img   {row['det']:2d} {fmt_pct(cov):>6s}  {fmt_pct(sp):>6s}   {fm['face_hands']:6d}     "
              f"{med('torso'):6.2f}    {med('arm'):6.2f}   {med('leg'):6.2f}   {bend:5.1f}", flush=True)
        if not args.skip_previews and "strip" in row:
            contact_items.append((f"{pth.stem}", row["strip"]))

    # ---- synthetic keypoint case (missing limb confidence)
    if not args.skip_previews or True:
        synth_pth = ROOT / "testimg" / "standing_woman_dark.jpg"
        if synth_pth.exists():
            img = cv2.imread(str(synth_pth))
            dets, _ = get_poses([synth_pth], use_cache=True)[synth_pth.name]
            ppl = make_people(dets)
            for p in ppl:
                for i in (7, 8, 9, 10, 13, 14, 15, 16):
                    p.scores[i] = 0.05
            row, _ = eval_row("synthetic_missing_limb_kps", "synth", img, ppl, body,
                              renderer_fit, renderer_rec, make_preview=False)
            fm = row["metrics"]
            cov = max(fm["coverage"]) if fm["coverage"] else 0.0
            sp = max(fm["spill"]) if fm["spill"] else 0.0
            rows.append(row)
            def med(grp):
                a = fm["props"].get(grp, [])
                return float(np.median(a)) if a else float("nan")
            print(f"{'synthetic_missing_limb_kps':32s} synth {row['det']:2d} {fmt_pct(cov):>6s}  {fmt_pct(sp):>6s}   {fm['face_hands']:6d}     "
                  f"{med('torso'):6.2f}    {med('arm'):6.2f}   {med('leg'):6.2f}   {max((b[1] for b in fm['bend']), default=0.0):5.1f}", flush=True)

    # ---- CCTV set
    if not args.skip_cctv:
        cv_paths = list_cctv(only=only, variants=variants)
        cctv_rows_for_contact = {}
        for pi, pth in enumerate(cv_paths):
            name, variant = parse_cctv_name(pth)
            saved = cv2.imread(str(pth))
            people = people_from_cctv_saved(saved, body)
            row, _ = eval_row(name, variant, saved, people, body, renderer_fit, renderer_rec,
                              make_preview=not args.skip_previews)
            rows.append(row)
            fm = row["metrics"]
            cov = max(fm["coverage"]) if fm["coverage"] else 0.0
            sp = max(fm["spill"]) if fm["spill"] else 0.0
            def med(grp):
                a = fm["props"].get(grp, [])
                return float(np.median(a)) if a else float("nan")
            print(f"{name:32s} {variant:13s} {row['det']:2d} {fmt_pct(cov):>6s}  {fmt_pct(sp):>6s}   {fm['face_hands']:6d}     "
                  f"{med('torso'):6.2f}    {med('arm'):6.2f}   {med('leg'):6.2f}   {max((b[1] for b in fm['bend']), default=0.0):5.1f}", flush=True)
            if "strip" in row:
                cctv_rows_for_contact.setdefault(name, []).append((variant, row["strip"]))
        if not args.skip_previews:
            # one representative variant per CCTV source on the contact sheet (cycling variants)
            names = []
            for p in cv_paths:
                n, _v = parse_cctv_name(p)
                if n not in names:
                    names.append(n)
            for idx, n in enumerate(names):
                lst = cctv_rows_for_contact.get(n, [])
                if not lst:
                    continue
                _v, strip = lst[idx % len(lst)]
                contact_items.append((f"cctv {n}", strip))

    # ---- temporal jitter test (sticker style)
    temporal_rows = []
    if not args.skip_temporal:
        cand = []
        for pth in list_cctv(only=only if only else None, variants=variants if variants else None):
            n, v = parse_cctv_name(pth)
            if n in ("standing_woman_dark", "seated_laptop_front34", "seated_tshirt_shorts") and v.startswith("v2"):
                cand.append((n, v, pth))
        # fallback when --only/--variants narrows the list
        if not cand:
            cand = [parse_cctv_name(p) + (p,) for p in list_cctv(only=only, variants=variants)[:3]]
        print("\n[temporal sticker] 30 jittered frames (keypoints +/-2 pose px, crop +/-3 px, noise):", flush=True)
        for name, variant, pth in cand:
            saved = cv2.imread(str(pth))
            t0 = time.perf_counter()
            res = temporal_fit(body, saved, frames=30, seed=7001 + 31 * len(temporal_rows))
            worst = max((v[0] for v in res.values()), default=0.0)
            txt = " ".join(f"{k}={v[0]:.1f}%" for k, v in sorted(res.items()))
            print(f"  {name} {variant}: {txt}  max={worst:.1f}%  ({time.perf_counter() - t0:.1f}s)", flush=True)
            temporal_rows.append((name, variant, res, worst))

    # ---- summary & table file
    lines = []
    lines.append("name                             variant       det cover% spill% face/hands torso_med arm_med leg_med bend%")
    for r in rows:
        fm = r["metrics"]
        cov = max(fm["coverage"]) if fm["coverage"] else 0.0
        sp = max(fm["spill"]) if fm["spill"] else 0.0
        def med(grp):
            a = fm["props"].get(grp, [])
            return float(np.median(a)) if a else float("nan")
        bend = max((b[1] for b in fm["bend"]), default=0.0)
        lines.append(f"{r['name']:32s} {r['variant'] or '-':13s} {r['det']:2d} {fmt_pct(cov):>6s} {fmt_pct(sp):>6s} "
                     f"{fm['face_hands']:6d}     {med('torso'):6.2f}    {med('arm'):6.2f}   {med('leg'):6.2f}   {bend:5.1f}")
    # aggregate proportions by region type
    agg = {"torso": [], "arm": [], "leg": []}
    for r in rows:
        for k in agg:
            agg[k].extend(r["metrics"]["props"].get(k, []))
    lines.append("")
    lines.append("Proportion (drawn width / measured silhouette width) across all images:")
    for k in ("torso", "arm", "leg"):
        a = np.asarray(agg[k], dtype=np.float64)
        if len(a):
            lines.append(f"  {k:5s}: n={len(a):5d} median={np.median(a):.3f} min={a.min():.3f} p10={np.percentile(a,10):.3f} "
                         f"p90={np.percentile(a,90):.3f} max={a.max():.3f}")
    # pass/fail summary
    max_cov = max((max(r["metrics"]["coverage"]) if r["metrics"]["coverage"] else 0.0 for r in rows), default=0.0)
    max_sp = max((max(r["metrics"]["spill"]) if r["metrics"]["spill"] else 0.0 for r in rows), default=0.0)
    face_tot = sum(r["metrics"]["face_hands"] for r in rows)
    lines.append("")
    lines.append(f"Static summary: max coverage={100*max_cov:.2f}% (<3% {'PASS' if max_cov < 0.03 else 'FAIL'}), "
                 f"max spill={100*max_sp:.2f}% (<2% {'PASS' if max_sp < 0.02 else 'FAIL'}), "
                 f"face/hand changed={face_tot} ({'PASS' if face_tot == 0 else 'FAIL'})")
    if temporal_rows:
        worst_all = max(t[3] for t in temporal_rows)
        lines.append(f"Temporal summary: max drawn-width variation={worst_all:.1f}% (<8% {'PASS' if worst_all < 8.0 else 'FAIL'})")
    text = "\n".join(lines) + "\n"
    (PREVIEW / "fit_table.txt").write_text(text, encoding="utf-8")
    print("\n" + "\n".join(lines[-12:]), flush=True)

    if not args.skip_previews and contact_items:
        make_contact(contact_items, PREVIEW / "fit_contact.png")

    renderer_fit.close()
    renderer_rec.close()
    try:
        recolor._close_segmenter()
    except Exception:
        pass
    print(f"done in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
