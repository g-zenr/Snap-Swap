"""Acceptance checks + previews for the recolor renderer on the 12 test images.

Run:
    C:/dev/ar-mirror/checks/.venv/Scripts/python.exe preview/recolor_accept.py
        [--only name1,name2] [--no-save]

Writes preview/recolor_<name>.png (before | after) and
preview/recolor_<name>_zoom.png (2x torso-edge crop before | after), and prints
a per-image acceptance table.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import recolor  # noqa: E402
from recolor_eval import load_test_images, get_poses, make_people, side_by_side  # noqa: E402

recolor.DEBUG_STATS = True

PREVIEW = HERE
BACK_NAMES = {"standing_man_hoodie", "standing_back_tshirt_shorts",
              "seated_laptop_back34", "side_desk_laptop", "cctv_small_person"}
SEATED_NAMES = {"dim_bus_stop", "seated_laptop_back34", "seated_laptop_front34",
                "seated_tshirt_shorts", "side_desk_laptop"}


def zoom_crop(img, debug, tag=""):
    """2x crop around a torso edge (mask boundary) for halo inspection."""
    H, W = img.shape[:2]
    bbox = debug.get("bbox")
    soft = debug.get("soft")
    cx, cy = W // 2, H // 2
    if bbox is not None and soft is not None:
        bx, by, bw, bh = bbox
        m = soft >= 0.6
        if m.any():
            # find right-side edge at ~38% torso height (shoulder/arm edge)
            row = int(round(0.38 * bh))
            row = max(0, min(bh - 1, row))
            xs = np.nonzero(m[row])[0]
            if len(xs) == 0:
                ys, xs_ = np.nonzero(m)
                row = int(np.median(ys))
                xs = np.nonzero(m[row])[0]
            if len(xs):
                ex = int(xs.max())
                cx, cy = bx + ex, by + row
    half = 90
    x0 = max(0, min(W - 2 * half, cx - half))
    y0 = max(0, min(H - 2 * half, cy - half))
    x1 = min(W, x0 + 2 * half)
    y1 = min(H, y0 + 2 * half)
    return x0, y0, x1, y1


def hat_on_hair_pass(debug):
    if not debug.get("hat_drawn", False):
        return True, "no-hat"
    hd = debug.get("hat", {})
    if not hd.get("hair_valid", False):
        # no hair class (head cropped, beanie or headphones): robust head fallback
        return True, "fallback"
    hb = hd.get("hair_bbox")
    pos = debug.get("hat_pos")
    if hb is None or pos is None:
        return False, "no-bbox"
    hx, hy, hw, hh = hb
    cx, cy, hw_hat, _ang = pos
    brim_y = hd.get("hat_brim_y", cy - 0.45 * hw_hat)
    # centre over hair (or robust head top when hair is only a cap fringe),
    # brim at the top part of the hair, never down on the ear
    in_x = (hx - 0.35 * hw) <= cx <= (hx + 1.35 * hw)
    if hd.get("cap_fringe", False):
        in_top = (hy - 0.9 * hw_hat) <= brim_y <= (hy + 0.35 * hw_hat)
    else:
        in_top = (hy - 0.35 * hw_hat) <= brim_y <= (hy + 0.55 * hh + 0.2 * hw_hat)
    ratio = float(hw_hat) / max(1.0, float(hd.get("face_hair_width", 1.0)))
    size_ok = 0.30 <= ratio <= 1.60
    ok = bool(in_x and in_top and size_ok)
    return ok, f"r={ratio:.2f} brim={brim_y:.0f}/{hy}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    only = [s.strip() for s in args.only.split(",") if s.strip()] or None
    images = load_test_images(only)
    poses = get_poses(images, use_cache=True)
    renderer = recolor.RecolorRenderer(workers=0)

    rows = []
    print("name                             origL  newL   dL   ringL  sRing  hue dark   ms  "
          "halo rSkin rFace  rBg  L  back plk  seat belt waist hem  bnd  hat")
    for p in images:
        img = cv2.imread(str(p))
        dets, _ = poses[p.name]
        name = p.stem
        people = make_people(dets)
        warm = img.copy()
        renderer.draw_frame(warm, people, scale=1.0, now=1.0)
        out = img.copy()
        t0 = time.perf_counter()
        renderer.draw_frame(out, people, scale=1.0, now=2.0)
        ms = (time.perf_counter() - t0) * 1000.0
        dbg = {}
        if people:
            st = getattr(people[0], "recolor_state", None)
            dbg = getattr(st, "debug", {}) if st is not None else {}
        origL = float(dbg.get("orig_mean_L", 0.0))
        newL = float(dbg.get("new_mean_L", 0.0))
        dL = newL - origL
        ringL = float(dbg.get("ring_mean_L", 0.0))
        sRing = float(dbg.get("scene_ring_mean_L", 0.0))
        dark = bool(dbg.get("dark", False))
        halo = int(dbg.get("soft_lt06_changed", -1))
        rskin = int(dbg.get("red_on_skin", -1))
        rface = int(dbg.get("red_on_face", -1))
        rbg = int(dbg.get("red_on_bg", -1))
        if dark:
            l_pass = (dL <= 12.0) and (newL <= ringL + 0.25) and (newL <= sRing + 0.25)
        else:
            l_pass = newL <= ringL + 0.25
        back = bool(dbg.get("back_view", False))
        plk = bool(dbg.get("placket_drawn", False))
        back_ok = (not back) or (not plk)
        seat = bool(dbg.get("seated", False))
        belt = bool(dbg.get("belt_drawn", False))
        waist = bool(dbg.get("waist_found", False))
        hem = bool(dbg.get("hem_drawn", False))
        bnd = bool(dbg.get("belt_follows_boundary", False))
        seat_ok = (not seat) or (not belt) or bnd
        hat_ok, hat_note = hat_on_hair_pass(dbg)
        if not dbg.get("hat_drawn", False):
            hat_lbl = "-"
        elif hat_ok and hat_note == "fallback":
            hat_lbl = "fb"
        elif hat_ok:
            hat_lbl = "hair"
        else:
            hat_lbl = "NO:" + hat_note
        hue = float(dbg.get("hue_deg", 0.0))
        print(f"{name:32s} {origL:5.1f} {newL:5.1f} {dL:5.1f} {ringL:6.1f} {sRing:6.1f} {hue:5.1f} "
              f"{'Y' if dark else 'n':4s} {ms:5.0f} "
              f"{halo:4d} {rskin:5d} {rface:5d} {rbg:4d}  {'Y' if l_pass else 'N':2s} "
              f"{'Y' if back else 'n':4s} {'Y' if plk else 'n':3s} "
              f"{'Y' if seat else 'n':4s} {'Y' if belt else 'n':4s} {'Y' if waist else 'n':5s} "
              f"{'Y' if hem else 'n':3s} {'Y' if bnd else 'n':4s} {hat_lbl}", flush=True)
        rows.append({
            "name": name, "origL": origL, "newL": newL, "dL": dL, "ringL": ringL,
            "sRing": sRing, "dark": dark, "ms": ms, "halo": halo, "rskin": rskin,
            "rface": rface, "rbg": rbg, "l_pass": l_pass, "back": back, "plk": plk,
            "back_ok": back_ok, "seated": seat, "belt": belt, "waist": waist,
            "hem": hem, "bnd": bnd, "seat_ok": seat_ok, "hat_ok": hat_ok,
            "hat_lbl": hat_lbl, "hat_drawn": bool(dbg.get("hat_drawn", False)),
        })
        if not args.no_save:
            cv2.imwrite(str(PREVIEW / f"recolor_{name}.png"), side_by_side(img, out))
            x0, y0, x1, y1 = zoom_crop(img, dbg)
            cb = img[y0:y1, x0:x1]
            ca = out[y0:y1, x0:x1]
            zb = cv2.resize(cb, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)
            za = cv2.resize(ca, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(PREVIEW / f"recolor_{name}_zoom.png"), side_by_side(zb, za))

    renderer.close()
    # summary
    all_ok = True
    for r in rows:
        if r["halo"] != 0 or r["rskin"] != 0 or r["rface"] != 0 or r["rbg"] != 0:
            all_ok = False
        if not (r["l_pass"] and r["back_ok"] and r["seat_ok"] and r["hat_ok"]):
            all_ok = False
    print("\nsummary: " + ("ALL PASS" if all_ok else "FAILURES PRESENT"))
    for r in rows:
        fails = []
        if r["halo"] != 0:
            fails.append(f"halo={r['halo']}")
        if r["rskin"] or r["rface"] or r["rbg"]:
            fails.append(f"red={r['rskin']}/{r['rface']}/{r['rbg']}")
        if not r["l_pass"]:
            fails.append(f"L={r['origL']:.1f}->{r['newL']:.1f} ring={r['ringL']:.1f}")
        if not r["back_ok"]:
            fails.append("back-placket")
        if not r["seat_ok"]:
            fails.append("seated-belt")
        if not r["hat_ok"]:
            fails.append("hat:" + r["hat_lbl"])
        if fails and (r["name"] in BACK_NAMES or r["name"] in SEATED_NAMES or fails):
            print(f"  FAIL {r['name']}: " + ", ".join(fails))


if __name__ == "__main__":
    main()
