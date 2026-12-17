import utils.transport
import utils.session
import os
import sys

# Keep FFmpeg quiet (it ignores these for some messages, hence the fd guard below).
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay",
)

# STDERR GUARD: redirect OS-level fd 2 to devnull for the whole process, before cv2 is imported.
if "--debug-stderr" not in sys.argv:
    _devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(_devnull_fd, 2)
    os.close(_devnull_fd)


def _excepthook(exc_type, exc, tb):
    # Never print the exception message: it can contain the RTSP URL or credentials.
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    where = f"{tb.tb_frame.f_code.co_filename}:{tb.tb_lineno}" if tb is not None else "unknown"
    print(f"error: {exc_type.__name__} at {where}", flush=True)


sys.excepthook = _excepthook

import argparse
import threading
import time
from collections import deque

_T_STARTUP = time.perf_counter()

import cv2
import numpy as np

from camera import LatestFrameReader, rtsp_target
from faces import FaceWorker
from outfit import (
    _composite_rgba,
    _darken_mask,
    _round_rect_into,
    _round_rect_mask,
    draw_outfit,
    name_tag,
)
from pose import DEFAULT_MAX_PEOPLE, LivePose, detect, make_pose, pose_provider, warmup_pose
from track import Tracker

WINDOW_TITLE = "AR Christmas mirror"
BANNER_TEXT = "Live AR, nothing is recorded"
POSE_W, POSE_H = 640, 360


def parse_args():
    ap = argparse.ArgumentParser(description="AR Christmas mirror prototype (nothing is recorded).")
    ap.add_argument("--env-file", default=None, help="path to .env with CAMERA_* vars")
    ap.add_argument("--source", default=None, help="webcam index or video file path (testing; overrides camera)")
    ap.add_argument("--no-main", action="store_true", help="skip face recognition (and main stream in sub display mode)")
    ap.add_argument("--display", choices=["main", "sub"], default="main", help="which stream feeds the display (default main)")
    ap.add_argument("--display-width", type=int, default=1280, help="display width in pixels for --display main (default 1280)")
    ap.add_argument("--mode", choices=["balanced", "lightweight"], default="balanced")
    ap.add_argument("--style", choices=["recolor", "sticker", "mascot", "mascot+recolor"], default="recolor",
                    help="outfit style: recolor (default), sticker, mascot (cartoon mascot head, real clothes) or mascot+recolor")
    ap.add_argument("--no-frame", action="store_true",
                    help="mascot styles: turn off the festive screen dressing (title frame, sparkles, snow, badge)")
    ap.add_argument("--no-suit", action="store_true",
                    help="mascot style: skip the character body costume (show real clothes; mascot+recolor falls back to Santa red)")
    ap.add_argument("--max-people", type=int, default=DEFAULT_MAX_PEOPLE)
    ap.add_argument("--rotate", type=int, choices=[0, 90, 270], default=0)
    ap.add_argument("--scale", type=float, default=2.0, help="display upscale factor for --display sub")
    ap.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True, help="horizontal mirror, like a real mirror (default on)")
    ap.add_argument("--hud", action="store_true", help="show the debug HUD at startup ('h' toggles it)")
    ap.add_argument("--fullscreen", action="store_true", help="open the window fullscreen ('f' toggles it)")
    ap.add_argument(
        "--mask",
        action="append",
        default=[],
        metavar="x,y,w,h",
        help="blur a rectangle in display pixels before mirroring (repeatable)",
    )
    ap.add_argument("--clock", action="store_true", help="draw time.time() %% 100 (3 decimals) top-right")
    ap.add_argument("--benchmark", type=float, default=None, metavar="SECONDS", help="headless benchmark duration")
    ap.add_argument("--debug-stderr", action="store_true", help="do not redirect fd 2 to devnull")
    ap.add_argument("--debug-faces", action="store_true", help="print per-attempt face diagnostics to stdout")
    ap.add_argument("--debug-mascot", action="store_true",
                    help="print a privacy-safe numeric mascot log once per second to stdout "
                         "(no images, names or embeddings; nothing written to disk)")
    return ap.parse_args()


def parse_masks(specs):
    out = []
    for s in specs or []:
        try:
            parts = [int(float(p.strip())) for p in str(s).split(",")]
            if len(parts) != 4:
                raise ValueError
            x, y, w, h = parts
            if w <= 0 or h <= 0:
                raise ValueError
            out.append((x, y, w, h))
        except Exception:
            print(f"warning: ignoring bad --mask {s!r}", flush=True)
    return out


def apply_masks(img, masks):
    H, W = img.shape[:2]
    for x, y, w, h in masks:
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W, x + w), min(H, y + h)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        k = max(11, min(x2 - x1, y2 - y1) // 3) | 1
        k = min(k, 61)
        img[y1:y2, x1:x2] = cv2.GaussianBlur(img[y1:y2, x1:x2], (k, k), 0)


def rotate_frame(frame, rotate):
    if rotate == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rotate == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def _needs_face(people, now):
    for p in people:
        if float(p.scores[0]) > 0.3 and now - p.last_face_try_t >= 1.0:
            return True
    return False


def _apply_face_result(p, name, score, last_match_t, last_try_t, now):
    """Apply one drained FaceWorker result to track `p`.

    Returns True when the name state changed.  A match whose last_match_t is
    older than the track's latest name clear (track.Person.name_clear_t) or
    overlap start (track.Person.overlap_since) is a stale in-flight result and
    is ignored, so it can never put a name back for even one frame.
    """
    p.last_face_try_t = last_try_t
    p.match_score = score
    if name is None:
        return False
    if name == "":
        # A clear is always safe, but do not let a stale clear wipe a newer
        # match that was confirmed after the worker's attempt started.
        if float(last_try_t) >= float(p.last_match_t):
            p.name = None
            p.last_match_t = 0.0
            if now > getattr(p, "name_clear_t", 0.0):
                p.name_clear_t = float(now)
        return True
    block_t = max(float(getattr(p, "name_clear_t", 0.0)),
                  float(getattr(p, "overlap_since", 0.0)))
    if float(last_match_t) < block_t:
        return False
    p.name = name
    p.last_match_t = last_match_t
    return True


def _text(img, text, org, scale=0.55, color=(255, 255, 255), thick=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, text, org, font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, color, thick, cv2.LINE_AA)


def make_starting_frame(W, H):
    """Simple dark frame with a 'Starting...' message shown while models,
    segmenter workers and mascot asset/collar caches warm up."""
    W, H = max(160, int(W)), max(90, int(H))
    img = np.zeros((H, W, 3), dtype=np.uint8)
    # soft vertical gradient
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    img[..., 0] = (30 + 14 * (1.0 - yy)).astype(np.uint8)
    img[..., 1] = (18 + 10 * (1.0 - yy)).astype(np.uint8)
    img[..., 2] = (14 + 8 * (1.0 - yy)).astype(np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = max(0.8, min(2.2, W / 620.0))
    th = max(2, int(round(fs * 2.0)))
    text = "Starting..."
    (tw, tht), _base = cv2.getTextSize(text, font, fs, th)
    cx, cy = W // 2 - tw // 2, H // 2 + tht // 2
    cv2.putText(img, text, (cx + 2, cy + 2), font, fs, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, text, (cx, cy), font, fs, (238, 244, 255), th, cv2.LINE_AA)
    fs2 = max(0.45, fs * 0.36)
    (tw2, th2), _b2 = cv2.getTextSize(BANNER_TEXT, font, fs2, 1)
    cv2.putText(img, BANNER_TEXT, (W // 2 - tw2 // 2, cy + int(tht * 1.2)), font, fs2,
                (190, 200, 214), 1, cv2.LINE_AA)
    return img


def draw_banner(img):
    """Small semi-transparent rounded pill at the bottom centre."""
    H, W = img.shape[:2]
    font = cv2.FONT_HERSHEY_DUPLEX
    fs = max(0.38, min(0.58, W / 2300.0))
    thick = max(1, int(round(fs * 1.6)))
    (tw, th), base = cv2.getTextSize(BANNER_TEXT, font, fs, thick)
    pad_x = max(11, int(round(th * 0.85)))
    pad_y = max(5, int(round(th * 0.42)))
    bw = tw + 2 * pad_x
    bh = th + base + 2 * pad_y
    x1 = (W - bw) // 2
    y2 = H - max(8, int(round(H * 0.022)))
    y1 = y2 - bh
    S = 2
    margin = 6
    ox, oy = x1 - margin, y1 - margin
    rw, rh = bw + 2 * margin, bh + 2 * margin
    big = np.zeros((rh * S, rw * S, 4), dtype=np.uint8)
    radius = bh * S // 2
    dx, dy = margin * S, margin * S
    pm = _round_rect_mask(rh * S, rw * S, dx, dy, dx + bw * S, dy + bh * S, radius)
    big[dy:dy + bh * S, :, :3] = 20
    big[..., 3] = (pm.astype(np.float32) * 0.56).astype(np.uint8)
    tx = dx + pad_x * S
    ty = dy + pad_y * S + th * S
    cv2.putText(big, BANNER_TEXT, (tx, ty), font, fs * S, (255, 255, 255, 255), thick, cv2.LINE_AA)
    small = cv2.resize(big, (rw, rh), interpolation=cv2.INTER_AREA)
    sh_off = max(1, int(round(bh * 0.12)))
    sm = np.zeros((rh, rw), dtype=np.uint8)
    _round_rect_into(sm, margin, margin + sh_off, margin + bw, margin + sh_off + bh, bh / 2.0)
    sm = cv2.GaussianBlur(sm, (0, 0), max(1.0, bh * 0.12))
    _darken_mask(img, sm, 0.26, ox, oy)
    _composite_rgba(img, small, ox, oy)


def draw_clock(img):
    H, W = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    ct = f"{time.time() % 100:.3f}"
    cscale = max(1.0, min(2.6, W / 640.0))
    cthick = max(2, int(round(cscale * 1.8)))
    (tw, th), _base = cv2.getTextSize(ct, font, cscale, cthick)
    _text(img, ct, (max(8, W - tw - 18), th + 22), cscale, (255, 255, 255), cthick)


def draw_hud(img, fps, people_count, pose_ms, e2e_ms, provider, style=None):
    H, W = img.shape[:2]
    lines = [
        f"fps {fps:.1f}",
        f"people {people_count}",
        f"pose_ms {pose_ms:.1f}",
        f"e2e (from frame arrival) {e2e_ms:.1f} ms",
        f"provider {provider}",
    ]
    if style is not None:
        lines.append(f"style {style}")
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thick = 1
    pad = 8
    line_h = int(22 * max(1.0, min(1.8, H / 420.0)))
    fs = scale * max(1.0, min(1.6, W / 900.0))
    widths = [cv2.getTextSize(t, font, fs, thick)[0][0] for t in lines]
    pw = max(widths) + pad * 2
    ph = line_h * len(lines) + pad * 2
    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (8 + pw, 8 + ph), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, img, 0.5, 0, dst=img)
    y = 8 + pad + int(line_h * 0.75)
    for t in lines:
        _text(img, t, (8 + pad, y), fs, (255, 255, 255), thick)
        y += line_h


def _mascot_blend_str(prof):
    """Compact 'view:weight+view:weight' string for the --debug-mascot log."""
    try:
        views = list(prof.get("views") or [])
        ws = list(prof.get("view_blend") or [])
        if views and len(ws) == len(views):
            return "+".join(f"{v}:{float(w):.2f}" for v, w in zip(views, ws))
        if ws:
            return "+".join(f"{float(w):.2f}" for w in ws)
    except Exception:
        pass
    return "none"


def _stats(vals):
    if not vals:
        return None
    a = np.asarray(vals, dtype=np.float64)
    return float(a.min()), float(np.median(a)), float(np.percentile(a, 95))


def _set_fullscreen(flag):
    try:
        cv2.setWindowProperty(
            WINDOW_TITLE,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN if flag else cv2.WINDOW_NORMAL,
        )
    except Exception:
        pass


class LivePipeline:
    """One live frame: rotate -> mirror -> pose on 640x360 -> tracker -> display
    resize -> style renderer (recolor segments the full-resolution source frame,
    sticker follows the body frame) -> name tags.  main.py's loop and the CCTV
    evaluation/benchmark scripts call this same `process_frame` path."""

    def __init__(self, body, tracker, style="recolor", recolor_mod=None, *,
                 mode="main", display_width=1280, scale=2.0,
                 pose_w=POSE_W, pose_h=POSE_H, mirror=True, rotate=0,
                 max_people=DEFAULT_MAX_PEOPLE, masks=None, on_people=None, fit_mod=None,
                 mascot_mod=None):
        self.body = body
        self.tracker = tracker
        self.style = style
        self.recolor_mod = recolor_mod
        self.fit_mod = fit_mod
        self.mascot_mod = mascot_mod
        self.mode = mode
        self.main_path = (mode == "main")
        self.display_width = int(display_width)
        self.scale = float(scale)
        self.pose_w = int(pose_w)
        self.pose_h = int(pose_h)
        self.mirror = bool(mirror)
        self.rotate = int(rotate)
        self.max_people = int(max_people)
        self.masks = masks
        self.on_people = on_people
        self.live_pose = LivePose(body, max_people=self.max_people)
        self.frame_idx = 0

    def process_frame(self, frame, now, t_cap=None):
        if self.rotate:
            frame = rotate_frame(frame, self.rotate)
        framed = cv2.flip(frame, 1) if self.mirror else frame

        pose_src = None
        if self.main_path:
            fh, fw = framed.shape[:2]
            # Round 5: detection/pose coordinate frame is the main frame
            # downscaled to at most 1280 wide (1280x720 for a 2560x1440 main
            # stream).  The person detector tiles this frame; RTMPose crops
            # each box from the full-resolution `framed` source, so keypoints
            # carry the full-res detail while staying in detection coordinates.
            max_w = 1280
            if fw > max_w:
                dw = max_w
                dh = max(2, int(round(dw * fh / float(fw))))
                pose_frame = cv2.resize(framed, (dw, dh), interpolation=cv2.INTER_AREA)
            else:
                pose_frame = framed
            pose_src = framed
            disp_w_req = max(160, int(self.display_width))
            disp_h_req = max(90, int(round(disp_w_req * fh / fw)))
            pose_size = (pose_frame.shape[1], pose_frame.shape[0])
        else:
            pose_frame = framed
            ph0, pw0 = pose_frame.shape[:2]
            pose_size = (pw0, ph0)

        t0 = time.perf_counter()
        # 1-based frame index so detection (every 6th) lands on segmentation phase frames
        self.frame_idx += 1
        dets = self.live_pose(pose_frame, now, self.max_people, frame_idx=self.frame_idx,
                              pose_src=pose_src)
        pose_ms = (time.perf_counter() - t0) * 1000.0
        people = self.tracker.update(dets, now)
        if self.on_people is not None:
            self.on_people(people, {"now": now, "framed": framed, "pose_size": pose_size,
                                    "pose_frame": pose_frame})

        already_mirrored = False
        if self.main_path:
            if self.mirror and not self.masks:
                # framed is already mirrored, so resize/copy it directly for
                # the display instead of resize + a second full-frame flip.
                if framed.shape[1] == disp_w_req and framed.shape[0] == disp_h_req:
                    disp = framed.copy()
                elif (pose_frame is not framed
                      and pose_frame.shape[1] == disp_w_req
                      and pose_frame.shape[0] == disp_h_req):
                    disp = pose_frame.copy()
                else:
                    disp = cv2.resize(framed, (disp_w_req, disp_h_req), interpolation=cv2.INTER_AREA)
                already_mirrored = True
            else:
                disp = cv2.resize(frame, (disp_w_req, disp_h_req), interpolation=cv2.INTER_AREA)
        else:
            dw = max(1, int(round(frame.shape[1] * self.scale)))
            dh = max(1, int(round(frame.shape[0] * self.scale)))
            if (dw, dh) != (frame.shape[1], frame.shape[0]):
                disp = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_LINEAR)
            else:
                disp = frame.copy()
        if self.masks:
            apply_masks(disp, self.masks)
        if self.mirror and not already_mirrored:
            disp = cv2.flip(disp, 1)

        disp_h, disp_w = disp.shape[:2]
        kp_scale = (disp_w / float(pose_size[0]), disp_h / float(pose_size[1]))
        src_scale = (framed.shape[1] / float(pose_size[0]), framed.shape[0] / float(pose_size[1]))
        t_draw0 = time.perf_counter()
        if people:
            if self.mascot_mod is not None:
                # mascot or mascot+recolor: MascotRenderer draws the character
                # body costume (or classic recolor / real clothes with --no-suit)
                # and then the worn head, collar and motion-matched trim on top.
                self.mascot_mod.draw_frame(disp, people, scale=kp_scale, now=now,
                                           src_img=framed, src_scale=src_scale)
            elif self.recolor_mod is not None:
                # Segmentation crops come from `framed` (full-resolution main
                # stream), never from pose_frame (640x360).
                self.recolor_mod.draw_frame(disp, people, scale=kp_scale, now=now,
                                            src_img=framed, src_scale=src_scale)
            elif self.fit_mod is not None:
                # Silhouette-fitted sticker style uses the same segmentation
                # pipeline (crops from the full-res frame, workers, grid reuse).
                self.fit_mod.draw_frame(disp, people, scale=kp_scale, now=now,
                                        src_img=framed, src_scale=src_scale)
            else:
                for p in people:
                    draw_outfit(disp, p, scale=kp_scale, now=now)
            for p in people:
                if p.name:
                    name_tag(disp, p, p.name, scale=kp_scale)
        draw_ms = (time.perf_counter() - t_draw0) * 1000.0
        return disp, {
            "people": people,
            "pose_ms": pose_ms,
            "draw_ms": draw_ms,
            "kp_scale": kp_scale,
            "src_scale": src_scale,
            "pose_size": pose_size,
            "framed": framed,
            "disp_size": (disp_w, disp_h),
        }


def main():
    args = parse_args()
    if args.source is None and not args.env_file:
        print("error: --env-file is required unless --source is given", flush=True)
        return 2
    masks = parse_masks(args.mask)

    sub_reader = None
    main_reader = None
    face_worker = None
    is_source = args.source is not None
    main_path = args.display == "main"

    show_window = args.benchmark is None
    hud_on = bool(args.hud)
    fullscreen = bool(args.fullscreen)
    if main_path:
        init_w = max(160, int(args.display_width))
        init_h = max(90, int(round(init_w * 9 / 16)))
    else:
        init_w, init_h = int(640 * args.scale), int(360 * args.scale)
    if show_window:
        # Open the window with a 'Starting...' frame immediately, before any
        # heavy model/asset warm-up, so launch never looks like a 12 s hang.
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_TITLE, init_w, init_h)
        cv2.imshow(WINDOW_TITLE, make_starting_frame(init_w, init_h))
        cv2.waitKey(1)
        if fullscreen:
            _set_fullscreen(True)
        print(f"[startup] starting frame shown at {(time.perf_counter() - _T_STARTUP) * 1000.0:.0f} ms",
              flush=True)

    if is_source:
        print(f"[source] {args.source}", flush=True)
        main_reader = LatestFrameReader(source=args.source, safe_label="source")
        main_reader.start()
    elif main_path:
        # Main display needs only the main stream; the sub-stream reader is not opened.
        try:
            main_url, main_label = rtsp_target(args.env_file, "main")
        except Exception as e:
            print(str(e) if isinstance(e, RuntimeError) else "camera: cannot read env file", flush=True)
            return 2
        print(f"camera {main_label}", flush=True)
        main_reader = LatestFrameReader(url=main_url, safe_label=main_label)
        main_reader.start()
        if not args.no_main:
            face_worker = FaceWorker(debug=args.debug_faces)
            face_worker.start()
    else:
        try:
            sub_url, sub_label = rtsp_target(args.env_file, "sub")
        except Exception as e:
            print(str(e) if isinstance(e, RuntimeError) else "camera: cannot read env file", flush=True)
            return 2
        print(f"camera {sub_label}", flush=True)
        sub_reader = LatestFrameReader(url=sub_url, safe_label=sub_label)
        sub_reader.start()
        if not args.no_main:
            try:
                main_url, main_label = rtsp_target(args.env_file, "main")
            except Exception as e:
                print(str(e) if isinstance(e, RuntimeError) else "camera: cannot read env file", flush=True)
                sub_reader.stop()
                return 2
            print(f"camera {main_label}", flush=True)
            main_reader = LatestFrameReader(url=main_url, safe_label=main_label)
            main_reader.start()
            face_worker = FaceWorker(debug=args.debug_faces)
            face_worker.start()

    if is_source and not args.no_main:
        print("[main] skipped: test source has no main stream", flush=True)

    primary_reader = main_reader if (main_path or is_source) else sub_reader

    # ---- startup warm-up: models, segmenter workers, every mascot asset view,
    # collar, dressing layer and suit LUT cache.  Pose loads in parallel with
    # renderer/worker/asset warm-up; the Starting frame stays on screen.
    t_warm0 = time.perf_counter()
    pose_box = {}

    def _load_pose():
        try:
            _b = make_pose(args.mode)
            warmup_pose(_b)
            pose_box["body"] = _b
        except Exception as ex:
            pose_box["err"] = ex

    pose_th = threading.Thread(target=_load_pose, name="pose-warm", daemon=True)
    pose_th.start()
    recolor_mod = None
    fit_mod = None
    mascot_mod = None
    if args.style in ("mascot", "mascot+recolor"):
        import mascot as _mascot_import
        if args.style == "mascot+recolor":
            import recolor as _recolor_import
            recolor_mod = _recolor_import.get_renderer()  # start background segmentation workers now
            mascot_mod = _mascot_import.MascotRenderer(engine=recolor_mod, dressing=not args.no_frame,
                                                       suit=not args.no_suit)
        else:
            mascot_mod = _mascot_import.MascotRenderer(workers=2, dressing=not args.no_frame,
                                                       suit=not args.no_suit)
        if hasattr(mascot_mod, "warmup"):
            mascot_mod.warmup(init_w, init_h)
    elif args.style == "recolor":
        import recolor as recolor_mod
        _rr = recolor_mod.get_renderer()  # start background segmentation workers now
        if hasattr(_rr, "warmup"):
            _rr.warmup()
    else:
        import fit as fit_mod
        _fr = fit_mod.get_renderer()  # silhouette-fitted sticker: same workers/model
        if hasattr(_fr, "warmup"):
            _fr.warmup()
    if show_window:
        cv2.waitKey(1)
    pose_th.join()
    if "err" in pose_box:
        print(f"error: pose model failed to load: {type(pose_box['err']).__name__}", flush=True)
        return 2
    body = pose_box["body"]
    provider = pose_provider(body)
    if show_window:
        cv2.waitKey(1)
    print(f"[startup] warm-up done in {(time.perf_counter() - t_warm0) * 1000.0:.0f} ms", flush=True)
    # Real-time loop tuning: yield the GIL to the main render thread quickly
    # while background segmentation/prep workers run, and stop cyclic GC from
    # pausing a live draw for tens of milliseconds (temporaries are freed by
    # refcounting).
    try:
        sys.setswitchinterval(0.0005)
    except Exception:
        pass
    try:
        import gc
        gc.collect()
        gc.freeze()
        gc.disable()
    except Exception:
        pass
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadPriority(ctypes.windll.kernel32.GetCurrentThread(), 1)
    except Exception:
        pass

    def handle_key(key):
        nonlocal running, hud_on, fullscreen
        if key in (ord("q"), 27):
            running = False
        elif key == ord("h"):
            hud_on = not hud_on
        elif key == ord("f"):
            fullscreen = not fullscreen
            _set_fullscreen(fullscreen)

    tracker = Tracker()

    def face_hook(people, ctx):
        if face_worker is None:
            return
        now_ = ctx["now"]
        framed_ = ctx["framed"]
        pose_size_ = ctx["pose_size"]
        for tid, name, score, last_match_t, last_try_t in face_worker.drain():
            p = tracker.get(tid)
            if p is None:
                continue
            _apply_face_result(p, name, score, last_match_t, last_try_t, now_)
        if not face_worker.busy() and _needs_face(people, now_):
            if main_path:
                # Same full main frame (rotated + mirrored) that pose came from.
                face_worker.submit(framed_, people, pose_size_, now_)
            else:
                mframe, _mt, _mseq = main_reader.get()
                if mframe is not None:
                    if args.rotate:
                        mframe = rotate_frame(mframe, args.rotate)
                    if args.mirror:
                        mframe = cv2.flip(mframe, 1)
                    face_worker.submit(mframe, people, pose_size_, now_)

    processor = LivePipeline(
        body, tracker, style=args.style, recolor_mod=recolor_mod,
        mode=args.display, display_width=args.display_width, scale=args.scale,
        mirror=args.mirror, rotate=args.rotate, max_people=args.max_people,
        masks=masks, on_people=face_hook if face_worker is not None else None,
        fit_mod=fit_mod, mascot_mod=mascot_mod,
    )
    last_seq = -1
    t_loop_start = time.perf_counter()
    t_last_print = t_loop_start
    frames_in_window = 0
    frames_total = 0
    frame_times = deque()
    bench_fps = []
    bench_pose = []
    bench_e2e = []
    bench_draw = []
    prev_render_t = None
    startup_logged = False
    dbg_pose_win = []
    dbg_draw_win = []
    dbg_t0 = t_loop_start
    running = True
    deadline = t_loop_start + args.benchmark if args.benchmark is not None else None

    while running:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        frame, t_cap, seq = primary_reader.get()
        if frame is None or seq == last_seq:
            time.sleep(0.002)
            if show_window:
                key = cv2.waitKey(1) & 0xFF
                if key != 255:
                    handle_key(key)
            continue
        last_seq = seq
        now = time.perf_counter()
        disp, info = processor.process_frame(frame, now, t_cap=t_cap)
        people = info["people"]
        pose_ms = info["pose_ms"]
        draw_ms = info["draw_ms"]
        if args.benchmark is not None and people:
            bench_draw.append(draw_ms)
        if args.debug_mascot:
            dbg_pose_win.append(float(pose_ms))
            dbg_draw_win.append(float(draw_ms))

        t_hud = time.perf_counter()
        frame_times.append(t_hud)
        while frame_times and t_hud - frame_times[0] > 1.0:
            frame_times.popleft()
        if len(frame_times) >= 2 and frame_times[-1] > frame_times[0]:
            hud_fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
        else:
            hud_fps = 0.0
        e2e_hud = (t_hud - t_cap) * 1000.0

        if hud_on:
            draw_hud(disp, hud_fps, len(people), pose_ms, e2e_hud, provider, style=args.style)
        if args.clock:
            draw_clock(disp)
        draw_banner(disp)

        if show_window:
            cv2.imshow(WINDOW_TITLE, disp)
            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                handle_key(key)

        t_end = time.perf_counter()
        if not startup_logged:
            startup_logged = True
            print(f"[startup] first live frame rendered at {(t_end - _T_STARTUP) * 1000.0:.0f} ms "
                  f"(pose_ms={pose_ms:.1f} draw_ms={draw_ms:.1f})", flush=True)
        e2e_ms = (t_end - t_cap) * 1000.0
        bench_pose.append(pose_ms)
        bench_e2e.append(e2e_ms)
        if prev_render_t is not None and t_end > prev_render_t:
            bench_fps.append(1.0 / (t_end - prev_render_t))
        prev_render_t = t_end
        frames_in_window += 1
        frames_total += 1

        if t_end - t_last_print >= 1.0:
            fps_win = frames_in_window / max(t_end - t_last_print, 1e-6)
            if args.debug_mascot:
                # Privacy-safe numeric mascot log: one line per tracked person
                # plus one summary line.  No images, names or embeddings; stdout
                # only, nothing is written to disk.
                for p in people:
                    prof = getattr(p, "mascot_prof", None) or {}
                    sc = getattr(p, "scores", None)
                    sc_vals = [0.0] * 7
                    if sc is not None:
                        for i in range(min(7, len(sc))):
                            sc_vals[i] = float(sc[i])
                    vc = prof.get("view_cat")
                    if vc not in ("front", "3-4", "profile", "back"):
                        vw = str(prof.get("view", "front"))
                        if vw == "back":
                            vc = "back"
                        elif "34" in vw:
                            vc = "3-4"
                        else:
                            vc = "front"
                    rs = getattr(p, "recolor_state", None)
                    if rs is not None:
                        suit_yes = bool(getattr(rs, "suit_drawn", False))
                        suit_reason = str(getattr(rs, "suit_reason", "no_suit") or "no_suit")
                        suit_path = str(getattr(rs, "suit_path", "") or ("drawn" if suit_yes else "none"))
                        mask_age_s = float(getattr(rs, "mask_age_s", 0.0) or 0.0)
                        clothes_px = int(getattr(rs, "suit_clean_px", 0) or 0)
                        clothes_L = float(getattr(rs, "suit_mean_L", 0.0) or 0.0)
                    else:
                        suit_yes = False
                        suit_reason = "no_recolor_state"
                        suit_path = "none"
                        mask_age_s = 0.0
                        clothes_px = 0
                        clothes_L = 0.0
                    fast_hit = bool(prof.get("fast_hit", False))
                    frame_noise = float(prof.get("frame_noise", 0.0) or 0.0)
                    grain_std = float(prof.get("grain_std", 0.0) or 0.0)
                    grain_ratio = grain_std / max(frame_noise, 1e-6)
                    cached_fast = bool(fast_hit or suit_path in ("render_cache", "empty_cached"))
                    print(
                        f"MASCOT_PERSON t={t_end - dbg_t0:.3f} id={int(getattr(p, 'track_id', 0))} "
                        f"view={vc} yaw={float(prof.get('yaw', 0.0)):.2f} "
                        f"kp_nose={sc_vals[0]:.3f} kp_eye_l={sc_vals[1]:.3f} kp_eye_r={sc_vals[2]:.3f} "
                        f"kp_ear_l={sc_vals[3]:.3f} kp_ear_r={sc_vals[4]:.3f} "
                        f"kp_sh_l={sc_vals[5]:.3f} kp_sh_r={sc_vals[6]:.3f} "
                        f"kp_head_h_px={float(prof.get('hw', 0.0)):.1f} "
                        f"seg_head_h_px={float(prof.get('seg_h', 0.0)):.1f} "
                        f"drawn_head_h_px={float(prof.get('mascot_h', 0.0)):.1f} "
                        f"shoulder_w_px={float(prof.get('sw_meas', 0.0)):.1f} "
                        f"torso_len_px={float(prof.get('torso_len', 0.0)):.1f} "
                        f"face_in={int(prof.get('face_inside', 0))}/{int(prof.get('face_visible', 0))} "
                        f"min_margin_hw={float(prof.get('face_min_margin', 0.0)):.3f} "
                        f"suit={'yes' if suit_yes else 'no'} suit_reason={suit_reason} "
                        f"suit_path={suit_path} cached_fast={'yes' if cached_fast else 'no'} "
                        f"fast_path={'yes' if fast_hit else 'no'} "
                        f"clothes_px={clothes_px} clothes_mean_L={clothes_L:.1f} "
                        f"mask_age_s={mask_age_s:.2f} "
                        f"grain_std={grain_std:.2f} frame_noise={frame_noise:.2f} "
                        f"grain_ratio={grain_ratio:.2f} "
                        f"tracer_src={str(prof.get('tracer_src', 'none'))} "
                        f"anchor_err={float(prof.get('anchor_err', 0.0)):.3f} "
                        f"mouth_open={float(prof.get('mouth_open', 0.0)):.2f} "
                        f"pose_yaw={float(prof.get('pose_yaw', 0.0)):.1f} "
                        f"pose_pitch={float(prof.get('pose_pitch', 0.0)):.1f} "
                        f"pose_roll={float(prof.get('pose_roll_deg', 0.0)):.1f} "
                        f"view_blend={_mascot_blend_str(prof)} "
                        f"mouth_state={str(prof.get('mouth_state', 'half'))} "
                        f"eye_state={str(prof.get('eye_state', 'open'))} "
                        f"draw_ms={float(prof.get('draw_ms', 0.0)):.2f}",
                        flush=True,
                    )
                p_ms = (sum(dbg_pose_win) / len(dbg_pose_win)) if dbg_pose_win else 0.0
                d_ms = (sum(dbg_draw_win) / len(dbg_draw_win)) if dbg_draw_win else 0.0
                print(
                    f"MASCOT_SUMMARY t={t_end - dbg_t0:.3f} people={len(people)} fps={fps_win:.2f} "
                    f"pose_ms={p_ms:.2f} draw_ms={d_ms:.2f}",
                    flush=True,
                )
                dbg_pose_win = []
                dbg_draw_win = []
            else:
                parts = [f"fps={fps_win:.1f} people={len(people)} pose_ms={pose_ms:.1f} e2e_ms={e2e_ms:.1f}"]
                for i, p in enumerate(people):
                    parts.append(f"#{i + 1} {p.name if p.name else 'unknown'} {p.match_score:.2f}")
                print(" | ".join(parts), flush=True)
            t_last_print = t_end
            frames_in_window = 0

    if show_window:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
    if face_worker is not None:
        face_worker.stop()
        face_worker.join(timeout=2.0)
    if sub_reader is not None:
        sub_reader.stop()
    if main_reader is not None:
        main_reader.stop()
    if mascot_mod is not None:
        mascot_mod.close()
    if recolor_mod is not None:
        if hasattr(recolor_mod, "close_renderer"):
            recolor_mod.close_renderer()
        else:
            recolor_mod.close()
    if fit_mod is not None:
        fit_mod.close_renderer()
    elapsed = time.perf_counter() - t_loop_start

    if args.benchmark is not None:
        attempts = int(face_worker.attempts) if face_worker is not None else 0
        matches = int(face_worker.matches) if face_worker is not None else 0
        avg_fps = frames_total / max(elapsed, 1e-6)
        print(
            f"benchmark: {elapsed:.2f}s frames={frames_total} avg_render_fps={avg_fps:.1f} style={args.style}",
            flush=True,
        )
        for label, vals in (("render fps", bench_fps), ("pose_ms", bench_pose), ("e2e_ms", bench_e2e),
                            ("draw_ms (frames with people)", bench_draw)):
            st = _stats(vals)
            if st is None:
                print(f"benchmark {label}: no samples", flush=True)
            else:
                print(
                    f"benchmark {label}: min={st[0]:.1f} median={st[1]:.1f} p95={st[2]:.1f} (n={len(vals)})",
                    flush=True,
                )
        print(f"benchmark faces: attempts={attempts} matches={matches}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
