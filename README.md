# AR Christmas mirror prototype (throwaway)

Reads the Hikvision main (default) or sub stream, tracks 1-4 people with RTMPose
keypoints, renders a Santa outfit with One Euro keypoint smoothing and per-track
temporal smoothing, and greets opt-in enrolled people by name using faces from the
main stream. Nothing is recorded; no frames or crops are written to disk.

Two styles (`--style`, default `recolor`):

- `recolor` (`recolor.py`): segments each person's real clothes with MediaPipe Image
  Segmenter (`models/selfie_multiclass_256x256.tflite`) on a padded square crop around
  the person, recolours them in LAB keeping the original luminance folds (jacket red
  above the hip line, pants a slightly darker red below), adds procedural fur trim
  (front placket, hem, sleeve cuffs only when skin is visible beyond the sleeve, pants
  cuffs) clipped to the clothes mask, a black belt with gold buckle on the hip line,
  and the existing hat image colour-matched to the scene. No scarf. Hands, arms,
  laptops and anything not in the clothes mask stay original. Segmentation runs in two
  background worker threads with canonical-grid mask reuse warped by the torso keypoint
  motion; a synchronous fallback segments every 2nd+ frame per person when slow.
- `sticker` (`outfit.py`): the original sticker renderer (CC0 / procedural artwork hat,
  jacket, sleeves, scarf, pants, belt, boots; `assets/ASSETS.md`).

Uses the existing checks venv. Packages added for recolor: `mediapipe==0.10.35`
(`--no-deps`; 1.4.0's unsigned `libmediapipe.dll` is blocked by this machine's
Application Control policy with WinError 4551) plus pure deps `absl-py`, `certifi`,
`attrs`, `matplotlib`. `onnxruntime-gpu`, `opencv-contrib-python` and `numpy` were not
changed. Downloaded models: `models/selfie_multiclass_256x256.tflite` (Apache-2.0), and for the round-11 face tracer `models/face_landmarker.task` (MediaPipe Face Landmarker, Apache-2.0) and `models/face_detection_yunet_2023mar.onnx` (YuNet, MIT); URLs and licences are listed in `assets/ASSETS.md`.

## Run (PowerShell)

```powershell
cd C:\dev\ar-mirror\prototype
C:\dev\ar-mirror\checks\.venv\Scripts\python.exe main.py --env-file <path-to-your>\.env
```

Options:

- `--display main|sub` display/pose source (default `main`). `main` opens only the
  main stream, poses on a 640x360 copy (INTER_AREA) and draws the outfit on the same
  main frame resized to `--display-width` (default 1280), so artwork stays aligned.
  `sub` keeps the old sub-stream pose path and only opens the main stream for faces.
- `--display-width 1280` display width in pixels for `--display main`.
- `--mirror` / `--no-mirror` horizontal mirror like a real mirror (default on; applied
  before pose).
- `--mask x,y,w,h` blur a rectangle in display pixels before mirroring (repeatable;
  use it to hide the camera's own date/"Camera 01" overlay).
- `--hud` show the debug HUD at startup; `h` toggles it (hidden by default).
- `--fullscreen` open fullscreen; `f` toggles fullscreen.
- `--clock` draws `time.time() % 100` (3 decimals) top-right for the glass-to-glass latency test.
- `--scale 2.0` display upscale factor for `--display sub` (default 2.0).
- `--no-main` skips face recognition; in `--display main` the main stream stays open
  because it is the display source (in `--display sub` it skips the main stream too).
- `--mode balanced|lightweight` pose model (default balanced).
- `--style recolor|sticker` outfit renderer (default `recolor`).
- `--max-people 4`, `--rotate 0|90|270`.
- `--benchmark 8` headless run for 8 seconds, prints min/median/p95 of render fps,
  pose_ms, e2e_ms, and face-worker attempts/matches.
- `--source 0` or `--source C:\path\to\video.mp4` tests without a camera (overrides
  the env file, loops files at their fps, disables the main stream and faces).
- `--debug-stderr` leaves stderr unredirected (debug only; FFmpeg will be noisy).

Keys: `q` or `Esc` quits, `h` toggles the HUD, `f` toggles fullscreen.

## Synthetic previews (no camera)

`python preview/make_previews.py` renders `preview/a.png` .. `e.png` (full-body
synthetic 1280x720 canvases with hand-made COCO keypoints and a "Guest" tag, legs
and boots visible; `d` is a small far person with head ~25 px, `e` has the head
turned with one eye and one ear visible), plus `f.png` (sitting, knees bent, ankles
hidden), `g.png` (side-on seated, one shoulder low score, shoulders 15 px apart,
torso 90 px) and `h.png` (3/4 view). Each canvas gets a synthetic skin-tone head,
eye dots and mouth line drawn before the outfit. It also writes
`preview/assets_sheet.png` (every asset with its anchor points), runs a 60-frame
noisy synthetic stability sequence (ears dropping/collapsing, forward lean),
prints hat-width and jacket-width coefficient of variation before vs after temporal
smoothing, and writes `preview/stability.png` (8 frames). It prints the count of
outfit-changed pixels inside each face ellipse (must be 0), then prints the
`draw_outfit` timing for 4 people on a 1280x720 frame. These are synthetic test
canvases, not camera frames.

`preview/make_assets.py` regenerates the procedural `assets/leg.png` and
`assets/boot.png` and measures their anchors into `assets/anchors.json`.

## Outfit rendering notes

- Draw order: boots, pants legs (behind the jacket), jacket, belt, scarf, sleeves,
  hat, then the name tag. Everything is clipped by the face-protection ellipse.
- Head width is robust: median of ear-to-ear x1.25, eye-to-eye x2.6 and shoulder
  width x0.55 (profile-corrected), clamped to [0.35, 0.8] x shoulder width and
  floored at 0.35 x torso height x 0.5.
- Per-track derived parameters (head centre/width/angle, shoulder width, torso
  height, facing ratio, profile blend, sleeve widths, hip width) are exponentially
  smoothed (alpha ~0.25 at 20 fps, time-based) with size changes limited to +/-8%
  per frame. Lost parts are held for 0.6 s, then fade out over 0.3 s; appearing
  parts fade in over 0.2 s.
- Facing ratio = shoulder width / torso height (1.4 x last smoothed torso height
  when hips are missing). Below 0.55 the jacket morphs smoothly to a profile quad
  with the front trim strip on the nose side; in profile the far-arm sleeve is drawn
  only when its elbow score exceeds 0.5.
- Legs: upper leg needs hip + knee scores above 0.3, lower leg and boot need the
  ankle above 0.3. Hidden knees draw no pants. Boots point away from the knee and
  are sized from the shin width.
- `--benchmark 3` needs a source without a camera: generate a synthetic clip and
  pass `--source preview/synth_bench.avi --display sub --no-main --benchmark 3`.

## Recolor tuning on still photos (no camera)

- `testimg/` holds 11 CC0 photos (StockSnap via Openverse, see `testimg/SOURCES.md`)
  and `cctv_small_person.png`, a simulated wide CCTV frame.
- `preview/recolor_eval.py [--only a,b] [--styles recolor,sticker] [--use-cache]`
  runs pose + renderer on them and writes `preview/recolor_<name>.png` and
  `preview/sticker_<name>.png` (before | after). It uses the internal pose cache in the
  temp folder; drop `--use-cache` to recompute poses.
- `preview/recolor_accept.py` runs the acceptance checks on the 12 images, prints the
  per-image table and writes `preview/recolor_<name>.png` plus
  `preview/recolor_<name>_zoom.png` (2x torso-edge crop before | after).
- `preview/recolor_bench.py [--frames 80] [--style recolor|sticker]` builds a
  synthetic 2-person 1280x720 frame from the CC0 photos and reports pose / draw /
  whole-frame / per-person segmentation and recolor medians.
- `preview/recolor_seg_bench.py` reports MediaPipe segmentation ms per person crop.
- `preview/make_cctv_set.py` builds the 36-file CCTV-like test set in `testimg/cctv/`
  (12 CC0 sources x 3 variants: blue/cyan 250 px, warm 320 px, neutral dim 400 px;
  degraded, noisy, burned-in date/Camera 01 text, mirrored; see `testimg/SOURCES.md`).
- `preview/cctv_eval.py` runs the live `main.LivePipeline` path on the CCTV set for
  both styles, writes `preview/cctv_<name>_<variant>.png` (original | sticker |
  recolor, 1280x720 panels), `preview/cctv_contact.png`, `preview/cctv_table.txt`,
  and runs 30 jittered temporal frames per image (mask IoU, fur/belt variation).
- `preview/cctv_speed.py` measures whole-frame ms for 1 and 2 people at CCTV size
  with the live pipeline and background segmentation workers.
- `preview/TUNING.md` logs the tuning rounds (including the body-frame fix, CCTV set,
  acceptance table, temporal checks, timings and known limits).
- Recolor frames used by `main.py --source preview/synth_bench.avi --display sub
  --no-main --benchmark 5` are synthetic video frames, not camera frames.

## Enroll / list / delete people

```powershell
C:\dev\ar-mirror\checks\.venv\Scripts\python.exe enroll.py --name Ana --image C:\path\to\ana1.jpg --image C:\path\to\ana2.jpg
C:\dev\ar-mirror\checks\.venv\Scripts\python.exe enroll.py --list
C:\dev\ar-mirror\checks\.venv\Scripts\python.exe enroll.py --delete Ana
```

Each image is read once, never copied or written. The largest face per image is
encoded with SFace; the features are averaged and saved to `private\faces.npz`.
Cosine match threshold is 0.363 (SFace official). Recognition needs the main
stream because faces on the sub-stream are too small. A name clears 3 seconds
after the last successful match.

## Glass-to-glass latency test (`--clock`)

1. Run with `--clock`.
2. Point the CCTV camera at the screen showing the large top-right millisecond readout
   (or film both the screen and a clock with a phone).
3. Read the on-screen value at the moment the camera sees it and subtract it from the
   live value at that moment (values wrap at 100). The difference is the
   glass-to-glass lag including camera, network, pose, and display.

The HUD `e2e (from frame arrival)` is only in-process time from the frame arriving
in the reader to the rendered frame; it excludes camera exposure, encode, and network.

## Privacy and security rules

- Camera settings come only from `--env-file` via `dotenv_values()`; the file is never
  loaded into `os.environ` and never printed.
- The RTSP URL, username, and password never reach stdout, stderr, logs, exceptions,
  or the window title. Logs only show `camera host=<host> stream=sub|main`.
- In `main.py`, fd 2 is redirected to `os.devnull` before `cv2` is imported, because
  FFmpeg ignores the OpenCV log env vars. Own output goes to stdout. Uncaught
  exceptions print only the exception type and innermost `file:line`, never the message.
- No camera frames, crops, or images are written to disk. The only stored biometric
  data is face templates in `private\faces.npz`. (`preview/make_previews.py` writes
  only synthetic canvases made from scratch.)
- `.env`, `private/`, `models/`, and `__pycache__/` are in `.gitignore`. Do not commit them.
- YuNet and SFace model files are downloaded once into `models\` on first use
  (the URL is printed while downloading).

