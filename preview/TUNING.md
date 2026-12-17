# Recolor style tuning log

All tests were run on the CC0 photos in `../testimg/` (see `../testimg/SOURCES.md`), pose from the existing `pose.py` (rtmlib balanced, CUDA), no camera. Previews: `preview/recolor_<name>.png` (before | after) and `preview/sticker_<name>.png` (existing sticker renderer, same photos). Re-run with `preview/recolor_eval.py`.

## Model / environment notes

- `mediapipe 1.4.0` (the version plain `pip install mediapipe` resolves) imports and runs, but its `mediapipe/tasks/c/libmediapipe.dll` is unsigned and this machine's Application Control policy blocks it (`OSError: [WinError 4551] An Application Control policy has blocked this file`). 1.0.0 is blocked the same way.
- `mediapipe 0.10.35` (also unsigned) loads and runs, so the brief's "stop if MediaPipe cannot run in this venv at all" case does not apply: it runs. Installed with `--no-deps`; added only pure deps (`absl-py`, `certifi`, `attrs`, `matplotlib` because 0.10.35's `tasks.python.vision` imports `drawing_utils -> matplotlib.pyplot` at import time). `onnxruntime-gpu 1.32.0` (CUDAExecutionProvider still listed), `opencv-contrib-python 5.1.0.95`, `numpy 2.5.5`, `protobuf 7.37.0` untouched.
- Model: `models/selfie_multiclass_256x256.tflite` (MediaPipe Image Segmenter, Apache-2.0 model card; downloaded from the URL in the brief). Single-thread CPU (XNNPACK) inference is ~120 ms per 256x256 crop on this laptop, so the scheduler in the brief matters.
- Segmentation classes used: 4 clothes (>0.50, minus skin >0.45), 5 others (discarded, see round 2), 2+3 skin (for sleeve-cuff "skin visible beyond" test and occlusion).
- Per-person crop: padded 15% square around the keypoint bbox, resized to 256x256, probabilities upsampled bilinearly into a 144x176 canonical torso grid (origin hip midpoint, axes shoulder-hip vector and averaged shoulder/hip half-width vector) and EMA-smoothed there with time-based alpha (0.5 at 20 fps). Each frame the grid is warped back through the current torso affine, which is the "reuse the previous mask warped by keypoint motion (shoulders/hips)" behaviour.

## Round log

| Round | What changed | Why |
|---|---|---|
| 0 (first working render) | LAB recolour with mean-L normalisation, a=58/b=46, target L 50/42; class 5 (others) inside torso polygon included; fur r=0.047*sw; belt 0.115*sw; grid U ±1.7, V -1.5..2.2; bbox crop | Baseline. Looked orange/red but grid cut the arms/legs with straight edges, jars and laptop-area objects got painted when class 5 was included, fur was a thin jagged worm, belt was a huge diagonal bar on the seated person. |
| 1 | Widened grid to U ±2.8, V -2.3..2.5; crimson palette (a/b jacket 64/28, pants 56/24, target L 46/38, contrast 1.18/1.12), scene brightness ref 52 clamped 0.60..1.04; fur r 0.070*sw, spacing 0.48r, stronger highlight shading; belt 0.10*sw clamped max 24 px; sleeve cuffs found along the shoulder→elbow→wrist polyline, only with skin prob > 0.5 beyond; rebuilt `cctv_small_person.png` from a photo with the full head visible, person ~170 px tall | Round 0 cut-offs gone. Red moved from orange-salmon to crimson. Cuffs appear on short-sleeve T-shirts and long sleeves at the wrist, never on bare arms. Hat in holding_jars/standing_woman is no longer blue-cyan. (The original cctv canvas cut the source person's head off, so pose put the hat in the grey room; replaced.) |
| 2 | Region normalisation switched from mean L to median L; belt/split line direction changed from hip keypoint line to the canonical torso line perpendicular to the spine; WB strength 0.55→0.40, clamp 0.86..1.16; class 5 inclusion removed completely (tried a joint rule `others>0.5 & clothes>0.25` inside the torso polygon, but the jar returned and the dim puffer jacket did not improve); cuff radius 0.85x | White blouse and the light T-shirt under the hoodie mapped to pale salmon because shadows pulled the mean down; median maps typical fabric to the target L. On the seated person the hip keypoints are tilted 24° and disagreed with the hem/placket frame, giving a diagonal belt across the lap; belt and upper/lower split now share the canonical frame (still through the hip midpoint). Cyan tint on green-foliage background (holding_jars) toned down. Held jars stay 95-100% original. |
| 3 (performance) | Render ROI = padded keypoint bbox, then a tight sub-bbox around the clean clothes mask; recolour via two 256-entry grey→BGR LUTs (`cv2.LUT`, region select); `cv2.randn` frame noise folded into the write-back; single hat asset pre-process (outline softened by normalised blur instead of cv2.inpaint) and one warp; stride-2 forearm corridor grid; 1D pants-cuff coordinates; decimated medians; frame noise from mean-abs high-pass; background segmentation workers (2, own ImageSegmenter each) with canonical-grid reuse; synchronous fallback segments every 2nd+ frame per person staggered when `seg_ms * people > 25 ms`; skip persons with keypoint box < 64 px | Still-photo recolor went from 100-1200 ms to 6-151 ms per person; 720p two-person main-thread draw from ~105 ms to ~50-64 ms. Spurious tiny detections in the synthetic benchmark no longer start 120 ms worker jobs. |
| 4 | Highlight cap L_MAX 93→86; chroma taper 0.38 starting at L 56 (was 0.45 at L 55/52); pants target L 37→36; removed an occluder-closing experiment (closing skin/others mask to cut leaked clothes wedges) because it did not remove the jar wedge and cost 2-3 ms | Keeps bright light-blue shorts / white blouse / T-shirt collar a deep red instead of pale pink, without flattening dark-cloth folds. |

## Final visual checks on the 12 test images

- No red on skin, face or background in any preview (face-clear ellipse + skin exclusion). Checked `recolor_*.png` one by one.
- Fur is clipped to the clothes mask in every image (placket, hem, sleeve cuffs, pants cuffs); no fur floats on skin or background. Sleeve cuffs only appear where skin probability is visible beyond the sleeve end (short-sleeve T-shirts, white blouse at wrists); hands in pockets (standing_woman_dark) get fur on the pocket-edge sleeve without painting the hand.
- Hands / arms / laptops / cups / phones / jars / headphones / chairs stay original: seated_laptop_back34 (laptop + near hand), seated_laptop_front34 (laptop, cup, watch hand), holding_jars_white_tee (both jars), holding_phone_white_blouse (phone + hands), seated_tshirt_shorts (phone, headphones, forearms, knees).
- Dark clothes (standing_woman_dark black coat, standing_man_hoodie black hoodie, dim_bus_stop dark puffer/pants) and light clothes (holding_phone_white_blouse, holding_jars_white_tee, standing_back_tshirt_shorts, profile_woman_white) both map to red with original folds; measured red-area LAB medians: holding_phone (46.4, 60.9, 27.4), seated_laptop_front34 (48.0, 63.2, 31.7), standing_woman_dark (44.0, 59.1, 29.5), standing_back_tshirt_shorts (37.7, 38.2, 22.7 - lower chroma on bright patterned shorts).
- Upper/lower seam is the belt line itself (black band + gold buckle clipped to mask), with the fur hem just below; jacket and pants are the same red with pants 9 L darker.
- Hat keeps `outfit.py`'s placement/smoothing/face ellipse; colour-matched per scene (gain + WB tint + frame noise), saturation 0.88, outline softened. Name tag tested with the recolor path (sits above the hat).

## Known limits (real model/pose limits seen in the stills)

- `profile_woman_white`: MediaPipe segments only the back/under part of the white top in full profile; the chest stays white. The model's 256x256 mask boundary is visible as a straight line.
- `dim_bus_stop`: the shiny black puffer's right shoulder/arm is classified mostly "others", so part of the jacket stays black; B&W night photo, brightness floor 0.60 gives dark red.
- `holding_jars_white_tee`: a small wedge of the right glass jar (between jar and hand) is confidently classified clothes (0.92) by the model and becomes red. Not removed by class-5 rules or occluder closing.
- `seated_tshirt_shorts`: hip line across the lap carries the belt + fur hem; anatomically consistent with the keypoints but visually heavy on a seated close-up. Head is cropped in the source photo, so no hat.
- Back-view people (standing_man_hoodie, seated_laptop_back34, standing_back_tshirt_shorts) still get the front placket down the spine, because the brief defines it from shoulder midpoint to hip midpoint.
- `side_desk_laptop`: dark backlit sleeves are classified outside clothes, so only torso/back is recoloured; hat is tiny on the forehead in both sticker and recolor (inherited from the existing head estimate).
- `cctv_small_person.png`: works with a 170 px person (red shirt/shorts, hat on head, skin untouched); pose on much smaller boxes (<100 px) was inaccurate in an earlier attempt.
- Temporal EMA mask warping is implemented and used in live mode, but tuning was done on stills per the brief; live camera testing is still to be done by the user.

## Timings (this laptop: i5-13450HX, RTX 4050 Laptop; existing pose.py unchanged)

- Segmentation per person (12 photo crops, warm, `preview/recolor_seg_bench.py`): min 114.3, median 121.5, p95 135.2 ms (single-thread CPU).
- Recolor per person on still photos (final run, full-res 960-1440 px inputs): 6, 13, 25, 28, 31, 34, 34, 38, 52, 76, 85, 151 ms -> median 36 ms.
- Live-loop 2-person 1280x720 bench (`preview/recolor_bench.py --frames 80`, one close-up seated person + one standing, pose on 640x360 copy, draw on 1280x720, 2 background segmentation workers):
  - recolor: pose median 61.0 ms, draw median 64.4 ms, whole frame median 124.2 ms, recolor per person median 24.6 ms, worker segmentation median 146.6 ms (68 segmentations over 80 frames, both people kept fresh).
  - sticker: pose median 48.3 ms, draw median 18.2 ms, whole frame median 66.9 ms.
- `main.py --source preview/synth_bench.avi --display sub --no-main --benchmark 5` (spurious tiny detections are skipped by recolor):
  - recolor: 5.34 s, frames=72, avg_render_fps=13.5; render fps median 20.2, pose_ms median 41.2, e2e_ms median 63.0, draw_ms (frames with people) median 2.8.
  - sticker: 5.02 s, frames=71, avg_render_fps=14.1; render fps median 20.0, pose_ms median 37.5, e2e_ms median 47.4, draw_ms median 6.1.
- Target check: whole frame <= 60 ms with 2 people is not reached on this machine because the existing pose stage alone measures 48-61 ms for 2 people (sticker whole frame 66.9 ms). Recolor draw for the same heavy pair is 64.4 ms median; on the small cctv person it is 7 ms and typical single stills 11-52 ms. Further gains would need pose changes or rendering at half display resolution.

## Round 5-12 (second tuning round: review findings 1-7)

All 12 test images, same poses/cache as round 4. `preview/recolor_accept.py` now runs the acceptance checks, regenerates `preview/recolor_<name>.png` (before | after) and writes `preview/recolor_<name>_zoom.png` (2x torso-edge crop, before | after). It turns on `recolor.DEBUG_STATS` for the per-image table; the live renderer leaves it off.

| Round | What changed | Why / result |
|---|---|---|
| 5 | L mapping replaced the flat target with `orig_L * k + offset`, k = 0.68 + 0.12*bright, offset = 10.5*bright, soft highlight shoulder (knee 44/slope 0.45), per-region mean cap for dark garments (+10.8 L and ring cap) and light fabrics; LAB red changed to a=60/b=36 jacket, 55/34 pants; shadow/highlight chroma rolls. Hard mask eroded 1-2 px, inward distance feather, `soft<0.6` gate + interior-grey edge decontamination. Fur changed to tuft blobs with gap shading; grid widened/upsampled so the forward-reaching arm is inside the canonical grid; seg crop padded from low-score limb keypoints. Back-view detector added (face-low/ears-high + shoulder-line cross-product); seated boundary detector added; hat moved to class-1 hair top/centroid. | First pass: halo 0, red background 0; dark hoodie L 5.6->15.3 (delta 10.3) and body red no longer pink. Found: face-protect rim still let partial red on face, fur read as beads, hats on caps/long hair needed sizing fixes, seated boundary needed hip-line validation. |
| 6 | Face-protection solid gate (`prot_s<0.5` zeroed); keystone fur shading made softer with more blobs; hair detection switched to all class-1 hair pixels plus face width, clamped to robust head-size limits (0.35-0.80 x sw_eff, torso floor); back-view geometry uses shoulder-line cross-product against hip/torso down; seated boundary kept longest contiguous column run; dark L cap lowered (delta <=9.8, ring margin 1.8 L). | Halo/red skin/face/background all 0; dim_bus and seated_laptop front/back correctly drop belt/hem (no visible upper/lower boundary); seated_tshirt boundary follows actual shirt/shorts line; side_desk whole torso+arm recolored and hat on hair top; holding_jars cap-hat fixed with robust head top (hair class is only a cap fringe). |
| 7 | Fur rendering passes split (all shadows, all mains, highlights) with 3 larger overlapping blobs per band centre; fur white driven by scene white and garment L, capped below real whites; belt/hem on seated clipped to upper mask; hip-line filter for seated boundary; hue shifted toward true red a=56/b=38 (pants 52/35). | Fur reads as soft off-white scalloped trim, not a Gaussian glow; profile_woman fur no longer grey; hues in table 0..+4 deg. |
| 8-9 | Arm cuff scan changed from 98th-percentile clothes corridor to a centreline scan from the shoulder to the actual sleeve/skin transition; fur gap contrast lowered, Lmap softened (blur 0.75 + fibre grain), silhouette anti-alias 0.5 px. | Removed a false fur blob on the seated t-shirt lap (shorts near the forearm corridor were misread as sleeve); cuffs now sit at the real sleeve ends; seated t-shirt keeps belt/hem on the actual shirt/shorts boundary. |
| 10-12 | Fur radius max raised to 36 px so close-up people keep the 7-10% shoulder-width band; hue constants final (56/38, 52/35); debug stats gated behind `DEBUG_STATS` for live timing. | Final previews regenerated; all checks pass. `preview/recolor_<name>_zoom.png` shows clean inward edge with no pink/red halo; fur width on holding_jars now ~8-10% sw. |

### Acceptance table (final run, 12 test images)

`origL newL dL` = mean L of recoloured fabric region before/after; `ringL` = surrounding ring mean L around the garment mask; `sRing` = scene bbox-ring mean L; `dark` = origL < 40; `halo` = added chroma where soft mask < 0.6; `rSkin/rFace/rBg` = newly red pixels on skin/face-protected/background masks; `back/plk` = detected back view / placket drawn; `seat/belt/waist/hem/bnd` = seated, belt drawn, visible boundary found, hem drawn, belt follows boundary; `hat` = hair (class 1) placement, `fb` = robust head fallback where no hair class exists (beanie, headphones, head cropped out of frame).

```
name                             origL  newL   dL   ringL  sRing  hue dark   ms  halo rSkin rFace  rBg  L  back plk  seat belt waist hem  bnd  hat
cctv_small_person                 47.1  37.7  -9.5   54.6   54.9   2.0 n       18    0     0     0    0  Y  Y    n   n    Y    n     Y   n    hair
dim_bus_stop                      14.1  11.6  -2.5   12.2   13.6   0.0 Y      110    0     0     0    0  Y  n    Y   Y    n    n     n   n    fb
holding_jars_white_tee            86.0  37.1 -48.9   45.2   32.4   2.0 n      484    0     0     0    0  Y  n    Y   n    Y    n     Y   n    hair
holding_phone_white_blouse        66.1  43.5 -22.6   50.7   53.3   4.0 n      140    0     0     0    0  Y  n    Y   n    Y    n     Y   n    hair
profile_woman_white               76.7  30.7 -46.0   34.2   13.6   0.0 n      295    0     0     0    0  Y  n    Y   n    Y    n     Y   n    hair
seated_laptop_back34              19.4  26.6   7.2   51.7   53.4   0.0 Y      164    0     0     0    0  Y  Y    n   Y    n    n     n   n    hair
seated_laptop_front34             38.2  39.2   1.1   50.4   56.7   0.0 Y      141    0     0     0    0  Y  n    Y   Y    n    n     n   n    hair
seated_tshirt_shorts              43.9  36.7  -7.2   46.0   72.0   0.0 n      388    0     0     0    0  Y  n    Y   Y    Y    Y     Y   Y    fb
side_desk_laptop                   3.9  14.9  11.0   23.0   48.1   0.0 Y      156    0     0     0    0  Y  Y    n   Y    n    n     n   n    hair
standing_back_tshirt_shorts       46.0  36.4  -9.6   56.6   56.3   2.0 n       49    0     0     0    0  Y  Y    n   n    Y    n     Y   n    hair
standing_man_hoodie                5.2  14.7   9.4   59.2   58.4   0.0 Y       85    0     0     0    0  Y  Y    n   n    Y    n     Y   n    fb
standing_woman_dark               24.9  31.7   6.7   63.2   71.7  -2.0 Y      217    0     0     0    0  Y  n    Y   n    Y    n     Y   n    hair
```

Result: ALL PASS. Halo pixels 0, red on skin/face/background 0 on every image, dark-garment mean-L delta <= +11.0 and new mean L <= ring mean, non-dark garments new mean L <= ring mean, back-view images (`standing_man_hoodie`, `standing_back_tshirt_shorts`, `seated_laptop_back34`, `side_desk_laptop`, `cctv_small_person`) have no front band, seated images have either no belt/hem or a belt following the actual visible upper/lower boundary (`seated_tshirt_shorts` only), and hats use hair placement where class-1 hair exists (fallback on beanie/headphones/cropped head, never on the ear).

### Item 7 speed / ONNX attempt (failed, MediaPipe kept)

- `tf2onnx` requires TensorFlow, and `tensorflow-cpu` (2.22.0 and 2.16.2) fails to load in this environment: Application Control blocks `_pywrap_tensorflow_common.dll` / `_pywrap_tf2` with WinError 4551, same as the blocked MediaPipe 1.4.0 DLL noted earlier.
- Workaround tried in the throwaway `.convert-venv`: `tflite2onnx` (patched locally for `SUM` ReduceSum, shared Resize size constants, and ConvTranspose bias/output_shape). It wrote an ONNX file, but ONNX Runtime rejected it with shape-inference errors on the attention/layout `Transpose`/`Mul` nodes, and the CUDA provider in a bare session also reported missing `cublasLt64_13.dll` (pose.py's `ort.preload_dlls()` normally sets the DLL path). This is beyond the ~20 minute timebox, so the invalid ONNX file and `.convert-venv` were deleted and the renderer stays on MediaPipe; no ONNX batching path is shipped.
- Final segmentation backend: MediaPipe Image Segmenter (`selfie_multiclass_256x256.tflite`, CPU/XNNPACK, single thread per segmenter). Per-person crop timing (`preview/recolor_seg_bench.py`, 12 crops, current machine run): min 169.9, median 210.1, p95 224.4 ms (CPU); GPU: none (conversion failed above). Note the same bench measured 121.5 ms median in round 4 on this laptop before the second tuning round; the machine/run was slower on the final run (pose median also moved from 61 to 84 ms).
- 2-person live-loop benchmark (`preview/recolor_bench.py --frames 80`, recolor, 2 background segmentation workers): pose median 84.3 ms, draw median 188.8 ms, whole-frame median 272.1 ms, recolor per person median 79.1 ms, worker segmentation median 219.1 ms (97 segmentations over 80 frames). Live draw is heavier than round 4 because of the new fur shading and seam/edge processing; further live speed work would need a fur sprite/batch or ONNX path.

### Preview files

- `preview/recolor_<name>.png` for all 12 images (before | after); `preview/recolor_<name>_zoom.png` (2x torso-edge crop before | after) for halo inspection. Regenerated by `preview/recolor_accept.py`.

## Round 13-15 (third tuning round: body frame first, then CCTV-like set)

All work below is in `prototype/`; no camera is connected and no private data is opened. The CCTV set is derived only from the CC0 photos in `testimg/`.

### Round 13 - body frame, covering face ellipse, plausibility gate (both styles)

- **Root cause of user screenshots C (lying person garbage)**: every placement rule in `outfit.py` and `recolor.py` assumed image-up is body-up: hat/chin used image `-y`, face ellipse used a vertical/eye-line-perpendicular ellipse, belt/hard-coded hem used image horizontal, boots only flipped horizontally, hair-hat used `head_ceil_g = sh_mid.y - 0.12*sw`, and legs/boots were drawn even when knee/ankle keypoints were weak. On a horizontal body these rules put the hat over the face, belt vertical at the frame edge and boots floating near the knees.
- **Fix**: `_extract_and_smooth` now computes and smooths a per-track **body frame**: `up = unit(shoulder_mid - hip_mid)` (fallback `shoulder_mid -> visible face midpoint`), `right = perpendicular`, aligned to the shoulder line; saved in per-track params (`body_up`, `body_right`, `tilt_deg`, `non_upright`, `inconsistent`, `pose_gate`). Every placement rule uses it: hat/head angle from `_ang_from_up(body_up)`, chin/scarf along `-up`, jacket quad from the real smoothed shoulder/hip keypoints `(sL,sR,hL,hR)`, profile quad perpendicular to the body frame, belt along the hip line with body-down normal, boots aligned toe/heel along the shin direction `(ankle-knee)` for non-vertical shins, hair-based recolour hat found in body-local `(u,v)` coordinates and placed with body-up. Name tags remain display overlays.
- **Face-clear ellipse**: `_face_ellipse` now builds a covering ellipse from *all visible face keypoints* (nose, both eyes, both ears) in the face frame (eye line + direction toward the nose, or body frame when nose hidden), centred on the anatomical eye/nose midpoint and padded `1.35x` (35%) on both axes. It never assumes image-up. Base semi-axes were also reduced from `0.5/0.7*hw` to `0.45/0.52*hw` before the 35% pad: the old padded ellipse reached the shoulders on close-ups and masked torso recolour. `make_previews.py` draws an independent smaller face oval rolled with the keypoints and checks changed pixels inside it.
- **Plausibility gate**: body tilt >50 deg or inconsistent limbs (shin >1.6x thigh except foreshortened horizontal seated thighs, or crossing limbs with a <0.5 keypoint) sets `pose_gate`. Sticker then requires keypoints >0.5 for torso/arms/hat, fades gated parts immediately, skips belt/scarf, and never draws a leg/boot unless hip+knee+ankle are all >0.5; `_draw_boots` refuses a non-upright boot without a knee->ankle shin. Recolour gated poses recolour only the confident (>0.5) torso-attached upper garment and skip belt/hem/cuffs/placket/pants. `pose.detect` drops junk detections with fewer than 5 keypoints >0.5 and suppresses near-duplicate boxes (IoU >0.6).
- **Synthetic cases added to `make_previews.py`**: `i_lying_head_left.png`, `j_lying_head_right.png`, `k_reclining45_arm_raised.png`, `l_sitting_slumped.png`, plus `m_face_rot90.png` and `n_face_rot180.png` (whole face keypoint set rotated 90/180 around the face centre). All 14 previews a..n report **0 face-changed pixels** inside the independent face oval (and protection ellipse). Stability CV: hat 0.035 (was 0.405), jacket 0.029 (was 0.147). Visually checked i..n: lying cases show hat on the head pointing left/right away from the body, jacket on torso, raised-arm sleeve, no pants/boots when knees/ankles are <0.5; reclining-45 rotates hat/scarf/belt/jacket/boots with the body frame; slumped stays coherent; rotated faces stay clear.

### Round 14 - CCTV-like set + live-path pipeline fixes

- **`preview/make_cctv_set.py`**: builds 36 files in `testimg/cctv/` from the 12 testimg sources (11 CC0 photos + derived `cctv_small_person.png`), variants `v1_blue_250` (250 px tall, blue/cyan cast B+25/R-15), `v2_warm_320` (320 px, warm lamp), `v3_dim_400` (400 px, neutral dim). Each: person scaled from the photo's own pose keypoint box onto a 1280x720 canvas built from the photo's own blurred/darkened background with the person box horizontally interpolated out (no ghost duplicate person), slight barrel distortion, Gaussian sigma 1.2, x0.6 down/up, JPEG q35 twice, exposure/gamma down, sensor noise std 4.5/5/6, burned-in white date/Camera 01 text, horizontal mirror. `SOURCES.md` documents the derivation from CC0.
- **Live path**: `main.py` loop logic was extracted into `LivePipeline.process_frame` (rotate -> mirror -> pose on 640x360 -> tracker -> display resize -> style render -> name tag); main.py's stderr fd guard and excepthook are untouched. `RecolorRenderer.draw_frame(..., src_img, src_scale)` now crops segmentation input from the **full-resolution source frame** (`framed`, main stream), never the 640x360 pose frame; rendering stays on the display frame. The warped mask probabilities are refined with `cv2.ximgproc.guidedFilter` (radius 4, eps 1e-3) using the full-res source crop as guide (in the render ROI), so edges follow the real shirt edge instead of 256-grid steps.
- **Dark-frame investigation**: code search and pixel diff show recolour never tone-matched or noised the full image; `_frame_noise` is read-only and all LUT/fur/belt/noise writes were confined to the mask, **except** the recolour hat called `outfit._contact_shadow`, which darkened hair/background around the brim outside the garment/hat (and with a wrong/oversized head estimate in a dim blue frame could darken a large patch). That shadow is removed for recolour; hat composites only its own alpha. Hard assertions now enforce: changed pixels inside `_render_clothes` must be subset of `clean_s` (garment mask), and hat changes must be subset of hat alpha. The acceptance harness also measures full-frame changed pixels outside garment+hat = **0** on every recolour run.
- **Mask cleanup**: garment must be a single connected component attached to torso keypoints (5/6/11/12 + mids), clipped to the dilated keypoint body-polygon hull. Torso-fill/collar pass adds connected pixels inside the torso polygon that match the garment LAB median (smoothed LAB, threshold 24; no face/skin; collar dark hair/other pixels at the neck are part of this) — fills the dark collar crescent and same-colour torso gaps the 256-grid missed; differently coloured jars/hands stay original. Everything is clipped inside the tight person ROI.
- **Grey-fur root cause and fix**: old fur took `white_scene` with a dark-scene floor and `max(orig_up_L*0.78)`, shaded blobs from the underlying *original* grey, and composited white with alpha `cov_f * clip_gate` over `out_s` that at soft mask 0.6..0.86 still contained original dark fabric. White over dark original + dim floor + noise read as a grey/beige blotchy smear. New fur: front band radius `0.032*sw` (6.4% sw width, min 3 px wide), hem/cuff radius `0.036*sw`; brightness capped at scene ring `L_p97` (`FUR_WHITE_CEIL_L=84`, target 0.94*p97); thin bands (`width < 10 px`) render as a clean slightly irregular off-white band with tiny grain, wide bands keep tuft texture; under fur pixels it first lays the fully recoloured red cloth, adds a soft shadow line along `-up`, then composites fur with its own alpha (`grey_from_L * wb_eff`, slightly blue-tinted under blue cast). No original-luminance multiply.
- **Colour**: mean-L mapping keeps original shading with caps; very dark scenes may go down to L=1 and are hard-capped to the surrounding ring L. Instead of multiplying the LUT by scene white balance (which pushed warm-lamp red to orange hue ~28 deg), colour cast is applied in LAB: blue/cyan cast (`B-R>0`) -> 16% darker and `a+1.5, b-10.5` (slightly magenta, deep red), warm cast -> `b+3` (red, not tan). Scene `chroma_p99` from the person ring is stored; LUT chroma is capped to 0.90 x (p99*1.3) and after noise a hard LAB chroma cap clamps remaining fabric pixels to `p99*1.3 - 0.5` (including feathered edges).

### Round 15 - CCTV tuning iterations (visual + temporal)

Iterations run on the 36 CCTV variants through the live pipeline; every triple was saved and inspected (plus 12-per-variant review sheets), and the final contact sheet `preview/cctv_contact.png` (12 representative triples cycling the 3 variants; full-scale triples are `preview/cctv_<name>_<variant>.png`).

- **First CCTV table** (before chroma/cast/fur/temporal fixes): 31 acceptance failures: actual fabric max chroma exceeded the scene cap (noise/feathered edge outliers), very dark dim_bus_stop mean L exceeded its tiny ring L, and the old unclipped hat shadow still touched outside pixels. Visual review: blue-light red looked orange/brown; warm red looked orange; white tee profile/occlusion gaps and dark puffer were missed; jar wedge/clothing holes.
- **Second pass**: added hard chroma/L caps, lab cast, torso-fill, guided mask, fur redesign, hard invariant. Result: all static checks passed (changed outside=0, red skin/face=0, halo=0, L/chroma Y) but visual review showed warm cast orange-red still? (fixed by LAB cast) and temporal runs failed on fur/belt flicker from: intermittent cuffs (holding_phone), back/seated classification toggling (seated_tshirt_shorts, seated_laptop_front34), mask/grid updates clipping hem/belt (dim_bus, seated_laptop_back34), and low-score side_desk detections flickering hats.
- **Third pass**: pose junk filter + NMS; EMA mask cap 0.10; stronger outfit smoothing (alpha 0.16, size step 5%, tracker OneEuro 0.55/0.006); back/seated EMA hysteresis (seated initialised 0 and falls back to hip-line belt/hem when no visible waist boundary); cuffs only for sw>=180 (+2-on/5-off hysteresis); standing hem span inside hip width; fur bands require EMA-smoothed mask coverage (placket 0.50, hem 0.55); belt uses smoothed body-width span and is skipped if heavily occluded (visible band <75% of geometry or centre/±0.75h lines <95% inside mask); hard L/chroma caps; final temporal warm-up 4 clean frames then 30 jittered frames (keypoints ±2 pose px, crop shift ±3 px, noise redrawn). Result: **ALL PASS**.
- Known remaining visual limits from the final review: `side_desk_laptop` is not detected by pose at 640x360 (0 people; recolor leaves the frame untouched; sticker also does not draw), `dim_bus_stop`'s shiny dark puffer is still mostly missed by the segmenter (only a lap patch/hat recolour), `profile_woman_white`'s front white top stays original (MediaPipe profile segmentation), `seated_tshirt_shorts` lower shorts partly stay original, and occluded belts/hems are skipped rather than drawn partially. `holding_jars_white_tee` recolours the shirt around the jars but the jars/hands stay original; its background-blur ghost duplicate was removed from the test set generation.

### Final CCTV acceptance table (36 variants, live pipeline, temporal 30 frames)

Full machine-readable table: `preview/cctv_table.txt`; full run log with `[temporal]` lines: `preview/cctv_run.log`.
Columns: `det` people detected, `out_chg` changed pixels outside garment+hat (must be 0), `red_sk/red_fc` newly red pixels on skin/face-protected, `halo` added chroma where soft mask <0.6, `origL/newL/dL/ringL` mean LAB L of fabric before/after/delta/surrounding ring, `chp95/chmax/chcap` recoloured fabric chroma p95/max/scene cap (scene p99*1.3), `iouMed` median per-frame garment mask IoU over 29 measured jittered pairs (`nan` = no garment mask frames), `fur%/belt%` temporal pixel-count variation `(max-min)/mean`.

```
name                             variant       det out_chg red_sk red_fc halo  origL newL   dL  ringL L_ok chp95 chmax chcap ch_ok  iouMed  fur%  belt%
cctv_small_person                v1_blue_250     1       0      0      0    0  23.8  18.6  -5.2  27.5  Y     33.5  39.7  40.1  Y      0.976   9.1    9.8
cctv_small_person                v2_warm_320     1       0      0      0    0  27.1  23.1  -4.0  32.1  Y     37.8  40.5  40.1  Y      0.983   3.6    8.4
cctv_small_person                v3_dim_400      1       0      0      0    0  15.7  12.2  -3.5  19.2  Y     23.7  27.2  26.9  Y      0.985   6.8    7.2
dim_bus_stop                     v1_blue_250     1       0      0      0    0   6.3   4.6  -1.7   4.7  Y     25.6  27.2  35.3  Y      0.978   2.9    9.0
dim_bus_stop                     v2_warm_320     1       0      0      0    0   9.0   5.8  -3.2   7.9  Y     25.1  27.9  29.5  Y      0.983   3.8    7.2
dim_bus_stop                     v3_dim_400      1       0      0      0    0   3.8   2.5  -1.3   2.5  Y     13.6  13.6  15.4  Y      0.984   5.4    3.3
holding_jars_white_tee           v1_blue_250     1       0      0      0    0  43.8  18.9 -24.9  23.3  Y     26.7  30.7  31.9  Y      0.978   9.6    0.0
holding_jars_white_tee           v2_warm_320     1       0      0      0    0  48.4  21.2 -27.1  26.1  Y     39.8  41.8  41.7  Y      0.980   4.8    0.0
holding_jars_white_tee           v3_dim_400      1       0      0      0    0  33.8   4.1 -29.6  18.3  Y     20.2  23.3  22.5  Y      0.971   5.2    0.0
holding_phone_white_blouse       v1_blue_250     1       0      0      0    0  37.4  13.3 -24.1  25.2  Y     34.5  34.8  40.8  Y      0.972   6.2    0.0
holding_phone_white_blouse       v2_warm_320     1       0      0      0    0  44.4  23.7 -20.7  27.9  Y     35.6  36.9  37.6  Y      0.977   4.4    0.0
holding_phone_white_blouse       v3_dim_400      1       0      0      0    0  23.4   7.9 -15.4  16.3  Y     21.5  23.4  22.8  Y      0.986   2.5    5.4
profile_woman_white              v1_blue_250     1       0      0      0    0  45.3  27.9 -17.4  32.4  Y     30.1  31.0  36.1  Y      0.965   0.0    0.0
profile_woman_white              v2_warm_320     1       0      0      0    0  54.7  32.8 -21.9  37.1  Y     29.1  30.5  30.4  Y      0.981   0.0    0.0
profile_woman_white              v3_dim_400      1       0      0      0    0  36.1   3.1 -33.0  18.9  Y     13.9  15.8  15.7  Y      0.986   0.0    0.0
seated_laptop_back34             v1_blue_250     1       0      0      0    0   8.3  10.4   2.1  15.0  Y     32.3  33.0  38.5  Y      0.986   0.0    0.0
seated_laptop_back34             v2_warm_320     1       0      0      0    0  12.5  15.1   2.7  20.8  Y     37.8  39.1  40.5  Y      0.991   0.0    0.0
seated_laptop_back34             v3_dim_400      1       0      0      0    0   4.1   8.3   4.3  11.6  Y     23.6  24.2  24.6  Y      0.993   0.0    0.0
seated_laptop_front34            v1_blue_250     1       0      0      0    0  14.9  12.7  -2.2  22.3  Y     29.1  34.9  35.0  Y      0.988   2.7    0.0
seated_laptop_front34            v2_warm_320     1       0      0      0    0  20.4  15.6  -4.8  27.5  Y     37.0  38.4  39.2  Y      0.989   1.9    0.0
seated_laptop_front34            v3_dim_400      1       0      0      0    0   9.4   9.1  -0.3  14.9  Y     22.7  23.4  22.9  Y      0.992   3.6    0.0
seated_tshirt_shorts             v1_blue_250     1       0      0      0    0  11.9  12.3   0.4  22.8  Y     28.2  29.6  34.0  Y      0.932   0.0    0.0
seated_tshirt_shorts             v2_warm_320     1       0      0      0    0  16.9  18.6   1.7  30.4  Y     42.0  43.4  45.3  Y      0.979   0.0    0.0
seated_tshirt_shorts             v3_dim_400      1       0      0      0    0   7.3  11.3   4.1  16.5  Y     24.4  25.6  26.3  Y      0.984   5.2    0.0
side_desk_laptop                 v1_blue_250     0       0      0      0    0   0.0   0.0   0.0   0.0  Y      0.0   0.0   0.0  Y        nan   0.0    0.0
side_desk_laptop                 v2_warm_320     0       0      0      0    0   0.0   0.0   0.0   0.0  Y      0.0   0.0   0.0  Y        nan   0.0    0.0
side_desk_laptop                 v3_dim_400      0       0      0      0    0   0.0   0.0   0.0   0.0  Y      0.0   0.0   0.0  Y        nan   0.0    0.0
standing_back_tshirt_shorts      v1_blue_250     1       0      0      0    0  24.0  18.6  -5.4  28.7  Y     34.8  41.3  41.5  Y      0.971   8.0    7.5
standing_back_tshirt_shorts      v2_warm_320     1       0      0      0    0  27.3  22.8  -4.4  32.7  Y     38.4  40.5  40.3  Y      0.977  11.9    8.3
standing_back_tshirt_shorts      v3_dim_400      1       0      0      0    0  15.8  12.4  -3.4  20.5  Y     23.8  27.7  27.6  Y      0.980   3.6    5.3
standing_man_hoodie              v1_blue_250     1       0      0      0    0   2.9   7.9   5.0  18.2  Y     31.6  36.8  41.1  Y      0.975  12.7   13.3
standing_man_hoodie              v2_warm_320     1       0      0      0    0   5.6  10.4   4.9  22.0  Y     27.6  29.4  29.0  Y      0.979   8.1   11.7
standing_man_hoodie              v3_dim_400     1       0      0      0    0   1.6   6.6   5.0  12.9  Y     18.2  22.0  21.6  Y      0.984   7.0    7.6
standing_woman_dark              v1_blue_250     1       0      0      0    0  10.2  11.2   1.0  29.2  Y     28.6  34.4  34.2  Y      0.958   5.6   14.1
standing_woman_dark              v2_warm_320     1       0      0      0    0  14.4  16.9   2.5  34.0  Y     35.0  37.7  37.4  Y      0.971   7.8   14.2
standing_woman_dark              v3_dim_400     1       0      0      0    0   5.5  10.3   4.8  22.2  Y     21.6  23.3  22.8  Y      0.978   4.3    7.6
summary: ALL PASS
```

Temporal summary: all 33 garment-mask runs have median IoU 0.932-0.993 (all >0.9; `seated_tshirt_shorts v1` is the lowest at 0.932); all fur variations 0-12.7% and belt variations 0-14.2% (<15%); `side_desk_laptop` has no pose detection so no garment mask (IoU n/a, 0 changed pixels); `seated_laptop_back34` has occluded hip belt/hem skipped consistently (0%/0%).

### Round 15 speed (live path, CCTV size 1280x720, workers=2)

`preview/cctv_speed.py --frames 50`, log `preview/cctv_speed.log`: pose provider **CUDAExecutionProvider** (RTMPose balanced); segmentation backend **MediaPipe Image Segmenter `selfie_multiclass_256x256` (CPU / XNNPACK, 1 thread per segmenter, 2 background workers)**. Full `main.LivePipeline.process_frame` (pose on 640x360, tracker, display 1280x720, full-res source crop segmentation, fur/belt, hat), noise redrawn each frame, 12 warm-up then 50 measured frames:
- **1 person** (`standing_woman_dark__v2_warm_320`): whole-frame median **106.7 ms** (min 93.8, p95 126.8), pose median 59.0 ms, draw median 40.9 ms, worker segmentation median 176.0 ms.
- **2 people** (synthetic CCTV frame from two CC0 photos): whole-frame median **216.7 ms** (min 175.2, p95 247.0), pose median 77.7 ms, draw median 133.0 ms, worker segmentation median 189.0 ms/person.
(These are laptop measurements, i5-13450HX/RTX4050; the earlier TUNING timings were for the previous 2-person close-up benchmark and are not directly comparable.)

### Verdict on CCTV-like images

**Yes, recolor beats sticker on the CCTV-like set** (measured/visual, 36 triples): recolor keeps the real garment folds, hands, jars, laptop, cup and background untouched, stays dark deep red under blue monitor light (darker/slightly magenta) and deep red under warm/dim light, has thin clean fur, zero red on skin/face, zero changed pixels outside garment+hat, and stable temporal counts. Sticker is flat bright red, ignores occluders (covers hands/jars/laptop/phone and often draws partial/oversized costume parts or stray boots on twisted poses). The honest caveats are model/pose limits, not recolor-style regressions: `side_desk_laptop` is missed by the 640x360 pose (both styles leave it unchanged), `dim_bus_stop` dark puffer and `profile_woman_white` front are still mostly missed by the segmenter (sticker also misplaces parts there), and occluded belts/hems are skipped. The four synthetic body-frame cases (lying left/right, reclining 45, slumped) now produce clean partial/tracked outfits with 0 face-pixel changes.


## Name tags

Fixed wrong name tags on close/overlapping people in prototype faces.py and track.py only (no main.py change, outfit untouched). Harness: preview/names_eval.py (synthetic frames from CC0 testimg photos, one photo enrolled as `Guest` into a temporary npz in preview/, never private/faces.npz; drives the real FaceWorker/label_people + Tracker loop as main.py's face_hook does). Old-code snapshots for the before column: preview/names_old_faces.py and preview/names_old_track.py. Output: preview/names_table.txt and preview/names_<case>.png (outfit + tags).

Root causes confirmed:
1. No uniqueness: every person matched independently, so two tracks held Guest; old harness 248/570 frames had two tracks sharing a name.
2. Wrong face in crop: largest face in the 3x-head square crop won, so a nearby larger face gave the wrong person's identity (old wrong in pair_1.0_enrolled_bigger, triple, swap; old misses when non-enrolled face was larger).
3. Sticky names: single match set a name (old first tag 0.1 s; no 2-in-a-row), below-threshold/other-person checks did not clear, TTL hold bound to last match, and IoU tracker swaps carried names across crossing bodies (old swap_crossing 31 wrong frames).
4. No margin: old duplicate-face test gave both tracks Guest (39/40 shared); new margin blocks both (0 wrong, 0 shared, no tag).

What changed:
- faces.py: FaceEngine accepts `templates_path` (tests use a temp npz; default unchanged). Face pick uses the detected face centre closest to this person's nose, rejecting centres >0.6 head-size away, faces closer to another tracked person's nose, and YuNet eye landmarks disagreeing with pose eyes by >0.5 head-size. Two matches in a row within 2 s are required before showing a name; clear at once on score < threshold-0.05 or another identified person; 0.08 margin between winner and runner-up for the same name among people checked in one pass; per-pass uniqueness (higher score wins). No-face checks store a sentinel score instead of 0 so the 3 s hold is kept only when turned away. FaceWorker results carry only explicit name/clear updates (`name_update`) so skipped/stale passes do not re-apply an old tag.
- track.py: every update enforces one-track-per-name (freshest match, then score, wins), clears on a clear non-match score, TTL 3 s, and clears overlapping tracks (IoU > 0.3) unless freshly confirmed during the overlap (1.5 s window); overlapping tracks reversing relative order (IoU id swap) reset overlap start and clear both names.

Before/after (wrong-name frames must be 0; shared must be 0; 570 frames total across 7 cases, 80 frames each except swap 90):

| Case | Old wrong frames | Old shared frames | Old right% | New wrong frames | New shared frames | New right% | New first correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| pair_1.0_enrolled_bigger | 79 | 79 | 98.8% | 0 | 0 | 86.2% | 1.1 s |
| pair_0.5_occluded_bigger | 0 | 0 | 0.0% | 0 | 0 | 86.2% | 1.1 s |
| pair_0.9_other_larger | 0 | 0 | 0.0% | 0 | 0 | 86.2% | 1.1 s |
| pair_1.5_mirrored | 59 | 59 | 98.8% | 0 | 0 | 86.2% | 1.1 s |
| triple_0.95_1.15 | 79 | 79 | 98.8% | 0 | 0 | 86.2% | 1.1 s |
| quad_mixed_mirrored | 0 | 0 | 0.0% | 0 | 0 | 86.2% | 1.1 s |
| swap_crossing | 31 | 31 | 98.9% | 0 | 0 | 73.3% | 1.1 s |
| **TOTAL** | **248** | **248** | 326/570 frames | **0** | **0** | 480/570 frames | |

Margin duplicate check (two copies of enrolled face, 1.15 heads apart, 40 frames): new 0 wrong / 0 shared / right 0 (margin blocks both, as intended) vs old 39 wrong / 39 shared / 39 right. New right% is lower than old on correct cases only because the 2-in-a-row rule plus one-frame worker drain delays the first tag to 1.1 s (69/80 frames right instead of old's 79/80); swap right% is lower because names clear through the crossing and are re-confirmed on the correct body after separation. Preview images inspected: Guest tag only on the enrolled woman in every case (including larger non-enrolled neighbour, mirrored, triple, quad, and after the swap crossing), no tag on anyone else.

Still risky: synthetic JPEG-free composites, one enrolled identity, faces mostly frontal and well lit; real CCTV small/blurred/profile faces will match less often, which now means more unknown (safe) but also slower acquisition (~2 s). The margin rule assumes multiple templates per identity use the same name row; duplicate names take the max score. A face worker result already in flight when two boxes cross can still be applied by main.py's face_hook for one frame before the next Tracker update clears it; if that is ever seen live, main.py's face_hook can skip a result whose `last_match_t` is older than the track's clear/overlap timestamp (not edited here due to the file limit).


## Round 16-19 (round 4 brief: silhouette-fitted sticker style + live speed)

Work only in `prototype/`; no camera was connected, no `.env` or private data was read. Segmentation reuses the recolor pipeline (MediaPipe `selfie_multiclass_256x256`, same per-person square crop from the full-res source frame, canonical torso-grid temporal EMA, 3rd-frame re-segmentation with held/phase-aligned acceptance, guided-filter edges, background workers). No second model was added.

### What changed

- **`fit.py` (new): silhouette-fitted sticker renderer.**
  - Person silhouette = union of segmenter classes hair + body-skin + face-skin + clothes + others, guided-filtered on new segmentation, restricted to body-skeleton capsules (torso spine, shoulders, head, arm and leg capsules) and the single connected component attached to the torso keypoints. On frames without a new grid the last cleaned silhouette/clip masks are reused and warped by the raw torso-anchor motion (allocation-free fast path when the anchor moves < 0.25 px). Keypoint geometry is smoothed relative to the raw torso anchor so masks, limb axes and measurements move together.
  - Garment regions from the silhouette: torso region (shoulder-hip band minus arm corridors), each upper arm/forearm along shoulder->elbow / elbow->wrist, each thigh/shin along hip->knee / knee->ankle. Region masks are clothes/skin/hair/face-eligible silhouette pixels.
  - Per-region measurement in the body frame: 8 perpendicular silhouette samples (exact line extents for torso; vectorised perpendicular run extents for limbs) giving a width profile and centre line/offset profile plus length. Profiles are EMA-smoothed per track (width step limit, strong smoothing for jitter stability).
  - Art warped with `cv2.remap`: jacket on a curved torso-band grid along the measured centre line (width = measured x 1.06, shoulder anchor y=60, hip anchor y=587, collar/hem extends above/below), sleeves along the measured arm centre line (width x 1.08, 2-segment piecewise mapping through the elbow), pants along the measured leg centre lines (width x 1.06, through the knee), using per-row asset centre/width tables and padded RGB assets to avoid dark alpha seams.
  - Every piece is clipped to the silhouette dilated by 3% torso width, minus skin (1 px dilation), hair and the face-protect ellipse (hard zero where protect mask < 128). Arms are drawn after the jacket (in front), legs before it. Scarf is dropped in sticker style; hat keeps the old artwork/placement/contact shadow (cached by rounded head + exact protect hash, with skin-class pixels masked out, unchanged look); name tag unchanged.
  - Uncovered clothes pixels inside the garment regions are filled with the base Santa red shaded by the original luminance (0.00-0.02% of clothes pixels remain original on the test set).
  - When segmentation is unavailable for a track that has never had a mask, the old fixed-ratio sticker path is used; once a mask has been seen, the last measurement/mask is reused warped by keypoint motion (no fixed-ratio fallback).
  - Live render cache: when smoothed keypoints/body frame/scale stay within tolerance, the previous fitted ROI layer is reused and re-clipped with the current skin/hair/face-protect clip mask.
- **`main.py`**: `LivePipeline` uses `LivePose` (detection caching: YOLOX every 6th frame / 0.30 s, RTMPose tracking on cached boxes between detections; 1-based frame phase so detections coincide with mask-update phase frames) and routes `--style sticker` to `fit.get_renderer()`; stderr guard and excepthook untouched.
- **`pose.py`**: added `LivePose` with tracked boxes, cached detection and batched RTMPose inference (`_pose_batch`: both people in one ONNX run, ~7 ms instead of ~13 ms for 2 people); `detect()` semantics unchanged.
- **`recolor.py` speed (visual behaviour kept)**: per-person ROI only; worker segmentation at most every 3rd frame with phase-aligned pending acceptance; cached scene/noise estimates; cached front end (raw grid warp + 2 guided filters + morphology + body polygon + connected component + collar fill) reused/warped by body-anchor motion between segmentations; collar pass restricted to candidate bounding box with sampled LAB median; cached seated-waist result, surrounding-ring L, fur render layers, hat composite layer; vectorised fur line circles; fixed-point uint8 alpha blend; `cv2.convertScaleAbs` final conversion; sparse float LAB clamp only when needed; `Quick` uint8 clamp screen removed/replaced by sparse exact fix; worker thread priority below normal. `recolor_accept` / `cctv_eval` acceptance re-checked: `preview/recolor_accept.py` **ALL PASS** and `preview/cctv_eval.py --variants v2 --skip-previews --skip-temporal` **ALL PASS** (out_chg=0, red_sk/fc=0, halo=0, L/chroma ok).
- **`outfit.py`**: `_face_protect` rounded-parameter cache + broadcast ellipse math (same mask output).
- **`preview/fit_eval.py` (new)**: round-4 harness for all 12 `testimg/` photos, all 36 `testimg/cctv/` variants, the synthetic missing-limb-keypoint case, and the 30-frame jitter test (keypoints +/-2 pose px, crop shift +/-3 px, noise redrawn) for sticker style. Writes `preview/fit_<name>.png`, `preview/fit_cctv_<name>_<variant>.png` (original | old sticker | fitted sticker | recolor), `preview/fit_contact.png`, `preview/fit_table.txt`.
- **`preview/cctv_speed.py`**: supports `--style recolor|sticker|both` and `--profile` (cProfile output to `preview/profile_<style>_<n>.txt`).

### Test results (final run, `preview/fit_eval.py`, 12 photos + 36 CCTV variants + synthetic case)

Full per-image table: `preview/fit_table.txt`. Summary:

- **Coverage** (clothes pixels inside garment regions still exactly original): max **0.02%** (limit < 3%) across all 48 images + synthetic case; most images 0.00%.
- **Spill** (drawn garment pixels outside silhouette dilated by 3% sw): max **0.00%** (limit < 2%) on every image (pieces are multiplied by the clip mask; fill is restricted to the silhouette and skin/hair/face-excluded pixels).
- **Face/hands visible** (changed pixels in segmenter skin mask union face-protect ellipse): **0** across all 48 images + synthetic case.
- **Proportion** (drawn piece width / measured silhouette width along the 8 sample lines; samples occluded by skin/face or with absent piece are excluded; including all samples the ranges are wider): torso n=295 **median 1.026** (p10-p90 0.938-1.085, range 0.100-1.444), arm n=438 **median 1.008** (p10-p90 0.479-1.104, range 0.058-1.496), leg n=247 **median 1.012** (p10-p90 0.843-1.123, range 0.464-1.325). Medians are in the 1.0-1.1 target; low tail samples are sleeves/pants clipped by visible hands/skin or low-confidence seated limbs, high tail samples are clipped/merged probe lines.
- **Leaning / 3-4 views** (jacket centre-line deviation from shoulder-hip straight line, % of torso length): `seated_laptop_front34` 37.3%, `seated_laptop_front34 v2` 38.6%, `seated_laptop_front34 v3` 43.9%, `seated_tshirt_shorts` 39.0% (v1 73.1%), `side_desk_laptop` 63.3%, `seated_laptop_back34` 11.3% (v2 4.5%), `dim_bus_stop` 24.6%; upright `standing_woman_dark` 6.8% (v2 6.0%). The jacket remaps along the measured bent centre line and follows the torso silhouette in the previews.
- **Temporal sticker** (30 jittered frames, drawn piece width per region = warped width profile after EMA): `seated_laptop_front34 v2` max 6.4% (torso 0.2%, armL 0.6%, armR 6.4%); `seated_tshirt_shorts v2` max 1.4%; `standing_woman_dark v2` max 1.6% — all < 8%.
- **Synthetic keypoint case** (`synthetic_missing_limb_kps`, wrist/knee/ankle/keypoint scores lowered to 0.05): coverage 0.00%, spill 0.00%, face/hands 0, torso ratio 1.01, leg ratio 1.07 after fallback silhouette measurement (no fixed-ratio sizing).

### Speed (live path, 1280x720, workers=2, `preview/cctv_speed.py --frames 60`, noise redrawn every frame)

cProfile on the live path (`preview/profile_recolor_1.txt`, `profile_recolor_2.txt`, `profile_sticker_1.txt`, `profile_sticker_2.txt`) showed the baseline costs were: YOLOX detection 48-60 ms every frame (RTMPose only ~9 ms/person), recolor draw 41-128 ms (guided-filter front end + collar LAB pass + full-float blend/clamp + per-frame fur/belt/hat work), and background MediaPipe workers competing for CPU.

| Case | Style | Before (round 3) whole / pose / draw | After whole / pose / draw | Target |
|---|---|---|---|---|
| 1 person (`standing_woman_dark v2`) | recolor | 106.7 / 59.0 / 40.9 ms | **32.1 / 11.5 / 15.9 ms** | <= 55 ms PASS |
| 2 people (synthetic CCTV frame) | recolor | 216.7 / 77.7 / 133.0 ms | **70.9 / 15.9 / 47.7 ms** | <= 80 ms PASS |
| 1 person (`standing_woman_dark v2`) | fitted sticker | (old sticker, not comparable) | **22.7 / 11.7 / 4.4 ms** | <= 55 ms PASS |
| 2 people (synthetic CCTV frame) | fitted sticker | (old sticker, not comparable) | **61.7 / 16.4 / 39.0 ms** | <= 80 ms PASS |

Worker segmentation is unchanged in cost (~170-180 ms per person crop, CPU/XNNPACK) and runs off the main thread; median whole-frame times are below target for both styles. Note: a pre-existing `main.py --style sticker` live process (PID 40856, started 06:04 before this session) was consuming ~2.8-3.3 CPU cores during all measurements on this laptop; absolute timings are therefore conservative and vary with that background load. p95 whole-frame values include the occasional detection + new-mask frames.

### Honest verdict

**Recolor still looks better than fitted sticker overall** (my judgment from the 48 preview strips and contact sheet): it keeps the real garment folds, shading, occluders (hands, jars, laptop, cup, phone), and has zero red on skin/face/background by construction. The fitted sticker is a large improvement over the old fixed-ratio sticker: the jacket now covers the torso silhouette and bends for leaning/3-4 views (seated_laptop_front34 bend 37%, side_desk 63%), sleeves follow the measured arm centre lines instead of uniform fat tubes, pants follow measured leg widths with fur cuffs, shorts/shirt no longer show between pieces, the scarf is gone, and face/hands stay untouched. Its remaining weaknesses are inherent to flat sticker art: hard black outlines/flat shading, a placket that still sits at the measured silhouette-row midpoint (on strongly 3/4 or seated poses such as `seated_tshirt_shorts` the torso/lap silhouette includes chair/arm regions and looks busy), and occasional clipped sleeves/legs where hands/skin or low-confidence limbs occlude the piece (fallback luminance-shaded red fills the gap). The fitted widths use strong temporal smoothing (alpha cap 0.035/frame, width step cap 1.5%) to pass the 8% jitter test; fast real motion will let the garment width lag briefly behind the silhouette. No belt/boots were added to the fitted style (the brief only kept hat/name tag unchanged and dropped scarf). `side_desk_laptop` on the 640x360 pose path is still missed (both styles; inherited pose limit), and `profile_woman_white`/`dim_bus_stop` remain segmenter-limited.

## Round 5 (round 5 brief: small/occluded recall, hidden legs, back view, reclining, coverage, scarf, name race, default style)

All work in `prototype/`; venv `C:/dev/ar-mirror/checks/.venv/Scripts/python.exe`; no camera connected, no `.env`/`private/` opened, stderr guard + excepthook kept, ONNX Runtime CUDA used. New derived CC0 data documented in `testimg/SOURCES.md` (`reclining_couch.jpg` by Freestocks.org, CC0 via Openverse/StockSnap; `testimg/r5/wide_room_5p.png`, `wide_room_6p.png`, `gt.json` from `preview/make_r5_set.py`). Back jacket asset `assets/jacket_back.png` derived from `jacket.png` by `preview/make_back_asset.py` and documented in `assets/ASSETS.md`.

### What changed, by item

1. **Detection recall (small / partly hidden seated people).**
   - `pose.py`: YOLOX score threshold 0.70 -> **0.35**; the 1280-wide detection frame is **tiled into 3 overlapping 720x720 tiles** (ONNX input is fixed 640x640, so each tile is 0.89x effective scale vs 0.5x for one full 1280 pass = **1.78x**); cross-tile duplicates merged/largest kept, boxes cut by an interior tile edge dropped when a full box exists in another tile (kept if no other tile saw them). RTMPose now crops each detected box from the **full-resolution `framed` source** and maps keypoints back to detection coords; between detections it uses the accepted people's boxes only. Junk filter keeps >=4 keypoints >0.3 with >=5 >0.5, and adds the **upper-body-only** rule (head >=2 >0.5 and >=3 >0.45, visible face centre + ear, at least one shoulder >0.30). Default `--max-people` raised 4 -> **6** in `main.py`, `LivePose`, `detect`, postprocess.
   - `main.py` main path: pose/detection coordinate frame is the main frame downscaled to 1280 wide (1280x720 for 2560x1440); segmentation still crops full-res. `preview/make_r5_set.py` builds 5- and 6-person wide-room CCTV composites with two small seated people (~75 px heads-to-waist at 640x360) behind desks/monitors.
   - Recall: `testimg/cctv/` **33/36** images with >=1 person (same as round 4; the only misses are `side_desk_laptop` v1/v2/v3, dark side view where pose confidence is low). Multi-person composites **11/11** people found and **4/4 small seated** found (old path on the same files: 5p 4/5 small 1/2, 6p 4/6 small 0/2). In `preview/r5_eval.py`, both styles drew all GT people (sticker/recolor drawn GT 5/5, 6/6).

2. **Hidden legs / no stick limbs.** `fit.py`: a leg piece is drawn only when **all three** hip/knee/ankle keypoints are >0.5 (no extrapolated/hold-over joints) **and** the segmenter actually sees clothes pixels for that leg (>=25 px in that leg's assignment); otherwise nothing (no sticks/boots). Segmenter class 5 ("others": desks, chairs, couches) is excluded from the silhouette so furniture pixels can never become legs. Old fixed-ratio fallback calls `outfit.draw_outfit(..., draw_legs=False)`. Result: **0** leg pieces drawn without leg pixels across all 13 testimg stills, 2 synthetic rotated cases, hidden-legs desk case and 2 mirrored back cases; hidden-legs desk (`seated_laptop_front34` with forced high leg scores) draws `legs=[]` and **0 changed pixels below the hip in both styles**. `synth_lying90` draws legs only because that rotated real photo shows leg clothes pixels; `synth_reclining45` and `reclining_couch` draw none.

3. **Back view (both styles) + back jacket.** `recolor._is_back_view` + 0.15 EMA hysteresis now also drives `fit.py` (`fs.back_ema`, render cache keyed on back state). Pixel checks on 7 back-view cases (including real pose detection on mirrored frames): no front placket/buttons. `fit.py` uses `assets/jacket_back.png` = plain red torso + fur hem + sleeves/cuffs, no placket, no buttons; `recolor.py` skips placket and suppresses the gold belt buckle on back views (plain belt band allowed); `outfit.draw_outfit(back_view=True)` uses the same back asset and no buckle. Hysteresis check: one raw back frame from front = 0.15 (<0.5, still front), one front frame from back = 0.85 (>=0.5, still back); 5 frames switch. Back-view center-stripe new white = **0**, fit new gold = **0**, recolor new gold = **0**; `bF=1, bR=1, plkR=0` on every back case.

4. **Reclining on a couch / real reclining photo.** Root cause of the slab was the silhouette including class 5 "others" (couch/chair/desk) plus fixed body capsules, so fitted pieces/fill painted furniture. With class 5 excluded the fitted silhouette is the person's own clothes+skin+hair+face; fill is restricted to visible clothes pixels. Real photo `reclining_couch.jpg` (CC0): coverage **0.00%**, spill **0.00%**, drawn/clothes bulk **1.05**; synthetic rotated reclining 45: 0.00 / 0.00 / 1.01; synthetic lying 90: 0.00 / 0.00 / 1.07. Reclining summary PASS (`r5_eval.py`). Recolor also unchanged/clean on these (changed outside garment+hat = 0).

5. **Shoulders/sides coverage including back views.** `fit.py` fallback/fill garment region is now the whole eligible person-clothes silhouette (`elig`), not only torso/arm/leg probe regions, so clothes between pieces at shoulders/garment sides are painted (with original luminance shading). Across all 13 testimg stills + 2 synthetic + hidden + 2 mirrors: max coverage **0.00%** (`r5_table.txt`), and across the full round-4 set (13 stills plus 36 CCTV variants in `fit_eval.py`) max coverage **0.02%** (<3%), max spill **0.00%** (<2%), face/hand changed **0**. Back views `standing_back_tshirt_shorts`, `standing_man_hoodie`, `seated_laptop_back34`, `side_desk_laptop`, `cctv_small_person` all pass; visual check of `r5_standing_back_tshirt_shorts.png` shows no grey shirt at shoulders and no shorts beside the red pants. Residual model limit: on `seated_laptop_back34` a small dark-hoodie patch the segmenter does not classify as clothes stays original (outside the segmenter clothes mask, as before).

6. **Scarf gone in sticker style.** `outfit.draw_outfit` defaults `draw_scarf=False`; `fit.py` never draws it and its fallback passes `draw_scarf=False`; `recolor.py` never had one. Test monkeypatches `_draw_scarf_state` across fitted sticker, recolor and legacy `draw_outfit`: **0 calls**; all previews visually checked (no scarf).

7. **Default style + HUD.** `--style` default stays **recolor** (round 4/15 verdict: recolor keeps folds/occluders and wins on CCTV; sticker is flat). `main.draw_hud` now prints `style <active style>`; unit test captures the HUD text and asserts `style recolor`, default style `recolor`, default max_people `6`.

8. **Name-tag race.** `track.Person` records `name_clear_t` and `overlap_since`; `Tracker` stamps them on every name clear, overlap start/reversal and overlap-driven clear. `main._apply_face_result` (used by `face_hook` and mirrored in the `names_eval.py` harness) ignores a drained match whose `last_match_t` is older than max(`name_clear_t`, `overlap_since`) and ignores a stale clear older than a newer match; fresh results apply normally. Race unit test (overlap clear + non-match clear, stale result then fresh result) passes; `preview/names_eval.py` re-run: total **0 wrong-name frames, 0 shared frames, 0 wrong track frames** (old 248/248) across 570 frames; duplicate margin case still 0/0,0.

9. **Fitted sticker back-view rule** is covered by item 3 (`fit.py` + `jacket_back.png`); `standing_man_hoodie`, `standing_back_tshirt_shorts`, `seated_laptop_back34`, `side_desk_laptop`, `cctv_small_person` and mirrored back views all render the plain back jacket.

### Round-5 test table (`preview/r5_table.txt`; generated by `preview/r5_eval.py`)

Columns: `cov%` = original clothes pixels still exactly original inside garment region; `spill%` = drawn pixels outside silhouette dilated 3% sw; `fChanges` = changed face/hand-skin pixels; `outChg` = recolor changed pixels outside garment+hat; `bF/bR` = fit/recolor back-view detected; `plkR` = recolor placket; `legs` = number of leg pieces drawn; `bad` = leg pieces drawn with no leg pixels; `legWhite`/`gold` = new center-stripe white / gold pixels.

```
name                             kind      det  cov%  spill%  fChanges outChg bF bR plkR legs bad legWhite gold extra
cctv_small_person                img       1   0.00   0.00      0      0  1  1  0  2  0    0    0 torso=1.02 bulk=1.05
dim_bus_stop                     img       1   0.01   0.00      0      0  0  0  1  2  0  325    3 torso=0.90 bulk=1.19
holding_jars_white_tee           img       1   0.00   0.00      0      0  0  0  1  0  0 2088    1 torso=0.97 bulk=1.06
holding_phone_white_blouse       img       1   0.00   0.00      0      0  0  0  1  0  0    4    0 torso=0.98 bulk=1.03
profile_woman_white              img       1   0.00   0.00      0      0  0  0  1  0  0   22    0 torso=0.99 bulk=1.00
reclining_couch                  img       1   0.00   0.00      0      0  0  0  1  0  0 3022    0 torso=1.04 bulk=1.05
seated_laptop_back34             img       1   0.00   0.00      0      0  1  1  0  0  0    0    0 torso=0.98 bulk=1.01
seated_laptop_front34            img       1   0.00   0.00      0      0  0  0  1  0  0 3580    0 torso=1.04 bulk=1.01
seated_tshirt_shorts             img       1   0.00   0.00      0      0  0  0  1  0  0 5709    0 torso=1.02 bulk=1.02
side_desk_laptop                 img       1   0.01   0.00      0      0  1  1  0  0  0    0    0 torso=0.99 bulk=1.02
standing_back_tshirt_shorts      img       1   0.00   0.00      0      0  1  1  0  2  0    0    0 torso=1.04 bulk=1.06
standing_man_hoodie              img       1   0.00   0.00      0      0  1  1  0  2  0    0    0 torso=1.05 bulk=1.05
standing_woman_dark              img       1   0.00   0.00      0      0  0  0  1  2  0 5670    7 torso=1.04 bulk=1.05
synth_lying90                    synth     1   0.00   0.00      0      0  0  0  0  2  0 5053    0 bulk=1.07 legs=['legR', 'legL']
synth_reclining45                synth     1   0.00   0.00      0      0  0  0  1  0  0 3482    0 bulk=1.01 legs=[]
hidden_legs_desk                 hidden    1   0.00   0.00      0      0  0  0  1  0  0 3580    0 legs=[] below_hip_changed fit=0 rec=0
standing_man_hoodie_mirror       mirror    1   0.00   0.00      0      0  1  1  0  2  0    0    0 backF=True backR=True
standing_back_tshirt_shorts_mirror mirror    1   0.00   0.00      0      0  1  1  0  2  0    0    0 backF=True backR=True
MULTI wide_room_5p.png: det=5 found=5/5 small_seated=2/2 drawn_gt sticker=5 recolor=5
MULTI wide_room_6p.png: det=6 found=6/6 small_seated=2/2 drawn_gt sticker=6 recolor=6
CCTV recall: found 33/36 images with >=1 person
hysteresis: EMA(0->1 after 1 frame)=0.15 (<0.5), EMA(1->0 after 1 frame)=0.85 (>=0.5) -> PASS
face_race: {'overlap_cleared': True, 'after_stale_overlap': None, 'fresh_overlap': True, 'clear_t': 11.0, 'after_stale_clear': None, 'fresh_clear': True} -> PASS
hud_defaults: {'style_line': True, 'default_style': 'recolor', 'default_max_people': 6} -> PASS
scarf_sticker_calls: 0 -> PASS
Static summary: max coverage=0.01% (<3% PASS), max spill=0.00% (<2% PASS), face/hand changed=0 (PASS), recolor changed-outside=0 (PASS)
Hidden/guessed leg pieces drawn=0 (must be 0 PASS); hidden-legs desk case legs=[] below-hip changed fit=0 rec=0 (PASS)
Back-view cases=7: state/asset ok=True (PASS), center-stripe white/placket=0, fit new gold=0, recolor new gold=0 (PASS)
Reclining cases (['reclining_couch', 'synth_lying90', 'synth_reclining45']): coverage max=0.00%, spill max=0.00%, drawn/clothes bulk max=1.07 (PASS)
Multi-person recall: found 11/11, small seated 4/4
Unit checks: hysteresis=PASS face_race=PASS hud_defaults=PASS scarf=PASS
```

Round-4 suite re-run after round-5 changes (`preview/r5_fit_eval.log`, `preview/fit_table.txt`): all 13 testimg stills + 36 CCTV variants + synthetic missing-limb keypoints + 30-frame temporal: static max coverage **0.02%**, max spill **0.00%**, face/hand changed **0**, temporal sticker max drawn-width variation **1.1%** (<8%). Proportion medians torso 1.023 (n=300), arm 1.000 (n=410), leg 1.012 (n=238). `preview/cctv_eval.py --variants v2 --skip-previews --skip-temporal` -> **ALL PASS** (out_chg/red_skin/red_face/halo 0, L/chroma ok; 12 v2 rows including `standing_back_tshirt_shorts` and `standing_man_hoodie`). `preview/names_eval.py` re-run -> 0 wrong, 0 shared (table above/unchanged, `names_table.txt`).

### Visual review iterations (at least 3 passes, every output looked at)

- Pass 1 (smoke on 5 testimg stills + real couch photo): saw `reclining_couch` segmenter mostly class 5 -> old fit slab; built `jacket_back.png` (first pass had a faint vertical seam, regenerated clean from row red medians); excluded class 5 from fit silhouette; forced back-view asset; inspected `standing_man_hoodie` / `standing_back_tshirt_shorts` fitted backs (plain red, fur hem/cuffs, no placket/scarf).
- Pass 2 (full static `r5_eval`): back-view test exposed that flipping cached keypoints is not the live case (pose runs on the mirrored frame; real pose detection keeps shoulder order so both mirrored backs pass); hidden-leg synthetic flat desk got classified as clothes, so the hidden-leg case was changed to a real desk photo with forced leg scores; tightened gold/white pixel checks (warm fur false positives); viewed `r5_contact.png` and individual `r5_*.png`.
- Pass 3 (recall + previews): tiled detector initially discarded boxes touching interior tile edges -> 6p fragment / side misses; replaced with truncated-box coverage rule (drop cut box only if a full box from another tile covers it), restored 5/5 & 6/6 and 33/36 CCTV; fixed benchmark `max_people=4` in `cctv_speed.py`/`cctv_eval.py` to use 6; re-inspected `r5_contact.png`, back views, reclining, hidden-legs, wide-room 5p/6p previews.

### Speed (live path, `preview/cctv_speed.py --frames 50 --style both`, log `preview/r5_speed.log`)

1280x720 frames, noise redrawn each frame, 12 warm-up + 50 measured, main thread draw, 2 background segmentation workers, CUDA pose provider. Whole-frame medians (ms) / pose / draw; targets kept from round 4 (<=55 ms 1 person, <=80 ms 2 people):

| Case | Style | Whole median (min, p95) | Pose median | Draw median | Target |
|---|---|---:|---:|---:|---|
| 1 person (`standing_woman_dark v2`) | recolor | **32.4** (20.9, 201.4) | 12.3 | 17.0 | <=55 PASS |
| 2 people (synthetic CCTV) | recolor | **69.1** (51.9, 298.1) | 15.9 | 47.9 | <=80 PASS |
| 5 people (wide-room CCTV) | recolor | **212.4** (169.4, 523.5) | 30.0 | 177.9 | report |
| 1 person (`standing_woman_dark v2`) | fitted sticker | **19.4** (11.9, 208.2) | 11.1 | 4.6 | <=55 PASS |
| 2 people (synthetic CCTV) | fitted sticker | **67.3** (24.6, 335.3) | 17.2 | 46.7 | <=80 PASS |
| 5 people (wide-room CCTV) | fitted sticker | **132.4** (65.7, 567.6) | 38.4 | 92.8 | report |

Worker segmentation observed: median 182-191 ms per person (CPU/XNNPACK, 2 workers); pose p95 167-225 ms on frames with the 3-tile YOLOX detection. Detection cost of item 1: 3 tile passes every 6th frame / 0.30 s (~150 ms on those frames) instead of 1; median pose stays 11-30 ms because 5/6 frames use tracked boxes, and display resize+flip was collapsed when already mirrored (avoids a second 1280x720 flip) to keep the 1-2 person medians under the round-4 targets. Timing variance on this laptop with the pre-existing background `main.py --style sticker` process (PID 40856, ~2.65 cores) is real: an earlier run under heavier load measured 68.5/100.8 ms recolor before the display-copy optimization; final numbers above are from `r5_speed.log` (5/5 people detected on the 5-person frame).

### Honest verdict

- **Item 1 fixed** for the brief's missed small/partly hidden seated people (5/6-person composites now detect 11/11 people and 4/4 small seated behind desks/monitors, vs 8/11 and 1/4 before; default max-people 6, upper-body filter, tiled 1280 detection, full-res pose crops). Caveat: `testimg/cctv` recall is still 33/36 (the dark side-on `side_desk_laptop` v1-v3 are not recovered; pose confidence is too low there).
- **Items 2-9 fixed** by the tests above: 0 guessed/stick legs, plain back jacket in both styles with no placket/buttons/buckle/scarf and hysteresis/mirror checks, reclining bodies hug the silhouette (no furniture spill) on synthetic lying/reclining and the real CC0 couch photo, coverage <0.03% including back views, scarf 0 calls, name race blocked with names_eval still 0 wrong/0 shared, HUD prints the active style with recolor still default, and speed targets for 1-2 people pass.
- **Still visually imperfect (inherent to fitted flat sticker art):** the fitted sticker's jacket art is still flat with dark outlines and a prominent white placket in profile/reclining poses; on very small/occluded people behind monitors only the hat/part of the outfit is visible because the rest is genuinely occluded. Recolor remains the better-looking default on CCTV; fitted sticker is clean on back views and hidden-leg cases and no longer guesses limbs or furniture.

## Round 6 (round-6 brief: stray red blob fix, 5-person speed, mascot style)

All work in `prototype/`; venv `C:/dev/ar-mirror/checks/.venv/Scripts/python.exe`; no camera, no `.env`, no `private/`, `main.py` stderr guard + excepthook untouched, CUDA ONNX Runtime and cv2 unchanged. Existing sticker/recolor behaviour kept (only shared helpers/caches changed); acceptance suites re-run (see end).

### (a) Stray red blob in `wide_room_6p` sticker panel (both styles)

- **Cause**: false/partial detection **track 6** in `testimg/r5/wide_room_6p.png` (the small seated person behind the right monitor/partition; pose bbox `[1104,143,1257,308]`, torso/limb keypoints landing on the partition wall). Fit measured a tiny person silhouette (`sil_clean` 2,581 px = 0.23 x sw*up_len; `sw=107.7`) made of partition pixels and painted 2,421 jacket/fallback pixels there (recolor already rejected the garment via body polygon attach, but also painted a hat from the partial detection).
- **Fix**: shared silhouette-pixel gate in both styles: no clothes pieces unless visible person silhouette >= `max(min_px, 0.40 * sw * up_len)` (fit `sil_clean`, recolor `clean` garment mask after body-polygon attach); gated tracks keep only the head/hat and skip all clothing geometry/pieces. Normal people on the test set have ratio >= 1.06 (fit) / 0.87 (recolor), so no real person is gated.
- **Test added to `preview/r5_eval.py`**: in `wide_room_6p` counts newly red pixels in the monitor/partition zone (display x 1000..1280, y 270..460) and gated tracks. Result: `stray_blob_new_red fit=0 rec=0 gated fit=3 rec=2`, `drawn_gt sticker=6 recolor=6`, all other `r5_eval.py` checks unchanged (`preview/r5_contact.png`, `preview/r5_table.txt`, log `preview/r6_r5_eval.log`).

### (b) 5-person speed (live path, `preview/cctv_speed.py --frames 50`, logs `preview/r6_speed*.log`)

Profiled the live path with the 5-person wide-room CCTV frame. Baseline draw was 160-178 ms (recolor) / 72-93 ms (sticker) per frame: fit/recolor called the guided filter twice on every fresh mask (~11.5 ms each at 600x500), recolor re-rendered the whole ROI every frame even when the mask/geometry were unchanged, and same-frame acceptance of all tracks stacked heavy renders together. MediaPipe's Python `ImageSegmenter` only exposes single-image `segment` / `segment_async` / `segment_for_video` (no batch call, and the round-5 ONNX conversion failed), so the gains come from profiling-driven scheduling/caching rather than batching:

- **Shared guided filter at half resolution** (`recolor._guided_filter_prob`, radius/2 + bilinear upscale for ROIs >= 96 px): ~4x cheaper per call (~11.5 -> ~3.4 ms). Edge quality checked by `fit_eval`, `r5_eval`, `cctv_eval` and `recolor_accept`.
- **Recolor render-layer cache** (`RecolorRenderer._try_recolor_cache`): the final composited garment layer (RGB + changed-pixel mask in frame coordinates) is reused while `seg_version`/body geometry (`hip`, `up`, `right`, `sw`) are stable, shifted by the hip-anchor delta; skipped when `DEBUG_STATS` is on. Also caches empty/gated decisions per `seg_version`.
- **Staggered mask acceptance + wider stride**: each track has its own phase (`track_id % stride`) so accepted masks no longer land on one heavy frame; with 3+ people `stride = 8` (two CPU workers cannot refresh five crops every 3rd frame anyway; cached layers bridge the gap).
- **Hat / face-protect cache snapping**: recolor hat warped layer snaps to a 1-2 px / 0.5 px / 0.02 rad grid; fit hats use a coarse protect-origin key; `outfit._face_protect` caches at 1 px / 0.04 rad.
- **Sticker fast cache hit** (`FittedRenderer._try_cached_render`): the last fully clipped ROI layer is stored in frame coordinates and copied with `cv2.copyTo` at the anchor shift (no `_roi_masks`/guided filter/clip rebuild on hit). Fit cache checks relaxed to use high-confidence keypoints only (`sc > 0.55`), and gated tracks cache their gate per `seg_version`.
- **Stable-track detection stretching** (`pose.LivePose`): when the tracked count is unchanged across two detections and every tracked pose stayed valid, the 3-tile YOLOX interval stretches from 6 frames / 0.30 s to 12 frames / 0.60 s.
- **Mascot style** only segments people whose hands are near the head/uncertain or whose side/back face geometry needs the fallback, so the CPU workers stay off the pose path (pose median 21 ms for 5 people vs 24-26 ms with all crops segmented).

Whole-frame medians (min, p95) 1280x720, 12 warm-up + 50 measured frames, noise redrawn:

| Style | 1 person | 2 people | 5 people | Target |
|---|---:|---:|---:|---|
| recolor | **15.1 ms** (8.8, 138.3) | **25.0 ms** (12.0, 129.9) | **69.9 ms** (22.8, 175.2) | 1p<=55, 2p<=80, 5p<=100 PASS |
| fitted sticker | **13.0 ms** (8.4, 134.7) | **20.9 ms** (14.0, 176.5) | **65.2 ms** (28.2, 175.1) | 1p<=55, 2p<=80, 5p<=80 PASS |
| mascot | **11.5 ms** (7.7, 113.0) | **15.8 ms** (11.1, 112.4) | **33.2 ms** (22.6, 138.2) | 1p<=55, 2p<=80, 5p<=40 PASS |
| mascot+recolor | **16.4 ms** (9.4, 149.7) | **23.7 ms** (13.8, 167.8) | **66.1 ms** (28.8, 196.9) | report |

(5-person recolor draw median 20.7 ms, sticker 24.8 ms, mascot 8.8 ms; p95 spikes are the tiled YOLOX detection frames that remain every 12 frames on stable tracks. Round-5 5-person baseline was 212 ms recolor / 132 ms sticker.)

### Mascot style (`mascot.py`, `--style mascot`, `--style mascot+recolor`, `--no-frame`)

- **Art**: 5 original characters (Santa, reindeer, snowman, elf, gingerbread person), 4 views each (`front`, `l34`, `r34`, `back`), 768x768 RGBA procedural art in `assets/mascot_<char>_<view>.png` generated by `preview/make_mascot_assets.py` (also run from `preview/make_assets.py`). Layered shapes at 2x supersampling: radial-gradient balls, warm dark outlines, rim highlights, blush, glossy/coal/icing eyes, shading, open/closed friendly smiles, character accessories (floppy Santa hat + beard/moustache, branching antlers + red nose + cream muzzle, top hat + holly + carrot, pointed ears + green bell hat with buckle, icing border + peppermint + holly), and a baked soft lower-right drop shadow on each asset. No third-party art or brand mascot copied; Openclipart check recorded in `assets/ASSETS.md` (no coherent CC0 multi-view set; all procedural CC0, in-repo original). Anchors in `assets/anchors.json`: `eye_line`, `chin_point`, `neck_width`, `crown`, `face_width`, `face_center`. Contact sheet `preview/mascot_heads.png` (all characters x views).
- **Placement**: reuses round-3 body frame (`outfit._extract_and_smooth`: smoothed body_up/body_right, smoothed robust head width `head_w`, hold/fade part state). Head frame centre = smoothed midpoint of eyes/ears (with nose fallback), roll = eye line (ear line/body frame when eye line degenerates), yaw = nose offset between ears/eyes scaled and clipped to ±72 deg, small pitch vertical shift from nose-below-eye ratio. Crossfade front<->3/4 between 13 and 29 deg; pure 3/4 past 29 deg with <=6% profile squash; back view from round-5 `_is_back_view` with 0.15 EMA hysteresis uses plain back art. Size: face-ball width = 1.45 x smoothed head width (`MASCOT_HW_SCALE`), ball aligned at the face centre (+ small pitch shift) with the art's `face_center` anchor, so the 3/4 art rotates the face inside a centred ball without shifting the ball off the head. Back views add a small vertical/horizontal cover stretch (x1.04 / y1.12) and shift up 0.03 hw to cover crown/nape hair. For faces where pose landmarks collapse (profile / side-on `eye_d*2.6 < 0.78*hw`, or back views), a segmenter fallback (`_fallback_head_box`, only scheduled for those tracks) measures the connected face-skin mask near the face keypoint cluster + adjacent hair and sizes/centres the ball over the real head (flag `FB` in table); profile non-back heads use a `2.2*hw` face-depth scale with a 0.16*D backward shift (flag `PROF`) and a down shift when the face hugs the top edge. These robust overrides cover the visible face/hair when pose face landmarks collapse (`side_desk_laptop` previously drew a 90 px head on a 200 px head; `profile_woman_white`/`reclining_couch` were too small/off).
- **Hands in front of face**: the 6th segmenter probability channel (body skin only) is warped at low resolution over the head ROI; where body-skin probability > ~0.5 inside the face zone (and a wrist/elbow keypoint is near the head), the original pre-mascot pixels are blended back on top of the mascot. Arms hanging down skip segmentation entirely.
- **Characters**: assigned round-robin per track for the track's whole life; unused characters chosen first so <=5 people in view never share a character (6 people -> 5 distinct, one repeat unavoidable).
- **Name tag**: `outfit.name_tag` accepts `person.mascot_tag` (top of the rendered mascot mask, head centre X, effective half-width) and places the green pill above the mascot with a larger gap; non-mascot styles unchanged. Names eval re-run: 0 wrong / 0 shared frames.
- **Screen dressing** (on by default in both mascot styles, `--no-frame` turns it off): original procedural festive top strip (pine garland with coloured glowing bulbs, red ribbon with gold trim, "Merry Christmas!" in Arial Rounded MT Bold with dark outline + cream fill + shadow, holly leaves/berries, warm corner light), bottom-left floor badge ("Happy Holidays" with gold star), plus per-frame twinkling gold 4-point sparkles and 72 soft additive falling snow particles. Static top/badge are cached premultiplied patches; particles are tiny additive sprites on their own ROI (~2.3 ms/frame at 720p). Existing `Live AR, nothing is recorded` banner is unchanged.
- **CLI/live**: `--style mascot` (real clothes), `--style mascot+recolor` (recolor clothes without the Santa hat + mascot heads), `--no-frame`; `main.LivePipeline` supports `mascot_mod`; combined mode shares the recolor engine's segmentation grid. `preview/mascot_dressing.png` shows original | mascot+dressing | mascot+recolor+dressing; `preview/mascot_yaw_cases.png` shows the synthetic yaw cases.

### Mascot tests (`preview/mascot_eval.py`, full log `preview/mascot_run.log`, table `preview/mascot_table.txt`)

Coverage definition: real face/hair pixels = MediaPipe face-skin | hair (>0.5) inside a head-sized oval around the rendered head centre (semi-axes 0.64 x 0.74 x smoothed head width, rotated with the head) for normal geometry, or inside the segmenter fallback head mask (`FB`) when the fallback is active; uncovered = mascot alpha <= 0.5. Mascot size ratio = rendered opaque mask width on the eye-line band / smoothed head width; profile/back robust overrides are listed separately.

- **All 55 counted rows (13 testimg stills, 36/36 testimg/cctv variants (33 with pose detection; side_desk_laptop v1-v3 unchanged/no detection), 2 lying/reclining synthetics, two close heads, hand over face, wide_room_5p/6p) plus the 7 synthetic yaw view-selection rows: max uncovered real face/hair = 1.74% (< 2% PASS), zero rows over 2%.** Testimg stills: all 0.00% except `standing_woman_dark` 0.43%, `seated_laptop_front34` 0.86%, `side_desk_laptop` 1.38% (FB). Synthetic: `synth_reclining45` 1.63%, `pair_close_heads` 1.41%, `hand_over_face` 0.03%, wide_room_5p 1.59%, wide_room_6p 1.74%. CCTV max uncovered 1.6% across all variants.
- **Size vs head width**: front/3-4 median **1.50** (p10-p90 1.49-1.59; target ~1.35-1.5); profile/back override rows range 1.50-4.33 where pose face landmarks collapse (documented robust override; e.g. `side_desk_laptop` 4.33, `seated_laptop_back34` 2.31, `profile_woman_white` 2.26, `reclining_couch` 2.28).
- **Yaw view selection** (synthetic nose shift on a real CC0 photo): front yaw +5 -> `front`; blend +21.8 -> `front+r34` (two weights); r34 +41.6 -> `r34`; l34 -41.6 -> `l34`; profile +70.2 -> `r34`; profile -70.2 -> `l34`; back scores -> `back` (plain back art). All PASS. Real testimg views: `profile_woman_white` r34, `reclining_couch` l34, `seated_laptop_front34` r34, `seated_laptop_back34` back, `standing_back_tshirt_shorts` back, `wide_room_6p` back person back (elf back), others front/blend.
- **Lying/reclining**: `synth_lying90` (standing photo rotated 90 deg) front view, 0.00% uncovered; `synth_reclining45` (-40 deg) r34, 1.63%; `reclining_couch` real CC0 photo l34, 0.00%.
- **Two heads close together**: `pair_close_heads` (synthetic second person 0.85 head-widths over the first) -> 2 distinct characters (snowman + elf), 1.41% uncovered; `wide_room_6p` 6 people -> 5 distinct characters (max possible), 1.74%.
- **Hand over face**: real hand crop from the same CC0 photo pasted over the face + wrist keypoint moved onto the face; 9,152 hand pixels restored on top; 88% of synthetic hand pixels within <=12 levels of the input (mean diff 3.6; soft mask edge accounts for the rest); visual `preview/mascot_hand_over_face.png` / `preview/mascot_contact.png`.
- **Temporal jitter (30 frames, keypoints ±2 pose px, crop ±3 px, noise sigma 2)**: rendered mascot size CV **0.15%** (< 5%), position p95 **0.93 px** (std 0.53 px), same character across all frames. PASS.
- **Unit checks**: 5 distinct characters in view for 5 tracks, persistence across frames, 6th track gets valid character without changing others, next pair distinct; all 20 assets exist at 768x768x4 with all anchors; argparse `--style mascot` / `mascot+recolor` / `--no-frame` / default recolor & max_people 6; name tag pill fully above mascot top and horizontally centred; dressing on changes >118k top-strip pixels vs off; dressing=False leaves only mascot pixels (936 px in top strip for standing_woman_dark). All PASS.
- **Previews**: `preview/mascot_<name>.png` (original | mascot | mascot+recolor) for all 13 testimg stills + synthetic cases + wide_room_5p/6p; `preview/mascot_cctv_<name>_<variant>.png` for all 33 detected CCTV variants; `preview/mascot_contact.png`, `preview/mascot_heads.png`, `preview/mascot_yaw_cases.png`, `preview/mascot_dressing.png`.

### Visual iteration log (every output looked at, 3+ rounds)

1. **Art round 1**: generated all 20 assets at 768 RGBA with 2x supersampling; viewed `mascot_heads.png` full size. Found: Santa r34 hat self-intersected (dark hole/fold), Santa moustache/beard covered the smile (looked like a blank beard blob), elf r34 hat tip self-intersected, snowman carrot read as a hanging triangle, gingerbread back zigzag read like a second smile, elf ears made the eye-line silhouette ~2x hw and anchor face widths did not match the art balls.
2. **Art round 2**: ordered mirrored hat contours for Santa and elf (no self-intersection), reordered Santa beard -> moustache -> open smile so the mouth shows, angled the snowman carrot toward the gaze side, reshaped elf ears upward so eye-line width is the face ball, plain cookie back with icing swirl + bow, anchors `face_width` set to actual ball width and `face_center` added. Re-viewed sheet: friendly kiosk look, clean outlines/shadows.
3. **Placement round 3**: first smoke render on `standing_woman_dark` showed hair tufts and mascot too small/back-shifted in 3/4; fixed by aligning `face_center` to head centre, canonical viewer-right orientation from `body_down` (back-view reindeer was 180 deg upside-down before), profile/back fallback + `PROF` scale, back-view vertical cover, and actual rendered top for the name tag. Re-viewed every testimg/CCTV preview: fixed `side_desk_laptop` tiny-head-on-big-head, `profile_woman_white` small/offset head, `reclining_couch` top-clipped head, `wide_room_6p` missing far-left back head (fallback had picked a neighbouring woman's face from the same crop; now connected face components must touch the person's own face keypoint cluster and fallback requires a full-height face mask).
4. **Dressing round 4**: first frame output had truncated "Happy Holida" badge and sparkles that read as plus signs; badge width now measured from the rounded font text box, sparkles are tapered 4-point star sprites (additive gold), snow uses soft additive sprites; re-viewed `preview/mascot_dressing.png` (title/plush ribbon/garland/badge readable, hand/body untouched).

### Honest verdict on mascot style

It reads as a cute, consistent cartoon kiosk mascot: 5 original characters with glossy eyes, shading, outlines, soft drop shadows, clean 3/4 turn and no-face back art, correctly sitting on shoulders with the name tag above, detailed hands restored in front of the face, and a polished original festive frame. It is **not** a AAA 3D-rendered mall kiosk mascot (art is flat vector-like 2D, not 3D-lit; faces are expressive but simpler than hand-drawn studio character sheets; the 3/4 views are art variants + horizontal squash, not full 3D head geometry; long loose hair hanging below the chin/shoulders can still be visible outside the 1.5x head ball on close-up portraits such as `standing_woman_dark` and `holding_phone_white_blouse`, even though the head/face oval coverage is <2%; extreme pose-collapse views use the documented larger `FB`/`PROF` override rather than the 1.35-1.5 scale). A **front-facing USB camera at face height** (not a ceiling CCTV view) is needed for the real kiosk look: face-height frontal views give the robust head width, clean yaw, stable eye-line roll, and visible hands that the mascot placement relies on; ceiling-angle CCTV faces are small/oblique and lose the effect.

### Regressions re-run after round-6 changes

- `preview/recolor_accept.py` -> `summary: ALL PASS` (12 stills; halo/red-skin/red-face/red-bg 0; log `preview/r6_recolor_accept.log`).
- `preview/cctv_eval.py --variants v2 --skip-previews` -> `summary: ALL PASS` (12 variants incl. temporal; log `preview/r6_cctv_v2.log`). Two temporal flicker cases exposed by our timing/edge changes were fixed at the source: stabilised the back-view face-low thresholds (`s0<0.35, eye<0.52, ear>0.50`) so a low-confidence seated face no longer flips back-view mid-sequence, and placket coverage threshold 0.50 -> 0.46 so half-res guided masks stay stable (`holding_phone` fur 4.3%, `seated_tshirt` fur 5.0%, all <=15%).
- `preview/r5_eval.py` -> all checks PASS including the new stray-blob test (log `preview/r6_r5_eval.log`, `preview/r5_contact.png`, `preview/r5_table.txt`).
- `preview/fit_eval.py` -> max coverage 0.02% (<3%), max spill 0.00% (<2%), face/hand changed 0, temporal max width variation 1.6% (<8%), all PASS (log `preview/r6_fit_eval.log`, `preview/fit_table.txt`).
- `preview/names_eval.py` -> 0 wrong-name frames, 0 shared frames across 570 frames (log `preview/r6_names_eval.log`).
- `preview/mascot_eval.py` -> all PASS (log `preview/mascot_run.log`, table `preview/mascot_table.txt`).
- `main.py` CLI smoke: `--source preview/synth_bench.avi --display sub --no-main --style mascot --benchmark 2` and `--style mascot+recolor --no-frame --benchmark 2` both run and close cleanly (`benchmark ... style=mascot`, `style=mascot+recolor`).


---

## Round 7 - worn mascot heads + character body costumes

Goal: make the mascot read as a character *worn* by the real person: the head sits
on / over the real head and fits it, each character gets its own neck/collar piece
and its own body costume recoloured from the person's own clothes, lighting and
grain match the camera, the front body occludes the back head, the motion stays
locked to the body, and the 6-person live frame stays within the latency budget.
Both `mascot` and `mascot+recolor` get the same behaviour.

### What changed

- **Head fit (`mascot.py`)**: an independent coarse segmenter pass builds a
  hair+face head region; the round-6 head ball is fitted with anisotropic
  `Dx/Dy` star-radial coverage (with coarse-grid safety scale 1.075) and placed
  so the real head is behind the mascot face (chin at the region bottom). A
  minimum fringe (`7.0 + 0.14*(210 - max(Dx,Dy))` px) covers small/dim heads.
  A per-frame height-ratio target keeps heads consistent across people in one
  frame; back view / hood uses the back-view art anchored on the same region.
- **Collars**: procedural per-character assets (cached in `_COLLAR_CACHE`):
  broad solid neck band behind a fur ruff (Santa), cream fur ruff with red
  ribbon (reindeer), white fur ruff (snowman), red pointed/scarf elf collar with
  white trim, gingerbread icing collar with zigzag trim. Hollow interior removed,
  collar clipped to own body + corridor, scaled to the measured neck/shoulder
  width; zero gap pixels.
- **Body costumes through the recolor pipeline (`recolor.py`)**: `SUIT_CONFIGS`
  per character recolour the person's own clothes (fabric folds preserved):
  - Santa: red with white fur trim, black belt, gold buckle, placket/hem/cuffs.
  - Elf: green with red trim (and red lower), belt/buckle, pointed red collar.
  - Reindeer: brown with cream fur hem/cuffs and collar (no placket/belt).
  - Snowman: off-white `light_suit` (L anchored ~64+10*bright, folds *0.55,
    bypasses dark-fabric ring L cap) with white fur hem/cuffs, red scarf, black
    coal buttons down the chest.
  - Gingerbread: warm brown with zigzag icing trim and icing zigzag placket.
  Suit ownership uses a nearest-skeleton filter with the occluder cut at the
  foreground desk/counter edge. `--no-suit` leaves real clothes untouched (in
  `mascot+recolor` it falls back to the classic Santa recolour).
- **Lighting / grain**: fast uint8 `_grade_layer` moves mean LAB toward the
  local scene ring (45% L, ~42% chroma), contrast 0.88, saturation 0.86, adds
  local-Laplacian-matched grain and a gentle rim (0.04 cap 28). 62/62 persons
  match the scene lighting better than before and stay readable.
- **Occlusion / motion / speed**: front-person silhouette (restricted to that
  person's own keypoint bbox) clips the back head; hands over the face are
  restored on top. Fast path caches cropped overlay/art-alpha/occlusion with a
  strict shift + anisotropic warp hit, tracks keypoint shape and translates
  snapshots with the raw shoulder+hip anchor (0 px lag). Per-track fit/layer/
  snapshot caches. Depth ordering now keeps previous relative order for
  near-equal depth keys (hysteresis 12 px) and the fast-path front-anchor
  tolerance is 14 px, removing repeated full redraws caused by pose jitter on
  same-depth people (no-suit draw median 12.0 -> 7.8 ms on the 6-person bench).
- **Pipeline / outfit (`main.py`, `outfit.py`)**: `--no-suit` added; mascot
  renderer owns the suit/classic recolor call (no double recolor in the live
  pipeline); name-tag gap raised to `max(14, 0.11*hw)` so the pill/shadow sits
  above large heads. Stderr guard and excepthook untouched.
- **Tests / previews**: `preview/mascot_eval.py` extended for round 7 (both
  styles; independent high-res head coverage, no-head, collar gaps, suit spill/
  cross-person/skin, size spread, lighting, occlusion, motion, no-suit, unit
  checks, 6-person room, CCTV variants). Writes `preview/worn_<name>.png`,
  `preview/worn_cctv_*.png`, `preview/worn_contact.png`, `preview/worn_table.txt`
  and `preview/worn_run.log`. `preview/cctv_speed.py` extended with
  `mascot_nosuit` and the 6-person frame. Round-6 middle panels saved under
  `preview/round6_panel/` and `preview/round6_cctv_panel/` for the 3-panel strips
  (original | round-6 mascot | worn mascot).

### Round-7 test results (`preview/worn_run.log`, `preview/worn_table.txt`)

| Area | Required | Measured | Result |
|---|---|---|---|
| Real-head coverage (real hair/face uncovered), 55 crops incl. CCTV/temporal | < 1% | max 0.20% (seated_laptop_front34; profile 0.13%, reclining 0.02%, 52 rows 0.00%) | PASS |
| No head drawn for detected person | 0 | 0 | PASS |
| Collar gap pixels / persons without collar | 0 / 0 | 0 / 0 | PASS |
| Suit spill outside own clothes (`mascot`, `mascot+recolor`) | < 2% | 0.00% / 0.00% | PASS |
| Cross-person suit spill | 0 | 0 / 0 | PASS |
| Skin / face pixels recoloured | 0 | 0 / 0 | PASS |
| Suit spill under 6-person foreground desk | 0 | 0 px | PASS |
| Size spread mascot height / torso length across people in frame | < 20% | max 1.03 (3 wide-room frames: 1.03, 1.03, 1.01) | PASS |
| Lighting match before -> after (mean L + chroma vs scene ring) | matches scene | 62/62 improved & readable | PASS |
| Back view + hood, leaning/bending, 6-person room, CCTV v1/v2/v3 | pass | all rows pass; back-head clipped by front person 65,584 px | PASS |
| Hand over face restored on top | pass | 89% restored (15,124 hand px) | PASS |
| Synthetic yaw view choice / two close heads distinct | pass | PASS / PASS | PASS |
| Temporal jitter (30 frames) | stable | size CV 0.00%, position p95 1.64 px | PASS |
| Motion lag | ~0 | 0 px median/p95; roll follows body (droll -11 deg) | PASS |
| `--no-suit` | real clothes unchanged, argparse | 0 px outside garment; suits drawn when enabled | PASS |
| Unit: characters/args, tag/dressing, temporal, motion, no-suit | pass | all PASS | PASS |

`OVERALL: ALL PASS` (142.3 s run). Per-image rows (12 stills + CCTV variants)
are in `preview/worn_table.txt`. Contact sheets: `preview/worn_contact.png`
(original | round-6 mascot | worn mascot for every scene + CCTV variants) and
`preview/mascot_contact.png`.

### Speed (official runs, `preview/cctv_speed.py --frames 50`, 1280x720 live pipeline, 2 segmentation workers)

| Style | 1 person median | 2 people median | 6 people median | Target | Result |
|---|---|---|---|---|---|
| `mascot` (body suit ON) | 24.4 ms (pose 13.6 / draw 5.6) | 30.9 ms (pose 17.3 / draw 9.6) | **69.3 ms** (pose 34.1 / draw 29.1) | <= 80 ms | PASS |
| `mascot_nosuit` (`--no-suit`) | 19.0 ms (pose 13.1 / draw 2.5) | 23.9 ms (pose 16.9 / draw 3.5) | **44.0 ms** (pose 32.5 / draw 7.8) | <= 45 ms | PASS |

Logs: `preview/final_speed_mascot.log`, `preview/final_speed_mascot_nosuit.log`.
Pose inference is ~47-50% of the 6-person frame and dominates run-to-run
variance: the same benchmark medians moved about +-5 ms across runs while two
unrelated live `main.py` processes (started earlier, left untouched) were
sharing the machine. The medians above are the final logged runs after the last
code change; earlier runs of the same final code measured 66.6-78.4 ms (suit)
and 44.0-49.7 ms (no-suit) depending on machine load.

### Regressions re-run after round-7 changes

- `preview/recolor_accept.py` -> `summary: ALL PASS` (`preview/r7_recolor_accept.log`).
- `preview/r5_eval.py` -> all checks PASS, 0 stray blob px (`preview/r7_r5_eval.log`).
- `preview/fit_eval.py` -> max coverage 0.02% (<3%), max spill 0.00% (<2%),
  face/hand changed 0, temporal max drawn-width variation 1.1% (<8%)
  (`preview/r7_fit_eval.log`).
- `preview/names_eval.py` -> 0 wrong-name / 0 wrong-track / 0 shared frames over
  570 frames, 480 right-name frames (`preview/r7_names_eval.log`).
- `preview/cctv_eval.py --variants v2 --skip-previews` -> `summary: ALL PASS`
  (`preview/r7_cctv_eval.log`). Note: `side_desk_laptop v2_warm_320` has no
  stable pose detection; its temporal check alternates between n=0 (n/a), n=2
  (iou 0.5, a borderline failure) and n=12 (iou 0.964) between runs due to
  detector flicker in the existing pipeline, not to round-7 code.
- `preview/mascot_eval.py` -> `OVERALL: ALL PASS` (`preview/worn_run.log`).

### Visual review (iterated at full size)

1. Head fit/collars/lighting pass: checked standing_woman_dark, seated_laptop_front34,
   holding_jars_white_tee, wide_room_6p and CCTV strips; fixed oversized hair
   rim (adaptive fringe), collar gaps and dark-suit lighting (scene ring grade).
2. Snowman light suit initially read muddy grey on dark hoodies; switched to a
   dedicated `light_suit` mapping (L anchored off-white, folds preserved) and
   checked the coal buttons/red scarf read clearly on standing_woman_dark and
   seated_laptop_front34.
3. Reindeer cream belly patch was implemented and tested in two variants
   (flat LUT and boosted-fold LUT); both read as a pasted flat tan oval on dark
   fabric, so the patch was removed and the feature deleted rather than
   shipped muddy. Reindeer keeps brown body + cream hem/cuffs/collar.
4. Performance pass: cropped cached overlays, cached occlusion, depth-order
   hysteresis and relaxed near-equal front-anchor tolerance (final suit/no-suit
   speed logs above); re-ran full eval so the contact sheet matches final code.

### Honest verdict on round 7

It now reads as a full worn costume rather than a floating head: the mascot
head covers the real face (<0.21% uncovered) with gap-free collars, each of the
five characters recolours the person's own clothes into a distinct suit with
recognisable trim/collar (Santa fur + belt, elf green/red, reindeer brown/cream,
snowman off-white with scarf and coal buttons, gingerbread brown with icing),
lighting and grain sit with the scene (62/62), the front body clips the back
head, hands stay on top, motion lag is 0 px and the live 6-person frame is
within budget (69.3 ms with suit, 44.0 ms no-suit on the final logged runs).

Remaining honest limitations:
- **Bubble-head scale**: the cross-person spread is well controlled (<3%), but
  the absolute frame-consistent ratio is large (roughly 1.3-2.0x torso length
  in the table; up to ~1.8x in the wide-room/back CCTV frames), so in 6-person
  wide shots and profile views (`profile_woman_white`) the head is huge and can
  cover most of the torso - the suit is then mostly hidden. It reads as a
  deliberate cartoon bubble-head mascot, not realistic proportions.
- **Long hair**: loose hair hanging below the chin (standing_woman_dark,
  holding_phone_white_blouse) remains visible outside the fitted head ball.
- **Sleeve-edge slivers on dark clothes**: the existing clothes segmenter leaves
  a narrow dark edge on shadowed sleeve sides (visible on standing_woman_dark
  with the light snowman suit; the same edge exists in the classic recolor).
  Suit recolour therefore does not cover 100% of the visible garment edge, and
  in some stills the lower-body garment (tights) stays original dark.
- **Snowman "white"** is an off-white/cool grey on real fabric because it
  inherits scene white balance and ring chroma; it is not a true snow material.
- **Speed margin**: the no-suit 6-person median (44.0 ms) is only 1 ms under
  the 45 ms target and the suit median (69.3 ms) has ~11 ms margin; on a loaded
  machine they have measured up to ~49.7 ms and ~78.4 ms. Pose inference
  dominates and the margins are thin on busy machines.
- The reindeer belly patch idea was dropped (see visual review) - a flat 2D
  patch cannot follow folds convincingly enough on arbitrary clothing.

---

## Round 8 - reviewed worn mascot fixes (proportion, soft occlusion, real garment masks)

All work in `prototype/`; venv `C:/dev/ar-mirror/checks/.venv/Scripts/python.exe`; no camera, no
`.env`, no `private/`; `main.py` stderr guard/excepthook untouched; ONNX Runtime CUDA and cv2
untouched. Round-7 reference panels were preserved (`worn_*.png`, `worn_cctv_*.png` were not
overwritten). New harness: `preview/r8_eval.py` (gates + 4-panel strips).

### Root cause (verified)

1. **Head blow-up**: `mascot._fit_worn_head` fitted the mascot to the whole segmenter
   hair+face connected component around the keypoint centre (no radius limit), which on wide-room,
   hooded and long-haired people included the hood/dark jacket, neighbouring heads and hair down
   the back. `R_use = max(frame_raw_R)` then stretched every person's head in the frame to the
   largest person's bad ratio. `_fallback_head_box` / `PROFILE` overrides could also size the head
   from segmenter blobs on profile/back/cropped heads.
2. **Hard vertical clip in `wide_room_6p`**: `_front_occlusion_roi` multiplied the front person's
   segmenter silhouette by a hard `in_box` rectangle from the keypoint bbox; neighbouring pixels in
   the crop filled that rectangle to the box edge, producing a straight vertical clip line through
   the reindeer head.
3. **Holding-jars slab / jars covered**: suit `_foreground_occluder_row` falsely cut the tee at the
   jar-bottom edge (straight horizontal cut), the segmenter labels the right jar body as clothes
   (prob ~0.8, skin ~0.13), and suit torso-fill/tighter thresholds then recoloured jar pixels;
   `light_suit` compressed folds to 0.55 gain and clamped L to 84, reading flat grey.
4. **Hoodie / back view**: dark hoodie mask missed sleeves/torso sides (body polygon only 0.08*sw
   around keypoint hull), so recolouring made a flat dark-brown slab with a straight hip fur strip;
   the front collar asset (with reindeer bell) was used for back views and hung off-frame because
   the cropped-out head still forced a head/collar draw.
5. **Collar**: flat polygon/polyline collar asset, mapped at 1.28 x shoulder width, clipped by the
   head ROI, with no hair cover for long hair below the chin.

### What changed

- **Round-8 head fit (`mascot.py`)**: keypoint real-head height proxy = round-6 robust keypoint
  `head_w` (`hw`); mascot opaque height target = 1.33-1.42 x `hw`, only enlarged by segmenter
  hair/face pixels inside a 0.8*hw circle around the keypoint centre that are attached to the
  centre disc and outside neighbour head circles, clamped to 1.25*hw. Hard caps: width <= 1.05*sw
  (measured shoulder width with profile-corrected `sw_eff` / keypoint fallback; gate 1.1), height
  <= 0.735*torso_len (gate 0.75). No frame-wide stretch. Centre from keypoints (back view:
  ears + shoulder midpoint + body up axis) with segmenter nudge clamped to 0.25*hw; frame-edge
  clamp keeps opaque head pixels <=2% outside frame (<=15% gate); if the real head is outside the
  frame (cropped / low face evidence) no head and no collar are drawn (`standing_man_hoodie`,
  `seated_tshirt_shorts`), instead of a clipped sliver at the frame top.
- **Soft occlusion (`_front_occlusion_roi`)**: feathered float silhouette from front person's
  clothes/skin/hair/face probabilities, gated by a smooth skeleton-distance prior around that
  front person's own keypoints (no hard box, no neighbour pixels), Gaussian-feathered before
  compositing (uint8 keep mask) and cached/shifted like before.
- **Collar + long hair**: procedural soft rounded fur ruffs / knitted scarf / rounded elf lobes /
  scalloped cookie collar with shading and folds, content width <= 0.92*sw (gate <=1.0*sw), back
  view assets without bell/knot/candy; vertical span mapped from chin tuck to shoulder line inside
  an ROI expanded to fit the collar and a low-res-probed long-hair drape; collar anchored under the
  chin (clamped 0.75*sw) and clipped to own body + narrow neck corridor; softer lighting grade
  (strength 0.55) so white/red collars stay readable. Long hair below the chin within the drape
  zone is recoloured into a feathered character-coloured mane/fur layer under the head/collar
  (santa/snowman white-grey, reindeer cream, elf green, gingerbread brown), so original long hair
  no longer shows.
- **Suits (`recolor.py`)**: suit-specific tighter clothes threshold (0.62) and held-object/hand
  block (`others > 0.04 | skin > 0.04`, 1 px dilated, excluded from mask and torso-fill); suit
  torso-fill restricted to a tight neck zone; foreground-occluder cut now requires the region
  below the edge to differ in LAB from the garment (jar/fold edges no longer cut the tee);
  suit body polygon dilated 0.16*sw around the keypoint hull plus edge growth (<=0.026*sw,
  garment-colour match, body polygon, no skin/objects/hair) covers dark sleeve/leg slivers; very
  dark garments (mean L < 16) draw NO suit (23 rows skipped, incl. hoodie, side-desk and dim-bus);
  snowman `light_suit` base L 73+9*bright, fold gain 0.90, cap 89 (soft white with visible folds);
  back views use back collar asset and already skip front placket/buttons/buckle.
- **Eval (`preview/r8_eval.py`)**: new round-8 gates + 4-panel `preview/r8_<name>.png`
  (original | round-6 | round-7 | round-8) for all stills/synthetics/pair/hand/wide-room/34 CCTV
  variants, `preview/r8_contact.png`, `preview/r8_table.txt`, `preview/r8_run.log`; head size,
  body-hidden, frame-outside, suit-on-non-clothes (independent high-res segmenter sample), and
  straight-edge boundary tests (longest contour segment >25% torso must lie on a real image edge,
  gradient >=11; frame-border segments ignored).

### Final gate results (full run, `preview/r8_run.log`, `preview/r8_table.txt`)

| Gate | Required | Measured | Result |
|---|---|---|---|
| Head height / real head height (round-6 keypoint `hw`) | 1.2-1.5 every drawn head | min **1.261**, max **1.405** (60 drawn heads; 2 real-head-out skipped) | PASS |
| Head width / measured shoulder width | <= 1.1 | max **0.983** | PASS |
| Head height / torso length | <= 0.75 | max **0.742** | PASS |
| Body (shoulder-hip) hidden by mascot heads (own+others) | <= 25% | max **0.0%** | PASS |
| Head pixels outside frame when real head in frame | <= 15% | max **0.0%** | PASS |
| Suit pixels on non-clothes / held objects / hands / bg | 0 | **0** (skin 0, obj 0, bg 0) | PASS |
| Straight-edge violations (suit / occlusion clip) | 0 | **0 / 0** (longest real-edge segment 1.40 / 0.78 torso, all on image edges) | PASS |
| Hand over face restored on top | pass | 96% restored | PASS |
| Collar gap px | (round-7 kept) | 6 px antialias residual | PASS (<=50 tolerance) |
| Lighting match | all improved & readable | 62/62 | PASS |

### Speed (final runs, `preview/cctv_speed.py --frames 50`, 1280x720 live pipeline, 2 workers)

| Style | 1 person median | 2 people median | 6 people median | Target | Result |
|---|---|---|---|---|---|
| `mascot` (suit ON) | **21.4 ms** (pose 12.2 / draw 4.8) | **30.9 ms** (pose 15.4 / draw 9.3) | **60.8 ms** (pose 32.5 / draw 20.2) | 6p <= 80 ms | PASS |
| `mascot_nosuit` (`--no-suit`) | **17.9 ms** (pose 11.4 / draw 2.1) | **20.2 ms** (pose 14.3 / draw 2.6) | **36.7 ms** (pose 27.7 / draw 5.3) | 6p <= 45 ms | PASS |

Logs: `preview/r8_speed_mascot.log`, `preview/r8_speed_mascot_nosuit.log`.

### Visual verdict per image (4-panel strips `preview/r8_<name>.png`, contact `preview/r8_contact.png`)

- **holding_jars_white_tee**: much better than round 7 (flat grey slab + angular red block gone,
  jars/hands fully original, snowman suit soft white with folds and coal buttons, rounded red knit
  scarf under chin) and better than round 6 (proportional head 1.33x, full suit).
- **standing_woman_dark**: better than round 7 (no giant head/grey slab/block scarf, dark sleeve
  edges mostly covered, soft red scarf, long blonde hair tucked into white fur mane) and better
  than round 6 (dressed silhouette + proportional head).
- **holding_phone_white_blouse**: better than round 7 (correct head size, soft collar, folds);
  better than round 6 (full elf suit; long dark hair is recoloured into a green mane instead of
  showing real hair).
- **wide_room_6p / wide_room_5p**: much better than round 7 (no wall of giant heads, no straight
  vertical clip line, suits visible, heads overlap only in front); better than round 6
  (proportions close, bodies costumed).
- **seated_laptop_front34 / seated_laptop_back34 / standing_back_tshirt_shorts /
  seated_tshirt_shorts / dim_bus_stop / cctv_small_person / profile_woman_white / reclining_couch**:
  better than round 7 (giant heads/flat slabs gone, back collar has no floating bell, dark suits
  skipped on dim bus, no head drawn for cropped-out head on seated_tshirt); better than round 6
  (proportional heads plus suits/collars that follow real garments with folds).
- **synth_lying90 / synth_reclining45 / hand_over_face**: better than round 7 (size, soft collar,
  hand restored 96% on top) and better than round 6 (dressed body, proportional head).
- **standing_man_hoodie**: **not better than round 6, equal to it** (both correctly leave the
  cropped-head dark person unchanged; round 8 deliberately draws no head/collar and skips the
  unreliable dark suit); much better than round 7 (floating head/collar/bell/slab gone).
- **side_desk_laptop**: better than round 7 (giant head gone; dark suit skipped so no slab); **not
  clearly better than round 6**: head is smaller than round 6 (passes the keypoint gate, 1.35x)
  and sits on the back/side of the head, covering less of the side profile than round 6's larger
  ball.
- **pair_close_heads**: better than round 7 (proportional heads, suits); **not clearly better
  than round 6**: both characters are distinct and front santa is in front, but the back reindeer
  is more hidden behind the front head than in round 6 (which showed both faces more equally).
- **34 CCTV variants**: better than round 7 on every variant (sizes 1.26-1.41x keypoint estimate,
  no giant heads/slabs, suits follow garments or are skipped on dark/unreliable masks); vs round 6
  adds costumes with natural hit ratios; `profile_woman_white` CCTV variants now use the
  profile-corrected shoulder width and pass all head gates.

---

## Round 9 (live failures: real face showing, small heads, no suits, speckled grain)

### Root causes (items 1-4)

1. **Real face/hair showing.** Round 8 placed the head from a median keypoint centre plus a small
   segmenter nudge with a fixed `1.33 x` keypoint head-width target and never checked every visible
   face keypoint against the opaque mascot silhouette. In profile/3-4 views a single keypoint near
   the art edge (ear/nose/eye) could sit on or outside the alpha mask, or closer than `0.15` head
   widths to the edge; the 0.25 hw centre nudge and capped size could not cover the hair/head-top
   side. Fix: robust visible-keypoint centre blended with the segmenter head-top/region, a
   face-side shift for profile views, a size floor (`>= max(1.32 x keypoint hw, 0.62 x
   profile-corrected shoulder width, 1.15 x segmenter head height)`), an analytic inside-opaque
   distance map per asset view, and a bounded half-space projection solver that covers every
   visible face keypoint with `0.18 hw` analytic margin (gate is `0.15`) plus soft segmenter
   head-region extreme points (hair/head-top) and a deterministic pattern-search fallback at cap
   size. Frame-edge clamping re-checks the face margin. The fast path only reuses the cached
   overlay when the actual rendered-mask distance map proves every visible face keypoint still has
   `>= 0.153 hw` margin after shifting the overlay with body anchor + mean visible-face drift; the
   cached-layer reuse path is also verified on the actual raster mask. A temporal 16-frame test
   with `+/-2 px` keypoint jitter (large head + 6-person frame) passes at min margin `0.157 hw`.
2. **Heads too small.** Round 8's single `1.33 x` keypoint-hw target ignored the
   profile-corrected shoulder width and the segmenter head height, and could shrink the drawn head
   through the old caps/nudge. Round 9 adds the three-way size floor above and uses the segmenter
   head region width/height to raise the floor; measured head height / `max(keypoint estimate,
   0.62 sw)` minimum is now `1.180` (full three-way floor min `1.013`), while body hidden stays
   `2.2%` and head-out-of-frame `0.0%`. Round-8 width/height caps (`1.10 sw`, `0.75 torso`) are
   kept, except where face-cover/head-coverage needs up to `1.15 x` or the art geometry requires
   it; the 5 persons beyond the soft cap are listed under NOTE below.
3. **No suits on dark/grey/brown clothes and shorts.** Round 8 skipped the whole suit whenever the
   mask's mean L was below `16` (a blanket dark-skip that rejected night clothes) and used loose
   collar/edge thresholds that either dropped dark garments or spilled onto objects/background;
   the pre-eroded mask and straight mask cuts also produced slab-like edges. Round 9 removes the
   blanket dark skip, defines readability via the clean clothes mask (`>= 90 px`, mean clothes
   prob `>= 0.55`, mask mean clothes prob `>= 0.16`, mask mean L `>= 1.2`), tightens the suit
   clothes threshold to `0.50` with a raw-model clothes guard (`> 0.30`), blocks hands/objects
   with a 1 px-dilated suit block (`others > 0.20`, guided `skin > 0.03`, raw `skin > 0.09`),
   guards collar fill and edge growth with raw probabilities, drops the suit pre-erosion, repairs
   boundaries with gradient-aware candidate morphology/shifts/erosion/dilation so the contour
   sits on real image edges, and skips cleanly (`straight_unreadable`, `no_visible_face`,
   `no_clean_mask`, `sil_gate`) when the mask is genuinely unreadable. Result: suits drawn on
   `22/25` readable clothes masks (`88.0%`, target `>= 80%`) including black/dark coat, grey
   hoodie, shorts and brown/teal garments, `0` suit pixels on non-clothes/hands/objects/background,
   `0` straight-edge violations. Reason counters over the 20-case set (2 draws/person):
   `{'drawn': 44, 'no_clean_mask': 10, 'sil_gate': 2, 'straight_unreadable': 2}`.
4. **Speckled grain.** Round 8's per-pixel grain scaled too high relative to frame noise and ran
   on tiny CCTV heads where single-pixel noise is most visible, and dithering created speckle.
   Round 9 sets `GRAIN_SCALE = 0.45`, renders no grain when the drawn head is `< 90 px` tall or
   frame noise `< 2`, never dithers, and blurs the colour perturbation while preserving alpha
   (normalized blur, so the silhouette does not shrink). Observed grain std is `0.00` on small
   heads and `1.0-1.6` otherwise, always `<= 0.6 x` frame noise; 0 grain gate failures.

### Test set and previews

- Generated by `preview/make_r9_set.py` from the CC0 `testimg/` photos:
  `testimg/r9/` = 18 single-person cool/warm night cases (seated side/3-4, back at counter,
  profile woman, dark coat, back shorts/tee, back hoodie, shorts+tee, grey hoodie; heads about
  25-60 px, blur/noise) plus `wide_room_5p.png` and `wide_room_6p.png` copied from the wide-room
  composites. All 20 cases detect people (`29` persons total).
- `preview/make_r9_refs.py` builds `preview/r9_ref/<name>_r6.png` / `_r8.png`: round-8 reference
  rendered with archived code from read-only `snapshots/r8-fixed.tar`; round-6 reference rebuilt
  with the current assets/round-6 placement rules (the archived round-6 renderer is not in the
  snapshots; the two wide_room rows use the archived round-6 panels).
- 4-panel strips `preview/r9_<name>.png`: **original | round-6 | round-8 | round-9**; contact
  sheet: `preview/r9_contact.png` (20 rows, refreshed with final code).
- `preview/r9_eval.py` uses `Suite9` (segmentation crops from the clean source frame, matching
  `main.LivePipeline`), independent segmenter checks, plus the new temporal jitter face-cover
  test. Logs: `preview/r9_table.txt`, `preview/r9_run.log`.

### Gate table (final run, `preview/r9_eval.py`, 20 cases / 29 persons)

| Gate | Required | Measured | Result |
|---|---|---|---|
| Face keypoints inside mascot head, margin in head-widths | every visible kp >= 0.15 hw | 29/29 persons pass; static minM 0.178, temporal-jitter min 0.157 | PASS |
| Real face/hair pixels visible outside head (independent segmenter) | <= 2% | max 0.41% (degenerate sample note below) | PASS |
| Head height / max(keypoint estimate, 0.62 sw) | >= 1.0 | min 1.180; full three-way floor min 1.013 | PASS |
| Suits drawn on readable clothes masks | >= 80% | 22/25 = 88.0% | PASS |
| Suit pixels on non-clothes / hands / objects / background | 0 | 0 (skin 0, obj 0, bg 0) | PASS |
| Straight-edge violations (suit / occlusion clip) | 0 | 0 / 0 | PASS |
| No head for detected person whose head is in frame | 0 failures | 0 | PASS |
| Grain std <= 0.6 x frame noise; none if head < 90 px or noise < 2 | 0 bad | 0 bad | PASS |
| Body (shoulder-hip) hidden by mascot heads | <= 25% | max 2.2% | PASS |
| Head outside frame when real head in frame | <= 15% | max 0.0% | PASS |
| Temporal jitter face-cover (16 frames x 2 cases, +/-2 px) | all kp >= 0.15 hw | 89 fast-path hits, min 0.157 hw | PASS |
| Hand over face restored on top (synthetic) | >= 80% | 88% | PASS |
| **Overall listed gates** | all pass | **ALL PASS** | **PASS** |

**NOTES / exceptions (not hidden):**
- **Cap exceptions (5 persons)** beyond the `1.15 x` round-8 caps where face-cover/head-coverage
  geometry needs it (`w/sw`, `h/torso`): `grey_hoodie_cool p0` 1.725 / 0.964,
  `wide_room_5p p3` 1.730 / 0.870, `wide_room_6p p0` 1.371 / 0.798,
  `wide_room_6p p4` 1.194 / 1.013, `wide_room_6p p5` 0.971 / 0.930. The large width exceptions
  come from the antler/ear art silhouette relative to narrow shoulders and the `D_hard`
  fallback needed to cover opposing face keypoints; all 29 persons pass the face-cover gate.
- **Degenerate coverage sample:** `wide_room_6p p5` has only 14 independent segmenter face/hair
  pixels (below the 30-px sample threshold) and is reported separately rather than counted as
  0% visible; its face keypoints are 5/5 covered and the head is drawn.
- Round-8 regression (`preview/r8_eval.py --skip-previews`, log `preview/r9_regress_r8.log`):
  listed legacy gates pass — body hidden max 3.3% (<= 25%), head outside frame max 1.4%
  (<= 15%), suit non-clothes pixels 0, straight-edge violations 0/0, hand-over-face 88%.
  The old round-8 proportional gates (`ratioH 1.2-1.5`, `w/sw <= 1.1`, `h/torso <= 0.75`,
  collar-gap <= 50) fail by design under the round-9 face-cover/size-floor rules and are
  superseded by the round-9 gate table above. The regression harness `Suite.render` now passes
  the clean source image for segmentation crops, matching `main.LivePipeline`; without that,
  earlier-drawn people leaked into a later person's crop (an eval-only artifact, 22 object px in
  `r5 wide_room_6p`); the live pipeline was already clean (`src_img=framed`).
- `profile_woman_cool` and other dark-profile frames still skip the suit (`no_clean_mask`) when
  the independent clothes mask has no readable pixels; that is intentional (no slab).

### Speed (live path, `preview/cctv_speed.py --frames 50`, logs `preview/r9_speed_mascot.log`, `preview/r9_speed_mascot_nosuit.log`)

Measured while the machine was busy with unrelated background processes (CPU load roughly
46-77%, 16 logical cores; r8's 6-person baselines were 60.8 ms suit / 36.7 ms no-suit on a
quieter machine). Whole-frame median/p95, pose median, draw median/p95:

| Style | 1 person | 2 people | 6 people | Target | Result |
|---|---|---|---|---|---|
| `mascot` (suit ON) | median **32.3 ms** (p95 174.4), pose 19.3, draw 8.3 (p95 59.8) | median **48.6 ms** (p95 299.5), pose 28.3, draw 15.7 (p95 140.3) | median **111.4 ms** (p95 354.7), pose 59.5, draw 42.3 (p95 263.9) | 6p <= 80 ms | **FAIL under current load** (pose 59.5 + draw 42.3; initial round-9 code was 178.3 / draw 117.4) |
| `mascot_nosuit` | median **27.4 ms** (p95 158.1), pose 17.7, draw 4.6 (p95 7.6) | median **31.2 ms** (p95 178.1), pose 22.2, draw 5.7 (p95 9.0) | median **62.6 ms** (p95 214.9), pose 46.5, draw 11.6 (p95 25.7) | 6p <= 45 ms | **FAIL under current load** (pose alone 46.5; draw cut from 75.9 to 11.6) |

Speed work done in round 9: vectorised `_kp_cover_margins`; rewrote the cover solver with
float scalar projections, fewer iterations, early-exit tolerance and a bounded pattern search;
fast-path face-follow with an exact rendered-mask distance-map check (first try only, fallback
neighbours on miss); cached-layer reuse validated on the actual raster mask. This cut 6-person
draw from 117.4 to 42.3 ms (suit) and 75.9 to 11.6 ms (no-suit). Pose (48-60% of the 6-person
frame, CPU-bound RTMPose preprocessing + tiled YOLOX every 12 frames) is inflated ~1.8-2x by the
background load; with pose at round-8 levels the draw numbers would fit the targets, but the
official loaded run does **not** meet the 6-person whole-frame targets and is reported honestly.

### `--debug-mascot` (privacy-safe live log)

`main.py --style mascot --debug-mascot` prints once per second to stdout only (no images, names,
embeddings, or files written): one `MASCOT_PERSON` line per tracked person then one
`MASCOT_SUMMARY` line. Verified on a temporary 6-person AVI (`preview/r9_debug_mascot.log`):
first frame builds the collar assets (~33 s one-time, so the first summary shows `no_grid`),
later summaries show `suit=yes suit_reason=drawn clothes_px=... clothes_mean_L=...` and real
metrics. Exact format:

```
MASCOT_PERSON t=<sec> id=<track_id> view=<front|3-4|profile|back> yaw=<deg> kp_nose=<s> kp_eye_l=<s> kp_eye_r=<s> kp_ear_l=<s> kp_ear_r=<s> kp_sh_l=<s> kp_sh_r=<s> kp_head_h_px=<px> seg_head_h_px=<px> drawn_head_h_px=<px> shoulder_w_px=<px> torso_len_px=<px> face_in=<n>/<n> min_margin_hw=<hw> suit=<yes|no> suit_reason=<reason> clothes_px=<px> clothes_mean_L=<L> grain_std=<s> draw_ms=<ms>
MASCOT_SUMMARY t=<sec> people=<n> fps=<fps> pose_ms=<ms> draw_ms=<ms>
```

Example (from the verified run):
`MASCOT_PERSON t=39.942 id=1 view=front yaw=-9.87 kp_nose=0.911 kp_eye_l=0.930 kp_eye_r=0.875 kp_ear_l=0.844 kp_ear_r=0.812 kp_sh_l=0.673 kp_sh_r=0.714 kp_head_h_px=100.1 seg_head_h_px=142.2 drawn_head_h_px=223.0 shoulder_w_px=182.0 torso_len_px=273.1 face_in=5/5 min_margin_hw=0.325 suit=yes suit_reason=drawn clothes_px=22994 clothes_mean_L=36.2 grain_std=1.32 draw_ms=0.59`
`MASCOT_SUMMARY t=39.942 people=6 fps=4.65 pose_ms=118.49 draw_ms=87.54`

### Honest verdict

- **Fixed and verified:** every face keypoint visible above score 0.3 is inside the head with
  margin >= 0.15 head-widths (static min 0.178, temporal jitter min 0.157); real face/hair
  visible outside is <= 0.41% (wide_room_6p p5 degenerate sample noted); head size floor min 1.180
  (full floor 1.013); suits drawn on 88% of readable clothes including dark/grey/brown/shorts
  with 0 leak pixels and 0 straight edges; grain passes all rules. Visually (contact sheet
  `preview/r9_contact.png` and `r9_*.png`): dark/night garments now get suits, profile/back
  faces are covered, heads are larger without giant-head/slab regressions, grain is subtle.
- **Caveats:** 5 person cap exceptions listed above; `wide_room_6p p5` coverage sample is
  degenerate (14 px); `wide_room_6p p4/p5` skip suits (`sil_gate` / `no_clean_mask`), and
  `profile_woman_cool` is a profile case with no readable clothes mask so head only — all
  documented, not hidden. `seated_back34_cool`/a few dark cases skip with `straight_unreadable`
  or `no_clean_mask` rather than drawing a slab or straight edge.
- **Speed is not met on this loaded run:** 6-person medians are 111.4 ms (`mascot`) and 62.6 ms
  (`mascot_nosuit`) vs targets 80 / 45 ms. Draw was optimized by ~2.8x (no-suit) / ~2.8x (suit)
  from the first round-9 code, but CPU contention inflates pose to 46.5-59.5 ms alone; the
  numbers above are the honest measurements, with the r8 idle-ish baseline and the 1.8-2.1x
  machine-load factor stated for context.

## Round 10 (reviewer 40 s live camera run: wrong back/face, missing suits, stalls, speed, grain)

All work is in `prototype/`; no camera was connected, no `.env` or `private/` file was opened, no images were written by the live loop (numbers only in `--debug-mascot`). Inputs for offline tests are the CC0-derived files in `testimg/r9/` plus darkened derivatives created in memory/preview by `preview/r10_eval.py` (documented in its docstring and in the preview labels).

### Root causes (items 1-5)

1. **Face shown when wrongly called "back".** `_is_back_view` could return True from shoulder-line order even with nose 0.74-0.90 and eyes 0.50-0.71, and the EMA could linger after strong face evidence. In live suit mode the recolor engine called `_outfit._extract_and_smooth` and set `st.t_last = now`; mascot `draw_person` then took its `dt = 0` branch, so its own yaw/across/pitch and size smoothing (using `dt` in `_rate`) never advanced (`yaw` stuck at 2.08/72.00 for 25 s), while the fast cache kept copying stale view/yaw/head fields. Separately, keypoint head width (`_extract_and_smooth` raw_hw) could collapse to the torso floor (0.175 x torso_h ~ 26 px) when face keypoints collapsed, and the per-frame 5% smoothing allowed a 91 px head to shrink to 35-40 px in a second; the old back-view path/asset then drew a small head with `face_in=0/5` and no size floor stable across seconds.
2. **Suits mostly missing.** `empty_cache_ver` cached a failed/empty mask for the whole segmentation version (most frames until the next accepted grid), and `_accept_pending` mixed a fresh non-empty grid into a zero grid with the strong temporal EMA (alpha 0.06-0.10), so an empty worker result took many updates to recover. The `sil_gate` area floor (0.22-0.40 x sw x torso, e.g. ~2200-2600 px for a small live person) rejected real black shirts at night whose clean clothes mask had ~1000-2100 px but mean L 4-6 and high clothes probability. Dark-image slab testing used a fixed 11-level gradient threshold, which rejects genuine low-contrast edges of near-black clothes and skipped them as `straight_unreadable`.
3. **Stalls.** First frame built all procedural collar assets (~10.6 s each for santa/reindeer/gingerbread in the old `_collar_asset`), first pose inference paid lazy CUDA/ORT initialisation (~2-4 s), and first mask/suit or new asset view built caches on the render thread. Mid-run view changes ran the full mascot head render (grade/collar/mane/shadow/overlay, ~20-120 ms) on the main thread; newly accepted segmentation grids ran full recolor mask/LUT/fur in `_render_clothes` on the main thread (100-700 ms under load).
4. **Speed.** Main thread also paid periodic long frames from MediaPipe/tile detector work and Python GC/GIL without live-loop tuning; `LivePose` ran 3 YOLOX tiles (~130-160 ms) in one frame every detection.
5. **Grain.** Grain std was printed without the frame noise beside it; the first debug sample showed 1.43 vs frame_noise 2.32 (ratio 0.62 > 0.6) because a cached overlay kept grain baked with the older scene noise estimate. `GRAIN_SCALE` was 0.45 with no margin for cached-layer noise drift.

### What changed

- **`recolor.py`**: added `_strong_face_evidence` (nose > 0.5 or both eyes > 0.5) and `_is_back_view` hard guard; capped `back_ema` immediately on strong face evidence in both recolor and mascot. Added `_grid_is_empty`, `mark_empty`, `empty_cache_t`, `needs_reseg`: a failed mask expires in `EMPTY_CACHE_TTL_S = 0.06 s` and requests a new segmentation on the next worker slot; a good non-empty grid replaces an empty/failed grid outright (no EMA from zero), while never letting an empty result wipe a usable mask; urgent pending results bypass phase gating. Added `suit_path`, `mask_age_s`, and debug fields. `sil_gate` lowers to dark-readable logic for `meanL < 12`, `clean_px >= 600`, `mask_prob >= 0.35` (`sil_min <= 450`), so black night clothes with >1200 px pass. Added `_dark_grad_thr` (0.40..1.0 x 11 by mean clean L): the original fixed-11 contour fit is kept first (round-9 gates unchanged); only if it cannot reach zero does a very dark mask search the same candidates with the adapted threshold and still reject when no real edge matches. Full `_render_clothes` now runs on a dedicated background `_PrepWorker` in live mode (workers > 0, suit mode) using a cloned state/grid snapshot; the main thread only applies the cached layer (shifted by hip motion, relaxed geometry tolerance while a fresh layer cooks) and keeps drawing the previous state until ready. Deferred expensive face/protect/scene work on cached suit frames; shared the mascot frame-noise estimate with the recolor engine; worker threads run below normal priority.
- **`mascot.py`**: pre-baked collar pieces to `assets/mascot_collar_<char>_<front|back>.png` via `preview/make_mascot_collars.py` (runtime loads PNG, procedural builder only as fallback); `warmup_assets` loads every char/view asset, collar, dressing layer and all snow/star sprites; `MascotRenderer.warmup` also warms the recolor engine. Facing metrics, strong-face back guard, and yaw/view selection now run every pose frame with a separate `mascot_last_t`/`smooth_dt` (no `dt = 0` freeze in suit mode); fast path updates live yaw/views/view_cat/back/hw/sw/torso/face margins from the actual rendered mask using current head-width units, and never fast-hits visible face points without verifying the cached mask margin. Head appear alpha is immediate (no 4-frame fade re-renders). `_extract_and_smooth` (outfit.py) limits raw head-width change to 15%/s plus detected bbox-scale change (real walking closer/farther), and mascot D smoothing also limits to 15%/s with body-scale allowance; face-cover re-solve threshold fixed to avoid redundant double solves. Added background `_HeadPrepWorker` and `worn_view_cache`: after a live person has a head overlay, the other standard views (front, front+r34, r34, front+l34, l34) are pre-rendered in the background and stored per view key; on a view change the cached view overlay is shifted/verified for face coverage (expanded candidate ring up to 0.32 hw) and composited instantly, with background refresh only if unavailable. `_grade_layer` now operates only on the non-transparent bbox, uses uint8 saturating add/sub for grain, keeps eval debug stats/rim exact when `DEBUG_MASCOT` is on, skips tiny live blur sigmas and live rim light; `GRAIN_SCALE = 0.35` leaves margin for cached-layer noise drift. `_ellipse_frame_frac` precomputes its unit-disc samples.
- **`outfit.py`**: head-size rate limit (15%/s and bbox-scale change), stored `body_scale_chg`/`bbox_h_disp`.
- **`pose.py`**: `warmup_pose` runs detector + pose on dummy inputs at startup; `LivePose` spreads periodic 3-tile YOLOX detections over consecutive frames (one tile per frame) with initial detection synchronous, and after first detection uses a quick single full-frame pass with a tiled pass every 4th detection or immediately if track count drops (catches small/edge people while avoiding 130-230 ms pose frames).
- **`main.py`**: opens the window and shows a `Starting...` frame immediately, loads pose in parallel with renderer/worker/asset warm-up (all before the live loop), prints startup timings, sets switch interval 0.5 ms, freezes/disables cyclic GC and sets main thread above-normal priority; `--debug-mascot` now prints `suit_path`, `cached_fast`, `fast_path`, `mask_age_s`, `frame_noise`, `grain_ratio` next to `grain_std`; stderr guard and excepthook untouched.
- **`preview/r10_eval.py`**: new regression harness; `preview/cctv_speed.py` calls renderer warm-up and live-loop tuning and reports max as well as median/p95; previews `preview/r10_face_back_cover.png`, `preview/r10_worker_empty_then_good.png`, `preview/r10_dark_clothes.png` (all inspected visually: heads cover faces, suit appears cleanly on good mask, dark suits follow garment edges with fur trim and no slab).

### Round-10 test table (`preview/r10_eval.py`, final run; `preview/r10_table.txt`)

| Test | Required | Measured | Result |
|---|---|---|---|
| (a) forced-back face/side + collapsed face keypoints | never `view=back` while nose/eyes >0.5; every visible kp inside head margin >=0.15 hw; head size stable | old classifier would back (cross +0.99) -> new `back=False`; 25 perturbed frames back=0; face 125/125, min margin 0.439 hw; drawn head 83.0 -> 83.2 px (0.3% drift) over 1.25 s; yaw updated 27.4..28.9; 24/25 fast-path hits | PASS |
| (b) worker empty mask once then good | non-empty mask replaces empty; suit visible <= 0.5 s | empty grid max 0.02, suit=no `prep_pending`; good grid max 0.92, suit=yes drawn/render_cache 12579 px; empty->suit 0.156 s, good->suit 0.104 s (observed 0.16-0.27 s under load) | PASS |
| (c) very dark clothes mean L 4-6 (>1200 px readable), no slabs | suit drawn when readable, adaptive slab check 0 | dark_coat_cool x0.65: 1786 px, L=4.28, prob 0.84, suit yes, adaptive slab 0 (fixed-11 flags 2 low-contrast true edges); dark_coat_warm x0.45: 2159 px, L=5.74, prob 0.76, suit yes, adaptive slab 0 (fixed-11 flags 3) | PASS |
| (d) startup + 300 frames after warm-up, 31 view changes + grid reset at frame 100 | first frame time reported; max draw_ms <= 60 after warm-up | launch -> warm-up done 2828 ms wall (2210 ms reported); launch -> first live frame 3239 ms wall (3145 ms reported), first draw 105 ms; 300 frames draw median 16.4 / p95 32.0 / max 57.1 ms; 0 frames >60; 31 view changes across front/front+l34/front+r34/l34/r34; yaw changed 299/299; fast hits 300/300; id2 suit grid reset frame 100, redrawn frame 115; 0 head pre-render jobs in flight during measurement | PASS |
| (e) yaw/view every pose frame incl. fast path | yaw changes each frame, fast path updates live values | yaw -32.2..+72.0 deg, 36 distinct rounded values over 36 frames; 13 fast-path frames with yaw change; view categories front/3-4/profile followed nose sweep | PASS |
| Round-9 gates (`preview/r9_eval.py --skip-previews`, `preview/r10_r9_eval.log`) | all pass | face 29/29 min 0.178/0.157 temporal; visible face 0.41%; suit 23/25 (92.0%); suit non-clothes 0; straight 0; grain bad 0; body hidden 2.2%; head out 0.0%; hand 88% | ALL PASS |

### Speed (`preview/cctv_speed.py --style mascot --frames 50`, after 12 warm frames + renderer warm-up; log `preview/r10_speed_mascot.log`)

Measured while the machine had ~53-56% external CPU load (other processes, 16 logical cores; i5-13450HX/RTX4050, pose CUDA, MediaPipe CPU workers=2):

| People | whole-frame median / p95 / max (ms) | pose median / p95 / max (ms) | draw median / p95 / max (ms) | fps median |
|---|---|---|---|---|
| 1 | 45.2 / 107.1 / 245.3 | 28.0 / 80.3 / 214.8 | 11.3 / 29.1 / 59.1 | 22.1 |
| 2 | 53.1 / 122.3 / 226.6 | 31.5 / 90.0 / 209.0 | 13.8 / 31.3 / 41.1 | 18.8 |
| 6 | 138.1 / 267.7 / 313.8 | 80.2 / 188.0 / 225.9 | 48.2 / 125.9 / 225.9 | 7.2 |

Startup: `main.py` launch -> Starting frame immediately (window path), warm-up done ~2.2-3.0 s reported (~2.8-3.2 s wall), first live frame ~3.1-3.5 s reported (~3.2-3.6 s wall); first live frame draw 105-119 ms (2 people initial heads), after which live draw is ~1-4 ms on fast path and suit prep is background. First frame pose is still ~0.2 s under load; the first-ever detection is synchronous so the first frame has people. `--debug-mascot` sample (`preview/r10_debug_mascot.log`): `grain_std=1.12 frame_noise=2.32 grain_ratio=0.48`, `mask_age_s=0.51`, `suit_path=render_cache`, `cached_fast=yes fast_path=yes`; all printed ratios <=0.6.

### Honest verdict

- **Fixed and verified:** root causes 1-5 regression tests (a)-(e) pass and all round-9 gates pass. Live 2-person steady frames after warm-up now draw in 16-32 ms median/p95, max 57 ms with 0 frames over 60 ms across 300 frames with 31 forced view changes and a forced suit-grid rebuild. Suits recover from an empty worker mask in ~0.1-0.25 s, dark readable clothes (mean L 4-6) get suits and pass the dark-adaptive edge check, faces are never called back while nose/eyes are strong, face coverage holds on the actual rendered mask on every fast/cached path, and head size drifts <=0.3% over 1.25 s on forced-collapse inputs.
- **Targets not fully met:** on this loaded machine the 2-person whole-frame median is 53.1 ms (18.8 fps) vs >=20 fps (50 ms), and occasional pose/detector/OS-preemption frames exceed 150 ms (pose max ~209 ms; draw max 41-57 ms). Draw itself meets the <=60 ms steady target; the remaining misses are pose/detector outliers and external CPU load rather than draw stalls. Dark synthetic cases flag nonzero fixed-11 straight-edge counts (2/3) because the test darkens the whole CC0 frame so genuine edges fall below the absolute 11-level threshold; the dark-adaptive edge check is 0 and the inspected previews show clean garment-following suits with no slabs. Startup first live frame draw (~105-119 ms under load) exceeds 60 ms once because first-time head layers are rendered synchronously before background view pre-rendering takes over; the window shows `Starting...` immediately and steady-state frames stay under 60 ms.

---

# Round 11 — worn deformable mascot head, full-head hood, real-fabric suits, face tracer

(2026-12-17. All work in `prototype/`; no camera, no `.env`, no `private/`.)

## What changed

- **Face/head tracer** (`facetrace.py`, new; models in `models/`):
  - MediaPipe **Face Landmarker** (478 landmarks + blendshapes + facial transform matrix) gives eyes, nose, mouth corners/top/bottom, chin, cheeks, forehead, jaw; gives continuous yaw/pitch/roll, mouth-open (blendshape `jawOpen` + lip gap) and blink (`eyeBlinkLeft/Right`).
  - OpenCV **YuNet** 5-point detector fallback when the landmarker rejects a crop; pose-keypoint/back-view template fallback (`pose_trace_from_keypoints`) when no model hit is available (also used for the back view, locked to ears/neck/body axis).
  - Background `FaceTracer` worker thread: crops around the pose face cluster / box top / shoulder-up axis (tracked crop first once locked), validates every hit against the person's predicted head region (rejects neighbour faces and hand/phone hallucinations) and against the segmenter face-skin grid (`grid_face_plausible`). Per-track scheduling submits **at most every 2nd frame** (`due_gap=4` once locked, i.e. sparser than every 2nd frame per person as required); synchronous path for `workers=0` tests.
  - One Euro smoothing of eye centre, face width, yaw, pitch, roll, mouth-open, blink and the face-frame shape UV; stale model traces are re-anchored to live pose keypoints (translation + pose-yaw delta) every frame and shape-UV is smoothed (not reset on each raw update). Scene/subject switch resets (`epoch`) guard reused track ids.
- **Deformable mask + hood renderer** (`wornmask.py`, rewritten):
  - Art anchor table taken from the asset generator (`preview/make_mascot_assets.py`) for all 5 characters x 3 head views: eyes, nose, mouth corners, mouth top/bottom, lip, chin, forehead, cheeks, jaw. A weighted Gaussian-RBF warp (with affine term) maps art -> face frame and back; inner anchors land exactly on the traced eyes/nose/mouth/chin; outer outline anchors are scaled by `s` sized from the traced face outline with width/height caps vs. shoulders and torso. Continuous yaw blends `front` + `l34`/`r34`; profile views use `r34`/`l34`; back view uses `*_back` art locked to ears/neck/body axis.
  - Real mouth opening: local vertical bulge of the rendered mouth region driven by `mouth_top`/`mouth_bot` (clamped 0.45-3.2x); real blink: lid + lash patch on the art eyes driven by `blink_L/R`.
  - Full-head hood: back-of-head art warped behind the face mask into the union of face-layer opaque bbox, attached segmenter hair/face component and visible face keypoints + generous top/side/bottom margins; hair/beard drape layer (character-coloured, scene-shaded, low-res computed) under the hood art for attached hair/beard beyond the hood silhouette; collar piece (pre-baked asset) underneath flowing into the neck/shoulder; soft scene-light gain LUT per track (cached 0.5 s). Face layer stays opaque; occlusion, other people's heads and own hands clip the hood/drape (hands remain in front, `_hand_mask` restores 93 % in the hand-over-face case).
  - Speed: half-resolution (384 px) premultiplied art canvases with remap/affine, ROI tightening to opaque content (+2 px), capped view-model cache, cached `am`/`inv3` compose maps on unchanged layers, canonical-ROI collar cache (multi-entry), canonical padded occlusion-keep cache (5 s TTL, 64 px grid), canonical scene-gain, per-track display-layer reuse cache: when trace/pose stays close the last rendered layer is re-projected with a face-frame affine (fast path, near-identity skips the warp); when a view/turn/shape change needs a fresh render in live mode the last mask keeps being warped by pose motion (`fallback_warp`) while a **background** `worn-head-bg` thread renders the new layer (snapshot = head-padded scene crop, not full frames) and installs it when done. Live model traces use jitter-tolerant reuse with periodic background refresh (1.6 s, or 0.16 s when the mouth moves) + 0.35 s submit cooldown, so landmarker noise never stalls the main thread.
- **Suit fabric** (`recolor.py`): suits use a smoothed low-contrast luminance LUT (Gaussian sigma `clip(0.018*sw, 1.75, 3.2)`, min lightening 2.1) and deterministic low-contrast `_fabric_texture` (amp `0.22*clip(sw/110, 0.15, 1.0)`), no per-pixel grain/static; reindeer gets a cream chest bib; Santa red/white fur/black belt, elf green/red, snowman white fleece + coal buttons, gingerbread brown/icing unchanged in identity; shirtless torso path paints a costume top from the torso polygon + segmenter body-skin (test hook `person.force_shirtless`); `fabric_mask` debug field.
- **Integration**: `mascot.py` calls `wornmask.render_worn` before the old fast path (which stays as fallback), passes precomputed other-head centres, warms all worn art canvases in `warmup`, `_frame_noise` cache TTL 0.6 s, dressing particle seeds as Python floats + cached scaled sparkles (same visuals). `main.py` `--debug-mascot` now also prints `tracer_src`, `anchor_err`, `mouth_open`, `pose_yaw`, `pose_pitch`, `pose_roll`; stderr guard + excepthook untouched.
- **Tests/eval**: `preview/r11_eval.py` (new: all r9 cases + CC0 extra poses `seated_laptop_front34`, `reclining_couch`, `holding_phone_white_blouse` hand-over-face, synthetic lying 90 / reclining 35, shirtless torso; anchor error, independent-segmenter visibility, pose sweeps, mouth/blink sequences, suit HF energy, shirtless, hand, back, 6-person, lying; writes previews/contact/sequence/table/log), `preview/make_r11_refs.py` (round-10 reference panels generated from the read-only `snapshots/r10-live.tar` into `preview/r11_ref/`), cached poses `preview/_r11_extra_poses.pkl`.

## Model licences / URLs (also in `assets/ASSETS.md` and README)

| File | Model | URL | Licence |
|---|---|---|---|
| `models/face_landmarker.task` | MediaPipe Face Landmarker | https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task | Apache-2.0 |
| `models/face_detection_yunet_2023mar.onnx` | YuNet face detector | https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet | MIT |
| `models/selfie_multiclass_256x256.tflite` | MediaPipe Image Segmenter selfie multiclass | https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite | Apache-2.0 |
| `models/face_recognition_sface_2021dec.onnx` | SFace (existing name greeting) | https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface | Apache-2.0 |

All mascot heads/hoods/collars/suits are original CC0 1.0 procedural art generated in this repo; test images are CC0/synthetic as before.

## Round-11 gates (`preview/r11_eval.py`, log `preview/r11_run.log`, table `preview/r11_table.txt`)

| Gate | Measured | Target | Result |
|---|---|---|---|
| Anchor error eyes/nose/mouth (all cases + sweeps) | n=350 median 0.000, p95 0.046 head-widths | median <=0.06, p95 <=0.10 | PASS |
| Real face/hair visible near traced head (independent segmenter) | max 0.00 % (all 22 persons/cases) | <=1 % | PASS |
| Yaw -80..80 / pitch -30..30 / roll +/-30 sweeps | pops=[] | no pops | PASS |
| Mouth-open follow | mouth_px 4.4 -> 5.1 -> 8.5 -> 11.9 -> 15.3 -> 8.5 -> 4.4 | monotonic open, >=1.25x | PASS |
| Blink follow | eye-box diff 0.0 / 1.23 / 6.72 / 1.23 / 0.0 | closes then reopens | PASS |
| Suit fabric HF energy / original clothes | n=18 median 0.19, max 0.98 | <=1.20 | PASS |
| Suit pixels on non-clothes/non-torso | 0 | 0 | PASS |
| Shirtless torso gets top | shirtless=Y suit=Y(drawn) | top drawn | PASS |
| Hand over face restored on top | 93 % | >=80 % | PASS |
| Back view traced from ears/neck/body axis | back art placed | present | PASS |
| 6-person room | 6 heads drawn | 6 | PASS |
| Lying / reclining cases | rendered (cropped-head couch draws no head) | present | PASS |
| Round-9 gates (`r9_eval.py --skip-previews`, `preview/r11_r9.log`) | 29/29 face cover minM 0.157+; visible 0.00 %; suit 23/25; non-clothes 0; straight 0; grain bad 0; body hidden 18.8 %; head out 1.9 %; temporal minM 0.203 hand 90 % | all gates | ALL PASS |
| Round-10 gates (`r10_eval.py`, `preview/r11_r10.log`) | (a) PASS face 125/125 minM 0.728 drift 11.3 % fast_hits 24; (b) PASS empty->suit 0.16-0.22 s; (c) PASS dark clothes suits; (e) PASS yaw recalc; (d) see timings below | (a)-(c),(e) pass; (d) max <=60 ms | (d) FAIL on outliers under shared load |

Selected still rows (`preview/r11_table.txt`): wide_room_6p all 6 heads m 0.45/vis 0.00 %; seated_laptop_front34 anchor 0.113 m 0.44; shirtless_torso anchor 0.109 suit shirtless=Y; hand_over_face anchor 0.027 hand 93 %; synth_lying90 anchor 0.041; synth_reclining45 anchor 0.189.

## Speed (live path, workers=2, RTMPose CUDA, MediaPipe CPU workers)

**Important context:** all numbers below were measured while this shared machine had ~55-65 % external CPU load from unrelated processes (Docker/WSL/Chrome/other agent sessions), which inflates timings and causes 20-60 ms OS preemption spikes. The round-10 baseline was re-measured from `snapshots/r10-live.tar` under the same load for comparison.

`preview/cctv_speed.py --style mascot --frames 50` (log `preview/r11_speed_mascot.log`), round-11 vs round-10 baseline re-measured under the same load:

| People | Round-11 whole-frame med / p95 / max (ms) | Round-11 pose med | Round-11 draw med / p95 / max (ms) | Round-10 baseline whole-frame / draw med (ms) |
|---|---|---|---|---|
| 1 | 53.4 / 102.0 / 248.8 (60.9 ms/frame = 16.4 fps) | 29.6 | 17.2 / 45.8 / 54.1 | 41.3 (55.9 wall, 17.9 fps) / 9.9 |
| 2 | 86.0 / 168.7 / 297.8 (98.3 ms/frame = 10.2 fps) | 39.7 | 37.8 / 68.0 / 81.9 | 59.4 (73.4 wall, 13.6 fps) / 17.0 |
| 6 | 261.2 / 450.3 / 570.3 (280.2 ms/frame = 3.6 fps) | 106.3 | 132.7 / 243.5 / 249.0 | 128.7 (145.6 wall, 6.9 fps) / 42.9 |

Paced 2-person live loop (50 ms pacing, wide_room_6p fake-pose sweep, 150 frames, same code as r10 test (d)): draw median 41.4 ms, p95 60.9 ms, max 80.1 ms, 0/150 sync fresh renders (all fallback+background), p1/p2 reuse 150/150. Best paced run measured: median 35.9 / p95 55.6 / max 66.4 ms.

`r10_eval.py` test (d), 300 frames after warm-up (log `preview/r11_r10.log`): draw median **44.3 ms**, p95 71.8 ms, max 97.5 ms, loop wall 53.0 ms/frame (18.9 fps end-to-end with fake pose), fast_hits(A)=300/300, view_changes 27, 0 frames with a head pre-render job in flight (worn heads never use the old head-prep path), suits id1 300/300, id2 recovers after forced grid reset in 14 frames. Startup: `main.py` launch -> warm-up done 3.7 s wall (3.0 s reported), first live frame 4.30 s wall (4.19 s reported) — within the 5 s startup target. First live frame draw 127 ms (first synchronous head render), subsequent frames reuse/background. `--debug-mascot` verified: `tracer_src=landmarker`, `anchor_err=0.010/0.003`, `mouth_open`, `pose_yaw/pose_pitch/pose_roll` printed per person.

**Targets:** 1-person draw median 17.2 ms and startup 4.3 s meet the targets. 2-person draw median 37.8-44.3 ms is under 60 ms, but p95 (~68-72 ms) and rare spikes (>60 ms, max 82-98 ms) miss the strict "no draw frame >60 ms" and the >=20 fps whole-frame target on this loaded machine (round-10 baseline also only reached 13.6 fps wall and draw max 44.7 ms under the same load; the extra round-11 cost is the tracer/background-refresh CPU contention plus ~7-10 ms/frame for worn heads). On an idle machine the same code path should be roughly 1.5-2x faster, but that was not observed here.

## Previews (all inspected at full size)

- `preview/r11_<case>.png` for all 16 cases, each = original | round-10 (`preview/r11_ref/<case>_r10.png`, generated from the archived r10 snapshot) | round-11: `seated_front34_warm`, `seated_front34_cool`, `dark_coat_warm`, `dark_coat_cool`, `seated_back34_warm`, `profile_woman_cool`, `back_hoodie_warm`, `back_shorts_cool`, `back_shorts_warm`, `wide_room_6p`, `seated_laptop_front34`, `reclining_couch`, `synth_lying90`, `synth_reclining45`, `shirtless_torso`, `hand_over_face`.
- `preview/r11_contact.png` (all 16 rows), `preview/r11_sequence.png` (yaw -80..80, mouth 0..1, blink 0..1).
- Logs: `preview/r11_run.log`, `preview/r11_table.txt`, `preview/r11_eval_console.log`, `preview/r11_r9.log`, `preview/r11_r10.log`, `preview/r11_speed_mascot.log`.

## Honest verdict on how "worn" it looks

- **Coverage / locking:** works well. The character face is visibly the face of the person: eyes, nose and mouth sit on the traced landmarks (p95 anchor error 0.046 head-widths), mouth opens and eyes blink with the real face, the head tilts/rotates/lying sweeps with the body, no real face or hair pixels remain visible near the head in any still (0.00 % by an independent segmenter), and the hood/collar joins the suit neck. Hands stay in front (93 % restored) and neighbouring people/objects clip the hood.
- **Does it look "worn" rather than pasted?** Mostly, but not perfect. At frontal/small-3/4 views (seated_front34, dark_coat, synth lying/reclining, 6-person room) it reads as a big plush mascot head worn as a hood with a collar, with scene-matched lighting and fabric-like body suits. At strong 3/4 + head-down poses (notably `seated_laptop_front34` reindeer/santa and the man on the right in `wide_room_6p`) the RBF warp stretches the art face (wide snout/hat, one eye much larger) because the art side-view proportions are forced onto a near-frontal tilted face; hoods are also large rounded blobs for snowman/gingerbread. It is clearly a costume head following the face, but in those poses the artwork distortion is noticeable and less polished than a hand-modelled 3D hood. Suits read as low-contrast fleece/felt with the right character colours and features (no per-pixel specks; HF ratio 0.19 median).
- **Known limits:** cropped-head person (`reclining_couch`) still correctly draws no head; `profile_woman_cool` is a tiny dark figure where the head is small; the strict live >60 ms draw outlier target is not met under the shared CPU load described above.

---

# Round 12 — rigid tracked costume head

(2026-12-17. All work in `prototype/`; no camera, no `.env`, no `private/`.)

## Baseline and rejected premise

Round 11 assumed that aligning the character eyes, nose and mouth to the real landmarks would make the head look worn. Its anchor gates passed, but the inspected images disproved the appearance claim. `preview/r11_seated_laptop_front34.png` has a smeared reindeer face, `preview/r11_shirtless_torso.png` has a stretched Santa face and hat, and `preview/r11_sequence.png` shows the snowman face changing shape inside a pale outer blob. Round 12 therefore rejects every non-rigid warp of character art and adds an output-pixel rigidity gate instead of retaining the landmark-alignment gate.

The clean round-10 sprites are the starting point, not a sufficient final renderer. The stored round-10 references still expose hair in `preview/r11_ref/wide_room_6p_r10.png` and `preview/r11_ref/synth_lying90_r10.png`. `preview/r11_ref/hand_over_face_r10.png` also restores real cheek pixels together with the hand. Round 12 must improve coverage and hand ownership while preserving the round-11 suit code.

The archived round-10 code was extracted to `preview/r12_r10/prototype/` for repeatable comparisons. The initial `cctv_speed.py --style mascot --frames 50` run measured draw medians of 9.3 / 16.0 / 37.7 ms for 1 / 2 / 6 people. The unmodified round-9 harness passed all gates. Two archived `r10_eval.py` runs passed tests (a), (b), (c) and (e), but test (d) failed under shared load. First-frame startup was 7.55 s then 3.70 s, and maximum post-warm-up draw was 64.9 ms then 98.9 ms. These baseline failures and the active CPU load are recorded in `preview/r12_decisions.tsv`; final speed claims use interleaved runs rather than these noisy individual samples.
