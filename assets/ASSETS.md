# Outfit artwork: sources, authors and licences

All artwork is from Openclipart. Openclipart releases every clipart under the
Creative Commons Zero 1.0 Public Domain Dedication (CC0 1.0); its FAQ says: "All
Clipart are Released into the Public Domain ... We use the Creative Commons Zero 1.0
Public Domain License every time an artist uploads a piece of clipart to Openclipart"
(<https://openclipart.org/faq>, retrieved 2026-12-16).

Openclipart serves PNG bitmaps at `/image/2000px/<id>` (max 800 px on the long side);
no SVG renderer was needed or used.

| File | Source page | Author | Licence as stated | Date | Derived changes |
|---|---|---|---|---|---|
| `hat.png` (766x800) | <https://openclipart.org/detail/20855/santa-claus-hat> (bitmap <https://openclipart.org/image/2000px/20855>) | `erics` (uploaded 2008-12-27) | CC0 1.0 Public Domain (Openclipart site-wide, per <https://openclipart.org/faq>) | retrieved 2026-12-16 | Cropped to content, alpha kept. Artwork unmodified. |
| `scarf.png` (753x661) | <https://openclipart.org/detail/214331/scarf-coloured> (bitmap <https://openclipart.org/image/2000px/214331>) | `frankes` (uploaded 2015-02-15) | CC0 1.0 Public Domain (Openclipart site-wide, per <https://openclipart.org/faq>) | retrieved 2026-12-16 | Cropped to content, alpha kept. Artwork unmodified. |
| `jacket.png` (429x667) | <https://openclipart.org/detail/192065/jacket> (bitmap <https://openclipart.org/image/2000px/192065>) | `alanspeak` (uploaded 2014-03-25) | CC0 1.0 Public Domain (Openclipart site-wide, per <https://openclipart.org/faq>) | retrieved 2026-12-16 | Torso front isolated (sleeves cut off at the shoulder seams), orange recoloured Santa red, gold/olive collar, placket and hem recoloured white; procedural fluffy fur circles (fixed seeds) added along the trim contours. |
| `jacket_back.png` (429x667) | derived in-repo from `jacket.png` (`preview/make_back_asset.py`) | `alanspeak` (source art), derivation in this repo | CC0 1.0 (source `jacket.png` CC0 as above; derivation procedural) | 2026-12-16 | Round 5 back-view jacket: same alpha silhouette and bottom fur hem; the front placket/collar fur and buttons area are painted with the row's own red cloth colour, producing plain red with fur hem (no placket, no buttons). |
| `sleeve.png` (179x480) | <https://openclipart.org/detail/192065/jacket> (bitmap <https://openclipart.org/image/2000px/192065>) | `alanspeak` (uploaded 2014-03-25) | CC0 1.0 Public Domain (Openclipart site-wide, per <https://openclipart.org/faq>) | retrieved 2026-12-16 | Left sleeve isolated from the same source, recoloured the same way, procedural fur cuff added. One sleeve; the renderer mirrors it for the wearer's left arm. |
| `leg.png` (240x632) | procedural, made in this repo (`preview/make_assets.py`) | procedural, made in this repo | CC0 1.0 (in-repo procedural artwork, no third-party source) | 2026-12-16 | Procedural Santa trouser leg (thigh + shin, white fur cuff at the bottom) drawn at 2x supersampling in the existing style: flat red with a darker shade side, thin dark outline, overlapping white fur circles at the cuff (fixed seed). One leg asset; the renderer mirrors it for the other leg. |
| `boot.png` (262x190) | procedural, made in this repo (`preview/make_assets.py`) | procedural, made in this repo | CC0 1.0 (in-repo procedural artwork, no third-party source) | 2026-12-16 | Procedural side-view black boot at 2x supersampling: dark charcoal fill with darker heel/back shade, thin dark outline, grey sole/rim. One boot asset; toe points image-right, the renderer mirrors it as needed. |
| belt (drawn at render time in `outfit.py`) | procedural, made in this repo | procedural, made in this repo | CC0 1.0 (in-repo procedural artwork, no third-party source) | 2026-12-16 | Procedural black belt band with thin dark outline and top highlight, plus a gold square buckle (two-tone gold face, dark inset, gold prong), drawn on top of the jacket in `_draw_belt`. No image file. |

## Procedural note

Hat, jacket, sleeves and scarf use the CC0 Openclipart artwork above; the fluffy
white fur trim baked onto `jacket.png` and `sleeve.png` (overlapping small circles
drawn at 2x supersampling) is procedural. The pants leg (`leg.png`), boot
(`boot.png`) and belt are procedural, made in this repo: `preview/make_assets.py`
regenerates `leg.png` and `boot.png` and measures their anchors, and `_draw_belt`
in `outfit.py` draws the belt at render time. The renderer still contains a
2x-supersampled procedural fallback (red gradient + white fur circles, fixed seed
per track) for the original parts, used only if an asset file is missing.

## Anchors

Pixel coordinates for every asset are in `assets/anchors.json`, measured from the
alpha masks with numpy (the existing Openclipart entries were kept unchanged).
`hat.png` anchors `brim_left`/`brim_right` sit on the bottom contour of the white
fur band (the edge that touches the forehead); `brim_span` (694 px) is the full
fur-band length used to scale the brim to 1.1 x head width. `scarf.png` anchor
`neck_top` is the top-most opaque pixel of the wrapped band. `leg.png` anchors are
`hip`, `knee`, `ankle` (row centres measured from alpha) and `width_at_hip`
(152 px), `width_at_knee` (118 px), `width_at_ankle` (102 px, red body just above
the fur cuff). `boot.png` anchors are `ankle` (centre of the top opening), `toe`
and `heel` (left/right-most opaque points; the toe direction is the vector
heel -> toe), `width_at_ankle` (112 px, used to size the boot from the shin width)
and `length` (226 px). Preview with markers: `preview/assets_sheet.png`.

## Mascot head artwork (round 6, `--style mascot` / `--style mascot+recolor`)

All mascot head assets (`assets/mascot_<character>_<view>.png` and the round-12
expression/profile variants `assets/mascot_<character>_<view>__<mouth>_<eye>.png`,
768x768 RGBA) are original procedural artwork drawn in this repo by
`preview/make_mascot_assets.py` (also invoked by `preview/make_assets.py`).
No third-party images, fonts, image-generation services or character IP are used
or copied, and no variant is an inpainting or warp of another raster: every file
is drawn from scratch by the same procedural primitives. They are released
CC0 1.0 as in-repo procedural artwork, like `leg.png` and `boot.png` above.

| Files | Characters / views | Source | Author | Licence | Date |
|---|---|---|---|---|---|
| `mascot_santa_{front,l34,r34,back}.png` | Santa: red hat with fur brim + pompom, white beard/moustache, rosy nose | procedural, `preview/make_mascot_assets.py` | this repo (procedural) | CC0 1.0 (in-repo original) | 2026-12-16 |
| `mascot_reindeer_{front,l34,r34,back}.png` | Reindeer: tan fur, branching antlers, big ears, cream muzzle, glossy red nose | procedural | this repo (procedural) | CC0 1.0 | 2026-12-16 |
| `mascot_snowman_{front,l34,r34,back}.png` | Snowman: snowball head, black top hat with red band + holly, coal eyes, carrot nose | procedural | this repo (procedural) | CC0 1.0 | 2026-12-16 |
| `mascot_elf_{front,l34,r34,back}.png` | Elf: pointed ears, green floppy hat with red band/buckle/gold bell, green eyes, rosy cheeks | procedural | this repo (procedural) | CC0 1.0 | 2026-12-16 |
| `mascot_gingerbread_{front,l34,r34,back}.png` | Gingerbread: baked cookie head with icing border, icing eyes, candy nose, holly + peppermint | procedural | this repo (procedural) | CC0 1.0 | 2026-12-16 |

Openclipart check (2026-12-16): `https://openclipart.org/search/?query=reindeer%20head%20front`
returned 0 results; `https://openclipart.org/search/?query=santa%20head`
returned 44 single-view clipart pieces. No coherent CC0 set with matching
front / left-3/4 / right-3/4 / back views, consistent proportions and clean
original characters (none resembling mall-kiosk brand mascots) was available,
so all five characters were drawn procedurally as original designs.

Each default file: 2x supersampled layered vector-like primitives
(radial-gradient balls, warm dark outlines, soft rim highlights, blush, glossy
eyes, shading), downsampled to 768x768 RGBA, with a baked soft lower-right drop
shadow. Anchors in `assets/anchors.json` per default file: `eye_line`,
`chin_point`, `neck_width`, `crown`, `face_width` (rendered face-ball width
target) and `face_center` (main ball centre used to align the head ball to the
estimated head centre). `preview/mascot_heads.png` is the round-10 sheet of the
5 characters x 4 views (left as-is; the round-12 generator does not overwrite
it).

### Round 12: rigid expression sprites and profile views

`preview/make_mascot_assets.py` now also writes discrete canonical mouth/eye
sprites for every character in the front, l34, r34, lprofile and rprofile views,
plus new canonical left/right profile drawings. These are original CC0 1.0
procedural variants generated by the same script.

- Views: `front`, `l34`, `r34`, `lprofile`, `rprofile`, `back`. All five
  expression views share one canonical eye / nose / mouth socket per character:
  the eye centres, nose ball (or snowman carrot base) and mouth centre are at
  the same 768 px coordinates in `front`, `l34`, `r34`, `lprofile` and
  `rprofile`, so cross-fades overlay concentric features instead of producing
  side-by-side duplicate noses/mouths. Shell cues carry the turn: the far eye
  is reduced in 3/4 views and omitted (with its brow) in `lprofile` (looking
  image-left) / `rprofile` (looking image-right), far ears/antlers are reduced
  or omitted, the snowman carrot tip points toward the gaze side, and hats,
  ears, antlers, beard/moustache/muzzle shells and cheek blush shift with the
  view. Back views carry no expression and exist only as the default file.
- Mouth states: `closed`, `half`, `open`. Eye states: `open`, `half`, `closed`.
  They are drawn at fixed sockets, so changing the state never changes the
  head/shell geometry.
- Defaults: eye `open` for every character; mouth `half` for santa, reindeer,
  snowman and elf (the original round-10 open smile), mouth `closed` for
  gingerbread (the original round-10 smile line). The default combination keeps
  the original filename `assets/mascot_<char>_<view>.png`; the 10 front/back
  default files (5 chars x front/back) stay pixel-identical (SHA-256 equal) to
  `preview/r12_r10/prototype/assets/`, while the 10 l34/r34 defaults were
  redrawn with the canonical aligned sockets and the 10 profile defaults are
  new drawings (all 20 new/changed defaults differ in pixels from round 10).
  Every other combination is
  `assets/mascot_<char>_<view>__<mouth>_<eye>.png` (for example
  `mascot_santa_front__closed_open.png`, `mascot_elf_lprofile__open_closed.png`).
  On disk: 230 head files = 30 default files (10 unchanged round-10 front/back
  + 20 new l34/r34/profile) + 200 expression variant files.
- Drawing rules: `open` eyes call the existing `glossy_eye` with unchanged
  arguments; `half` eyes are a smaller fixed-position sleepy eye at the same
  socket with an upper lid that restores the exact face pixels underneath;
  `closed` eyes are one simple curved lid line. `half` mouths reuse the
  existing round-10 smile calls exactly; `open` mouths are a larger drawn open
  smile; `closed` mouths are a drawn smile line (for gingerbread the default
  `closed` line is the original round-10 call and `half`/`open` are drawn open
  mouths).
- Manifest `assets/mascot_rigid.json` (version 1): character/view/state lists,
  per-character `default_mouth` and `default_eye`, an `assets` mapping
  `<char>/<view>/<mouth>/<eye>` -> filename for all 5 x 6 x 9 = 270 entries
  (every `back` key resolves to the same `mascot_<char>_back.png`), and
  `features` with the canonical eye/mouth sockets per character/view (ellipse
  centre, radii, tilt and axis-aligned bounding rect in 768 px sprite
  coordinates; back views have none).
- `assets/anchors.json`: front/back round-10 entries keep their geometry except
  `mascot_santa_back.png` `face_center` is aligned to the canonical [384, 352]
  shared with the other santa views; the 10 l34/r34 entries (canonical eye line)
  and the 10 new profile entries are regenerated in the same anchor schema.
- `preview/r12_art_contact.png`: contact sheet of all 5 characters, front and
  both profile views, 3 mouths x 3 eyes at 224 px per cell, default cell
  outlined.
- The generator composites inside each mask's bounding box (same arithmetic,
  byte-identical output) and renders with a small process pool
  (`MASCOT_JOBS=1` forces a single process).

## Round 11 face tracing models (`facetrace.py`, `models/`)

Downloaded model files used by the live face/head tracer (not committed; .gitignored):

| File | Model | Source URL | Licence |
|---|---|---|---|
| models/face_landmarker.task | MediaPipe Face Landmarker (478 landmarks + blendshapes + transform matrix) | https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task | Apache-2.0 (Google / MediaPipe) |
| models/face_detection_yunet_2023mar.onnx | YuNet face detector (5-point fallback) | https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet | MIT (OpenCV Zoo) |
| models/selfie_multiclass_256x256.tflite | MediaPipe Image Segmenter selfie multiclass (clothes / skin / hair / face) | https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite | Apache-2.0 (Google / MediaPipe) |
| models/face_recognition_sface_2021dec.onnx | SFace face recognition (existing name greeting, round 4) | https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface | Apache-2.0 (OpenCV Zoo) |

All mascot costume heads, hoods, collars and suits remain original CC0 1.0
procedural artwork generated in this repo (`assets/mascot_*.png`,
`preview/make_mascot_assets.py`); no third-party character art is used. Test
photos under `testimg/` are CC0/public-domain sources and synthetic composites
as documented in earlier rounds.
