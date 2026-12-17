"""AR Christmas "recolor" renderer.

Segments each person's real clothes with MediaPipe Image Segmenter
(selfie_multiclass_256x256), recolours them in CIELAB keeping the original
luminance folds, adds procedural fur trim / belt / fur cuffs clipped to the
clothes mask, and draws the existing Santa hat colour-matched to the scene.
No scarf.  Anything the segmenter does not call clothes (hands, arms, laptops,
jars, chairs, faces) stays original, so occlusion comes from the mask.

Segmentation runs on a padded square crop around the person's keypoint bbox,
resized to 256x256.  Class probabilities [clothes, others, skin] are warped
into a per-track canonical torso grid (origin hip midpoint, axes shoulder-hip
and shoulder width) and EMA-smoothed there.  Every frame the grid is warped
back through the current torso affine, so reusing a mask across frames is
automatically warped by the shoulder/hip keypoint motion.

When the measured segmentation time makes a per-frame pass too slow
(cost * people > 25 ms), segmentation moves to background worker threads (each
with its own ImageSegmenter) and the main loop renders with the latest mask;
synchronous mode (workers=0, used by the still-photo tool) instead segments
every 2nd+ frame per person, staggered.

Public API:
    draw_frame(img, people, scale=1.0, now=None, workers=2) -> stats dict
    close_renderer()
"""
import math
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

import outfit as _outfit

MODEL_PATH = Path(__file__).resolve().parent / "models" / "selfie_multiclass_256x256.tflite"

# MediaPipe selfie_multiclass class indices.
CLS_HAIR = 1
CLS_BODY_SKIN = 2
CLS_FACE_SKIN = 3
CLS_CLOTHES = 4
CLS_OTHERS = 5

# ---- tuning constants (rounds documented in preview/TUNING.md)
CLOTHES_THR = 0.50
SKIN_BLOCK = 0.45          # skin prob above this is never recoloured
FEATHER_PX = 1.4           # px, inward feather distance inside the eroded mask
ERODE_PX_LARGE = 1         # hard-mask erosion before feathering (sw >= 90 px)
ERODE_PX_SMALL = 1
SOFT_CHROMA_THR = 0.60     # no chroma/recolour where soft inward mask is below this
SOFT_FULL = 0.86           # soft mask value where the recolour is fully opaque
MORPH_FRAC = 0.016         # morphological kernel = odd(clamp(frac * sw, 3, 9))
MASK_GUIDE_RADIUS = 4      # guided-filter radius (full-res source crop guide)
MASK_GUIDE_EPS = 1.0e-3    # guided-filter regularisation
COLLAR_COLOR_THR = 17.0    # LAB distance to garment median for collar/neck pixels
TORSO_FILL_COLOR_THR = 24.0  # LAB distance for same-colour torso gaps/holes
COLLAR_ZONE_FRAC = 0.36    # neck zone height above shoulder line, in shoulder widths
BODY_POLY_DILATE_FRAC = 0.08  # body polygon dilation around keypoint hull, in sw
SUIT_BODY_POLY_DILATE_FRAC = 0.16  # suits: wider limb/sleeve capsule (keypoint hull -> garment edge)

# L mapping: keep original garment luminance and scene brightness instead of a flat
# painted target.  L_new = orig_L * k + offset, with a soft highlight shoulder;
# dark regions are additionally capped so the mean stays near the original/ring.
BRIGHT_REF_L = 52.0        # scene ring median L that maps to brightness 1.0
BRIGHT_MIN, BRIGHT_MAX = 0.60, 1.04
L_GAIN_BASE = 0.68         # k = L_GAIN_BASE + L_GAIN_BRIGHT * scene brightness
L_GAIN_BRIGHT = 0.12
L_OFFSET_BRIGHT = 10.5     # offset = L_OFFSET_BRIGHT * scene brightness
L_HIGHLIGHT_KNEE = 38.0    # above this target L, slope compresses highlights
L_HIGHLIGHT_SLOPE = 0.40
L_MIN, L_MAX = 1.0, 68.0
DARK_MEAN_L = 40.0         # region mean original L below this counts as a dark garment
DARK_LIFT_CAP = 9.8        # max mean L lift for dark garments (test threshold is +12)
RING_CAP_FRAC = 0.88       # recoloured mean L must stay below the surrounding ring mean
RING_CAP_MARGIN_DARK = 1.8 # extra headroom for noise/LAB-rounding on dark scenes
# CIELAB red near true sRGB red hue 0-5 deg (old a=64,b=28 was magenta/pink).
JACKET_A, JACKET_B = 56.0, 38.0
PANTS_A, PANTS_B = 52.0, 35.0
SHADOW_CHROMA_MIN = 0.52   # chroma multiplier floor in deep shadow
SHADOW_L_LO, SHADOW_L_HI = 8.0, 26.0
CHROMA_ROLL_START = 46.0   # L above which chroma tapers to avoid pale/pink highlights
CHROMA_ROLL_SLOPE = 0.50
WB_STRENGTH = 0.38
WB_MIN, WB_MAX = 0.86, 1.16
NOISE_SCALE = 0.9

# Fur: thin at CCTV size (5-8% of shoulder width, min 3 px wide = radius 1.5 px).
FUR_PLACKET_R_FRAC = 0.032 # front band radius -> 6.4% shoulder-width band
FUR_BAND_R_FRAC = 0.036    # hem / cuff radius -> 7.2% shoulder-width band
FUR_R_MIN, FUR_R_MAX = 1.5, 36.0
FUR_CUFF_SCALE = 1.0       # sleeve cuff radius relative to fur_band_r
FUR_SPACING = 0.52         # centre spacing / radius
FUR_TEXTURE_MIN_WIDTH = 10.0  # tuft texture only when band width >= 10 px
FUR_WHITE_FLOOR_L = 34.0
FUR_WHITE_CEIL_L = 84.0    # below the brightest real whites
FUR_WHITE_GAIN = 0.94      # fur base L = scene L p97 * gain, capped at p97
FUR_SHADE_BASE = 0.90
FUR_SHADE_GAIN = 0.08
FUR_GAP_FRAC = 0.82        # darker gaps between tufts (fraction of fur white)
FUR_HI_GAIN = 2.0
FUR_SHADOW_STRENGTH = 0.20 # soft shadow line on fabric under fur edges
FUR_PLACKET_V_TOP = 0.90

# Belt
BELT_H_FRAC = 0.10         # belt height / shoulder width
BELT_H_MIN = 3.5
BELT_H_MAX = 24.0
BELT_L_BASE = 13.0
BELT_L_GAIN = 0.22
BUCKLE_HALF_FRAC = 0.62    # buckle half side / belt height

# Mascot body costumes (round 7): each character recolours the person's own
# clothes through the same LAB LUT pipeline, keeping fabric folds, with its own
# fabric colours/trims.  "trim_kind" selects fur/red/icing colouring of the
# placket/hem/cuff bands; "trim_style" == "zigzag" lays icing in a zigzag.
SUIT_CONFIGS = {
    "santa": dict(
        upper_a=56.0, upper_b=38.0, lower_a=52.0, lower_b=35.0,
        trim_kind="fur", trim_a=0.0, trim_b=0.0, trim_style="fur",
        belt=True, buckle=True, placket=True, hem=True, cuffs=True,
        buttons=False, L_max=68.0, ring_cap=0.88,
        gain_base=0.68, gain_bright=0.12, off_bright=10.5, low_off=-1.0,
    ),
    "elf": dict(
        upper_a=-34.0, upper_b=18.0, lower_a=-30.0, lower_b=15.0,
        trim_kind="red", trim_a=52.0, trim_b=34.0, trim_style="fur",
        belt=True, buckle=True, placket=True, hem=True, cuffs=True,
        buttons=False, L_max=62.0, ring_cap=0.90,
        gain_base=0.68, gain_bright=0.12, off_bright=10.5, low_off=-7.0,
    ),
    "reindeer": dict(
        upper_a=22.0, upper_b=30.0, lower_a=19.0, lower_b=25.0,
        trim_kind="cream", trim_a=4.0, trim_b=15.0, trim_style="fur",
        belt=False, buckle=False, placket=False, hem=True, cuffs=True,
        buttons=False, L_max=66.0, ring_cap=0.90,
        gain_base=0.68, gain_bright=0.12, off_bright=10.5, low_off=-7.0,
    ),
    "snowman": dict(
        upper_a=1.5, upper_b=1.0, lower_a=1.0, lower_b=0.5,
        trim_kind="fur", trim_a=0.0, trim_b=1.0, trim_style="fur",
        belt=False, buckle=False, placket=False, hem=True, cuffs=True,
        buttons=True, L_max=90.0, ring_cap=1.28,
        gain_base=1.00, gain_bright=0.05, off_bright=4.0, low_off=-9.0,
        light_suit=True, knee=78.0, slope=0.32,
    ),
    "gingerbread": dict(
        upper_a=24.0, upper_b=33.0, lower_a=20.0, lower_b=27.0,
        trim_kind="icing", trim_a=0.0, trim_b=0.0, trim_style="zigzag",
        belt=False, buckle=False, placket=True, hem=True, cuffs=True,
        buttons=False, L_max=66.0, ring_cap=0.92,
        gain_base=0.68, gain_bright=0.12, off_bright=10.5, low_off=-7.0,
    ),
}


for _nm_, _cfg_ in SUIT_CONFIGS.items():
    _cfg_["_char"] = _nm_


def suit_config(char):
    return SUIT_CONFIGS.get(str(char), SUIT_CONFIGS["santa"])


_FABRIC_STYLE = {
    "santa": (1.35, 0.45),       # fleece
    "reindeer": (1.25, 0.75),    # plush
    "snowman": (1.45, 0.50),     # soft fleece
    "elf": (1.00, 0.12),         # felt
    "gingerbread": (0.95, 0.30),
}


def _fabric_texture(char, bh, bw, seed, sw):
    """Deterministic low-contrast procedural fabric texture in L units
    (approx std 1.0): soft value-noise cells + blurred fibre grain.  No
    per-pixel random speckle (the fibre layer is low-passed)."""
    if bh < 2 or bw < 2:
        return np.zeros((bh, bw), dtype=np.float32)
    ccoarse, cfine = _FABRIC_STYLE.get(str(char), (1.2, 0.4))
    rng = np.random.default_rng(int(seed) * 97 + 13 + (sum(ord(c) for c in str(char)) * 7))
    cell = max(4.0, min(10.0, 0.075 * float(sw)))
    gh = max(2, int(math.ceil(bh / cell)) + 2)
    gw = max(2, int(math.ceil(bw / cell)) + 2)
    coarse = rng.uniform(-1.0, 1.0, size=(gh, gw)).astype(np.float32)
    coarse = cv2.resize(coarse, (bw, bh), interpolation=cv2.INTER_CUBIC)
    coarse = coarse - float(coarse.mean())
    cs = float(coarse.std())
    if cs > 1e-4:
        coarse /= cs
    # fine fibre: smoothed noise (no per-pixel static)
    fine = rng.standard_normal((bh, bw)).astype(np.float32)
    fine = cv2.GaussianBlur(fine, (0, 0), 1.9)
    fine = fine - float(fine.mean())
    fs = float(fine.std())
    if fs > 1e-4:
        fine /= fs
    tex = ccoarse * 0.95 * coarse + cfine * 0.25 * fine
    return np.clip(tex, -3.0, 3.0).astype(np.float32)


# Hat
HAT_SATURATION = 0.88
HAT_BRIGHT_GAIN = 0.98

MIN_PERSON_SIZE = 64.0     # display px; smaller keypoint boxes are spurious / too tiny
# A detection must show enough real person silhouette/clothes pixels before any
# garment piece is painted (shared rule with fit.py; rejects partial detections
# whose torso keypoints land on furniture/monitors).
SIL_MIN_RATIO = 0.40
MIN_SIL_PX = 20
# Round 8 suit reliability/protection gates.
DARK_SUIT_SKIP_L = 16.0    # legacy round-8 dark skip (round 9 uses readable-mask gate)
SUIT_OTHERS_BLOCK = 0.04   # held objects/others class never recoloured by a suit
SUIT_SKIN_BLOCK = 0.04     # hands/arms (incl. skin-coloured jars) stay untouched
# Round 9 suit settings: ordinary indoor night clothes (black shirts, grey/brown
# tees, shorts) must still get a costume.  Keep held objects/hands/background
# out with a mask-confidence gate instead of rejecting dark fabric outright.
SUIT_CLOTHES_THR = 0.50    # suit clothes probability threshold (was 0.62)
SUIT_OTHERS_BLOCK_R9 = 0.20  # confident "others" block (jars/phones/cups/desks); dilated to protect edges
SUIT_SKIN_BLOCK_R9 = 0.03    # tight skin/hand block (independent non-clothes gate)
SUIT_RAW_SKIN_BLOCK_R9 = 0.09  # raw (unguided) model skin block: guided smoothing can hide thin hand edges
SUIT_MIN_MASK_PROB = 0.16    # mean clothes prob over the clean mask: below = unreadable mask
SUIT_DARK_UNREADABLE_L = 1.2  # near-black crushed mask (L < this) is unreadable
SUIT_REASON_COUNTS = {}      # per-person-frame suit outcome counters by reason (debug)
SUIT_SKIP_REASONS = ("no_suit", "no_grid", "no_visible_face", "small_bbox", "empty_cached",
                     "no_clean_mask", "mask_tiny", "sil_gate", "straight_unreadable",
                     "empty_bbox", "no_upper_lower", "unreadable_mask", "dark_unreadable",
                     "drawn", "cache")


def note_suit_reason(reason):
    SUIT_REASON_COUNTS[reason] = int(SUIT_REASON_COUNTS.get(reason, 0)) + 1


def reset_suit_reason_counts():
    SUIT_REASON_COUNTS.clear()

# Per-frame acceptance/debug statistics (mask/mask-L bookkeeping).  Off in the
# live renderer; preview/recolor_accept.py turns it on for the test table.
DEBUG_STATS = False

# Temporal / scheduling
EMA_HALF_S = 0.05          # alpha 0.5 at 20 fps interval, time based
EMA_MIN, EMA_MAX = 0.06, 0.10  # strong EMA cap: jittered mask/fur/belt counts stay stable
SEG_BUDGET_MS = 25.0       # per-frame segmentation budget
SEG_MIN_INTERVAL_S = 0.04  # min spacing between async requests per person
SEG_FRAME_STRIDE = 3       # re-segment each track at most every 3rd frame (warps reuse in between)
SCENE_CACHE_S = 0.25       # seconds a per-track scene estimate stays valid
NOISE_CACHE_S = 0.15       # seconds the whole-frame noise estimate stays valid
DEFAULT_WORKERS = 2
EMPTY_CACHE_TTL_S = 0.06   # failed/empty suit mask cache expires fast (reseat next worker slot)

# Canonical torso grid ranges in units of (half shoulder/hip width, hip->shoulder).
# U is generous so arms reaching forward/outstretched are not clipped by the grid.
GRID_W, GRID_H = 256, 200
U_MIN, U_MAX = -6.2, 6.2
V_MIN, V_MAX = -2.4, 2.8

_SEG_TLS = threading.local()


# --------------------------------------------------------------------------- small helpers
def _unit(v):
    n = float(np.hypot(v[0], v[1]))
    if n < 1e-6:
        return None
    return np.asarray(v, dtype=np.float64) / n


def _grey_lut():
    """LUT mapping LAB L (0..100, neutral chroma) to sRGB grey 0..1."""
    key = "_grey_lut"
    if key not in _outfit._CACHE:
        L = np.arange(101, dtype=np.float32).reshape(-1, 1, 1)
        ab = np.zeros((101, 1, 2), dtype=np.float32)
        bgr = cv2.cvtColor(np.concatenate([L, ab], axis=2), cv2.COLOR_LAB2BGR)[..., 0].reshape(-1)
        _outfit._CACHE[key] = np.clip(bgr, 0.0, 1.0).astype(np.float32)
    return _outfit._CACHE[key]


def _grey_from_L100(L):
    lut = _grey_lut()
    idx = np.clip(L, 0.0, 100.0).astype(np.int32)
    return lut[idx]


def _ema_alpha(dt):
    dt = max(0.0, float(dt))
    if dt <= 1e-6:
        return 1.0
    a = 1.0 - 0.5 ** (dt / EMA_HALF_S)
    return float(np.clip(a, EMA_MIN, EMA_MAX))


def _grid_is_empty(grid):
    """True when a canonical probability grid carries no usable clothes mask."""
    if grid is None:
        return True
    try:
        if grid.ndim != 3 or grid.shape[2] == 0 or grid.shape[0] == 0 or grid.shape[1] == 0:
            return True
        cl = grid[..., 0]
        if int((cl > 0.5).sum()) < 4:
            return True
        return float(cl.max()) < 0.05
    except Exception:
        return True


def _strong_face_evidence(sc):
    """Round 10: a visible nose (>0.5) or both eyes (>0.5) means the person is
    facing the camera/side, never 'back' regardless of shoulder-line geometry."""
    def s(i):
        return float(sc[i]) if i < len(sc) else 0.0
    return bool(s(0) > 0.5 or (s(1) > 0.5 and s(2) > 0.5))


# --------------------------------------------------------------------------- segmentation
def _create_segmenter():
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions

    opts = vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        output_confidence_masks=True,
        output_category_mask=False,
    )
    return vision.ImageSegmenter.create_from_options(opts), mp


def _get_segmenter():
    """One ImageSegmenter per thread (created lazily)."""
    seg = getattr(_SEG_TLS, "seg", None)
    if seg is None:
        seg, mp = _create_segmenter()
        _SEG_TLS.seg = seg
        _SEG_TLS.mp = mp
    return seg, _SEG_TLS.mp


def _close_segmenter():
    seg = getattr(_SEG_TLS, "seg", None)
    if seg is not None:
        try:
            seg.close()
        except Exception:
            pass


def _square_box(bbox, W, H, pad=0.15):
    """Square crop around bbox padded by `pad` on each side, clamped to image."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw, bh = max(x2 - x1, 2.0), max(y2 - y1, 2.0)
    side = max(bw, bh) * (1.0 + 2.0 * pad)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    x0 = cx - 0.5 * side
    y0 = cy - 0.5 * side
    if side <= W:
        x0 = min(max(x0, 0.0), W - side)
    else:
        x0 = 0.5 * (W - side)
    if side <= H:
        y0 = min(max(y0, 0.0), H - side)
    else:
        y0 = 0.5 * (H - side)
    return x0, y0, side


def _crop_seg_pair(img, box):
    """Crop box (possibly extending outside img) -> (256x256 RGB, full-res BGR crop)."""
    x0, y0, side = box
    H, W = img.shape[:2]
    ix0, iy0 = int(math.floor(x0)), int(math.floor(y0))
    ix1, iy1 = int(math.ceil(x0 + side)), int(math.ceil(y0 + side))
    ix1 = max(ix1, ix0 + 2)
    iy1 = max(iy1, iy0 + 2)
    canvas = np.zeros((iy1 - iy0, ix1 - ix0, 3), dtype=np.uint8)
    ax0, ay0 = max(ix0, 0), max(iy0, 0)
    ax1, ay1 = min(ix1, W), min(iy1, H)
    if ax1 > ax0 and ay1 > ay0:
        canvas[ay0 - iy0:ay1 - iy0, ax0 - ix0:ax1 - ix0] = img[ay0:ay1, ax0:ax1]
        if ix0 < 0:
            canvas[:, :ax0 - ix0] = canvas[:, ax0 - ix0:ax0 - ix0 + 1]
        if ix1 > W:
            canvas[:, ax1 - ix0:] = canvas[:, ax1 - ix0 - 1:ax1 - ix0]
        if iy0 < 0:
            canvas[:ay0 - iy0, :] = canvas[ay0 - iy0:ay0 - iy0 + 1, :]
        if iy1 > H:
            canvas[ay1 - iy0:, :] = canvas[ay1 - iy0 - 1:ay1 - iy0, :]
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] > 256:
        rgb256 = np.ascontiguousarray(cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA))
    else:
        rgb256 = np.ascontiguousarray(cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR))
    return rgb256, canvas


def _crop_seg_input(img, box):
    """Crop box (possibly extending outside img) and resize to 256x256 RGB."""
    return _crop_seg_pair(img, box)[0]


def _segment_crop(rgb256):
    """Run MediaPipe on a 256x256 RGB crop. Returns (256,256,6) float32
    probabilities [clothes, others, skin(face+body), hair, face_skin,
    body_skin].  The 6th channel (body skin only) is used by the mascot style
    to bring hands held in front of the face back on top of the head."""
    seg, mp = _get_segmenter()
    mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb256)
    res = seg.segment(mpimg)
    masks = res.confidence_masks
    out = np.empty((256, 256, 6), dtype=np.float32)
    out[..., 0] = masks[CLS_CLOTHES].numpy_view().reshape(256, 256)
    out[..., 1] = masks[CLS_OTHERS].numpy_view().reshape(256, 256)
    face = masks[CLS_FACE_SKIN].numpy_view().reshape(256, 256)
    body = masks[CLS_BODY_SKIN].numpy_view().reshape(256, 256)
    out[..., 2] = np.maximum(body, face)
    out[..., 3] = masks[CLS_HAIR].numpy_view().reshape(256, 256)
    out[..., 4] = face
    out[..., 5] = body
    return out


def _guided_filter_prob(guide, prob, radius=MASK_GUIDE_RADIUS, eps=MASK_GUIDE_EPS):
    """Guided filter a probability map with a grayscale guide.  Runs at half
    resolution for large ROIs (radius/2, bilinear upscale) which is ~4x cheaper
    while keeping the same edge-following refinement."""
    gf = getattr(cv2, "ximgproc", None)
    if gf is None or not hasattr(gf, "guidedFilter"):
        return prob
    h, w = prob.shape[:2]
    if h >= 96 and w >= 96:
        hh, ww = max(8, h // 2), max(8, w // 2)
        g_s = cv2.resize(guide, (ww, hh), interpolation=cv2.INTER_AREA)
        p_s = cv2.resize(prob, (ww, hh), interpolation=cv2.INTER_AREA)
        o = gf.guidedFilter(g_s, p_s, max(1, int(radius) // 2), eps)
        o = cv2.resize(o, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(o, 0.0, 1.0)
    return np.clip(gf.guidedFilter(guide, prob, radius, eps), 0.0, 1.0)


def _warp_prob_to_grid(prob256, G):
    return cv2.warpAffine(
        prob256, G, (GRID_W, GRID_H),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )


# --------------------------------------------------------------------------- scene stats
def _grey_L100_table():
    """256-entry table: sRGB grey value 0..255 -> LAB L (0..100)."""
    key = "_grey_L100_table"
    if key not in _outfit._CACHE:
        g = np.arange(256, dtype=np.uint8).reshape(1, 256, 1)
        bgr = np.repeat(g, 3, axis=2)
        L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0, :, 0].astype(np.float32) * (100.0 / 255.0)
        _outfit._CACHE[key] = L
    return _outfit._CACHE[key]


def _frame_noise(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[::4, ::4].astype(np.float32)
    blur = cv2.GaussianBlur(g, (0, 0), 0.8)
    res = g - blur
    res -= res.mean()
    sigma = 1.2533 * float(np.abs(res).mean())  # E|N(0,s)| = s*sqrt(2/pi)
    return float(np.clip(sigma, 0.35, 12.0))


def _person_scene(img, bbox, noise_sigma):
    """Scene white balance / brightness / white level from the ring around the
    person's keypoint bbox."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw, bh = max(x2 - x1, 2.0), max(y2 - y1, 2.0)
    side = max(bw, bh) * 1.30
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    x0 = cx - 0.5 * side
    y0 = cy - 0.5 * side
    x0 = min(max(x0, 0.0), W - side) if side <= W else 0.5 * (W - side)
    y0 = min(max(y0, 0.0), H - side) if side <= H else 0.5 * (H - side)
    ix0, iy0 = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
    ix1, iy1 = min(W, int(math.ceil(x0 + side))), min(H, int(math.ceil(y0 + side)))
    stride = max(2, int(round(max(ix1 - ix0, iy1 - iy0) / 72.0)))
    sub = img[iy0:iy1:stride, ix0:ix1:stride]
    if sub.size < 30:
        return {"wb": np.ones(3, np.float32), "wb_eff": np.ones(3, np.float32),
                "bright": 1.0, "scene_L": BRIGHT_REF_L, "white_L": 88.0, "noise": noise_sigma,
                "ring_L_mean": BRIGHT_REF_L, "L_p97": 88.0, "chroma_p99": 55.0,
                "cast_blue": 0.0}
    ys, xs = np.mgrid[iy0:iy1:stride, ix0:ix1:stride]
    pad = 0.02 * max(bw, bh)
    inner = (xs >= x1 - pad) & (xs <= x2 + pad) & (ys >= y1 - pad) & (ys <= y2 + pad)
    ring = sub[~inner]
    if len(ring) < 24:
        ring = sub.reshape(-1, 3)
    px = ring.astype(np.float32)
    med = np.median(px, axis=0)  # BGR 0..255
    wb = np.clip(med / max(float(med.mean()), 1.0), WB_MIN, WB_MAX).astype(np.float32)
    lab = cv2.cvtColor((px / 255.0).reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    Ls = lab[:, 0]
    scene_L = float(np.median(Ls))
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    low = Ls[chroma < 24.0]
    white_src = low if len(low) >= 24 else Ls
    white_L = float(np.percentile(white_src, 92))
    bright = float(np.clip(scene_L / BRIGHT_REF_L, BRIGHT_MIN, BRIGHT_MAX))
    return {
        "wb": wb,
        "wb_eff": (1.0 + (wb - 1.0) * WB_STRENGTH).astype(np.float32),
        "bright": bright,
        "scene_L": scene_L,
        "ring_L_mean": float(Ls.mean()),
        "white_L": float(np.clip(white_L, FUR_WHITE_FLOOR_L, FUR_WHITE_CEIL_L)),
        "L_p97": float(np.percentile(Ls, 97)),
        "chroma_p99": float(np.percentile(chroma, 99)),
        "cast_blue": float(wb[0] - wb[2]),   # B - R of scene white balance (>0 blue, <0 warm)
        "noise": float(noise_sigma),
    }


# --------------------------------------------------------------------------- state / workers
class RecolorState:
    def __init__(self):
        self.grid = None            # (GRID_H, GRID_W, 3) float32 EMA probabilities
        self.last_seg_t = None
        self.last_seg_ms = None
        self.last_submit_t = None
        self.frame_idx = 0
        self.next_due = 0           # sync mode: next frame index allowed to segment
        self.pending = None         # (grid_new, t_capture, dt_ms) from a worker
        self.worker_busy = False
        self.seg_count = 0
        self.seed = 0
        self.debug = {}
        self.hat_head = None
        self.seg_version = 0        # increments whenever a new grid is accepted
        self.seg_last_frame = -100  # frame index of last segmentation request
        self.front_cache = None     # cached clean mask / filtered probs between segmentations
        self.scene_cache = None     # (t, scene, bbox) per-track scene estimate
        self.ring_cache = None      # (seg_version, ring_L) surrounding-ring mean L
        self.waist_cache = None     # (seg_version, fx0, fy0, waist_or_None) seated seam
        self.fur_cache = None       # (key, rendered fur layers, fur_px)
        # Temporal hysteresis for clothing classification / intermittent cuffs.
        self.back_ema = None
        self.seated_ema = None
        self.cuff_active = [False, False]
        self.cuff_on = [0, 0]
        self.cuff_off = [0, 0]
        self.cuff_geo = [None, None]
        self.belt_span_ema = None
        self.plk_cov_ema = None
        self.hem_cov_ema = None
        # Round 6: staggered mask acceptance phase (1..SEG_FRAME_STRIDE) and
        # cached final garment layer in frame coordinates for stable frames.
        self.seg_phase = 1
        self.seg_stride = SEG_FRAME_STRIDE
        self.track_id = 0
        self.render_cache = None
        self.empty_cache_ver = None
        self.empty_cache_t = None
        self.needs_reseg = False
        self.gated_silhouette = False
        # Round 9/10: per-frame suit status for the privacy-safe live log and
        # reason counters (no images/names stored).
        self.suit_drawn = False
        self.suit_reason = "no_suit"
        self.suit_path = "no_suit"     # drawn / render_cache / empty_cached / no_grid ...
        self.suit_clean_px = 0
        self.suit_mean_L = 0.0
        self.suit_mask_prob = 0.0
        self.front_reason = ""
        self.last_front_px = 0
        self.last_front_mean_L = 0.0
        self.last_draw_ms = 0.0
        self.last_now = 0.0
        self.mask_age_s = 0.0
        self.prep_job = None           # one background suit-render prep at a time

    def mark_empty(self, ver):
        """Record a failed/empty suit mask: expire quickly and re-segment on
        the next worker slot."""
        self.empty_cache_ver = ver
        self.empty_cache_t = float(self.last_now or 0.0)
        self.needs_reseg = True


class _Job:
    __slots__ = ("state", "grid", "t", "G")

    def __init__(self, state, prob_grid, t, G):
        self.state = state
        self.grid = prob_grid
        self.t = t
        self.G = G


class _PrepJob:
    __slots__ = ("renderer", "state", "person", "kp", "sc", "protect", "scene",
                 "frame", "F", "kp_bbox", "hat_fallback", "img_copy", "src_img",
                 "suit_cfg", "others", "scale", "done", "result")

    def __init__(self, renderer, state, person, kp, sc, protect, scene, frame, F,
                 kp_bbox, hat_fallback, img_copy, src_img, suit_cfg, others, scale):
        self.renderer = renderer
        self.state = state
        self.person = person
        self.kp = kp
        self.sc = sc
        self.protect = protect
        self.scene = scene
        self.frame = frame
        self.F = F
        self.kp_bbox = kp_bbox
        self.hat_fallback = hat_fallback
        self.img_copy = img_copy
        self.src_img = src_img
        self.suit_cfg = suit_cfg
        self.others = others
        self.scale = scale
        self.done = False
        self.result = None


class _PrepWorker(threading.Thread):
    """Background full suit-layer renderer for live mode.  Keeps heavy recolor
    mask/LUT/fur work off the main render thread; the main thread keeps drawing
    the previous cached suit layer until a new one is ready."""

    def __init__(self):
        super().__init__(daemon=True, name="recolor-prep")
        self.cv = threading.Condition()
        self.jobs = deque()
        self.stopped = False

    def submit(self, job):
        with self.cv:
            self.jobs.append(job)
            self.cv.notify()

    def stop(self):
        with self.cv:
            self.stopped = True
            self.cv.notify()

    def run(self):
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadPriority(ctypes.windll.kernel32.GetCurrentThread(), -2)
        except Exception:
            pass
        while True:
            with self.cv:
                while not self.jobs and not self.stopped:
                    self.cv.wait()
                if self.stopped and not self.jobs:
                    break
                job = self.jobs.popleft()
            try:
                snap = job.state
                job.renderer._render_clothes(
                    job.img_copy, snap, job.kp, job.sc, job.protect, job.scene,
                    job.frame, job.F, job.kp_bbox, hat_fallback=job.hat_fallback,
                    src_img=job.src_img, suit_cfg=job.suit_cfg, others=job.others,
                    person=job.person, scale=job.scale)
                job.result = {
                    "seg_version": int(getattr(snap, "seg_version", 0)),
                    "render_cache": snap.render_cache,
                    "debug": snap.debug,
                    "hat_head": snap.hat_head,
                    "suit_drawn": bool(snap.suit_drawn),
                    "suit_reason": str(snap.suit_reason),
                    "suit_path": str(getattr(snap, "suit_path", "")),
                    "suit_clean_px": int(getattr(snap, "suit_clean_px", 0) or 0),
                    "suit_mean_L": float(getattr(snap, "suit_mean_L", 0.0) or 0.0),
                    "suit_mask_prob": float(getattr(snap, "suit_mask_prob", 0.0) or 0.0),
                    "last_front_px": int(getattr(snap, "last_front_px", 0) or 0),
                    "last_front_mean_L": float(getattr(snap, "last_front_mean_L", 0.0) or 0.0),
                    "front_cache": snap.front_cache,
                    "ring_cache": snap.ring_cache,
                    "waist_cache": snap.waist_cache,
                    "fur_cache": snap.fur_cache,
                    "back_ema": snap.back_ema,
                    "seated_ema": snap.seated_ema,
                    "cuff_active": list(snap.cuff_active),
                    "cuff_on": list(snap.cuff_on),
                    "cuff_off": list(snap.cuff_off),
                    "cuff_geo": list(snap.cuff_geo),
                    "belt_span_ema": snap.belt_span_ema,
                    "plk_cov_ema": snap.plk_cov_ema,
                    "hem_cov_ema": snap.hem_cov_ema,
                    "empty_cache_ver": snap.empty_cache_ver,
                    "empty_cache_t": snap.empty_cache_t,
                    "needs_reseg": bool(getattr(snap, "needs_reseg", False)),
                }
            except Exception:
                job.result = {"error": True, "seg_version": int(getattr(job.state, "seg_version", 0)),
                              "render_cache": None, "suit_drawn": False,
                              "suit_reason": "prep_error", "suit_path": "prep_error",
                              "debug": {"error": True}, "suit_clean_px": 0, "suit_mean_L": 0.0,
                              "suit_mask_prob": 0.0, "empty_cache_ver": None, "empty_cache_t": None,
                              "needs_reseg": True}
            job.done = True

    def close(self):
        self.stop()


class _Worker(threading.Thread):
    """Background segmentation worker with its own ImageSegmenter."""

    def __init__(self, owner):
        super().__init__(daemon=True, name="recolor-seg")
        self.owner = owner
        self.cv = threading.Condition()
        self.job = None
        self.stopped = False
        self.ready = threading.Event()

    def submit(self, job):
        with self.cv:
            self.job = job
            self.cv.notify()

    def stop(self):
        with self.cv:
            self.stopped = True
            self.cv.notify()

    def run(self):
        # Background segmentation must never starve the main render thread: run
        # the worker thread below normal priority (it still uses spare cores).
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadPriority(ctypes.windll.kernel32.GetCurrentThread(), -2)
        except Exception:
            pass
        try:
            _get_segmenter()
            # Warm the XNNPACK delegate and output buffers once per worker so
            # the first real segmentation does not stall the first live frame.
            _segment_crop(np.zeros((256, 256, 3), dtype=np.uint8))
        except Exception:
            self.ready.set()
            return
        self.ready.set()
        while True:
            with self.cv:
                while self.job is None and not self.stopped:
                    self.cv.wait()
                if self.stopped and self.job is None:
                    break
                job = self.job
                self.job = None
            t0 = time.perf_counter()
            dt = 0.0
            try:
                prob = _segment_crop(job.grid)
                gw = _warp_prob_to_grid(prob, job.G)
                dt = (time.perf_counter() - t0) * 1000.0
                with self.cv:
                    job.state.pending = (gw, job.t, dt)
                    job.state.worker_busy = False
                self.owner._note_seg_ms(dt)
            except Exception:
                with self.cv:
                    job.state.worker_busy = False
                    job.state.needs_reseg = True
        _close_segmenter()


# --------------------------------------------------------------------------- geometry
def _torso_frame(p):
    if "sh_mid" not in p or "sh_dir" not in p or "sw" not in p:
        return None
    sh_mid = np.asarray(p["sh_mid"], dtype=np.float64)
    sh_dir = _unit(np.asarray(p["sh_dir"], dtype=np.float64))
    if sh_dir is None:
        sh_dir = np.array([1.0, 0.0])
    sw = float(p["sw"])
    # Smoothed BODY FRAME (hip midpoint -> shoulder midpoint, right perpendicular).
    up_n = _unit(np.asarray(p.get("body_up", [0.0, -1.0]), dtype=np.float64))
    if up_n is None:
        up_n = np.array([0.0, -1.0], dtype=np.float64)
    right_n = _unit(np.asarray(p.get("body_right", [1.0, 0.0]), dtype=np.float64))
    if right_n is None:
        right_n = _outfit._perp_right(up_n, sh_dir)
    # Orthogonalise right against up; keep sign.
    right_n = _unit(right_n - up_n * float(np.dot(right_n, up_n)))
    if right_n is None:
        right_n = _outfit._perp_right(up_n, sh_dir)
    hip_mid = np.asarray(p.get("hip_mid", sh_mid - up_n * (1.3 * sw)), dtype=np.float64)
    hip_dir = _unit(np.asarray(p.get("hip_dir", sh_dir), dtype=np.float64))
    if hip_dir is None:
        hip_dir = sh_dir
    hip_w = float(p.get("hip_w", 0.85 * sw))
    half_w = 0.25 * (max(sw, 4.0) + max(hip_w, 4.0))
    right_vec = right_n * half_w
    up_len = float(np.dot(sh_mid - hip_mid, up_n))
    if up_len < max(2.0, 0.25 * sw):
        tv = sh_mid - hip_mid
        up_len = float(np.hypot(tv[0], tv[1]))
        if up_len < 2.0:
            up_len = max(1.3 * sw, 4.0)
    up_vec = up_n * up_len
    belt_dir = right_n
    return {
        "sh_mid": sh_mid, "sh_dir": sh_dir, "sw": sw, "hip_mid": hip_mid,
        "hip_dir": hip_dir, "hip_w": hip_w, "right_vec": right_vec, "up_vec": up_vec,
        "belt_dir": belt_dir, "up_n": up_n,
        "right_n": right_n, "up_len": up_len,
        "pose_gate": bool(p.get("pose_gate", False)),
        "non_upright": bool(p.get("non_upright", False)),
    }


def _grid_affine(hip_mid, right_vec, up_vec):
    F = np.zeros((2, 3), dtype=np.float64)
    F[:, 0] = ((U_MAX - U_MIN) / (GRID_W - 1)) * right_vec
    F[:, 1] = ((V_MAX - V_MIN) / (GRID_H - 1)) * up_vec
    F[:, 2] = hip_mid + U_MIN * right_vec + V_MIN * up_vec
    return F


def _seg_affine(F, box):
    x0, y0, side = box
    s = 256.0 / max(side, 1.0)
    G = np.zeros((2, 3), dtype=np.float64)
    G[:, :2] = s * F[:, :2]
    G[:, 2] = s * (F[:, 2] - np.array([x0, y0]))
    return G


def _keypoint_bbox(kp, sc, person, sx, sy):
    good = sc > _outfit.SCORE_MIN
    if int(good.sum()) >= 2:
        pts = kp[good].astype(np.float64)
        return (float(pts[:, 0].min()), float(pts[:, 1].min()),
                float(pts[:, 0].max()), float(pts[:, 1].max()))
    b = np.asarray(person.bbox, dtype=np.float64) * np.array([sx, sy, sx, sy])
    return tuple(float(v) for v in b)


def _seg_extent_bbox(kp, sc, person, sx, sy):
    """Bounding box for the segmentation crop.  Includes lower-score wrists,
    elbows, knees and ankles (arms reach past the torso keypoints) plus the
    tracker bbox, so the crop always contains the whole visible person."""
    good = sc > 0.12
    pts = []
    if int(good.sum()) >= 2:
        pts = list(kp[good].astype(np.float64))
    b = np.asarray(person.bbox, dtype=np.float64) * np.array([sx, sy, sx, sy])
    pts.append(b[[0, 1]])
    pts.append(b[[2, 3]])
    arr = np.asarray(pts, dtype=np.float64)
    x1, y1 = float(arr[:, 0].min()), float(arr[:, 1].min())
    x2, y2 = float(arr[:, 0].max()), float(arr[:, 1].max())
    # extra margin around limb tips (hands/forearms reach beyond wrist keypoints)
    m = 0.05 * max(x2 - x1, y2 - y1, 8.0) + 4.0
    return (x1 - m, y1 - m, x2 + m, y2 + m)


# --------------------------------------------------------------------------- facing / pose classification
def _is_back_view(kp, sc, frame, sw):
    """True when the person has their back to the camera.

    Two cues: face keypoints (nose/eyes) low while ears are high, or the
    shoulder line order is the back-view order relative to the torso/hip
    direction (cross product > 0 in image coordinates).  Both are visual
    conventions from the pose model and stay valid on mirrored frames.
    """
    def s(i):
        return float(sc[i]) if i < len(sc) else 0.0

    if _strong_face_evidence(sc):
        return False
    shoulders_ok = s(5) > _outfit.SCORE_MIN and s(6) > _outfit.SCORE_MIN
    face_low = (s(0) < 0.35 and max(s(1), s(2)) < 0.52 and max(s(3), s(4)) > 0.50
                and shoulders_ok)
    if face_low:
        return True
    if not shoulders_ok:
        return False
    sh_vec = np.asarray(kp[6], dtype=np.float64) - np.asarray(kp[5], dtype=np.float64)
    sh_len = float(np.hypot(sh_vec[0], sh_vec[1]))
    if sh_len < 4.0:
        return False
    if s(11) > _outfit.SCORE_MIN and s(12) > _outfit.SCORE_MIN:
        hip_m = 0.5 * (np.asarray(kp[11], dtype=np.float64) + np.asarray(kp[12], dtype=np.float64))
        sh_m = 0.5 * (np.asarray(kp[5], dtype=np.float64) + np.asarray(kp[6], dtype=np.float64))
        down = hip_m - sh_m
    else:
        down = np.asarray(frame["hip_mid"], dtype=np.float64) - np.asarray(frame["sh_mid"], dtype=np.float64)
    d_len = float(np.hypot(down[0], down[1]))
    if d_len < max(4.0, 0.2 * sw):
        down = np.array([0.0, 1.0], dtype=np.float64)
        d_len = 1.0
    cross = float(sh_vec[0] * down[1] - sh_vec[1] * down[0])
    return cross / (sh_len * d_len) > 0.12


def _is_seated(kp, sc, frame):
    """Seated when the hip->knee thighs are at least as horizontal as vertical."""
    horiz = vert = 0.0
    n = 0
    for hi, ki in ((11, 13), (12, 14)):
        if float(sc[hi]) > 0.25 and float(sc[ki]) > 0.25:
            dx = float(kp[ki][0]) - float(kp[hi][0])
            dy = float(kp[ki][1]) - float(kp[hi][1])
            if abs(dx) + abs(dy) > 4.0:
                horiz += abs(dx)
                vert += abs(dy)
                n += 1
    if n == 0:
        return False
    return horiz > 1.15 * vert


def _seated_waist_boundary(roi_u8, clean_s, hip_mid, fx0, fy0, sw, hip_pts=None):
    """Find the visible boundary between upper and lower garments for a seated
    person by two-colour clustering inside the clothes mask.  Returns a dict with
    per-column boundary rows (NaN where not visible), the upper/lower label masks
    and a tangent estimate, or None when no clear visible boundary exists."""
    bh, bw = clean_s.shape
    if int(clean_s.sum()) < 80:
        return None
    lab = cv2.cvtColor(roi_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    ys_f, xs_f = np.nonzero(clean_s)
    if len(xs_f) < 80:
        return None
    # deterministic 2-means on a subsample, colour weighted (L moderate, a/b high)
    stride = max(1, int(math.sqrt(len(xs_f) / 2500.0)))
    sub_y, sub_x = ys_f[::stride], xs_f[::stride]
    feats = lab[sub_y, sub_x]
    F = np.stack([(feats[:, 0] - 128.0) * 0.45,
                  (feats[:, 1] - 128.0) * 1.45,
                  (feats[:, 2] - 128.0) * 1.45], axis=1).astype(np.float32)
    c0 = F[np.argmin(F[:, 0])].copy() if len(F) > 4 else F[0].copy()
    c1 = F[np.argmax(np.linalg.norm(F - c0, axis=1))].copy()
    for _ in range(10):
        d0 = ((F - c0) ** 2).sum(1)
        d1 = ((F - c1) ** 2).sum(1)
        l0 = d0 <= d1
        if int(l0.sum()) < 8 or int((~l0).sum()) < 8:
            return None
        nc0 = F[l0].mean(0)
        nc1 = F[~l0].mean(0)
        if float(np.linalg.norm(nc0 - c0) + np.linalg.norm(nc1 - c1)) < 1e-3:
            c0, c1 = nc0, nc1
            break
        c0, c1 = nc0, nc1
    m0 = feats[l0].mean(0)
    m1 = feats[~l0].mean(0)
    d_lab = np.array([(m0[0] - m1[0]) * 100.0 / 255.0, m0[1] - m1[1], m0[2] - m1[2]])
    if float(np.linalg.norm(d_lab)) < 30.0:
        return None
    # assign all clothes pixels
    fa = np.stack([(lab[..., 0] - 128.0) * 0.45,
                   (lab[..., 1] - 128.0) * 1.45,
                   (lab[..., 2] - 128.0) * 1.45], axis=2).astype(np.float32)
    d0 = ((fa - c0) ** 2).sum(2)
    d1 = ((fa - c1) ** 2).sum(2)
    lab0 = clean_s & (d0 <= d1)
    lab1 = clean_s & (d0 > d1)
    n0, n1 = int(lab0.sum()), int(lab1.sum())
    area = n0 + n1
    if n0 < 0.18 * area or n1 < 0.18 * area:
        return None
    y0 = float(ys_f[lab0[ys_f, xs_f]].mean()) if n0 else 0.0
    y1 = float(ys_f[lab1[ys_f, xs_f]].mean()) if n1 else 0.0
    if abs(y0 - y1) < 4.0:
        return None
    upper = lab0 if y0 < y1 else lab1
    lower = lab1 if y0 < y1 else lab0
    # Per-column first lower row below visible upper pixels (no extrapolation).
    boundary = np.full(bw, np.nan, dtype=np.float32)
    gap_max = max(12, int(round(0.35 * sw)))
    for x in range(bw):
        if not clean_s[:, x].any():
            continue
        u_rows = np.nonzero(upper[:, x])[0]
        l_rows = np.nonzero(lower[:, x])[0]
        if len(u_rows) < 2 or len(l_rows) < 2:
            continue
        if float(u_rows.mean()) >= float(l_rows.mean()):
            continue
        cand = l_rows[l_rows > u_rows.min()]
        if len(cand) == 0:
            continue
        yb = int(cand.min())
        near_up = u_rows[(u_rows >= yb - gap_max) & (u_rows < yb)]
        if len(near_up) < 1:
            continue
        if len(l_rows[l_rows >= yb]) < 2:
            continue
        boundary[x] = float(yb) - 0.5
    # A seated waist boundary must lie near the actual hip line between the hip
    # keypoints; reject stray colour transitions (collar, knee folds, shorts).
    if hip_pts is not None:
        h1, h2 = hip_pts
        xg = fx0 + np.arange(bw, dtype=np.float32) + 0.5
        if abs(h2[0] - h1[0]) > 4.0:
            y_hip = h1[1] + (h2[1] - h1[1]) * (xg - h1[0]) / (h2[0] - h1[0])
        else:
            y_hip = np.full(bw, 0.5 * (h1[1] + h2[1]), dtype=np.float32)
        yg = boundary + fy0
        x_lo_h, x_hi_h = min(h1[0], h2[0]) - 0.15 * sw, max(h1[0], h2[0]) + 0.15 * sw
        near_hip = ((xg >= x_lo_h) & (xg <= x_hi_h)
                    & np.isfinite(boundary)
                    & (np.abs(yg - y_hip) <= 0.38 * sw))
        boundary = np.where(near_hip, boundary, np.nan).astype(np.float32)
    valid_cols = np.nonzero(np.isfinite(boundary))[0]
    if len(valid_cols) < max(8, int(0.12 * bw)):
        return None
    # keep only the longest contiguous run (small gaps bridged); no stray folds
    gap_ok = max(2, int(round(0.02 * sw)))
    runs = []
    start = 0
    for i in range(1, len(valid_cols) + 1):
        if i == len(valid_cols) or int(valid_cols[i] - valid_cols[i - 1]) > gap_ok:
            runs.append(valid_cols[start:i])
            start = i
    run = max(runs, key=lambda r: int(r[-1] - r[0]))
    bnd_clean = np.full_like(boundary, np.nan)
    bnd_clean[run] = boundary[run]
    boundary = bnd_clean
    valid_cols = run
    if float(valid_cols.max() - valid_cols.min()) < 0.25 * sw:
        return None
    # boundary must actually sit inside the image and above the mask bottom
    by = boundary[valid_cols]
    if float(np.median(by) + fy0) >= hip_mid[1] + 1.2 * sw:
        return None
    # local tangent around the centre of the boundary
    xc = int(round(float(np.median(valid_cols))))
    near = valid_cols[np.abs(valid_cols - xc) <= max(4.0, 0.12 * (valid_cols.max() - valid_cols.min()))]
    if len(near) >= 2:
        A = np.stack([near.astype(np.float64), boundary[near].astype(np.float64)], axis=1)
        mean = A.mean(axis=0)
        cov = (A - mean).T @ (A - mean)
        vals, vecs = np.linalg.eigh(cov)
        tang = vecs[:, int(np.argmax(vals))]
        if tang[0] < 0:
            tang = -tang
        bxc = float(mean[0])
        byc = float(np.interp(bxc, valid_cols.astype(np.float64), boundary[valid_cols].astype(np.float64)))
        tang = tang / max(1e-6, float(np.hypot(tang[0], tang[1])))
    else:
        tang = np.array([1.0, 0.0], dtype=np.float64)
        bxc = float(xc)
        byc = float(boundary[xc])
    return {
        "boundary": boundary,
        "valid_cols": valid_cols,
        "upper": upper,
        "lower": lower,
        "center": (bxc, byc),
        "tangent": tang,
    }


# --------------------------------------------------------------------------- fur helpers
def _line_circles(p0, p1, rng, r_px, spacing_px):
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    d = math.hypot(x1 - x0, y1 - y0)
    n = max(1, int(d / max(1.0, spacing_px)))
    m = n + 1
    t = np.linspace(0.0, 1.0, m, dtype=np.float32)
    jx = rng.uniform(-0.32, 0.32, m).astype(np.float32) * r_px
    jy = rng.uniform(-0.32, 0.32, m).astype(np.float32) * r_px
    rr = (r_px * rng.uniform(0.78, 1.18, m)).astype(np.float32)
    xs = x0 + (x1 - x0) * t + jx
    ys = y0 + (y1 - y0) * t + jy
    return list(zip(xs.tolist(), ys.tolist(), rr.tolist()))


def _arm_cuff_circles(clean, skin_p, rs, S, E, Wp, sw, fur_r, spacing, seed):
    """Fur cuff at the sleeve end along the arm polyline S->E->W (+ hand).

    `clean` and `skin_p` are in ROI coordinates (size rs=(rw, rh)).  Returns a
    list of (x, y, r) circles in ROI px, or None; only when forearm/hand skin
    is visible beyond the sleeve end.
    """
    rw, rh = rs
    d_fore = _unit(Wp - E)
    if d_fore is None:
        return None
    L_fore = float(np.hypot(*(Wp - E)))
    if L_fore < 6.0:
        return None
    pts = [S, E, Wp, Wp + d_fore * (0.40 * L_fore)]
    segs = []
    cum = 0.0
    for i in range(3):
        a, b = pts[i], pts[i + 1]
        v = b - a
        L = float(np.hypot(v[0], v[1]))
        if L < 1.0:
            continue
        segs.append((a, v / L, L, cum))
        cum += L
    if len(segs) < 2:
        return None
    t_total = cum
    t_wrist = segs[1][3] + segs[1][2]
    R_corr = max(3.0, 0.21 * sw)
    xs_all = np.array([p[0] for p in pts])
    ys_all = np.array([p[1] for p in pts])
    x0c = int(max(0, math.floor(float(xs_all.min()) - R_corr - 2)))
    x1c = int(min(rw, math.ceil(float(xs_all.max()) + R_corr + 2)))
    y0c = int(max(0, math.floor(float(ys_all.min()) - R_corr - 2)))
    y1c = int(min(rh, math.ceil(float(ys_all.max()) + R_corr + 2)))
    if x1c - x0c < 3 or y1c - y0c < 3:
        return None
    # stride-2 corridor grid is plenty for a fur cuff and 4x cheaper
    gy, gx = np.mgrid[y0c:y1c:2, x0c:x1c:2].astype(np.float32)
    best_d2 = np.full(gy.shape, 1e9, dtype=np.float32)
    best_t = np.zeros(gy.shape, dtype=np.float32)
    best_q = np.zeros(gy.shape, dtype=np.float32)
    for a, u, L, t0 in segs:
        rx = gx - float(a[0])
        ry = gy - float(a[1])
        s = rx * float(u[0]) + ry * float(u[1])
        q = -rx * float(u[1]) + ry * float(u[0])
        sc = np.clip(s, 0.0, L)
        d2 = (s - sc) ** 2 + q ** 2
        upd = d2 < best_d2
        best_d2 = np.where(upd, d2, best_d2)
        best_t = np.where(upd, t0 + sc, best_t)
        best_q = np.where(upd, q, best_q)
    corridor = best_d2 <= R_corr * R_corr
    sub_clean = clean[y0c:y1c:2, x0c:x1c:2]
    sleeve = corridor & sub_clean & (best_t <= t_wrist + 0.08 * L_fore)
    if int(sleeve.sum()) < 6:
        return None
    # sleeve end along the arm centreline: scan from the shoulder until the
    # clothes mask ends (stop at the actual sleeve/skin transition, not at
    # stray clothes pixels such as a lap/shorts lying near the forearm).
    def point_at(t):
        for k, (a, u, L, t0) in enumerate(segs):
            if t <= t0 + L or k == len(segs) - 1:
                sc_ = min(max(t - t0, 0.0), L)
                return a + u * sc_
        return pts[-1]

    step_t = max(1.0, 0.008 * t_total)
    t_end_scan = None
    missed = 0.0
    seen_clean = False
    t_cur = 0.04 * t_total
    t_stop = t_wrist + 0.06 * L_fore
    while t_cur <= t_stop:
        pt = point_at(t_cur)
        ix, iy = int(round(float(pt[0]))), int(round(float(pt[1])))
        hit = False
        if 0 <= ix < rw and 0 <= iy < rh:
            y_lo_, y_hi_ = max(0, iy - 1), min(rh, iy + 2)
            x_lo_, x_hi_ = max(0, ix - 1), min(rw, ix + 2)
            hit = bool(clean[y_lo_:y_hi_, x_lo_:x_hi_].any())
        if hit:
            seen_clean = True
            t_end_scan = t_cur
            missed = 0.0
        elif seen_clean and t_cur > 0.10 * t_total:
            missed += step_t
            if missed > max(2.5, 0.03 * L_fore):
                break
        t_cur += step_t
    if t_end_scan is None:
        return None
    t_end = float(t_end_scan)
    if t_end < 0.12 * t_total:
        return None
    gap = max(1.5, 0.05 * L_fore)
    t_a = t_end + gap
    t_b = min(t_total, t_end + 0.50 * L_fore)
    if t_b - t_a < 1.5:
        return None
    beyond = corridor & (best_t >= t_a) & (best_t <= t_b)
    if int(beyond.sum()) < 6:
        return None
    skin_frac = float((skin_p[y0c:y1c:2, x0c:x1c:2][beyond] > 0.5).mean())
    if skin_frac < 0.18:
        return None
    t_c = max(0.0, t_end - 0.45 * fur_r)
    band = corridor & sub_clean & (np.abs(best_t - t_c) <= 1.5 * fur_r)
    if int(band.sum()) < 4:
        return None
    q_half = max(float(np.percentile(np.abs(best_q[band]), 96.0)), 0.6 * fur_r)
    center = pts[0]
    tang = np.array([1.0, 0.0])
    for k, (a, u, L, t0) in enumerate(segs):
        if t_c <= t0 + L or k == len(segs) - 1:
            s_c = min(max(t_c - t0, 0.0), L)
            center = a + u * s_c
            tang = u
            break
    n_perp = np.array([-tang[1], tang[0]])
    p0 = center - n_perp * q_half
    p1 = center + n_perp * q_half
    return _line_circles(p0, p1, np.random.default_rng(seed), fur_r, spacing)


# --------------------------------------------------------------------------- hat
def _seg_dist2(xx, yy, a, b):
    """Squared distance from grid points (xx,yy) to segment a-b."""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    if L2 < 1e-6:
        dx, dy = xx - ax, yy - ay
        return dx * dx + dy * dy
    t = np.clip(((xx - ax) * vx + (yy - ay) * vy) / L2, 0.0, 1.0)
    dx = xx - (ax + t * vx)
    dy = yy - (ay + t * vy)
    return dx * dx + dy * dy


def _other_people_geometry(others, scale, person, min_group=0.30):
    """Torso segment / width / head circle of the other tracked people in
    display coordinates, for the round-7 suit ownership gate."""
    out = []
    if not others:
        return out
    scales = _outfit._scales(scale)
    sx, sy = float(scales[0]), float(scales[1])
    for op in others:
        if op is person:
            continue
        try:
            okp = np.asarray(op.keypoints, dtype=np.float64) * np.array([sx, sy], dtype=np.float64)
            osc = np.asarray(op.scores, dtype=np.float64)
        except Exception:
            continue
        if len(okp) < 13:
            continue
        st_p = getattr(op, "outfit_state", None)
        params = getattr(st_p, "params", {}) if st_p is not None else {}
        sh5, sh6 = float(osc[5]) > min_group, float(osc[6]) > min_group
        hp11, hp12 = float(osc[11]) > min_group, float(osc[12]) > min_group
        if sh5 and sh6:
            sL, sR = okp[5], okp[6]
            osw = max(float(np.hypot(*(sL - sR))), 8.0)
            osh = 0.5 * (sL + sR)
        else:
            osh = None
            osw = float(params.get("sw", 0.0)) or 60.0
        if sh5 and sh6 and hp11 and hp12:
            ohp = 0.5 * (okp[11] + okp[12])
        elif "hip_mid" in params:
            ohp = np.asarray(params["hip_mid"], dtype=np.float64)
        elif osh is not None:
            up = np.asarray(params.get("body_up", [0.0, -1.0]), dtype=np.float64)
            ohp = osh - up * (1.2 * osw)
        else:
            continue
        if osh is None:
            osh = ohp + np.asarray(params.get("body_up", [0.0, -1.0]), dtype=np.float64) * (1.2 * osw)
        if "sw" in params and float(params["sw"]) > 8.0:
            osw = 0.5 * osw + 0.5 * float(params["sw"])
        # head circle
        hp = [okp[i] for i in range(min(5, len(okp))) if float(osc[i]) > 0.30]
        if hp:
            ohc = np.mean(np.asarray(hp), axis=0)
        else:
            ohc = osh - np.asarray(params.get("body_up", [0.0, -1.0]), dtype=np.float64) * (0.7 * osw)
        out.append({"sh": np.asarray(osh, np.float64), "hip": np.asarray(ohp, np.float64),
                    "sw": float(max(osw, 8.0)), "head": np.asarray(ohc, np.float64)})
    return out


def _suit_ownership_filter(clean, xs, ys, frame, others_geo, sw):
    """Remove pixels in `clean` that belong to another person's torso/head
    (nearest-body ownership).  Guarantees a suit never merges with another
    person's clothes."""
    if not others_geo:
        return clean
    sh_mid = np.asarray(frame["sh_mid"], dtype=np.float64)
    hip_mid = np.asarray(frame["hip_mid"], dtype=np.float64)
    # ROI rectangle in absolute coordinates
    x_vals = np.asarray(xs).reshape(-1)
    y_vals = np.asarray(ys).reshape(-1)
    x_lo, x_hi = float(x_vals.min()), float(x_vals.max())
    y_lo, y_hi = float(y_vals.min()), float(y_vals.max())
    near = []
    for og in others_geo:
        pad = 0.85 * og["sw"]
        xa = min(float(og["sh"][0]), float(og["hip"][0])) - pad
        xb = max(float(og["sh"][0]), float(og["hip"][0])) + pad
        ya = min(float(og["sh"][1]), float(og["hip"][1])) - pad
        yb = max(float(og["sh"][1]), float(og["hip"][1])) + pad
        if xb >= x_lo and xa <= x_hi and yb >= y_lo and ya <= y_hi:
            near.append(og)
    if not near:
        return clean
    ys_c, xs_c = np.nonzero(clean)
    if len(xs_c) == 0:
        return clean
    px = x_vals[xs_c] if len(x_vals) > 1 else np.full(len(xs_c), x_vals[0])
    py = y_vals[ys_c] if len(y_vals) > 1 else np.full(len(ys_c), y_vals[0])
    d_own = np.sqrt(_seg_dist2(px, py, sh_mid, hip_mid)) / max(sw, 4.0)
    excl = np.zeros(len(xs_c), dtype=bool)
    for og in near:
        d_o = np.sqrt(_seg_dist2(px, py, og["sh"], og["hip"])) / max(og["sw"], 4.0)
        hd = np.hypot(px - float(og["head"][0]), py - float(og["head"][1])) / max(0.45 * og["sw"], 4.0)
        d_eff = np.minimum(d_o, hd * 0.8)
        excl |= (d_eff < d_own - 1e-4) & (d_eff < 0.95)
    if bool(excl.any()):
        clean = clean.copy()
        clean[ys_c[excl], xs_c[excl]] = False
    return clean


def _foreground_occluder_row(img, clean, rx0, ry0, rw, rh, sw):
    """Find a foreground desk/counter edge crossing the person in the lower
    part of the garment mask.  Returns a row index (ROI coords) to cut below,
    or None.  Vectorised over candidate rows (sub-millisecond)."""
    ys_c, xs_c = np.nonzero(clean)
    if len(xs_c) < 60:
        return None
    y_top, y_bot = int(ys_c.min()), int(ys_c.max())
    x_min, x_max = int(xs_c.min()), int(xs_c.max())
    h_clean = y_bot - y_top
    if h_clean < 40:
        return None
    H, W = img.shape[:2]
    r_start = max(int(y_top + 0.45 * h_clean), 6)
    r_end = min(int(y_bot - max(8, 0.10 * h_clean)), rh - 6)
    if r_end <= r_start:
        return None
    pad_x = int(max(8, 0.35 * sw))
    x0s = max(0, int(rx0) - pad_x)
    x1s = min(W, int(rx0) + rw + pad_x)
    ay0 = int(ry0)
    if x1s - x0s < 8 or ay0 + rh > H or x1s <= x0s:
        return None
    gray = cv2.cvtColor(img[ay0:ay0 + rh, x0s:x1s], cv2.COLOR_BGR2GRAY)
    rs = np.arange(r_start, r_end, 2, dtype=np.int32)
    if len(rs) == 0:
        return None
    diff = np.abs(gray[rs + 4].astype(np.int16) - gray[rs - 4].astype(np.int16))
    c_shift = int(rx0) - x0s
    d_c = diff[:, c_shift:c_shift + rw]
    row_clean = clean[rs]
    ptr = row_clean & clean[rs - 4] & clean[rs + 4]
    n_ptr = ptr.sum(axis=1)
    need_ins = max(6, int(0.15 * (x_max - x_min + 1)))
    n_rc = row_clean.sum(axis=1)
    need_rc = max(6, int(0.18 * (x_max - x_min + 1)))
    in_diff = (d_c * ptr).sum(axis=1) / np.maximum(1, n_ptr)
    strip_clean = np.zeros((len(rs), x1s - x0s), dtype=bool)
    strip_clean[:, c_shift:c_shift + rw] = row_clean
    out_mask = ~strip_clean
    out_cnt = np.maximum(1, out_mask.sum(axis=1))
    out_diff = (diff * out_mask).sum(axis=1) / out_cnt
    frac = (diff > 3).mean(axis=1)
    valid = (n_ptr >= need_ins) & (n_rc >= need_rc) & (in_diff >= 7.0) & (out_diff >= 4.0) & (frac >= 0.45)
    if not bool(valid.any()):
        return None
    score = in_diff * (0.5 + np.minimum(out_diff, 20.0) * 0.05)
    score = np.where(valid, score, -1.0)
    idx = int(np.argmax(score))
    cut = int(rs[idx])
    # Round-8 colour consistency gate: a real foreground desk/object edge
    # separates the garment from a differently-coloured region; if the pixels
    # just below the row still match the garment colour (e.g. a tee continuing
    # below the held jars/hands, or a fold edge) it is NOT a foreground occluder.
    try:
        pad_b = max(6, int(round(0.18 * sw)))
        y_a0 = max(0, cut - pad_b)
        y_b1 = min(rh, cut + 2 * pad_b)
        above = clean[y_a0:cut + 1]
        below = clean[cut + 3:y_b1]
        if int(above.sum()) >= 12 and int(below.sum()) >= 12:
            roi = img[ry0:ry0 + rh, rx0:rx0 + rw]
            pa = roi[y_a0:cut + 1][above]
            pb = roi[cut + 3:y_b1][below]
            ste = max(1, len(pa) // 1500)
            la = cv2.cvtColor(np.ascontiguousarray(pa[::ste]).reshape(-1, 1, 3),
                              cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
            lb = cv2.cvtColor(np.ascontiguousarray(pb[::ste]).reshape(-1, 1, 3),
                              cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
            ma = np.median(la, axis=0)
            mb = np.median(lb, axis=0)
            # LAB OpenCV scaling: L 0..255, a/b 0..255 centered 128
            dist = math.sqrt(((ma[0] - mb[0]) * (100.0 / 255.0)) ** 2 +
                             (ma[1] - mb[1]) ** 2 + (ma[2] - mb[2]) ** 2)
            if dist < 14.0:
                return None
    except Exception:
        pass
    return cut


def _dark_grad_thr(mean_L, base=11.0):
    """Adaptive low-gradient threshold for very dark but readable garments:
    at mean L 4-5 a real black-shirt edge only has a few grey levels of
    gradient, so the fixed 11-level slab test rejects real edges."""
    try:
        ml = float(mean_L)
    except Exception:
        ml = 16.0
    scale = 0.40 + 0.55 * max(0.0, min(16.0, ml)) / 16.0
    return float(base) * max(0.40, min(1.0, scale))


def _straight_bad_mask(mask, grad, off_x, off_y, torso_len, W, H, max_frac=0.25, grad_thr=11.0):
    """Count straight mask contour segments longer than max_frac*torso_len
    whose underlying image gradient is below grad_thr (same rule as r8_eval)."""
    if mask is None or not bool(mask.any()) or torso_len <= 1.0:
        return 0
    m8 = mask.astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    h, w = mask.shape[:2]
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
            if L <= max_frac * torso_len:
                continue
            x0w, y0w = p0[0] + off_x, p0[1] + off_y
            x1w, y1w = p1[0] + off_x, p1[1] + off_y
            if (x0w < border or x0w > W - border or y0w < border or y0w > H - border or
                    x1w < border or x1w > W - border or y1w < border or y1w > H - border):
                continue
            ns = max(5, int(L / 2.0))
            ts = np.linspace(0.08, 0.92, ns)
            xs = np.clip((p0[0] + (p1[0] - p0[0]) * ts).astype(np.int32), 0, w - 1)
            ys = np.clip((p0[1] + (p1[1] - p0[1]) * ts).astype(np.int32), 0, h - 1)
            if float(np.median(grad[ys, xs])) < grad_thr:
                bad += 1
    return bad


def _zigzag_circles(p0, p1, cycles, amp, r_px, rng):
    """Circles along a zigzag path between p0 and p1 (icing trim)."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    d = p1 - p0
    L = float(np.hypot(d[0], d[1]))
    if L < 2.0:
        return []
    dirv = d / L
    nrm = np.array([-dirv[1], dirv[0]], dtype=np.float64)
    n = max(6, int(round(L / max(1.1, r_px * 0.85))))
    out = []
    for i in range(n + 1):
        t = i / float(n) * cycles
        tri = 2.0 * abs(t - math.floor(t + 0.5)) - 0.5  # -0.5..0.5 triangle wave
        off = tri * (amp / 0.5)
        jx = float(rng.uniform(-0.12, 0.12) * r_px)
        jy = float(rng.uniform(-0.12, 0.12) * r_px)
        pt = p0 + dirv * (L * i / float(n)) + nrm * off
        out.append((float(pt[0] + jx), float(pt[1] + jy), float(r_px)))
    return out


def _draw_coal_buttons(out, painted, extras, clip_gate, clean_s, upper, c2s, up_len, sw,
                       bright, wb_eff, prot_s):
    """Three black coal buttons down the snowman suit front."""
    bh, bw = out.shape[:2]
    r = float(np.clip(0.050 * sw, 1.8, 14.0))
    r_btn = r * 0.35
    L_btn = float(np.clip(9.0 * bright + 3.0, 5.0, 22.0))
    grey = _grey_from_L100(np.array([[L_btn]], dtype=np.float32))
    g_scalar = float(np.asarray(grey).reshape(-1)[0])
    col = np.full((1, 1, 3), g_scalar, dtype=np.float32) * (
        255.0 * (0.35 + 0.65 * np.asarray(wb_eff, dtype=np.float32))).reshape(1, 1, 3)
    placed = 0
    for vfrac in (0.34, 0.56, 0.78):
        cx, cy = c2s(0.0, vfrac)
        x0, x1 = max(0, int(cx - r - 3)), min(bw, int(cx + r + 4))
        y0, y1 = max(0, int(cy - r - 3)), min(bh, int(cy + r + 4))
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d = np.hypot(xx - cx, yy - cy)
        a = np.clip((r - d) + 0.5, 0.0, 1.0)
        if float(a.max()) < 0.1:
            continue
        gate = clip_gate[y0:y1, x0:x1] * prot_s[y0:y1, x0:x1]
        up_m = upper[y0:y1, x0:x1]
        a = a * gate * up_m.astype(np.float32)
        if float(a.max()) < 0.05 or int((a > 0.25).sum()) < 3:
            continue
        # subtle highlight from above
        hl = np.clip(1.0 - np.hypot(xx - (cx - 0.30 * r), yy - (cy - 0.32 * r)) / max(1.0, r_btn), 0.0, 1.0)
        c_btn = col + hl[..., None] * np.array([70.0, 78.0, 84.0], dtype=np.float32) * (0.4 + 0.6 * bright)
        out[y0:y1, x0:x1] += a[..., None] * (np.clip(c_btn, 0.0, 255.0) - out[y0:y1, x0:x1])
        painted[y0:y1, x0:x1] += a * (1.0 - painted[y0:y1, x0:x1])
        extras[y0:y1, x0:x1] += a * (1.0 - extras[y0:y1, x0:x1])
        placed += 1
    return placed


def _process_hat_asset(asset):
    """Return BGRA uint8 with the dark outline softened and saturation slightly
    reduced (cached)."""
    key = "_recolor_hat_bgra"
    if key in _outfit._CACHE:
        return _outfit._CACHE[key]
    bgr = asset[..., :3].astype(np.float32)
    a = asset[..., 3]
    opaque = a > 128
    mx = bgr.max(axis=2)
    mn = bgr.min(axis=2)
    er = cv2.erode(opaque.astype(np.uint8), np.ones((5, 5), np.uint8))
    edge = opaque & (er == 0)
    outline = opaque & edge & (mx < 120) & ((mx - mn) < 60)
    if outline.any():
        # normalised-convolution fill from neighbouring non-outline opaque pixels
        w = (opaque & ~outline).astype(np.float32)
        num = cv2.GaussianBlur(bgr * w[..., None], (0, 0), 3.0)
        den = cv2.GaussianBlur(w, (0, 0), 3.0)[..., None]
        filled = num / np.maximum(den, 1e-4)
        bgr = np.where(outline[..., None], filled, bgr)
    lab = cv2.cvtColor(np.clip(bgr, 0, 255).astype(np.float32) * (1.0 / 255.0), cv2.COLOR_BGR2LAB)
    lab[..., 1] *= HAT_SATURATION
    lab[..., 2] *= HAT_SATURATION
    bgr = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0.0, 1.0) * 255.0
    out = np.empty_like(asset)
    out[..., :3] = np.clip(bgr + 0.5, 0, 255).astype(np.uint8)
    out[..., 3] = a
    _outfit._CACHE[key] = out
    return out


def _draw_hat_recolor(img, head, seed, protect=None, alpha=1.0, scene=None, state=None, face_sig=None):
    """Same placement maths as outfit._draw_hat, with scene colour matching.

    Returns (x1, y1, x2, y2, hat_mask_bool) for the pixels the hat may change,
    or None when nothing was drawn.  Unlike the sticker hat there is no contact
    shadow on hair/background: only hat-alpha pixels are modified."""
    if head is None or alpha <= 0.004:
        return None
    _cx, _cy, _hw, _ang = [float(v) for v in head]
    # Snap to a 1 px / 0.5 px / 0.02 rad grid so sub-pixel pose jitter still hits
    # the cached warped/blurred hat layer instead of re-rasterising every frame.
    cx, cy = round(_cx * 0.5) * 2.0, round(_cy * 0.5) * 2.0
    hw = max(1.0, round(_hw * 2.0) * 0.5)
    ang = round(_ang * 50.0) / 50.0
    alpha = round(float(alpha) * 20.0) / 20.0
    r = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
    up = np.array([math.sin(ang), -math.cos(ang)], dtype=np.float64)
    down = -up
    brim_center = np.array([cx, cy], dtype=np.float64) + up * (_outfit.HAT_BRIM_UP * hw)
    brim_w = _outfit.HAT_BRIM_WIDTH * hw
    asset = _outfit._asset("hat.png")
    an = _outfit._anchors("hat.png")
    if asset is None or an is None:
        _outfit._draw_hat(img, head, seed, protect=protect, alpha=alpha)
        return None
    bl = np.array(an["brim_left"], dtype=np.float64)
    br = np.array(an["brim_right"], dtype=np.float64)
    sv = br - bl
    ls = float(np.linalg.norm(sv))
    if ls < 1e-3 or brim_w <= 1.0:
        return None
    span = max(1e-3, float(an.get("brim_span", ls)))
    s = brim_w / span
    dtheta = math.atan2(r[1], r[0]) - math.atan2(sv[1], sv[0])
    c, sn = math.cos(dtheta) * s, math.sin(dtheta) * s
    R = np.array([[c, -sn], [sn, c]], dtype=np.float64)
    t = brim_center - R @ (0.5 * (bl + br))
    M = np.eye(3, dtype=np.float64)
    M[:2, :2] = R
    M[:2, 2] = t
    H, W = img.shape[:2]
    ah, aw = asset.shape[:2]
    corners = np.array([[0, 0, 1], [aw, 0, 1], [aw, ah, 1], [0, ah, 1]], dtype=np.float64) @ M.T
    pts = corners[:, :2] / corners[:, 2:3]
    pad = 4
    x1 = max(0, int(math.floor(float(pts[:, 0].min()))) - pad)
    y1 = max(0, int(math.floor(float(pts[:, 1].min()))) - pad)
    x2 = min(W, int(math.ceil(float(pts[:, 0].max()))) + pad)
    y2 = min(H, int(math.ceil(float(pts[:, 1].max()))) + pad)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    M2 = np.array([[1.0, 0.0, -float(x1)], [0.0, 1.0, -float(y1)], [0.0, 0.0, 1.0]]) @ M
    key = None
    cached = None
    if state is not None:
        sc_key = None
        if scene is not None:
            sc_key = (round(float(scene.get("bright", 1.0)), 1),
                      round(float(scene.get("noise", 1.0)), 1),
                      tuple(round(float(v), 1) for v in scene.get("wb_eff", (1.0, 1.0, 1.0))))
        key = (cx, cy, hw, ang, alpha, sc_key, seed,
               int(protect[1]) // 4 if protect is not None else -1,
               int(protect[2]) // 4 if protect is not None else -1,
               None if protect is None else protect[0].shape)
        hc = getattr(state, "hat_cache", None)
        if hc is not None and hc[0] == key:
            cached = hc[1]
    if cached is not None:
        x1, y1, x2, y2, rgb8, a, a3, inv, allowed_hat, under = cached
    else:
        proc = _process_hat_asset(asset)
        # warp a float premultiplied-free BGRA: colour and alpha separately to avoid
        # uint8 colour bleeding from transparent pixels
        warped = cv2.warpPerspective(
            proc, M2, (x2 - x1, y2 - y1),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
        )
        a = cv2.GaussianBlur(warped[..., 3], (0, 0), _outfit.FEATHER_SIGMA)
        a = _outfit._apply_protect(a, x1, y1, protect, None, fade=alpha)
        if int(a.max()) < 2:
            return None
        rgb = warped[..., :3].astype(np.float32)
        if scene is not None:
            gain = float(np.clip(scene["bright"] * HAT_BRIGHT_GAIN, 0.45, 1.05))
            rgb *= gain * scene["wb_eff"][None, None, :]
            sigma = scene["noise"] * NOISE_SCALE
            if sigma > 0.05:
                rng_n = np.random.default_rng(seed * 31 + 7)
                rgb += (rng_n.standard_normal(rgb.shape[:2], dtype=np.float32) * sigma)[..., None]
        rgb8 = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
        a3 = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        inv = cv2.bitwise_not(a3)
        allowed_hat = a > 0
        under = None
        if state is not None:
            state.hat_cache = (key, (x1, y1, x2, y2, rgb8, a, a3, inv, allowed_hat, under))
    dst = img[y1:y2, x1:x2]
    fg = cv2.multiply(rgb8, a3, scale=1.0 / 255.0)
    bg = cv2.multiply(dst, inv, scale=1.0 / 255.0)
    new_roi = cv2.add(fg, bg)
    if cached is not None:
        changed_hat = np.any(new_roi != dst, axis=2)
        if bool((changed_hat & (~allowed_hat)).any()):
            new_roi = np.where(allowed_hat[..., None], new_roi, dst)
        img[y1:y2, x1:x2] = new_roi
    else:
        changed_hat = np.any(new_roi != dst, axis=2)
        if bool((changed_hat & (~allowed_hat)).any()):
            new_roi = np.where(allowed_hat[..., None], new_roi, dst)
        img[y1:y2, x1:x2] = new_roi
    return x1, y1, x2, y2, allowed_hat


# --------------------------------------------------------------------------- renderer
class RecolorRenderer:
    def __init__(self, workers=0):
        self.workers = int(workers)
        self._worker_threads = []
        self._seg_ms = None
        self._people_hint = 1
        self._lock = threading.Lock()
        self._noise_cache = None
        self._noise_t = None
        self._noise_shape = None
        self._prep_worker = None
        if self.workers > 0:
            self._start_workers()
            self._prep_worker = _PrepWorker()
            self._prep_worker.start()

    def _note_seg_ms(self, ms):
        with self._lock:
            self._seg_ms = ms if self._seg_ms is None else (0.8 * self._seg_ms + 0.2 * ms)

    def _start_workers(self):
        started = []
        while len(self._worker_threads) < self.workers:
            w = _Worker(self)
            w.start()
            started.append(w)
            self._worker_threads.append(w)
        # start both segmenter workers first, then wait for both readiness events
        for w in started:
            w.ready.wait(timeout=20.0)

    def _idle_worker(self):
        for w in self._worker_threads:
            with w.cv:
                if w.job is None and not w.stopped:
                    return w
        return None

    def warmup(self):
        try:
            _grey_lut()
            _grey_L100_table()
        except Exception:
            pass
        return True

    def close(self):
        if self._prep_worker is not None:
            self._prep_worker.stop()
            self._prep_worker.join(timeout=2.0)
            self._prep_worker = None
        for w in self._worker_threads:
            w.stop()
        for w in self._worker_threads:
            w.join(timeout=1.0)
        self._worker_threads = []

    @staticmethod
    def _clone_state_for_prep(state):
        """Snapshot enough per-track state for the prep worker to run
        _front_mask/_render_clothes without racing the main thread."""
        import copy as _copy
        snap = _copy.copy(state)
        snap.grid = None if state.grid is None else np.ascontiguousarray(state.grid, dtype=np.float32).copy()
        snap.front_cache = None
        snap.render_cache = None
        snap.prep_job = None
        snap.debug = {}
        snap.cuff_active = list(state.cuff_active)
        snap.cuff_on = list(state.cuff_on)
        snap.cuff_off = list(state.cuff_off)
        snap.cuff_geo = [None if g is None else list(g) for g in state.cuff_geo]
        snap.empty_cache_ver = None
        snap.empty_cache_t = None
        snap.needs_reseg = False
        snap.last_now = float(getattr(state, "last_now", 0.0) or 0.0)
        snap.seg_version = int(state.seg_version)
        return snap

    def _schedule_prep(self, state, person, img, kp, sc, protect, scene, frame, F,
                       kp_bbox, hat_fallback, suit_cfg, others, scale, src_img=None):
        if self._prep_worker is None:
            return False
        try:
            snap = self._clone_state_for_prep(state)
            kp_c = np.asarray(kp, dtype=np.float32).copy()
            sc_c = np.asarray(sc, dtype=np.float32).copy()
            img_c = img.copy()
            job = _PrepJob(self, snap, person, kp_c, sc_c, protect, scene, frame, F,
                           tuple(kp_bbox), hat_fallback, img_c, src_img, suit_cfg,
                           others, scale)
            state.prep_job = job
            self._prep_worker.submit(job)
            return True
        except Exception:
            state.prep_job = None
            return False

    @staticmethod
    def _apply_prep_result(state, res):
        if not isinstance(res, dict):
            return
        for k in ("debug", "hat_head", "suit_drawn", "suit_reason", "suit_path",
                  "suit_clean_px", "suit_mean_L", "suit_mask_prob", "last_front_px",
                  "last_front_mean_L", "front_cache", "ring_cache", "waist_cache",
                  "fur_cache", "back_ema", "seated_ema", "cuff_active", "cuff_on",
                  "cuff_off", "cuff_geo", "belt_span_ema", "plk_cov_ema", "hem_cov_ema",
                  "empty_cache_ver", "empty_cache_t", "needs_reseg"):
            if k in res:
                v = res[k]
                if isinstance(v, list):
                    v = list(v)
                setattr(state, k, v)
        # only replace the cached layer when the new prep produced one, or clear
        # it if the new mask is genuinely unusable (matching live semantics)
        rc = res.get("render_cache")
        if rc is not None:
            state.render_cache = rc
        elif not res.get("suit_drawn", False) and int(res.get("seg_version", -1)) >= int(state.seg_version):
            # failure on the current grid version: drop stale layer so suit=no cleanly
            state.render_cache = None

    @staticmethod
    def _accept_pending(state, now):
        if state.pending is not None:
            # Hold worker results until this track's own phase frame (tracks are
            # spread over the stride phases) so all people's masks no longer
            # land on one heavy frame; an empty/failed mask or a missing first
            # grid is accepted immediately so a good non-empty mask replaces it.
            phase = int(getattr(state, "seg_phase", 1))
            stride = int(getattr(state, "seg_stride", SEG_FRAME_STRIDE))
            urgent = (state.grid is None or bool(getattr(state, "needs_reseg", False))
                      or state.empty_cache_ver is not None or state.front_cache is None)
            if (not urgent) and state.grid is not None and (state.frame_idx % stride) != phase:
                return
            gw, t_cap, dt = state.pending
            state.pending = None
            prev_t = state.last_seg_t if state.last_seg_t is not None else t_cap
            ema = _ema_alpha(now - prev_t)
            prev_exists = state.grid is not None
            prev_empty = _grid_is_empty(state.grid)
            new_empty = _grid_is_empty(gw)
            bad_prev = (not prev_exists or prev_empty or bool(getattr(state, "needs_reseg", False))
                        or state.empty_cache_ver is not None or state.front_cache is None)
            if new_empty:
                # Never let one empty/failed worker result wipe a usable mask;
                # if there was none, store it and ask for another worker slot.
                if (not prev_exists) or prev_empty:
                    state.grid = np.ascontiguousarray(gw, dtype=np.float32)
                    state.seg_version += 1
                state.needs_reseg = True
                changed = False
            else:
                # A non-empty mask replaces an empty/failed one outright (no
                # slow EMA mix back from zero), otherwise smooth as before.
                if bad_prev:
                    state.grid = np.ascontiguousarray(gw, dtype=np.float32)
                else:
                    state.grid = ema * gw + (1.0 - ema) * state.grid
                state.needs_reseg = False
                state.empty_cache_ver = None
                state.empty_cache_t = None
                state.seg_version += 1
                changed = True
            state.last_seg_t = now
            state.last_seg_ms = dt
            state.seg_count += 1
            if changed and state.front_cache is not None:
                state.front_cache = None
            return changed

    def segment_person(self, state, person, frame, F, img, kp, sc, sx, sy, now,
                       src_img=None, src_scale=None):
        """Schedule or run segmentation for one person and update state.grid.

        Returns (seg_ms, seg_n).  Shared by the recolor and silhouette-fit
        renderers so both use the same per-person crop, canonical torso grid,
        temporal EMA and worker scheduling.  Worker mode requests a new mask at
        most every SEG_FRAME_STRIDE frames; between requests the previous grid
        is reused and warped by the current torso affine/keypoints.
        """
        H, W = img.shape[:2]
        src = img if src_img is None else src_img
        Hs, Ws = src.shape[:2]
        if src is img:
            box_src = _square_box(_seg_extent_bbox(kp, sc, person, sx, sy), W, H, 0.14)
            F_src = F
        else:
            sx_s, sy_s = _outfit._scales(src_scale if src_scale is not None else (sx, sy))
            kp_src = np.asarray(person.keypoints, dtype=np.float32) * np.array([sx_s, sy_s], dtype=np.float32)
            seg_bbox_src = _seg_extent_bbox(kp_src, sc, person, sx_s, sy_s)
            box_src = _square_box(seg_bbox_src, Ws, Hs, 0.14)
            F_src = F.copy()
            F_src[0, :] *= (sx_s / sx) if abs(sx) > 1e-6 else 1.0
            F_src[1, :] *= (sy_s / sy) if abs(sy) > 1e-6 else 1.0

        seg_ms = 0.0
        seg_n = 0
        fi = state.frame_idx
        if self.workers > 0:
            # Workers take any due track as soon as one is idle; each track's
            # result is then accepted on its own phase frame (see _accept_pending).
            # With 3+ people the stride widens with the number of people (two
            # CPU workers cannot refresh many crops every 3rd frame anyway), so
            # more frames reuse the cached layer and workers stay off the main
            # thread's critical path.  Phases are spread across the stride.
            hint_n = max(1, int(self._people_hint))
            stride = SEG_FRAME_STRIDE if hint_n < 3 else min(24, max(8, int(round(3 * hint_n))))
            state.seg_stride = stride
            state.seg_phase = int(((int(getattr(state, "track_id", 0)) - 1) % max(1, hint_n))
                                  * stride / float(max(1, hint_n))) % stride
            due = ((state.grid is None) or bool(getattr(state, "needs_reseg", False))
                   or (fi - state.seg_last_frame >= stride))
            if (not state.worker_busy and due
                    and (state.last_submit_t is None or now - state.last_submit_t >= SEG_MIN_INTERVAL_S)):
                w = self._idle_worker()
                if w is not None:
                    G = _seg_affine(F_src, box_src)
                    rgb256 = _crop_seg_input(src, box_src)
                    state.worker_busy = True
                    state.needs_reseg = False
                    state.last_submit_t = now
                    state.seg_last_frame = fi
                    w.submit(_Job(state, rgb256, now, G))
        else:
            if self._seg_ms is None or state.grid is None:
                stride = 2 if self._seg_ms is None else max(
                    2, int(math.ceil(self._seg_ms * self._people_hint / SEG_BUDGET_MS)))
            else:
                stride = max(2, int(math.ceil(self._seg_ms * self._people_hint / SEG_BUDGET_MS)))
            stride = max(stride, SEG_FRAME_STRIDE) if state.grid is not None else 1
            if fi >= state.next_due or bool(getattr(state, "needs_reseg", False)):
                G = _seg_affine(F_src, box_src)
                rgb256 = _crop_seg_input(src, box_src)
                t0 = time.perf_counter()
                try:
                    prob = _segment_crop(rgb256)
                    gw = _warp_prob_to_grid(prob, G)
                    seg_ms = (time.perf_counter() - t0) * 1000.0
                    seg_n = 1
                    prev_t = state.last_seg_t if state.last_seg_t is not None else now
                    ema = _ema_alpha(now - prev_t) if state.grid is not None else 1.0
                    new_empty = _grid_is_empty(gw)
                    if state.grid is None or _grid_is_empty(state.grid) or state.needs_reseg or state.empty_cache_ver is not None:
                        if (not new_empty) or state.grid is None:
                            state.grid = np.ascontiguousarray(gw, dtype=np.float32)
                        elif _grid_is_empty(state.grid):
                            state.grid = np.ascontiguousarray(gw, dtype=np.float32)
                    elif not new_empty:
                        state.grid = ema * gw + (1.0 - ema) * state.grid
                    state.needs_reseg = bool(new_empty)
                    if not new_empty:
                        state.empty_cache_ver = None
                        state.empty_cache_t = None
                        state.front_cache = None
                    state.last_seg_t = now
                    state.last_seg_ms = seg_ms
                    state.seg_count += 1
                    state.seg_version += 1
                    self._note_seg_ms(seg_ms)
                    stride = 1 if new_empty else max(stride, 2)
                except Exception:
                    state.needs_reseg = True
                    stride = 1
                state.next_due = fi + stride
        return seg_ms, seg_n

    # -- per-frame entry
    def draw_frame(self, img, people, scale=1.0, now=None, stats=None, src_img=None, src_scale=None,
                   draw_hats=True, suit=False):
        """Draw recoloured clothes + hats for every person in `people`.

        `img` is the display-resolution frame (rendered in place).  `src_img` is
        the full-resolution source frame in the same orientation (main stream),
        and `src_scale` maps pose-frame keypoints to `src_img`; segmentation
        crops come from `src_img` when given, never from the 640x360 pose frame.

        `suit=True` uses each person's `suit_char` body-costume palette and
        enables the per-person ownership / foreground-occluder suit gates.
        """
        now = time.perf_counter() if now is None else float(now)
        if (self._noise_cache is None or self._noise_shape != img.shape
                or self._noise_t is None or now - self._noise_t > NOISE_CACHE_S
                or now < self._noise_t):
            self._noise_cache = _frame_noise(img)
            self._noise_t = now
            self._noise_shape = img.shape
        noise = self._noise_cache
        out = {"seg_ms": 0.0, "seg_n": 0, "recolor_ms": 0.0}
        self._people_hint = max(1, len(people))
        # other-person context for the suit ownership gate (same coordinate scale)
        other_ctx = None
        if suit and len(people) > 1:
            other_ctx = list(people)
        for person in people:
            cfg = suit_config(getattr(person, "suit_char", "santa")) if suit else None
            r = self.draw_recolor(img, person, scale=scale, now=now, noise=noise,
                                  src_img=src_img, src_scale=src_scale, draw_hats=draw_hats,
                                  suit_cfg=cfg, others=(other_ctx if suit else None))
            if r:
                out["seg_ms"] += r["seg_ms"]
                out["seg_n"] += r["seg_n"]
                out["recolor_ms"] += r["recolor_ms"]
        if stats is not None:
            stats.append(out)
        return out

    def draw_recolor(self, img, person, scale=1.0, now=None, noise=None,
                     src_img=None, src_scale=None, draw_hats=True, suit_cfg=None, others=None):
        sx, sy = _outfit._scales(scale)
        sx_s, sy_s = _outfit._scales(src_scale if src_scale is not None else scale)
        kp = np.asarray(person.keypoints, dtype=np.float32) * np.array([sx, sy], dtype=np.float32)
        sc = np.asarray(person.scores, dtype=np.float32)
        now = time.perf_counter() if now is None else float(now)
        st = getattr(person, "outfit_state", None)
        if not isinstance(st, _outfit._OutfitState):
            st = _outfit._OutfitState()
            person.outfit_state = st
        dt = _outfit.FIRST_DT if st.t_last is None else min(max(now - st.t_last, 0.0), 0.5)
        st.t_last = now

        obs = _outfit._extract_and_smooth(kp, sc, person, st, sx, sy, dt)
        async_ctx = bool(self.workers > 0 and suit_cfg is not None and self._prep_worker is not None)
        face = None
        protect = None
        if not async_ctx:
            raw_head = _outfit._head_info(kp, sc, person, sx, sy,
                                          body_up=st.params.get("body_up"),
                                          body_right=st.params.get("body_right"))
            face = _outfit._face_ellipse(kp, sc, raw_head,
                                         body_up=st.params.get("body_up"),
                                         body_right=st.params.get("body_right"))
            protect = _outfit._face_protect(img.shape, face)
        pose_gate = bool(st.params.get("pose_gate", False))
        conf_thr = _outfit.GATE_CONF if pose_gate else _outfit.SCORE_MIN
        face_conf = any(float(sc[i]) > conf_thr for i in range(min(5, len(sc))))
        head_sh_conf = (len(sc) > 6 and float(sc[5]) > conf_thr and float(sc[6]) > conf_thr)
        head_present = obs["head_present"] and (not pose_gate or face_conf or (st.head_fallback and head_sh_conf))
        alpha_head = _outfit._touch_part_gated(st.part("head"), head_present, now, dt, quick_fade=pose_gate)
        st.last_head_alpha = alpha_head

        state = getattr(person, "recolor_state", None)
        if not isinstance(state, RecolorState):
            state = RecolorState()
            state.seed = 1009 * int(getattr(person, "track_id", 0)) + 17
            state.seg_phase = int(getattr(person, "track_id", 0)) % SEG_FRAME_STRIDE
            state.track_id = int(getattr(person, "track_id", 0))
            person.recolor_state = state
        state.frame_idx += 1
        state.last_now = float(now)
        state.debug = {}
        state.hat_head = None
        state.suit_drawn = False
        state.suit_reason = "no_suit" if suit_cfg is None else "no_grid"
        state.suit_path = "no_suit" if suit_cfg is None else "no_grid"
        if state.last_seg_t is not None:
            state.mask_age_s = max(0.0, float(now) - float(state.last_seg_t))
        else:
            state.mask_age_s = 0.0
        if suit_cfg is not None:
            # headless / cropped-out person (no visible face keypoint inside the
            # frame): skip the body costume like the round-8 cropped-head rule
            try:
                W_i, H_i = img.shape[1], img.shape[0]
                vis_face = any(
                    i < len(sc) and i < len(kp) and float(sc[i]) > _outfit.SCORE_MIN
                    and 0.0 <= float(kp[i, 0]) < W_i and 0.0 <= float(kp[i, 1]) < H_i
                    for i in range(min(5, len(kp)))
                )
            except Exception:
                vis_face = True
            if not vis_face:
                state.suit_reason = "no_visible_face"
                state.suit_path = "no_visible_face"
                state.debug = {"suit_skip_reason": "no_visible_face"}
                state.last_draw_ms = 0.0
                note_suit_reason("no_visible_face")
                return {"seg_ms": 0.0, "seg_n": 0, "recolor_ms": 0.0}
        state.suit_mask_prob = 0.0
        state.front_reason = ""
        t_start = time.perf_counter()
        seg_ms = 0.0
        seg_n = 0

        self._accept_pending(state, now)
        if state.last_seg_t is not None:
            state.mask_age_s = max(0.0, float(now) - float(state.last_seg_t))
        frame = _torso_frame(st.params)
        if noise is None:
            noise = _frame_noise(img)
        bbox = _keypoint_bbox(kp, sc, person, sx, sy)
        if max(bbox[2] - bbox[0], bbox[3] - bbox[1]) < MIN_PERSON_SIZE:
            return {"seg_ms": 0.0, "seg_n": 0, "recolor_ms": 0.0}
        scene = None
        if not async_ctx:
            sc_ = state.scene_cache
            if (sc_ is not None and 0.0 <= now - sc_[0] <= SCENE_CACHE_S
                    and abs(sc_[2][0] - bbox[0]) + abs(sc_[2][1] - bbox[1])
                    + abs(sc_[2][2] - bbox[2]) + abs(sc_[2][3] - bbox[3]) < 0.05 * max(1.0, bbox[2] - bbox[0] + bbox[3] - bbox[1])):
                scene = sc_[1]
            else:
                scene = _person_scene(img, bbox, noise)
                state.scene_cache = (now, scene, bbox)
        H, W = img.shape[:2]

        def _ensure_face_protect():
            nonlocal face, protect
            if protect is None:
                rh = _outfit._head_info(kp, sc, person, sx, sy,
                                        body_up=st.params.get("body_up"),
                                        body_right=st.params.get("body_right"))
                face = _outfit._face_ellipse(kp, sc, rh,
                                             body_up=st.params.get("body_up"),
                                             body_right=st.params.get("body_right"))
                protect = _outfit._face_protect(img.shape, face)

        def _ensure_scene():
            nonlocal scene
            if scene is None:
                sc_ = state.scene_cache
                if (sc_ is not None and 0.0 <= now - sc_[0] <= SCENE_CACHE_S
                        and abs(sc_[2][0] - bbox[0]) + abs(sc_[2][1] - bbox[1])
                        + abs(sc_[2][2] - bbox[2]) + abs(sc_[2][3] - bbox[3]) < 0.05 * max(1.0, bbox[2] - bbox[0] + bbox[3] - bbox[1])):
                    scene = sc_[1]
                else:
                    scene = _person_scene(img, bbox, noise)
                    state.scene_cache = (now, scene, bbox)
            return scene

        if frame is not None:
            F = _grid_affine(frame["hip_mid"], frame["right_vec"], frame["up_vec"])
            seg_ms, seg_n = self.segment_person(
                state, person, frame, F, img, kp, sc, sx, sy, now,
                src_img=src_img, src_scale=src_scale)

            t_r0 = time.perf_counter()
            async_suit = bool(async_ctx)
            if state.grid is not None and async_suit:
                # live mascot/suit path: full suit mask/LUT/fur render runs on
                # the prep thread; the main thread draws the previous cached
                # layer (shifted by hip motion) until the new layer is ready.
                job = state.prep_job
                if job is not None and job.done:
                    self._apply_prep_result(state, job.result)
                    state.prep_job = None
                    job = None
                cached_ok = False
                if state.render_cache is not None:
                    cached_ok = self._try_recolor_cache(img, state, frame, kp, sc, scene,
                                                        ignore_version=True, relaxed=True)
                rc_ver = (int(state.render_cache.get("seg_version", -1))
                          if state.render_cache is not None else -1)
                # A failed/empty grid is not retried on the prep thread until a
                # new segmentation version arrives (needs_reseg asks the worker
                # for one immediately); this keeps the prep thread free for the
                # incoming good mask.
                fail_same = bool(state.empty_cache_ver == state.seg_version)
                if (state.prep_job is None and (not fail_same)
                        and ((not cached_ok) or rc_ver != int(state.seg_version))):
                    head0 = _outfit._head_from_state(st) if alpha_head > 0.0 else None
                    _ensure_face_protect()
                    _ensure_scene()
                    self._schedule_prep(state, person, img, kp, sc, protect, scene,
                                        frame, F, bbox, head0, suit_cfg, others,
                                        scale, src_img=src_img)
                if cached_ok:
                    state.suit_drawn = True
                    state.suit_path = "render_cache"
                else:
                    state.suit_drawn = False
                    if getattr(state, "prep_job", None) is not None:
                        if state.suit_reason in ("no_suit", "no_grid", ""):
                            state.suit_reason = "prep_pending"
                        state.suit_path = "prep_pending"
                    else:
                        if not state.suit_reason:
                            state.suit_reason = "no_clean_mask"
                        state.suit_path = state.suit_reason
            elif state.grid is not None:
                head0 = _outfit._head_from_state(st) if alpha_head > 0.0 else None
                _ensure_face_protect()
                _ensure_scene()
                self._render_clothes(img, state, kp, sc, protect, scene, frame, F, bbox,
                                     hat_fallback=head0, src_img=src_img, suit_cfg=suit_cfg,
                                     others=others, person=person, scale=scale)
            else:
                state.suit_drawn = False
                state.suit_reason = "no_grid"
                state.suit_path = "no_grid"
            recolor_ms = (time.perf_counter() - t_r0) * 1000.0
        else:
            state.suit_drawn = False
            state.suit_reason = "no_grid"
            state.suit_path = "no_grid"
            recolor_ms = 0.0
        state.last_draw_ms = float(recolor_ms)
        if suit_cfg is not None:
            note_suit_reason(state.suit_reason)

        # hat last, on top of the HAIR region (never the ear)
        head = state.hat_head
        if head is None and alpha_head > 0.0:
            head = _outfit._head_from_state(st)
        hat_drawn = False
        if draw_hats and head is not None and alpha_head > 0.0:
            _ensure_face_protect()
            if scene is None:
                _ensure_scene()
            face_sig = None
            if face is not None:
                face_sig = tuple(round(float(v), 1) for v in face)
            hat_mask_info = _draw_hat_recolor(img, head, state.seed + 3, protect, alpha_head, scene,
                                              state=state, face_sig=face_sig)
            hat_drawn = hat_mask_info is not None
            if isinstance(state.debug, dict) and hat_mask_info is not None:
                state.debug["hat_mask"] = hat_mask_info
        if isinstance(state.debug, dict):
            state.debug["hat_drawn"] = hat_drawn
            state.debug["hat_pos"] = list(head) if head is not None else None
        return {"seg_ms": seg_ms, "seg_n": seg_n, "recolor_ms": recolor_ms}

    # ------------------------------------------------------------------ clothes
    def _front_mask(self, img, state, frame, F, kp, sc, protect, rx0, ry0, rw, rh, src_img,
                    suit_cfg=None, others=None, person=None, scale=1.0):
        """Warp the canonical probability grid into the ROI, refine with a
        guided filter, and build the cleaned torso-attached garment mask.

        The heavy front end (grid warp, guided filter, body polygon, connected
        component, collar fill) only runs when a new segmentation grid arrived
        or the ROI moved too far; on frames in between the last cleaned masks
        are warped by the keypoint/ROI translation (mask reuse)."""
        H, W = img.shape[:2]
        sw = float(frame["sw"])
        hip_mid = frame["hip_mid"]
        right_vec = frame["right_vec"]
        up_n = frame["up_n"]
        sh_mid = frame["sh_mid"]
        right_n = frame.get("right_n")
        if right_n is None:
            right_n = _unit(right_vec)
        if right_n is None:
            right_n = np.array([1.0, 0.0], dtype=np.float64)
        pose_gate = bool(frame.get("pose_gate", False))
        non_upright = bool(frame.get("non_upright", False))
        prot_roi = np.ones((rh, rw), dtype=np.float32)
        if protect is not None:
            pmask, mx0, my0 = protect
            pmh, pmw = pmask.shape
            ax1, ay1 = max(rx0, mx0), max(ry0, my0)
            ax2, ay2 = min(rx0 + rw, mx0 + pmw), min(ry0 + rh, my0 + pmh)
            if ax2 > ax1 and ay2 > ay1:
                prot_roi[ay1 - ry0:ay2 - ry0, ax1 - rx0:ax2 - rx0] = (
                    pmask[ay1 - my0:ay2 - my0, ax1 - mx0:ax2 - mx0].astype(np.float32) * (1.0 / 255.0))
        fc = state.front_cache
        if (fc is not None and fc["ver"] == state.seg_version
                and fc["pose_gate"] == pose_gate and fc["non_upright"] == non_upright
                and abs(fc["sw"] - sw) <= 0.10 * max(sw, 1.0)):
            anchor = (float(hip_mid[0]) - rx0, float(hip_mid[1]) - ry0)
            if fc.get("anchor") is None:
                fc["anchor"] = anchor
            d_ax = anchor[0] - fc["anchor"][0]
            d_ay = anchor[1] - fc["anchor"][1]
            lim = max(10, int(round(0.16 * sw)))
            if abs(d_ax) <= lim and abs(d_ay) <= lim:
                if (abs(d_ax) < 0.25 and abs(d_ay) < 0.25 and rx0 == fc["rx0"]
                        and ry0 == fc["ry0"] and fc["skin"].shape == (rh, rw)):
                    state.suit_mask_prob = float(fc.get("mask_prob", 1.0))
                    return {"skin": fc["skin"], "hair": None, "face": None,
                            "clean": fc.get("clean_b"), "collar_added": fc["collar_added"],
                            "shirtless": bool(fc.get("shirtless", False)),
                            "pose_gate": pose_gate, "non_upright": non_upright,
                            "prot_roi": prot_roi, "hair_xy": fc["hair_xy"], "face_xy": fc["face_xy"]}
                M = np.float32([[1.0, 0.0, d_ax], [0.0, 1.0, d_ay]])
                skin_p = cv2.warpAffine(fc["skin"], M, (rw, rh), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                clean_u8 = cv2.warpAffine(fc["clean"], M, (rw, rh), flags=cv2.INTER_NEAREST,
                                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                clean = clean_u8.astype(bool)
                if int(clean.sum()) >= 20:
                    off = np.array([d_ax, d_ay], dtype=np.float32)
                    hair_xy = None if fc["hair_xy"] is None else fc["hair_xy"] + off
                    face_xy = None if fc["face_xy"] is None else fc["face_xy"] + off
                    state.suit_mask_prob = float(fc.get("mask_prob", 1.0))
                    return {"skin": skin_p, "hair": None, "face": None, "clean": clean,
                            "shirtless": bool(fc.get("shirtless", False)),
                            "collar_added": fc["collar_added"], "pose_gate": pose_gate,
                            "non_upright": non_upright, "prot_roi": prot_roi,
                            "hair_xy": hair_xy, "face_xy": face_xy}

        F_roi = F.copy()
        F_roi[:, 2] -= np.array([rx0, ry0], dtype=np.float64)
        probs = cv2.warpAffine(
            state.grid, F_roi, (rw, rh),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        clothes_p = probs[..., 0]
        clothes_raw = clothes_p.copy()   # pre-guided raw model probability (suit spill guard)
        skin_p = probs[..., 2]
        skin_raw = skin_p.copy()         # raw skin probability before guided smoothing
        others_p = probs[..., 1] if probs.shape[2] > 1 else np.zeros_like(clothes_p)
        hair_p = probs[..., 3] if probs.shape[2] > 3 else np.zeros_like(clothes_p)
        face_p = probs[..., 4] if probs.shape[2] > 4 else np.zeros_like(clothes_p)

        # Guided-filter the warped class probabilities with the real image crop
        # from the FULL-resolution source frame as guide, so mask edges follow
        # the shirt boundary instead of the 256-grid interpolation steps.
        try:
            if src_img is not None and src_img is not img:
                src_h, src_w = src_img.shape[:2]
                rxs = src_w / max(1.0, float(W))
                rys = src_h / max(1.0, float(H))
                sx0 = max(0, int(math.floor(rx0 * rxs)))
                sy0 = max(0, int(math.floor(ry0 * rys)))
                sx1 = min(src_w, int(math.ceil((rx0 + rw) * rxs)))
                sy1 = min(src_h, int(math.ceil((ry0 + rh) * rys)))
                if sx1 - sx0 >= 2 and sy1 - sy0 >= 2:
                    g_roi = src_img[sy0:sy1, sx0:sx1]
                    if g_roi.shape[1] != rw or g_roi.shape[0] != rh:
                        interp = cv2.INTER_AREA if (sx1 - sx0) > rw else cv2.INTER_LINEAR
                        g_roi = cv2.resize(g_roi, (rw, rh), interpolation=interp)
                    guide = cv2.cvtColor(g_roi, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
                else:
                    guide = cv2.cvtColor(img[ry0:ry0 + rh, rx0:rx0 + rw], cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
            else:
                guide = cv2.cvtColor(img[ry0:ry0 + rh, rx0:rx0 + rw], cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
            clothes_p = _guided_filter_prob(guide, clothes_p.astype(np.float32),
                                            MASK_GUIDE_RADIUS, MASK_GUIDE_EPS)
            skin_p = _guided_filter_prob(guide, skin_p.astype(np.float32),
                                         MASK_GUIDE_RADIUS, MASK_GUIDE_EPS)
        except Exception:
            pass

        # ---- shirtless torso: bare chest/abdomen inside the torso quad with no
        # clothes at all gets a costume top built from the segmenter body-skin
        # channel (hands/face stay blocked by the torso polygon + face protect)
        shirtless = False
        torso_sh = None
        if suit_cfg is not None:
            try:
                body_p = probs[..., 5].astype(np.float32) if probs.shape[2] > 5 else skin_p
                xs_s = np.arange(rw, dtype=np.float32)[None, :] + rx0 + 0.5
                ys_s = np.arange(rh, dtype=np.float32)[:, None] + ry0 + 0.5
                rn_s = right_n
                hip_w_s = float(frame.get("hip_w", 0.85 * sw))
                upv_s = np.asarray(up_n, dtype=np.float64)
                hipd_s = frame.get("hip_dir", rn_s)
                hipd_s = np.asarray(hipd_s, dtype=np.float64)
                q = np.array([
                    sh_mid + rn_s * (0.44 * sw),
                    sh_mid - rn_s * (0.44 * sw),
                    hip_mid - hipd_s * (0.50 * hip_w_s * 2.0 * 0.92),
                    hip_mid + hipd_s * (0.50 * hip_w_s * 2.0 * 0.92),
                ], dtype=np.float64) - np.array([rx0, ry0], dtype=np.float64)
                t_u8 = np.zeros((rh, rw), dtype=np.uint8)
                cv2.fillPoly(t_u8, [np.round(q).astype(np.int32)], 255)
                torso = t_u8 > 0
                n_t = int(torso.sum())
                if n_t > 200:
                    cl_frac = float(((clothes_p > 0.45) & torso).sum()) / float(n_t)
                    sk_m = torso & (body_p > 0.42) & (prot_roi > 0.5) & (face_p < 0.25)
                    sk_frac = float(sk_m.sum()) / float(n_t)
                    force_sh = bool(getattr(person, "force_shirtless", False))
                    if force_sh:
                        shirtless = True
                        torso_sh = (torso & (prot_roi > 0.5) & (face_p < 0.25) & (hair_p < 0.6)
                                    & (clothes_p > 0.35))
                    elif cl_frac < 0.12 and sk_frac > 0.30:
                        shirtless = True
                        torso_sh = sk_m & (hair_p < 0.5) & (others_p < 0.5)
            except Exception as _ex_sh:
                shirtless = False
                torso_sh = None
                try:
                    state._shirtless_err = repr(_ex_sh)
                except Exception:
                    pass
        clothes_thr = SUIT_CLOTHES_THR if suit_cfg is not None else CLOTHES_THR
        binary = (clothes_p > clothes_thr) & (skin_p < SKIN_BLOCK)
        if suit_cfg is not None:
            # guide filter can leak clothes probability across a dark blurred
            # garment edge; intersect with the raw model mask threshold so no
            # suit pixels land on background / held objects
            binary = binary & (clothes_raw > 0.30)
        if shirtless and torso_sh is not None:
            binary = torso_sh.copy()
        k = max(3, min(9, int(round(MORPH_FRAC * sw)) | 1))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m8 = binary.astype(np.uint8)
        m8 = cv2.morphologyEx(m8, cv2.MORPH_OPEN, kernel)
        m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, kernel)
        # Round 9: suits must leave held objects (jars/phones/cups) and hands
        # untouched, but the round-8 0.04 thresholds wiped dark/noisy night
        # garments where the segmenter leaked faint others/skin probabilities.
        # Block only confident object/skin pixels (1 px safety margin).
        suit_block = None
        if suit_cfg is not None and not shirtless:
            suit_block = (others_p > SUIT_OTHERS_BLOCK_R9) | (skin_p > SUIT_SKIN_BLOCK_R9) | (skin_raw > SUIT_RAW_SKIN_BLOCK_R9)
            # 1 px safety margin around hands/held objects/others
            suit_block = cv2.dilate(suit_block.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            m8 = m8 & (~suit_block).astype(np.uint8)
            # closing can fill a few low-confidence background/held-object pixels
            m8 = m8 & (clothes_p > 0.20).astype(np.uint8)
        if shirtless:
            m8 = (m8 > 0).astype(np.uint8)

        kp_roi = np.asarray(kp, dtype=np.float64) - np.array([rx0, ry0], dtype=np.float64)

        # ---- body polygon from confident keypoints, dilated; remove mask pieces
        # outside it, then keep the single connected garment attached to torso.
        conf_thr = _outfit.GATE_CONF if pose_gate else _outfit.SCORE_MIN
        good_idx = [i for i in range(min(17, len(sc))) if float(sc[i]) > conf_thr]
        body_u8 = np.zeros((rh, rw), dtype=np.uint8)
        if len(good_idx) >= 3:
            bpts = np.round(kp_roi[good_idx]).astype(np.int32)
            hull = cv2.convexHull(bpts).reshape(-1, 2)
            cv2.fillPoly(body_u8, [hull], 255)
            dil_frac = SUIT_BODY_POLY_DILATE_FRAC if suit_cfg is not None else BODY_POLY_DILATE_FRAC
            r_d = max(2, int(round(dil_frac * sw)))
            body_u8 = cv2.dilate(body_u8, cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * r_d + 1, 2 * r_d + 1)))
        elif len(good_idx) == 2:
            p0, p1 = np.round(kp_roi[good_idx]).astype(np.int32)
            cv2.line(body_u8, tuple(p0), tuple(p1), 255, max(4, int(round(sw))))
        elif len(good_idx) == 1:
            p0 = np.round(kp_roi[good_idx[0]]).astype(np.int32)
            cv2.circle(body_u8, tuple(p0), max(4, int(round(sw))), 255, -1)
        else:
            body_u8[:] = 255
        if suit_cfg is None:
            # classic recolour keeps the tight keypoint-hull prune; suits keep
            # the full model clothes component (a convex hull can cut a loose
            # coat sleeve along a straight artificial edge)
            m8 = m8 & (body_u8 > 0).astype(np.uint8)

        n_lab, labels = cv2.connectedComponents(m8, connectivity=8)
        counts = np.bincount(labels.ravel())
        if len(counts) <= 1:
            state.front_reason = "no_clean_mask"
            state.last_front_px = 0
            return None
        counts[0] = 0
        torso_pts = []
        for idx in (5, 6, 11, 12):
            if idx < len(sc) and float(sc[idx]) > conf_thr:
                torso_pts.append(kp_roi[idx])
        torso_pts.append(sh_mid - np.array([rx0, ry0], dtype=np.float64))
        torso_pts.append(hip_mid - np.array([rx0, ry0], dtype=np.float64))
        torso_pts.append(0.5 * (sh_mid + hip_mid) - np.array([rx0, ry0], dtype=np.float64))
        r_att = max(2, int(round(0.05 * sw)))
        hits = np.zeros(n_lab, dtype=bool)
        for pt in torso_pts:
            ix, iy = int(round(float(pt[0]))), int(round(float(pt[1])))
            x0w, x1w = max(0, ix - r_att), min(rw, ix + r_att + 1)
            y0w, y1w = max(0, iy - r_att), min(rh, iy + r_att + 1)
            if x1w > x0w and y1w > y0w:
                labs = labels[y0w:y1w, x0w:x1w]
                labs = labs[labs > 0]
                if labs.size:
                    hits[np.unique(labs)] = True
        cand_labs = np.nonzero(hits)[0]
        if cand_labs.size:
            best_lab = int(cand_labs[int(np.argmax(counts[cand_labs]))])
        else:
            best_lab = int(np.argmax(counts))
        clean = (labels == best_lab) if shirtless else ((labels == best_lab) & (skin_p < SKIN_BLOCK))
        if int(clean.sum()) < 20:
            state.front_reason = "mask_tiny"
            state.last_front_px = int(clean.sum())
            return None

        # ---- collar/neck inclusion: dark garment pixels the segmenter calls
        # hair/others next to the neck, inside the torso polygon, matching the
        # garment colour (LAB distance) and never face/skin.
        collar_added = 0
        try:
            if shirtless:
                raise ValueError
            sv_pts = []
            for idx, fallback_off in ((5, 0.5), (6, -0.5)):
                if idx < len(sc) and float(sc[idx]) > _outfit.SCORE_MIN:
                    sv_pts.append(kp_roi[idx])
                else:
                    sv_pts.append(sh_mid - np.array([rx0, ry0], dtype=np.float64) +
                                  right_n * (fallback_off * sw))
            hv_pts = []
            hip_w_cur = float(frame.get("hip_w", 0.85 * sw))
            hip_dir_cur = frame.get("hip_dir", right_n)
            for idx, fallback_off in ((11, 0.5), (12, -0.5)):
                if idx < len(sc) and float(sc[idx]) > _outfit.SCORE_MIN:
                    hv_pts.append(kp_roi[idx])
                else:
                    hv_pts.append(hip_mid - np.array([rx0, ry0], dtype=np.float64) +
                                  hip_dir_cur * (fallback_off * hip_w_cur))
            neck_h = max(0.25 * sw, COLLAR_ZONE_FRAC * sw)
            sh_roi = sh_mid - np.array([rx0, ry0], dtype=np.float64)
            torso_poly = np.array([
                sv_pts[0], sv_pts[1], hv_pts[1], hv_pts[0],
                sh_roi + up_n * neck_h + right_n * (0.35 * sw),
                sh_roi + up_n * neck_h - right_n * (0.35 * sw),
            ], dtype=np.float64)
            torso_u8 = np.zeros((rh, rw), dtype=np.uint8)
            cv2.fillPoly(torso_u8, [np.round(cv2.convexHull(torso_poly.astype(np.float32))).astype(np.int32)], 255)
            cand_zone = ((torso_u8 > 0) & (body_u8 > 0) & (~clean)
                         & (skin_p < min(SKIN_BLOCK, 0.32)) & (prot_roi > 0.5) & (face_p < 0.25))
            if suit_cfg is not None:
                cand_zone &= (~suit_block)
                # never fill suit pixels where the raw segmenter sees only
                # background / another object (prevents blur-colour neck spill)
                cand_zone &= (clothes_raw > 0.25)
            if cand_zone.any():
                cy_i, cx_i = np.nonzero(cand_zone)
                # colour of the upper garment (decimated pixel sample -> tiny LAB call)
                cu_i, cx_u = np.nonzero(clean)
                if len(cx_u):
                    vv = ((cx_u + rx0 + 0.5 - float(sh_mid[0])) * float(up_n[0])
                          + (cu_i + ry0 + 0.5 - float(sh_mid[1])) * float(up_n[1]))
                    up_sel = vv >= -0.25 * sw
                    if int(up_sel.sum()) >= 20:
                        cu_i, cx_u = cu_i[up_sel], cx_u[up_sel]
                stp = max(1, len(cx_u) // 4000)
                if len(cx_u) < 8:
                    raise ValueError
                pix = np.ascontiguousarray(img[ry0 + cu_i[::stp], rx0 + cx_u[::stp]])
                lab_s = cv2.cvtColor(pix.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
                med_L = float(np.median(lab_s[:, 0] * (100.0 / 255.0)))
                med_a = float(np.median(lab_s[:, 1] - 128.0))
                med_b = float(np.median(lab_s[:, 2] - 128.0))
                # work only on the candidate bounding box (+ blur context)
                pad_c = 6
                py0 = max(0, int(cy_i.min()) - pad_c)
                py1 = min(rh, int(cy_i.max()) + pad_c + 1)
                px0 = max(0, int(cx_i.min()) - pad_c)
                px1 = min(rw, int(cx_i.max()) + pad_c + 1)
                cw_, ch_ = px1 - px0, py1 - py0
                sub_bgr = np.ascontiguousarray(img[ry0 + py0:ry0 + py1, rx0 + px0:rx0 + px1])
                lab_roi = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
                Lr = lab_roi[..., 0] * (100.0 / 255.0)
                ar = lab_roi[..., 1] - 128.0
                br = lab_roi[..., 2] - 128.0
                Lr_s = cv2.GaussianBlur(Lr, (0, 0), 1.4)
                ar_s = cv2.GaussianBlur(ar, (0, 0), 1.4)
                br_s = cv2.GaussianBlur(br, (0, 0), 1.4)
                dist = np.sqrt((Lr_s - med_L) ** 2 + (ar_s - med_a) ** 2 + (br_s - med_b) ** 2)
                xs_c = (np.arange(px0, px1, dtype=np.float32) + rx0 + 0.5)[None, :]
                ys_c = (np.arange(py0, py1, dtype=np.float32) + ry0 + 0.5)[:, None]
                v_c = (xs_c - float(sh_mid[0])) * float(up_n[0]) + (ys_c - float(sh_mid[1])) * float(up_n[1])
                u_c = (xs_c - float(sh_mid[0])) * float(right_n[0]) + (ys_c - float(sh_mid[1])) * float(right_n[1])
                u_lim = 0.38 if suit_cfg is not None else 0.62
                near_neck = ((v_c >= -0.08 * sw) & (v_c <= neck_h + 0.06 * sw)
                             & (np.abs(u_c) <= u_lim * sw))
                if suit_cfg is not None:
                    # suits fill only neck/collar gaps with a tight colour
                    # match; hair/background/held objects must never be pulled in
                    fill_zone = near_neck
                    fill_thr = min(TORSO_FILL_COLOR_THR, 15.0)
                else:
                    fill_zone = near_neck | (dist < TORSO_FILL_COLOR_THR)
                    fill_thr = TORSO_FILL_COLOR_THR
                cand_c = cand_zone[py0:py1, px0:px1] & fill_zone & (dist < fill_thr)
                if cand_c.any():
                    combined = clean.copy()
                    combined[py0:py1, px0:px1] |= cand_c
                    n2, lab2 = cv2.connectedComponents(combined.astype(np.uint8), connectivity=8)
                    orig_labs = np.unique(lab2[clean])
                    keep_lut = np.zeros(n2, dtype=bool)
                    keep_lut[orig_labs] = True
                    new_clean = combined & keep_lut[lab2]
                    collar_added = int((new_clean & ~clean).sum())
                    clean = new_clean
        except Exception:
            collar_added = 0

        # ---- round-8 garment-edge growth for suits: cover narrow dark sleeve /
        # garment edge slivers the segmenter classified just outside clothes,
        # only within a few px of the mask, inside the body polygon, with a
        # colour matching the garment fabric and never into skin/objects/hair.
        if suit_cfg is not None and not shirtless:
            try:
                cu_i, cx_u = np.nonzero(clean)
                if len(cx_u) >= 20:
                    stp_c = max(1, len(cx_u) // 3000)
                    pix_c = img[ry0 + cu_i[::stp_c], rx0 + cx_u[::stp_c]]
                    lab_roi_c = cv2.cvtColor(np.ascontiguousarray(img[ry0:ry0 + rh, rx0:rx0 + rw]),
                                             cv2.COLOR_BGR2LAB).astype(np.float32)
                    lab_med = cv2.cvtColor(np.ascontiguousarray(pix_c).reshape(-1, 1, 3),
                                           cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
                    med_Lc, med_ac, med_bc = [float(np.median(lab_med[:, k])) for k in range(3)]
                    # smooth LAB once (only in the candidate bbox around clean)
                    ys_c, xs_c = np.nonzero(clean)
                    pad_g = max(4, int(round(0.03 * sw)))
                    gy0, gy1 = max(0, int(ys_c.min()) - pad_g), min(rh, int(ys_c.max()) + pad_g + 1)
                    gx0, gx1 = max(0, int(xs_c.min()) - pad_g), min(rw, int(xs_c.max()) + pad_g + 1)
                    sub_lab = lab_roi_c[gy0:gy1, gx0:gx1]
                    sub_L = cv2.GaussianBlur(sub_lab[..., 0], (0, 0), 1.1)
                    sub_a = cv2.GaussianBlur(sub_lab[..., 1] - 128.0, (0, 0), 1.1)
                    sub_b = cv2.GaussianBlur(sub_lab[..., 2] - 128.0, (0, 0), 1.1)
                    d_lab = np.sqrt((sub_L - med_Lc) ** 2 + (sub_a - (med_ac - 128.0)) ** 2 +
                                    (sub_b - (med_bc - 128.0)) ** 2)
                    rad_g = int(max(2, min(10, int(round(0.050 * sw)))))
                    clean_u8 = clean.astype(np.uint8)
                    dist_c = cv2.distanceTransform(1 - clean_u8, cv2.DIST_L2, 3)
                    sub_clean = clean[gy0:gy1, gx0:gx1]
                    sub_cand = ((~sub_clean) & (body_u8[gy0:gy1, gx0:gx1] > 0)
                                & (dist_c[gy0:gy1, gx0:gx1] <= float(rad_g))
                                & (d_lab <= 18.0)
                                & (skin_p[gy0:gy1, gx0:gx1] < 0.06)
                                & (skin_raw[gy0:gy1, gx0:gx1] < SUIT_RAW_SKIN_BLOCK_R9)
                                & (face_p[gy0:gy1, gx0:gx1] < 0.25)
                                & (prot_roi[gy0:gy1, gx0:gx1] > 0.5)
                                & (others_p[gy0:gy1, gx0:gx1] < 0.08)
                                & (clothes_p[gy0:gy1, gx0:gx1] > 0.15)
                                & (clothes_raw[gy0:gy1, gx0:gx1] > 0.30)
                                & (hair_p[gy0:gy1, gx0:gx1] < 0.35))
                    if suit_block is not None:
                        sub_cand &= ~suit_block[gy0:gy1, gx0:gx1]
                    if bool(sub_cand.any()):
                        comb = clean.copy()
                        comb[gy0:gy1, gx0:gx1] |= sub_cand
                        n_g, lab_g = cv2.connectedComponents(comb.astype(np.uint8), connectivity=8)
                        keep_l = np.zeros(n_g, dtype=bool)
                        keep_l[np.unique(lab_g[clean])] = True
                        new_clean = comb & keep_l[lab_g]
                        clean = new_clean
            except Exception:
                pass

        # ---- round-7 suit gates: one person's suit stays inside that person's
        # own clothes (nearest-body ownership across people, and a foreground
        # desk/counter edge cuts a suit that would otherwise spill below it).
        if suit_cfg is not None:
            try:
                xs_g = (np.arange(rw, dtype=np.float64) + rx0 + 0.5)[None, :]
                ys_g = (np.arange(rh, dtype=np.float64) + ry0 + 0.5)[:, None]
                if others:
                    ogeo = _other_people_geometry(others, scale, person)
                    if ogeo:
                        clean = _suit_ownership_filter(clean, xs_g, ys_g, frame, ogeo, sw)
                if int(clean.sum()) >= 20:
                    cut = _foreground_occluder_row(img, clean, rx0, ry0, rw, rh, sw)
                    if cut is not None:
                        clean[cut + 2:, :] = False
            except Exception:
                pass

        if pose_gate and not shirtless:
            xs_r = (np.arange(rw, dtype=np.float32) + rx0 + 0.5)[None, :]
            ys_r = (np.arange(rh, dtype=np.float32) + ry0 + 0.5)[:, None]
            s_hip_grid = ((xs_r - float(hip_mid[0])) * float(up_n[0])
                          + (ys_r - float(hip_mid[1])) * float(up_n[1]))
            clean_upper = clean & (s_hip_grid >= -0.12 * sw)
            if int(clean_upper.sum()) >= 20:
                clean = clean_upper

        # Silhouette-pixel gate: no clothes pieces for partial detections.
        up_len_g = float(frame.get("up_len", float(np.hypot(*frame.get("up_vec", (0.0, 1.0))))))
        if suit_cfg is not None:
            # remember the clean-mask quality of the suit mask for counters
            state.last_front_px = int(clean.sum())
            if shirtless:
                state.suit_mask_prob = 1.0
            else:
                try:
                    mp_vals = clothes_p[clean]
                    state.suit_mask_prob = float(mp_vals.mean()) if mp_vals.size else 0.0
                except Exception:
                    state.suit_mask_prob = 0.0
            try:
                if state.last_front_px > 0:
                    cs_gray = cv2.cvtColor(np.ascontiguousarray(img[ry0:ry0 + rh, rx0:rx0 + rw]),
                                           cv2.COLOR_BGR2GRAY)
                    state.last_front_mean_L = float(_grey_L100_table()[cs_gray[clean][::2]].mean())
            except Exception:
                pass
        sil_ratio = SIL_MIN_RATIO
        dark_readable = False
        clean_px_g = int(clean.sum())
        mean_L_g = float(getattr(state, "last_front_mean_L", 0.0) or 0.0)
        if suit_cfg is not None:
            # confident partial garments (seated/profile/back, high mean clothes
            # probability) are legitimate suits even when only part is visible;
            # low-confidence stray blobs keep the round-6 0.40 gate
            if float(getattr(state, "suit_mask_prob", 0.0)) >= 0.50:
                sil_ratio = min(sil_ratio, 0.22)
            # Round 10: a very dark but real garment (black shirt at night,
            # mask mean L 4-6 with >=1200 px, readable confidence) is still a
            # garment: lower the area gate for readable dark masks only.
            dark_readable = bool(mean_L_g < 12.0 and clean_px_g >= 600
                                 and float(getattr(state, "suit_mask_prob", 0.0)) >= 0.35)
            if dark_readable:
                sil_ratio = min(sil_ratio, 0.06)
        sil_min = max(MIN_SIL_PX, int(round(sil_ratio * sw * max(up_len_g, 1.0))))
        if dark_readable:
            sil_min = min(sil_min, 450)
        if clean_px_g < sil_min:
            state.front_reason = "sil_gate"
            state.last_front_px = clean_px_g
            return None
        state.front_reason = ""

        # round-9: if the suit mask contour has a long straight low-gradient
        # segment (e.g. a mask edge cut along a blurred garment side), pick a
        # small local boundary adjustment (1 px erode/dilate variants limited
        # to allowed clothes pixels) that places the contour on a real edge.
        if suit_cfg is not None and (not shirtless) and int(clean.sum()) > 60 and frame is not None:
            try:
                torso_g = max(float(frame.get("up_len", 1.0)), 1.0)
                roi_gray = cv2.cvtColor(np.ascontiguousarray(img[ry0:ry0 + rh, rx0:rx0 + rw]),
                                        cv2.COLOR_BGR2GRAY)
                gx_ = cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3)
                gy_ = cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3)
                grad_roi = np.hypot(gx_, gy_)
                base_pred = clean & (skin_p <= SUIT_SKIN_BLOCK_R9 + 0.005) & (prot_roi > 0.5) & (face_p < 0.25)
                try:
                    _L_g = _grey_L100_table()
                    _sel_cl = roi_gray[clean]
                    clean_L_g = float(_L_g[_sel_cl[::2]].mean()) if _sel_cl.size >= 8 else 16.0
                except Exception:
                    clean_L_g = 16.0
                grad_thr_eff = _dark_grad_thr(clean_L_g, 11.0)
                # Keep the original fixed-threshold contour fit for ordinary
                # garments (round-9 straight gate); very dark readable masks
                # fall back to the adaptive threshold only if no fixed-threshold
                # contour can be found.
                bad0 = _straight_bad_mask(base_pred, grad_roi, rx0, ry0, torso_g, W, H)
                if bad0 > 0:
                    allowed_add = ((clothes_p > 0.20) & (clothes_raw > 0.25)
                                   & (skin_p < SUIT_SKIN_BLOCK_R9 + 0.01)
                                   & (skin_raw < SUIT_RAW_SKIN_BLOCK_R9)
                                   & (others_p < SUIT_OTHERS_BLOCK_R9 + 0.02)
                                   & (face_p < 0.25) & (prot_roi > 0.5))
                    if suit_block is not None:
                        allowed_add &= ~suit_block
                    c_u8 = clean.astype(np.uint8)
                    k3 = np.ones((3, 3), np.uint8)
                    cands = [("base", clean)]
                    cands.append(("erode3", cv2.erode(c_u8, k3, iterations=1) > 0))
                    for nm, ker in (("dH", np.ones((1, 3), np.uint8)),
                                    ("dV", np.ones((3, 1), np.uint8)),
                                    ("d3", k3)):
                        cd = cv2.dilate(c_u8, ker, iterations=1) > 0
                        cd = (cd & allowed_add) | clean
                        cands.append((nm, cd))
                    cd2 = cv2.dilate(c_u8, k3, iterations=2) > 0
                    cd2 = (cd2 & allowed_add) | clean
                    cands.append(("d2", cd2))
                    cands.append(("erode2", cv2.erode(c_u8, k3, iterations=2) > 0))
                    for sdx, sdy in ((0, 1), (0, -1), (1, 0), (-1, 0),
                                     (0, 2), (0, -2), (2, 0), (-2, 0)):
                        Msh = np.float32([[1.0, 0.0, float(sdx)], [0.0, 1.0, float(sdy)]])
                        cs = cv2.warpAffine(c_u8, Msh, (rw, rh), flags=cv2.INTER_NEAREST) > 0
                        cs = (cs & allowed_add) | (clean & cs)
                        cands.append((f"s{sdx}_{sdy}", cs))
                    best_m = clean
                    best_bad = bad0
                    cand_preds = []
                    for nm, cm_ in cands[1:]:
                        if int(cm_.sum()) < max(20, int(0.5 * int(clean.sum()))):
                            continue
                        # keep only components attached to the original clean mask
                        nb, lb = cv2.connectedComponents(cm_.astype(np.uint8), connectivity=8)
                        if nb <= 1:
                            continue
                        keep_l = np.unique(lb[clean])
                        cm_a = cm_ & np.isin(lb, keep_l)
                        # predict the final changed mask (skin/face-protect gates)
                        cm_pred = cm_a & (skin_p <= SUIT_SKIN_BLOCK_R9 + 0.005) & (prot_roi > 0.5) & (face_p < 0.25)
                        cand_preds.append((cm_a, cm_pred))
                        b = _straight_bad_mask(cm_pred, grad_roi, rx0, ry0, torso_g, W, H)
                        if b < best_bad:
                            best_bad = b
                            best_m = cm_a
                            if b == 0:
                                break
                    if best_bad > 0:
                        # contour cannot reach the fixed 11-level threshold: for
                        # very dark readable garments search the same candidates
                        # with the dark-adapted threshold and accept only if the
                        # final contour follows real dark edges (no slab).
                        if grad_thr_eff >= 10.5:
                            state.front_reason = "straight_unreadable"
                            state.last_front_px = int(clean.sum())
                            return None
                        best_ad = _straight_bad_mask(base_pred, grad_roi, rx0, ry0, torso_g, W, H,
                                                     grad_thr=grad_thr_eff)
                        best_m_ad = clean
                        for cm_a, cm_pred in cand_preds:
                            ba = _straight_bad_mask(cm_pred, grad_roi, rx0, ry0, torso_g, W, H,
                                                    grad_thr=grad_thr_eff)
                            if ba < best_ad:
                                best_ad = ba
                                best_m_ad = cm_a
                                if ba == 0:
                                    break
                        if best_ad > 0:
                            state.front_reason = "straight_unreadable"
                            state.last_front_px = int(clean.sum())
                            return None
                        best_m = best_m_ad
                    clean = best_m
            except Exception:
                pass

        hy_i, hx_i = np.nonzero(hair_p > 0.45)
        hair_xy = None
        if len(hx_i):
            hair_xy = np.stack([hx_i.astype(np.float32) + (rx0 + 0.5),
                                hy_i.astype(np.float32) + (ry0 + 0.5)], axis=1)
        fy_i, fx_i = np.nonzero(face_p > 0.45)
        face_xy = None
        if len(fx_i):
            face_xy = np.stack([fx_i.astype(np.float32) + (rx0 + 0.5),
                                fy_i.astype(np.float32) + (ry0 + 0.5)], axis=1)
        state.front_cache = {
            "ver": state.seg_version, "rx0": rx0, "ry0": ry0, "sw": sw,
            "pose_gate": pose_gate, "non_upright": non_upright,
            "skin": skin_p.astype(np.float32), "clean": clean.astype(np.uint8),
            "clean_b": clean.astype(bool), "shirtless": bool(shirtless),
            "hair_xy": hair_xy, "face_xy": face_xy,
            "collar_added": collar_added,
            "mask_prob": float(state.suit_mask_prob),
            "anchor": (float(hip_mid[0]) - rx0, float(hip_mid[1]) - ry0),
        }
        return {"skin": skin_p, "hair": hair_p, "face": face_p, "clean": clean,
                "shirtless": bool(shirtless),
                "collar_added": collar_added, "pose_gate": pose_gate,
                "non_upright": non_upright, "prot_roi": prot_roi,
                "hair_xy": hair_xy, "face_xy": face_xy}

    @staticmethod
    def _scene_sig(scene):
        return (round(float(scene.get("bright", 1.0)), 2),
                round(float(scene.get("L_p97", 0.0)), 0),
                round(float(scene.get("noise", 0.0)), 1),
                round(float(scene.get("chroma_p99", 0.0)), 0),
                round(float(scene.get("cast_blue", 0.0)), 2),
                tuple(round(float(v), 2) for v in scene.get("wb_eff", (1.0, 1.0, 1.0))))

    def _try_recolor_cache(self, img, state, frame, kp, sc, scene,
                           ignore_version=False, relaxed=False):
        """Reuse the last fully rendered garment layer (final RGB + changed-pixel
        mask in frame coordinates) when the mask version, body geometry, scene
        and keypoints are stable.  Shifted by the hip-anchor delta like fit.py's
        cached sticker layer; skipped entirely when DEBUG_STATS is on."""
        rc = state.render_cache
        if rc is None:
            return False
        if (not ignore_version) and rc.get("seg_version") != state.seg_version:
            return False
        pose_gate = bool(frame.get("pose_gate", False))
        non_upright = bool(frame.get("non_upright", False))
        if rc["pose_gate"] != pose_gate or rc["non_upright"] != non_upright:
            return False
        # Scene/lighting changes and low-confidence limb score flicker are picked
        # up on the next mask update (at most a few frames away), so they do not
        # invalidate the cached layer; only mask version and body geometry do.
        hip = np.asarray(frame["hip_mid"], dtype=np.float32)
        sw = float(frame["sw"])
        dxf = float(hip[0] - rc["hip"][0])
        dyf = float(hip[1] - rc["hip"][1])
        up = np.asarray(frame["up_n"], dtype=np.float32)
        rn = frame.get("right_n")
        if rn is None:
            rn = _unit(frame["right_vec"])
        rn = np.asarray(rn, dtype=np.float32)
        if relaxed:
            lim = max(5.0, 0.12 * max(sw, 1.0))
            sw_tol = 0.14
            dot_tol = 0.985
        else:
            lim = max(2.0, 0.03 * max(sw, 1.0))
            sw_tol = 0.03
            dot_tol = 0.999
        ok_geom = (abs(dxf) <= lim and abs(dyf) <= lim
                   and abs(sw - rc["sw"]) <= sw_tol * max(rc["sw"], 1.0)
                   and float(np.dot(up, rc["up"])) >= dot_tol
                   and float(np.dot(rn, rc["right"])) >= dot_tol)
        if (not ok_geom) and relaxed:
            # While a fresh background suit layer is cooking, keep the previous
            # state on screen for moderate motion/turn rather than dropping it
            # or stalling the render thread.
            lim2 = max(14.0, 0.40 * max(sw, 1.0))
            if (abs(dxf) <= lim2 and abs(dyf) <= lim2
                    and abs(sw - rc["sw"]) <= 0.30 * max(rc["sw"], 1.0)
                    and float(np.dot(up, rc["up"])) >= 0.90
                    and float(np.dot(rn, rc["right"])) >= 0.90):
                ok_geom = True
        if not ok_geom:
            return False
        H, W = img.shape[:2]
        dx = int(round(dxf))
        dy = int(round(dyf))
        x0 = rc["x0"] + dx
        y0 = rc["y0"] + dy
        work = rc["work"]
        mask = rc["mask"]
        h, w = mask.shape[:2]
        sx0 = max(0, -x0)
        sy0 = max(0, -y0)
        sx1 = min(w, W - x0)
        sy1 = min(h, H - y0)
        if sx1 <= sx0 or sy1 <= sy0:
            return False
        dst = img[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1]
        cv2.copyTo(work[sy0:sy1, sx0:sx1], mask[sy0:sy1, sx0:sx1], dst)
        state.hat_head = rc.get("hat_head")
        state.debug = {"back_view": rc["back_view"], "seated": rc["seated"],
                       "shirtless": bool(rc.get("shirtless", getattr(state, "_last_shirtless", False)))}
        state.suit_drawn = bool(rc.get("suit_drawn", True))
        state.suit_reason = str(rc.get("suit_reason", "cache"))
        state.suit_path = "render_cache"
        state.suit_clean_px = int(rc.get("suit_clean_px", state.suit_clean_px))
        state.suit_mean_L = float(rc.get("suit_mean_L", state.suit_mean_L))
        state.suit_mask_prob = float(rc.get("suit_mask_prob", state.suit_mask_prob))
        return True

    def _render_clothes(self, img, state, kp, sc, protect, scene, frame, F, kp_bbox,
                        hat_fallback=None, src_img=None, suit_cfg=None, others=None,
                        person=None, scale=1.0):
        H, W = img.shape[:2]
        sw = float(frame["sw"])
        hip_mid = frame["hip_mid"]
        right_vec = frame["right_vec"]
        up_vec = frame["up_vec"]
        belt_dir = frame["belt_dir"]
        up_n = frame["up_n"]
        right_n = frame.get("right_n")
        if right_n is None:
            right_n = _unit(right_vec)
        if right_n is None:
            right_n = np.array([1.0, 0.0], dtype=np.float64)
        right_n = np.asarray(right_n, dtype=np.float64)

        # render ROI = keypoint bbox padded a little
        kx1, ky1, kx2, ky2 = kp_bbox
        pad = 0.12 * max(kx2 - kx1, ky2 - ky1) + 10.0
        rx0 = max(0, int(math.floor(kx1 - pad)))
        ry0 = max(0, int(math.floor(ky1 - pad)))
        rx1 = min(W, int(math.ceil(kx2 + pad)))
        ry1 = min(H, int(math.ceil(ky2 + pad)))
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw < 8 or rh < 8:
            state.suit_reason = "small_bbox"
            state.suit_path = "small_bbox"
            return
        if (not DEBUG_STATS) and state.empty_cache_ver == state.seg_version:
            age_e = float(getattr(state, "last_now", 0.0) or 0.0) - float(getattr(state, "empty_cache_t", 0.0) or 0.0)
            if age_e <= EMPTY_CACHE_TTL_S:
                state.debug = {"gated_silhouette": True, "empty_cached": True}
                state.suit_drawn = False
                state.suit_reason = "empty_cached"
                state.suit_path = "empty_cached"
                state.needs_reseg = True
                return
            # expired quickly: retry from the current grid and ask the next
            # worker slot for a fresh non-empty mask
            state.empty_cache_ver = None
            state.empty_cache_t = None
            state.needs_reseg = True
        if (not DEBUG_STATS) and self._try_recolor_cache(img, state, frame, kp, sc, scene):
            state.suit_path = "render_cache"
            return
        fr = self._front_mask(img, state, frame, F, kp, sc, protect, rx0, ry0, rw, rh, src_img,
                              suit_cfg=suit_cfg, others=others, person=person, scale=scale)
        if fr is None:
            state.debug = {"gated_silhouette": True}
            state.suit_drawn = False
            reason = state.front_reason or "no_clean_mask"
            if reason in ("no_clean_mask", "mask_tiny", "sil_gate", "straight_unreadable"):
                state.suit_reason = reason
            else:
                state.suit_reason = "no_clean_mask"
            state.suit_path = state.suit_reason
            state.suit_clean_px = int(getattr(state, "last_front_px", 0) or 0)
            state.suit_mean_L = float(getattr(state, "last_front_mean_L", 0.0) or 0.0)
            if not DEBUG_STATS:
                state.mark_empty(state.seg_version)
            return
        skin_p = fr["skin"]
        shirtless = bool(fr.get("shirtless", False))
        try:
            state._last_shirtless = bool(shirtless)
        except Exception:
            pass
        hair_xy = fr["hair_xy"]
        face_xy = fr["face_xy"]
        clean = fr["clean"]
        collar_added = fr["collar_added"]
        pose_gate = fr["pose_gate"]
        non_upright = fr["non_upright"]
        prot_roi = fr["prot_roi"]

        # tight sub-bbox around the clean clothes mask (+ margin for fur/shadow)
        cxb, cyb, cwb, chb = cv2.boundingRect(clean.astype(np.uint8))
        m = 4
        bx0 = max(0, cxb - m)
        by0 = max(0, cyb - m)
        bx1 = min(rw, cxb + cwb + m)
        by1 = min(rh, cyb + chb + m)
        fx0, fy0 = rx0 + bx0, ry0 + by0
        bw, bh = bx1 - bx0, by1 - by0
        if bw < 4 or bh < 4:
            state.suit_drawn = False
            state.suit_reason = "empty_bbox"
            state.suit_path = "empty_bbox"
            if not DEBUG_STATS:
                state.mark_empty(state.seg_version)
            return
        clean_s = clean[by0:by1, bx0:bx1]
        clean_f = clean_s.astype(np.float32)

        # Erode the hard mask 1-2 px, then feather INWARD only (distance ramp).
        er_px = ERODE_PX_LARGE if sw >= 90.0 else ERODE_PX_SMALL
        ker_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_px + 1, 2 * er_px + 1))
        clean_u8 = clean_s.astype(np.uint8)
        if suit_cfg is not None:
            clean_er = clean_u8
        else:
            clean_er = cv2.erode(clean_u8, ker_e, iterations=1)
            if int(clean_er.sum()) < 12:
                clean_er = clean_u8
        dist = cv2.distanceTransform(clean_er, cv2.DIST_L2, 3)
        soft_raw = np.clip(dist / FEATHER_PX, 0.0, 1.0)
        soft = (soft_raw * soft_raw * (3.0 - 2.0 * soft_raw)).astype(np.float32)

        # face protection on the sub-bbox (prot_roi built at ROI resolution above)
        prot_s = prot_roi[by0:by1, bx0:bx1]
        skin_s = skin_p[by0:by1, bx0:bx1]
        if shirtless:
            skin_block_s = np.ones_like(skin_s, dtype=np.float32)
        else:
            skin_block_s = (skin_s < SKIN_BLOCK).astype(np.float32)
        soft = soft * skin_block_s
        # Face protection is solid inside the ellipse; zero the feathered half too
        # so no red spills onto the face or its immediate rim.
        prot_gate_raw = np.clip((prot_s - 0.5) / 0.5, 0.0, 1.0)
        prot_gate = (prot_gate_raw * prot_gate_raw * (3.0 - 2.0 * prot_gate_raw)).astype(np.float32)

        # Chroma/recolour is applied only where the soft mask >= 0.6.
        gate_raw = np.clip((soft - SOFT_CHROMA_THR) / (SOFT_FULL - SOFT_CHROMA_THR), 0.0, 1.0)
        alpha_red = (gate_raw * gate_raw * (3.0 - 2.0 * gate_raw)).astype(np.float32) * prot_gate
        clip_gate = np.clip((soft - SOFT_CHROMA_THR) / max(0.05, SOFT_FULL - SOFT_CHROMA_THR),
                            0.0, 1.0) * prot_gate

        xs = (np.arange(fx0, fx0 + bw, dtype=np.float32) + 0.5)[None, :]
        ys = (np.arange(fy0, fy0 + bh, dtype=np.float32) + 0.5)[:, None]

        roi_u8 = np.ascontiguousarray(img[fy0:fy0 + bh, fx0:fx0 + bw])
        gray = cv2.cvtColor(roi_u8, cv2.COLOR_BGR2GRAY)  # uint8 luminance, keeps folds
        greyL = _grey_L100_table()

        # colour decontamination at the edges: edge pixels use the local interior
        # grey L rather than the mixed garment/background/skin pixel luminance.
        interior_w = (soft >= 0.90).astype(np.float32)
        sig_c = max(1.2, min(3.0, 0.015 * sw))
        num = cv2.GaussianBlur(gray.astype(np.float32) * interior_w, (0, 0), sig_c)
        den = cv2.GaussianBlur(interior_w, (0, 0), sig_c)
        grey_clean = num / np.maximum(den, 1e-3)
        gray_f = gray.astype(np.float32)
        grey_src = np.where(soft >= 0.90, gray_f, grey_clean)
        gray_u8 = np.clip(grey_src + 0.5, 0, 255).astype(np.uint8)
        gray_lut8 = gray_u8
        if suit_cfg is not None:
            # fabric shading from smoothed luminance (keeps large folds, removes
            # camera / compression pixel noise); bare torso gets a soft torso
            # shading gradient so it reads as cloth
            sig_f = float(np.clip(0.018 * sw, 1.75, 3.2))
            if bool(suit_cfg.get("light_suit", False)):
                sig_f = max(sig_f, 2.1)
            gray_fab = cv2.GaussianBlur(grey_src.astype(np.float32), (0, 0), sig_f)
            if shirtless:
                yy_f = np.linspace(1.0, 0.0, bh, dtype=np.float32)[:, None]
                xx_f = (np.linspace(-1.0, 1.0, bw, dtype=np.float32)[None, :]) ** 2
                gray_fab = gray_fab * (0.90 + 0.10 * yy_f) * (1.0 - 0.06 * xx_f)
            gray_lut8 = np.clip(gray_fab + 0.5, 0, 255).astype(np.uint8)

        # surrounding ring mean L around the garment mask (within the ROI).
        # Cached per segmentation version: the scene brightness around the
        # garment does not change between mask updates, and the wide elliptical
        # dilation is one of the more expensive single ops.
        rc = state.ring_cache
        if rc is not None and rc[0] == state.seg_version:
            ring_L = rc[1]
        else:
            L_roi = cv2.cvtColor(roi_u8, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) * (100.0 / 255.0)
            rr = max(5, min(18, int(round(0.10 * sw))))
            ring_ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))
            dil = cv2.dilate(clean_er, ring_ker) > 0
            ring_mask = dil & ~clean_s
            if int(ring_mask.sum()) >= 12:
                ring_L = float(L_roi[ring_mask].mean())
            else:
                ring_L = float(scene.get("ring_L_mean", scene["scene_L"]))
            state.ring_cache = (state.seg_version, ring_L)

        # signed distance to the hip line via column + row terms (one broadcast add)
        col_t = ((np.arange(fx0, fx0 + bw, dtype=np.float32) + 0.5) - hip_mid[0]) * up_n[0]
        row_t = ((np.arange(fy0, fy0 + bh, dtype=np.float32) + 0.5) - hip_mid[1]) * up_n[1]
        above = (row_t[:, None] + col_t[None, :]) > 0.0
        upper = clean_s & above
        lower = clean_s & ~above
        n_up, n_low = int(upper.sum()), int(lower.sum())
        if n_up < 10 and n_low < 10:
            state.suit_drawn = False
            state.suit_reason = "no_upper_lower"
            state.suit_path = "no_upper_lower"
            if not DEBUG_STATS:
                state.mark_empty(state.seg_version)
            return
        med_up_g = float(np.median(gray[upper][::3])) if n_up >= 10 else float(np.median(gray[clean_s][::3]))
        med_low_g = float(np.median(gray[lower][::3])) if n_low >= 10 else med_up_g
        L_low_med = float(greyL[int(round(med_low_g))])
        try:
            vals_l0 = greyL[gray[clean_s][::2]]
            if vals_l0.size == 0:
                vals_l0 = greyL[gray[clean_s]]
            mean_clean_L = float(np.mean(vals_l0)) if vals_l0.size else float(greyL[int(round(med_up_g))])
            if not math.isfinite(mean_clean_L):
                mean_clean_L = float(greyL[int(round(med_up_g))])
        except Exception:
            mean_clean_L = float(greyL[int(round(med_up_g))])
        state.suit_clean_px = int(clean_s.sum())
        state.suit_mean_L = float(mean_clean_L)
        # ---- round-9 suit mask readability gate: ordinary night clothes
        # (black shirts, grey/brown tees, shorts) get their costume as long as
        # the segmenter gave a confident, connected clothes mask.  Only truly
        # unreadable masks (near-empty / very low-confidence / crushed black)
        # are skipped; the old blanket mean-L<16 skip rejected live night clothes.
        if suit_cfg is not None:
            mean_up_L = mean_clean_L
            unreadable = (not shirtless) and (
                float(getattr(state, "suit_mask_prob", 1.0)) < SUIT_MIN_MASK_PROB
                or mean_up_L < SUIT_DARK_UNREADABLE_L)
            if unreadable:
                reason = "dark_unreadable" if mean_up_L < SUIT_DARK_UNREADABLE_L else "unreadable_mask"
                state.suit_drawn = False
                state.suit_reason = reason
                state.suit_path = reason
                state.debug = {"suit_skipped_dark": True, "orig_mean_L": mean_up_L,
                               "suit_skip_reason": reason, "back_view": False, "seated": False}
                if not DEBUG_STATS:
                    state.mark_empty(state.seg_version)
                return
        # ---- suit configuration (round 7): classic red when suit_cfg is None
        cfg = suit_cfg
        trim_kind = str(cfg.get("trim_kind", "fur")) if cfg is not None else "fur"
        trim_style = str(cfg.get("trim_style", "fur")) if cfg is not None else "fur"
        trim_a = float(cfg.get("trim_a", 0.0)) if cfg is not None else 0.0
        trim_b = float(cfg.get("trim_b", 0.0)) if cfg is not None else 0.0
        belt_on = bool(cfg.get("belt", True)) if cfg is not None else True
        placket_on = bool(cfg.get("placket", True)) if cfg is not None else True
        hem_on = bool(cfg.get("hem", True)) if cfg is not None else True
        cuffs_on = bool(cfg.get("cuffs", True)) if cfg is not None else True
        buttons_on = bool(cfg.get("buttons", False)) if cfg is not None else False
        bright = float(scene["bright"])
        wb_eff = scene["wb_eff"]
        if cfg is not None:
            k_l = float(cfg.get("gain_base", L_GAIN_BASE)) + float(cfg.get("gain_bright", L_GAIN_BRIGHT)) * bright
            off_l = float(cfg.get("off_bright", L_OFFSET_BRIGHT)) * bright
            l_max_c = float(cfg.get("L_max", L_MAX))
            ring_cap_frac = float(cfg.get("ring_cap", RING_CAP_FRAC))
            low_off = float(cfg.get("low_off", 0.0))
            upper_a_c, upper_b_c = float(cfg["upper_a"]), float(cfg["upper_b"])
            lower_a_c, lower_b_c = float(cfg["lower_a"]), float(cfg["lower_b"])
        else:
            k_l = L_GAIN_BASE + L_GAIN_BRIGHT * bright
            off_l = L_OFFSET_BRIGHT * bright
            l_max_c = L_MAX
            ring_cap_frac = RING_CAP_FRAC
            low_off = 0.0
            upper_a_c, upper_b_c = JACKET_A, JACKET_B
            lower_a_c, lower_b_c = PANTS_A, PANTS_B
        knee = L_HIGHLIGHT_KNEE
        if cfg is not None:
            knee = float(cfg.get("knee", L_HIGHLIGHT_KNEE))
            slope_c = float(cfg.get("slope", L_HIGHLIGHT_SLOPE))
            light_suit = bool(cfg.get("light_suit", False))
        else:
            slope_c = L_HIGHLIGHT_SLOPE
            light_suit = False
        # Colour cast: blue/cyan monitor light -> darker, slightly magenta-shifted
        # red cloth; warm lamp -> slightly warmer red but never orange/tan.
        cast_blue = float(scene.get("cast_blue", 0.0))
        blue_amt = float(np.clip(cast_blue / 0.30, 0.0, 1.0))
        warm_amt = float(np.clip(-cast_blue / 0.30, 0.0, 1.0))
        blue_dark = 1.0 - 0.16 * blue_amt

        def make_lut(region_mask, a_ch, b_ch, l_off_extra=0.0):
            """256-entry grey->BGR LUT.  L follows orig luminance * k + offset
            with a soft highlight shoulder; region mean is capped for dark
            garments (within +12 L and not above the surrounding ring) and
            kept below the ring for all fabrics."""
            reg = region_mask & (soft >= SOFT_CHROMA_THR)
            if int(reg.sum()) < 8:
                reg = region_mask & clean_s
            if int(reg.sum()) < 4:
                reg = clean_s if int(clean_s.sum()) > 0 else region_mask
            hist = np.bincount(gray[reg].ravel(), minlength=256).astype(np.float32)
            tot = max(1.0, float(hist.sum()))
            orig_mean = float(np.dot(hist, greyL) / tot)

            def map_L(src_L, off_):
                if light_suit:
                    # soft snow-white cloth: brighter base and stronger fold
                    # contrast than round 7 so the white tee reads as shaded
                    # fabric, never a flat pale-grey slab
                    base_L = float(np.clip(73.0 + 9.0 * bright, 66.0, l_max_c - 4.0))
                    return np.clip(base_L + l_off_extra * 0.7 + (src_L - orig_mean) * 0.90,
                                   4.0, l_max_c - 1.0)
                raw = src_L * k_l + off_ + l_off_extra
                hi = raw > knee
                out_L = np.where(hi, knee + (raw - knee) * slope_c, raw)
                out_L = out_L * blue_dark
                return np.clip(out_L, L_MIN, l_max_c)

            def mean_for(off_):
                return float(np.dot(hist, map_L(greyL, off_)) / tot)

            if light_suit:
                cap = l_max_c - 4.0
            elif orig_mean < DARK_MEAN_L:
                cap = min(orig_mean + DARK_LIFT_CAP,
                          ring_L * ring_cap_frac - RING_CAP_MARGIN_DARK,
                          float(scene.get("ring_L_mean", ring_L)) * ring_cap_frac - RING_CAP_MARGIN_DARK)
            else:
                cap = min(orig_mean + 12.0, ring_L * ring_cap_frac)
            off = off_l
            if mean_for(off) > cap:
                lo, hi = -80.0, off
                if mean_for(lo) > cap:
                    off = lo
                else:
                    for _ in range(12):
                        mid = 0.5 * (lo + hi)
                        if mean_for(mid) > cap:
                            hi = mid
                        else:
                            lo = mid
                    off = lo
            L_t = map_L(greyL, off)
            shadow = np.clip((L_t - SHADOW_L_LO) / max(1.0, SHADOW_L_HI - SHADOW_L_LO), 0.0, 1.0)
            cs = SHADOW_CHROMA_MIN + (1.0 - SHADOW_CHROMA_MIN) * shadow
            hi_roll = 1.0 - CHROMA_ROLL_SLOPE * np.clip(
                (L_t - CHROMA_ROLL_START) / max(1.0, 100.0 - CHROMA_ROLL_START), 0.0, 1.0)
            cs *= np.clip(hi_roll, 0.25, 1.0)
            # Cap chroma relative to the scene's most saturated real objects
            # (ring chroma p99 x 1.3); 0.94 margin absorbs the WB cast multiply.
            chroma_cap = max(4.0, float(scene.get("chroma_p99", 55.0)) * 1.3)
            target_chroma = max(1e-6, math.hypot(float(a_ch), float(b_ch)))
            cs = np.minimum(cs, min(1.0, 0.90 * chroma_cap / target_chroma))
            lab = np.empty((256, 1, 3), np.float32)
            lab[:, 0, 0] = L_t
            lab[:, 0, 1] = a_ch * cs + 1.5 * blue_amt - 1.0 * warm_amt
            lab[:, 0, 2] = b_ch * cs - 10.5 * blue_amt + 3.0 * warm_amt
            bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR).reshape(256, 3)
            np.clip(bgr, 0.0, None, out=bgr)
            bgr *= 255.0
            return (np.clip(bgr + 0.5, 0.0, 255.0).astype(np.uint8),
                    orig_mean, mean_for(off))

        lut_up, orig_up_mean, pred_up = make_lut(upper, upper_a_c, upper_b_c)
        lut_low, orig_low_mean, pred_low = make_lut(lower, lower_a_c, lower_b_c, l_off_extra=low_off)
        recol_up = cv2.merge([cv2.LUT(gray_lut8, np.ascontiguousarray(lut_up[:, c]).reshape(256, 1)) for c in range(3)])
        recol_low = cv2.merge([cv2.LUT(gray_lut8, np.ascontiguousarray(lut_low[:, c]).reshape(256, 1)) for c in range(3)])
        recol = np.where(upper[..., None], recol_up, recol_low)
        def c2s(u, v):
            p_ = hip_mid + u * right_vec + v * up_vec
            return p_[0] - fx0, p_[1] - fy0

        # Snowman: off-white suit with white fur hem/cuffs; the buttons are
        # drawn after the base blend (below).
        # uint8 fixed-point alpha blend (alpha_red is 0 or 1 on almost the whole
        # mask; cv2 multiply/add on uint8 is ~3x faster than float broadcasting)
        a8 = cv2.convertScaleAbs(alpha_red, alpha=255.0, beta=0.5)
        a3 = cv2.cvtColor(a8, cv2.COLOR_GRAY2BGR)
        inv3 = cv2.bitwise_not(a3)
        out_u8 = cv2.add(cv2.multiply(recol, a3, scale=1.0 / 255.0),
                         cv2.multiply(roi_u8, inv3, scale=1.0 / 255.0))
        out = out_u8.astype(np.float32)
        del out_u8, a3, inv3, a8
        painted = alpha_red.copy()
        extras = np.zeros((bh, bw), dtype=np.float32)

        # ---- round 11 suit fabric: soft procedural texture at low contrast,
        # deterministic (no per-pixel random noise), only on painted fabric.
        if suit_cfg is not None:
            try:
                suitch = str(cfg.get("_char", "santa"))
                tex = _fabric_texture(suitch, bh, bw, rng_seed, sw)
                fab_mask = alpha_red * (soft >= 0.55).astype(np.float32)
                amp = 0.22 * float(np.clip(sw / 110.0, 0.15, 1.0))
                out += (tex * amp * fab_mask)[..., None]
                # reindeer: cream plush chest bib (soft ellipse in torso coords)
                if suitch == "reindeer" and (not back_view) and (not pose_gate):
                    try:
                        Xf = xs - float(hip_mid[0])
                        Yf = ys - float(hip_mid[1])
                        rv = np.asarray(right_vec, dtype=np.float32)
                        uv_ = np.asarray(up_vec, dtype=np.float32)
                        det_ = float(rv[0]) * float(uv_[1]) - float(rv[1]) * float(uv_[0])
                        if abs(det_) > 1e-4:
                            uu_c = (Xf[:, :, None] if False else None)
                            u_c = (Xf * float(uv_[1]) - Yf * float(uv_[0])) / det_
                            v_c = (-Xf * float(rv[1]) + Yf * float(rv[0])) / det_
                            dd_c = (u_c / 0.56) ** 2 + ((v_c - 0.60) / 0.36) ** 2
                            bib = (1.0 - dd_c) / 0.24
                            bib = np.clip(bib, 0.0, 1.0)
                            bib = bib * bib * (3.0 - 2.0 * bib)
                            bib = bib * alpha_red * (soft >= 0.60).astype(np.float32)
                            bib = bib * (upper.astype(np.float32)) * (prot_s > 0.5).astype(np.float32)
                            if float(bib.max()) > 0.05:
                                Lg_f = greyL[gray_lut8].astype(np.float32)
                                Lc = np.clip((60.0 + 8.0 * bright) + (Lg_f - float(orig_up_mean)) * 0.55
                                             + tex * 0.9, 24.0, min(92.0, float(l_max_c) + 10.0))
                                lab_c = np.empty((bh, bw, 3), dtype=np.float32)
                                lab_c[..., 0] = Lc * blue_dark
                                lab_c[..., 1] = 3.0 * (1.0 - 0.5 * blue_amt) - 1.0 * warm_amt
                                lab_c[..., 2] = 17.0 - 8.0 * blue_amt + 3.0 * warm_amt
                                cream = cv2.cvtColor(lab_c, cv2.COLOR_LAB2BGR)
                                np.clip(cream, 0.0, None, out=cream)
                                cream *= (255.0 * wb_eff)[None, None, :]
                                out += bib[..., None] * (cream - out)
                                painted = np.maximum(painted, bib)
                    except Exception:
                        pass
            except Exception:
                pass

        strong_face = _strong_face_evidence(sc)
        raw_back = 0.0 if strong_face else (1.0 if _is_back_view(kp, sc, frame, sw) else 0.0)
        if state.back_ema is None:
            state.back_ema = raw_back
        else:
            state.back_ema += 0.15 * (raw_back - state.back_ema)
        if strong_face:
            # never back while nose > 0.5 or both eyes > 0.5 (no EMA lag)
            state.back_ema = min(float(state.back_ema), 0.45)
        back_view = bool(state.back_ema >= 0.5 and not strong_face)
        raw_seated = 1.0 if ((not pose_gate) and _is_seated(kp, sc, frame)) else 0.0
        if state.seated_ema is None:
            state.seated_ema = 0.0
        state.seated_ema += 0.15 * (raw_seated - state.seated_ema)
        seated = (not pose_gate) and (state.seated_ema >= 0.5)
        waist = None
        if seated:
            hip_pts = None
            if float(sc[11]) > _outfit.SCORE_MIN and float(sc[12]) > _outfit.SCORE_MIN:
                hip_pts = (np.asarray(kp[11], dtype=np.float64), np.asarray(kp[12], dtype=np.float64))
            wc = state.waist_cache
            if (wc is not None and wc[0] == state.seg_version
                    and abs(wc[1] - fx0) <= 8 and abs(wc[2] - fy0) <= 8
                    and (wc[3] is None or (wc[1] == fx0 and wc[2] == fy0))):
                waist = wc[3]
            else:
                waist = _seated_waist_boundary(roi_u8, clean_s, hip_mid, fx0, fy0, sw, hip_pts=hip_pts)
                state.waist_cache = (state.seg_version, fx0, fy0, waist)
            if waist is None:
                # No visible upper/lower seam: use the normal hip-line belt/hem
                # instead of dropping belt and hem on an intermittent seated flag.
                seated = False

        # ---- hat head from HAIR (class 1) in the BODY FRAME: "up" is the
        # smoothed hip->shoulder axis, so hats lie/recline with the person.
        state.hat_head = hat_fallback
        hat_dbg = {"hair_valid": False}
        try:
            up_dir = up_n
            right_dir = frame.get("right_n")
            if right_dir is None:
                right_dir = _unit(right_vec)
            if right_dir is None:
                right_dir = np.array([1.0, 0.0], dtype=np.float64)
            sh0 = np.asarray(frame["sh_mid"], dtype=np.float64)
            ang_new = _outfit._ang_from_up(up_dir)
            sh0x, sh0y = float(sh0[0]), float(sh0[1])
            upx, upy = float(up_dir[0]), float(up_dir[1])
            rtx, rty = float(right_dir[0]), float(right_dir[1])
            # hair/face pixel coordinates come precomputed from _front_mask
            n_hair = 0
            hx_abs = hy_abs = v_pix = u_pix = None
            if hair_xy is not None and len(hair_xy):
                hx_a0 = hair_xy[:, 0]
                hy_a0 = hair_xy[:, 1]
                v0 = (hx_a0 - sh0x) * upx + (hy_a0 - sh0y) * upy
                u0 = (hx_a0 - sh0x) * rtx + (hy_a0 - sh0y) * rty
                zone = (v0 >= 0.12 * sw) & (np.abs(u0) <= 1.15 * sw)
                n_hair = int(zone.sum())
                if n_hair >= max(12, int(0.0003 * rw * rh)):
                    hx_abs = hx_a0[zone].astype(np.float64)
                    hy_abs = hy_a0[zone].astype(np.float64)
                    v_pix = v0[zone].astype(np.float64)
                    u_pix = u0[zone].astype(np.float64)
            if n_hair >= max(12, int(0.0003 * rw * rh)):
                v_top = float(v_pix.max())
                v_bot = float(v_pix.min())
                hh = max(4.0, v_top - v_bot)
                top_band = v_pix >= (v_top - 0.42 * hh)
                u_top = u_pix[top_band]
                hair_u0, hair_u1 = float(u_top.min()), float(u_top.max())
                hair_w = max(4.0, hair_u1 - hair_u0)
                hair_uc = float(u_top.mean())
                # face skin near the hair, for hair+face width only (v over hair band)
                if face_xy is not None and len(face_xy):
                    fx_abs = face_xy[:, 0].astype(np.float64)
                    fy_abs = face_xy[:, 1].astype(np.float64)
                    fv = (fx_abs - sh0x) * upx + (fy_abs - sh0y) * upy
                    fu = (fx_abs - sh0x) * rtx + (fy_abs - sh0y) * rty
                    fm2 = ((fv >= v_top - 0.85 * hh) & (fv <= v_top + 0.15 * hh)
                           & (fu >= hair_u0 - hair_w - 25.0) & (fu <= hair_u1 + hair_w + 25.0)
                           & (fv >= 0.12 * sw) & (np.abs(fu) <= 1.15 * sw))
                else:
                    fu = None
                    fm2 = None
                n_face = int(fm2.sum()) if fm2 is not None else 0
                if n_face >= 8:
                    fu_sel = fu[fm2]
                    ux0 = min(hair_u0, float(fu_sel.min()))
                    ux1 = max(hair_u1, float(fu_sel.max()))
                    width_hf = max(4.0, ux1 - ux0)
                else:
                    width_hf = hair_w * 1.30
                # robust head-size clamp from torso/shoulder geometry
                torso_h = float(np.hypot(*up_vec))
                sw_eff = max(sw, 0.45 * torso_h)
                hw_new = float(width_hf * 0.85)
                hw_new = float(np.clip(hw_new, 0.35 * sw_eff, 0.80 * sw_eff))
                if torso_h > 1.0:
                    hw_new = max(hw_new, 0.175 * torso_h)
                brim_overlap = 0.16 * hw_new
                # brim sits just inside the hair top (toward the body); face/eye
                # midpoint is HAT_BRIM_UP * hw below the brim along -up.
                v_brim = v_top - brim_overlap
                u_center = hair_uc
                v_center = v_brim - _outfit.HAT_BRIM_UP * hw_new
                min_y = float(hy_abs.min())
                if min_y < 0.20 * hw_new:
                    # Head touches the frame top: slide the hat toward the body
                    # along -up so the brim stays visible on the hair.
                    v_center -= (0.20 * hw_new - min_y)
                cap_fringe = False
                if hat_fallback is not None and hair_w < 0.75 * width_hf:
                    hcx0, hcy0, hw0, hang0 = [float(v) for v in hat_fallback]
                    fb_up = np.array([math.sin(hang0), -math.cos(hang0)], dtype=np.float64)
                    exp_brim_pt = np.array([hcx0, hcy0], dtype=np.float64) + fb_up * (_outfit.HAT_BRIM_UP * hw0)
                    exp_brim_v = float(np.dot(exp_brim_pt - sh0, up_dir))
                    if v_brim > exp_brim_v + 0.12 * hw_new:
                        cap_fringe = True
                        u_center = float(np.dot(np.array([hcx0, hcy0], dtype=np.float64) - sh0, right_dir))
                        v_center = exp_brim_v - _outfit.HAT_BRIM_UP * hw_new
                center_pt = sh0 + right_dir * u_center + up_dir * v_center
                brim_pt = center_pt + up_dir * (_outfit.HAT_BRIM_UP * hw_new)
                cx_new, cy_new = float(center_pt[0]), float(center_pt[1])
                state.hat_head = (cx_new, cy_new, float(hw_new), float(ang_new))
                hair_bbox_img = [int(round(float(hx_abs.min()))), int(round(float(hy_abs.min()))),
                                 int(round(float(hx_abs.max() - hx_abs.min()))),
                                 int(round(float(hy_abs.max() - hy_abs.min())))]
                hat_dbg = {
                    "hair_valid": True,
                    "cap_fringe": bool(cap_fringe),
                    "hair_area": int(n_hair),
                    "hair_bbox": hair_bbox_img,
                    "hair_centroid": [float(hx_abs.mean()), float(hy_abs.mean())],
                    "face_hair_width": float(width_hf),
                    "hair_top_y": float(hy_abs.min()),
                    "hat_hw": float(hw_new),
                    "hat_cx": float(cx_new),
                    "hat_brim_y": float(brim_pt[1]),
                }
        except Exception:
            state.hat_head = hat_fallback
            hat_dbg = {"hair_valid": False}

        # ---- fur geometry in sub-bbox px
        fur_r_placket = float(np.clip(FUR_PLACKET_R_FRAC * sw, FUR_R_MIN, FUR_R_MAX))
        fur_r_band = float(np.clip(FUR_BAND_R_FRAC * sw, FUR_R_MIN, FUR_R_MAX))
        belt_h = float(np.clip(BELT_H_FRAC * sw, BELT_H_MIN, BELT_H_MAX)) if belt_on else 0.0
        spacing_p = max(1.3, FUR_SPACING * fur_r_placket)
        spacing_b = max(1.3, FUR_SPACING * fur_r_band)
        up_len = max(float(np.hypot(*up_vec)), 1.0)
        rng_seed = state.seed
        fur_circles = []  # (x, y, r, clip_mode) in sub-bbox coords
        placket_drawn = False
        hem_drawn = False
        belt_drawn = False
        belt_px = 0
        fur_px_accum = 0

        def add_band(circles, dx=0.0, dy=0.0, r_override=None, clip_mode=0):
            for cx, cy, r in circles:
                rr_ = r if r_override is None else r_override
                fur_circles.append((float(cx - dx), float(cy - dy), float(rr_), int(clip_mode)))

        def band_coverage(p0, p1, gate, thr=0.5):
            """Fraction of points along p0->p1 inside the garment gate mask."""
            d = float(math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            n = max(6, int(round(d)))
            ts = np.linspace(0.0, 1.0, n, endpoint=True)
            xs_ = p0[0] + (p1[0] - p0[0]) * ts
            ys_ = p0[1] + (p1[1] - p0[1]) * ts
            ix = np.clip(np.round(xs_).astype(np.int32), 0, bw - 1)
            iy = np.clip(np.round(ys_).astype(np.int32), 0, bh - 1)
            return float((gate[iy, ix] > thr).mean())

        # 1) jacket front centre line (front views only, not back views).
        # Only draw a band if its line actually lies inside the garment mask.
        v_bot = max(0.05, (0.5 * belt_h + 0.65 * fur_r_placket) / up_len)
        plk_cov = 0.0
        hem_cov = 0.0
        if placket_on and not back_view and not pose_gate:
            plk_a, plk_b = c2s(0.0, v_bot), c2s(0.0, FUR_PLACKET_V_TOP)
            plk_cov = band_coverage(plk_a, plk_b, clip_gate)
            if state.plk_cov_ema is None:
                state.plk_cov_ema = plk_cov
            else:
                state.plk_cov_ema += 0.25 * (plk_cov - state.plk_cov_ema)
            if state.plk_cov_ema >= 0.46:
                rng = np.random.default_rng(rng_seed + 11)
                if trim_style == "zigzag":
                    n_cyc = max(3.0, float(np.hypot(plk_b[0] - plk_a[0], plk_b[1] - plk_a[1])) / max(6.0, 2.6 * fur_r_placket))
                    add_band(_zigzag_circles(plk_a, plk_b, n_cyc, amp=1.55 * fur_r_placket,
                                             r_px=fur_r_placket * 0.60, rng=rng))
                else:
                    add_band(_line_circles(plk_a, plk_b, rng, fur_r_placket, spacing_p))
                placket_drawn = True
        elif state.plk_cov_ema is not None:
            state.plk_cov_ema += 0.25 * (0.0 - state.plk_cov_ema)

        # 2) sleeve cuffs (ROI coordinates -> shift into sub-bbox)
        fur_cuff = float(np.clip(fur_r_band * FUR_CUFF_SCALE, FUR_R_MIN, FUR_R_MAX))
        arm_thr = _outfit.GATE_CONF if pose_gate else _outfit.SCORE_MIN
        for arm_i, (si, ei, wi) in enumerate(((5, 7, 9), (6, 8, 10))):
            if not cuffs_on or pose_gate or sw < 180.0:
                # Small CCTV sleeves have sub-4 px cuffs whose skin probability
                # flickers; skip them entirely at sw < 180 so fur count is stable.
                continue
            if not (float(sc[si]) > arm_thr and float(sc[ei]) > arm_thr
                    and float(sc[wi]) > arm_thr):
                continue
            S = np.array(kp[si], dtype=np.float64) - np.array([rx0, ry0])
            E = np.array(kp[ei], dtype=np.float64) - np.array([rx0, ry0])
            Wp = np.array(kp[wi], dtype=np.float64) - np.array([rx0, ry0])
            circles = _arm_cuff_circles(clean, skin_p, (rw, rh), S, E, Wp, sw, fur_cuff,
                                        max(1.3, FUR_SPACING * fur_cuff), rng_seed + 23 + arm_i)
            # Hysteresis: a cuff must be found on 2 consecutive frames to appear
            # and stay missing for 5 frames to disappear (jitter cannot blink it).
            if circles:
                state.cuff_on[arm_i] += 1
                state.cuff_off[arm_i] = 0
                state.cuff_geo[arm_i] = circles
                if state.cuff_on[arm_i] >= 2:
                    state.cuff_active[arm_i] = True
            else:
                state.cuff_off[arm_i] += 1
                state.cuff_on[arm_i] = 0
                if state.cuff_off[arm_i] >= 5:
                    state.cuff_active[arm_i] = False
                    state.cuff_geo[arm_i] = None
            if state.cuff_active[arm_i] and state.cuff_geo[arm_i]:
                add_band(state.cuff_geo[arm_i], dx=bx0, dy=by0, r_override=fur_cuff)

        # 3) jacket hem: standing canonical hip line; seated follows the actual
        #    visible upper/lower garment boundary, clipped to the upper mask.
        if (not hem_on) or pose_gate:
            if state.hem_cov_ema is not None:
                state.hem_cov_ema += 0.25 * (0.0 - state.hem_cov_ema)
        elif seated:
            if waist is not None:
                rng = np.random.default_rng(rng_seed + 37)
                boundary = waist["boundary"]
                cols = waist["valid_cols"]
                # sample boundary arclength at spacing_b
                last_x = None
                last_y = None
                acc = spacing_b
                for x in cols:
                    yb = float(boundary[x])
                    if last_x is not None:
                        acc += math.hypot(float(x - last_x), yb - last_y)
                    if last_x is None or acc >= spacing_b:
                        acc = 0.0
                        yc = yb - 0.30 * fur_r_band
                        jx = float(x) + rng.uniform(-0.20, 0.20) * fur_r_band
                        jy = yc + rng.uniform(-0.15, 0.15) * fur_r_band
                        rr_ = fur_r_band * rng.uniform(0.82, 1.12)
                        fur_circles.append((jx, jy, rr_, 1))
                        hem_drawn = True
                    last_x, last_y = float(x), yb
        else:
            v_hem = -(0.5 * belt_h + 0.85 * fur_r_band) / up_len
            hem_a, hem_b = c2s(-0.88, v_hem), c2s(0.88, v_hem)
            hem_cov = band_coverage(hem_a, hem_b, clip_gate)
            if state.hem_cov_ema is None:
                state.hem_cov_ema = hem_cov
            else:
                state.hem_cov_ema += 0.25 * (hem_cov - state.hem_cov_ema)
            if state.hem_cov_ema >= 0.55:
                rng = np.random.default_rng(rng_seed + 37)
                # Span just inside the smoothed hip width (not past the silhouette),
                # so jittered mask edges do not clip the hem and flicker its count.
                if trim_style == "zigzag":
                    n_cyc = max(4.0, float(np.hypot(hem_b[0] - hem_a[0], hem_b[1] - hem_a[1])) / max(6.0, 2.6 * fur_r_band))
                    add_band(_zigzag_circles(hem_a, hem_b, n_cyc, amp=1.45 * fur_r_band,
                                             r_px=fur_r_band * 0.58, rng=rng))
                else:
                    add_band(_line_circles(hem_a, hem_b, rng, fur_r_band, spacing_b))
                hem_drawn = True

        # 4) pants cuffs at the bottom of the lower clothes mask (per side)
        if n_low > 20 and not pose_gate:
            uv_mat = np.array([[right_vec[0], up_vec[0]], [right_vec[1], up_vec[1]]], dtype=np.float64)
            if abs(float(np.linalg.det(uv_mat))) > 1e-6:
                inv = np.linalg.inv(uv_mat)
                yl, xl = np.nonzero(lower)
                Xf = (fx0 + xl + 0.5 - hip_mid[0]).astype(np.float64)
                Yf = (fy0 + yl + 0.5 - hip_mid[1]).astype(np.float64)
                u_l = inv[0, 0] * Xf + inv[0, 1] * Yf
                v_l = inv[1, 0] * Xf + inv[1, 1] * Yf
                for side_i, sel_side in enumerate((u_l < 0.0, u_l >= 0.0)):
                    if int(sel_side.sum()) < 8:
                        continue
                    v_s = v_l[sel_side]
                    u_s = u_l[sel_side]
                    # skip when the lower clothes mask is cut by the frame bottom
                    if (yl[sel_side] >= bh - 2).any() and (fy0 + bh >= H - 1):
                        continue
                    v_bot = float(np.percentile(v_s, 99.0))
                    if v_bot > -0.05:
                        continue
                    band_h = max(0.05, 2.0 * fur_r_band / up_len)
                    sel_b = (v_s >= v_bot - 0.02) & (v_s <= v_bot + band_h)
                    if int(sel_b.sum()) < 4:
                        sel_b = (v_s >= v_bot - 0.06)
                    if int(sel_b.sum()) < 4:
                        continue
                    u_b = u_s[sel_b]
                    u_lo, u_hi = float(u_b.min()), float(u_b.max())
                    if u_hi - u_lo < 1.5 * fur_r_band / max(float(np.hypot(*right_vec)), 1.0):
                        continue
                    v_cuff = v_bot + (0.45 * fur_r_band) / up_len
                    rng = np.random.default_rng(rng_seed + 53 + side_i)
                    add_band(_line_circles(c2s(u_lo, v_cuff), c2s(u_hi, v_cuff), rng,
                                           fur_r_band, spacing_b))

        # ---- fur rendering.  Thin CCTV bands (<10 px wide) are a clean, slightly
        # irregular off-white band with a soft shadow line; only wider close-up
        # bands get tuft texture.  Fur is composited with its own alpha over the
        # recoloured fabric, never multiplied into the dark original luminance.
        # The rendered fur layers (alpha/shadow/fur colour in sub-bbox coords)
        # are cached per track and re-applied while the geometry and mask gate
        # are unchanged, so the blob rasterisation/blur work is not repeated
        # every frame on a stationary or steadily tracked person.
        fur_key = None
        fur_cache_hit = False
        fur_layers = []
        try:
            if not (seated and waist is not None):
                cuff_key = None
                if state.cuff_active[0] or state.cuff_active[1]:
                    cuff_key = tuple(
                        None if state.cuff_geo[i] is None else
                        (int(round(state.cuff_geo[i][0][0] * 0.5)),
                         int(round(state.cuff_geo[i][0][1] * 0.5)),
                         int(round(state.cuff_geo[i][0][2])))
                        for i in (0, 1))
                fur_key = (
                    int(round(float(hip_mid[0]) / 1.5)), int(round(float(hip_mid[1]) / 1.5)),
                    int(round(float(up_vec[0]) * 40.0)), int(round(float(up_vec[1]) * 40.0)),
                    int(round(float(right_vec[0]) * 40.0)), int(round(float(right_vec[1]) * 40.0)),
                    int(round(sw * 0.5)), int(round(belt_h * 0.5)),
                    bool(back_view), bool(seated), bool(pose_gate),
                    bool(placket_drawn), bool(hem_drawn), cuff_key,
                    int(round(float(scene.get("bright", 1.0)) * 20.0)),
                    int(round(float(scene.get("L_p97", 60.0)))),
                    int(round(float(scene.get("noise", 0.0)) * 10.0)),
                    tuple(int(round(float(v) * 50.0)) for v in wb_eff),
                    trim_kind, trim_style, int(round(trim_a)), int(round(trim_b)),
                )
                fc_ = state.fur_cache
                if fc_ is not None and fc_[0] == fur_key:
                    fur_cache_hit = True
                    for L in fc_[1]:
                        y0 = L["y0"]
                        x0 = L["x0"]
                        y1 = min(int(bh), L["y1"])
                        x1 = min(int(bw), L["x1"])
                        if y1 <= y0 or x1 <= x0:
                            continue
                        h_l, w_l = y1 - y0, x1 - x0
                        cov_f = L["cov_f"][:h_l, :w_l]
                        gate_s = clip_gate[y0:y1, x0:x1]
                        fur_a = cov_f * gate_s
                        if float(fur_a.max()) <= 0.01:
                            continue
                        fur_px_accum += int((fur_a > 0.25).sum())
                        under_w = ((cov_f > 0.0) & (gate_s > 0.0)).astype(np.float32)
                        fur_rgb = L["fur_rgb"][:h_l, :w_l]
                        out_s = out[y0:y1, x0:x1]
                        recol_s = recol[y0:y1, x0:x1].astype(np.float32)
                        out_s += under_w[..., None] * (recol_s - out_s)
                        sh_base = L["sh_base"]
                        if sh_base is not None:
                            sh = sh_base[:h_l, :w_l] * gate_s * (1.0 - fur_a)
                            out_s *= (1.0 - sh)[..., None]
                        out_s += fur_a[..., None] * (fur_rgb - out_s)
                        painted_s = painted[y0:y1, x0:x1]
                        painted_s += under_w * (1.0 - painted_s)
                        extras_s = extras[y0:y1, x0:x1]
                        extras_s += fur_a * (1.0 - extras_s)
        except Exception:
            fur_cache_hit = False
            fur_layers = []
        if (not fur_cache_hit) and fur_circles:
            def render_fur_group(circles_group, clip_extra=None, rng_seed_off=0):
                nonlocal out, painted, extras, fur_px_accum
                rng_g = np.random.default_rng(rng_seed + 101 + rng_seed_off)
                radii = [float(r) for (_x, _y, r) in circles_group if float(r) >= 0.8]
                if not radii:
                    return
                r_med = float(np.median(radii))
                textured = (2.0 * r_med) >= FUR_TEXTURE_MIN_WIDTH
                if textured:
                    blobs_g = []  # (x, y, rb)
                    for (cx, cy, r) in circles_group:
                        if r < 0.8:
                            continue
                        for _ in range(3):
                            ang_b = rng_g.uniform(0.0, 2.0 * math.pi)
                            rad_b = r * math.sqrt(rng_g.uniform(0.0, 0.34 ** 2))
                            rb = r * rng_g.uniform(0.52, 0.78)
                            blobs_g.append((cx + math.cos(ang_b) * rad_b,
                                            cy + math.sin(ang_b) * rad_b, rb))
                    shape_pts = blobs_g
                else:
                    # clean band: the jittered circles themselves form the slightly
                    # irregular silhouette, no tuft gaps/beads.
                    shape_pts = [(cx, cy, r * 1.02) for (cx, cy, r) in circles_group if r >= 0.8]
                if not shape_pts:
                    return
                max_rb = max(p[2] for p in shape_pts)
                pad_f = int(math.ceil(max_rb + max(1.0, 0.45 * fur_r_band) + 3.0))
                fxl = max(0, int(math.floor(min(p[0] for p in shape_pts))) - pad_f)
                fxr = min(bw, int(math.ceil(max(p[0] for p in shape_pts))) + pad_f)
                fyt = max(0, int(math.floor(min(p[1] for p in shape_pts))) - pad_f)
                fyb = min(bh, int(math.ceil(max(p[1] for p in shape_pts))) + pad_f)
                fw, fh = fxr - fxl, fyb - fyt
                if fw <= 2 or fh <= 2:
                    return
                cov = np.zeros((fh, fw), np.uint8)
                for (bx, by, rb) in shape_pts:
                    ix, iy, ir = int(round(bx - fxl)), int(round(by - fyt)), int(round(rb * 1.08))
                    if ir < 1 or ix < -ir - 2 or iy < -ir - 2 or ix > fw + ir + 2 or iy > fh + ir + 2:
                        continue
                    cv2.circle(cov, (ix, iy), ir, 255, -1, cv2.LINE_AA)
                if not cov.any():
                    return
                cov_f = cv2.GaussianBlur(cov.astype(np.float32) * (1.0 / 255.0), (0, 0), 0.45)
                # Fur brightness is capped at the scene's 97th-percentile L, so
                # white cloth in a dim room stays as bright as the brightest real
                # object in the room (never a glowing white, never grey/beige).
                l_p97 = float(scene.get("L_p97", scene.get("white_L", FUR_WHITE_CEIL_L)))
                fur_cap_L = min(FUR_WHITE_CEIL_L, max(4.0, l_p97))
                white_scene = float(np.clip(fur_cap_L * FUR_WHITE_GAIN,
                                            min(FUR_WHITE_FLOOR_L, fur_cap_L), fur_cap_L))
                if textured:
                    Lgap = white_scene * FUR_GAP_FRAC
                    Lmap8 = np.full((fh, fw), int(round(Lgap * 2.55)), np.uint8)
                    blob_info = []
                    for (bx, by, rb) in blobs_g:
                        lx, ly = bx - fxl, by - fyt
                        if lx < -rb or ly < -rb or lx > fw + rb or ly > fh + rb:
                            continue
                        shade = FUR_SHADE_BASE + rng_g.uniform(-0.07, 0.07)
                        Lshade = float(np.clip(white_scene * shade, Lgap * 1.05, fur_cap_L))
                        blob_info.append((lx, ly, rb, Lshade))
                    for (lx, ly, rb, Lshade) in blob_info:
                        if rb < 1.0:
                            continue
                        cv2.circle(Lmap8, (int(round(lx)), int(round(ly))),
                                   max(1, int(round(0.92 * rb))),
                                   int(round(Lshade * 2.55)), -1, cv2.LINE_AA)
                    for (lx, ly, rb, Lshade) in blob_info:
                        if rb < 1.8:
                            continue
                        cv2.circle(Lmap8, (int(round(lx - 0.18 * rb)), int(round(ly - 0.22 * rb))),
                                   max(1, int(round(0.34 * rb))),
                                   int(round(min(fur_cap_L, Lshade + FUR_HI_GAIN) * 2.55)),
                                   -1, cv2.LINE_AA)
                    Lmap_f = cv2.GaussianBlur(Lmap8.astype(np.float32), (0, 0), 0.75) / 2.55
                    grain = rng_g.standard_normal((fh, fw), dtype=np.float32) * 1.2
                    Lmap_f = np.clip(Lmap_f + grain, 0.0, fur_cap_L)
                else:
                    # clean band: near-uniform off-white with tiny fibre grain,
                    # brightness <= scene L p97.
                    Lmap_f = np.full((fh, fw), white_scene, dtype=np.float32)
                    grain = rng_g.standard_normal((fh, fw), dtype=np.float32) * 0.7
                    Lmap_f = np.clip(Lmap_f + grain, 0.0, fur_cap_L)
                if cfg is not None:
                    if trim_kind == "red":
                        scale_red = (34.0 * max(0.75, bright) + 4.0) / max(white_scene, 1.0)
                        Lmap_t = np.clip(Lmap_f * scale_red, 4.0, 60.0)
                    elif trim_kind == "icing":
                        Lmap_t = np.clip(Lmap_f * 1.04, 0.0, min(92.0, fur_cap_L * 1.08))
                    else:
                        Lmap_t = Lmap_f
                    lab_f = np.empty((fh, fw, 3), dtype=np.float32)
                    lab_f[..., 0] = Lmap_t
                    lab_f[..., 1] = trim_a
                    lab_f[..., 2] = trim_b
                    bgr_f = cv2.cvtColor(lab_f, cv2.COLOR_LAB2BGR)
                    np.clip(bgr_f, 0.0, None, out=bgr_f)
                    fur_bgr = bgr_f * (255.0 * wb_eff)[None, None, :]
                else:
                    grey_f = _grey_from_L100(Lmap_f)
                    fur_bgr = grey_f[..., None] * (255.0 * wb_eff)[None, None, :]
                gate_s = clip_gate[fyt:fyb, fxl:fxr]
                if clip_extra is not None:
                    gate_s = gate_s * clip_extra[fyt:fyb, fxl:fxr]
                fur_a = cov_f * gate_s
                if float(fur_a.max()) <= 0.01:
                    return
                fur_px_accum += int((fur_a > 0.25).sum())
                # Under fur pixels, first lay down fully recoloured red cloth (so
                # partial fur alpha never mixes white with dark original pixels),
                # then a soft shadow line, then the fur with its own alpha.
                under_w = ((cov_f > 0.0) & (gate_s > 0.0)).astype(np.float32)
                fur_rgb = np.clip(fur_bgr, 0.0, 255.0)
                out_s = out[fyt:fyb, fxl:fxr]
                recol_s = recol[fyt:fyb, fxl:fxr].astype(np.float32)
                out_s += under_w[..., None] * (recol_s - out_s)
                sh_base = None
                if FUR_SHADOW_STRENGTH > 0.0:
                    shift = max(1, int(round(0.45 * r_med)))
                    sdx = int(round(-float(up_n[0]) * shift))
                    sdy = int(round(-float(up_n[1]) * shift))
                    if sdx or sdy:
                        Msh = np.float32([[1.0, 0.0, sdx], [0.0, 1.0, sdy]])
                        cov_shift = cv2.warpAffine(cov_f, Msh, (fw, fh), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    else:
                        cov_shift = cov_f
                    sh = cv2.GaussianBlur(cov_shift, (0, 0), max(0.55, 0.50 * r_med))
                    sh_base = np.clip(sh * FUR_SHADOW_STRENGTH, 0.0, 0.50).astype(np.float32)
                    sh = sh_base * gate_s * (1.0 - fur_a)
                    out_s *= (1.0 - sh)[..., None]
                out_s += fur_a[..., None] * (fur_rgb - out_s)
                painted_s = painted[fyt:fyb, fxl:fxr]
                painted_s += under_w * (1.0 - painted_s)
                extras_s = extras[fyt:fyb, fxl:fxr]
                extras_s += np.maximum(fur_a, under_w * 0.0) * (1.0 - extras_s)
                fur_layers.append({
                    "y0": fyt, "y1": fyb, "x0": fxl, "x1": fxr,
                    "cov_f": cov_f.astype(np.float32), "sh_base": sh_base,
                    "fur_rgb": fur_rgb.astype(np.float32),
                })

            upper_clip = None
            if seated and waist is not None:
                upper_clip = (waist["upper"].astype(np.float32) * clip_gate)
            group_main = [(x, y, r) for (x, y, r, cm) in fur_circles if cm == 0]
            group_upper = [(x, y, r) for (x, y, r, cm) in fur_circles if cm == 1]
            if group_main:
                render_fur_group(group_main, None, 0)
            if group_upper:
                render_fur_group(group_upper, upper_clip, 7)

        if (not fur_cache_hit) and fur_key is not None:
            state.fur_cache = (fur_key, fur_layers)

        # ---- suit buttons (snowman: 3 black coal buttons down the chest)
        if buttons_on and not back_view and not pose_gate:
            try:
                _draw_coal_buttons(out, painted, extras, clip_gate, clean_s, upper, c2s,
                                   up_len, sw, bright, wb_eff, prot_s)
            except Exception:
                pass

        # ---- belt + buckle (only inside the garment mask; skipped when gated)
        if not pose_gate and belt_on:
            if seated:
                if waist is not None:
                    belt_px = int(self._belt_blend_boundary(
                        out, painted, extras, xs, ys, waist, clip_gate, gray, greyL,
                        L_low_med, bright, wb_eff, prot_s, belt_h,
                        buckle=not back_view))
                    belt_drawn = belt_px > 0
            else:
                belt_px = int(self._belt_blend(
                    out, painted, fx0, fy0, bw, bh, xs, ys, hip_mid, belt_dir, up_n,
                    clean_s, clip_gate, belt_h, gray, greyL, L_low_med, bright, wb_eff, prot_s,
                    belt_half_span=float(np.hypot(right_vec[0], right_vec[1])) * 0.86,
                    state=state, buckle=not back_view))
                belt_drawn = belt_px > 0
                if belt_drawn:
                    extras = np.maximum(extras, np.clip(painted - alpha_red, 0.0, 1.0))

        # ---- frame noise on everything painted (folded into the final write-back)
        sigma = float(scene["noise"]) * NOISE_SCALE
        if suit_cfg is not None:
            # suits: no per-pixel random noise (fabric texture is deterministic)
            sigma = 0.0
        if sigma > 0.05:
            noise = np.empty((bh, bw), dtype=np.float32)
            cv2.randn(noise, 0.0, sigma)
            noise *= painted
            noise3 = cv2.merge((noise, noise, noise))
            cv2.add(out, noise3, dst=out)
        # Hard scene-relative chroma cap on every recoloured fabric pixel
        # (including feathered edges and sensor noise): chroma <= scene p99 * 1.3.
        cap_c = max(4.0, float(scene.get("chroma_p99", 55.0)) * 1.3) - 0.5
        cap_L = max(L_MIN, float(ring_L) - 0.30)
        if cfg is not None and light_suit:
            cap_L = min(l_max_c - 1.5, 89.0)
        clamp_mask = ((painted > 0.0) | (alpha_red > 0.0)) & (extras < 0.5)
        out8 = cv2.convertScaleAbs(out, alpha=1.0, beta=0.499)
        if bool(clamp_mask.any()):
            try:
                out_c = out * (1.0 / 255.0)
                np.clip(out_c, 0.0, 1.0, out=out_c)
                lab_c = cv2.cvtColor(out_c, cv2.COLOR_BGR2LAB)
                l_over = clamp_mask & (lab_c[..., 0] > cap_L)
                a_c = lab_c[..., 1]
                b_c = lab_c[..., 2]
                ch2 = a_c * a_c + b_c * b_c
                c_over = clamp_mask & (ch2 > cap_c * cap_c)
                mod = l_over | c_over
                if bool(mod.any()):
                    if bool(l_over.any()):
                        lab_c[..., 0] = np.where(l_over, cap_L, lab_c[..., 0])
                    if bool(c_over.any()):
                        ys, xs = np.nonzero(c_over)
                        sc = cap_c / np.maximum(np.sqrt(ch2[ys, xs]), 1e-6)
                        lab_c[ys, xs, 1] = a_c[ys, xs] * sc
                        lab_c[ys, xs, 2] = b_c[ys, xs] * sc
                    ys, xs = np.nonzero(mod)
                    if len(ys) * 4 < bh * bw:
                        px = np.ascontiguousarray(lab_c[ys, xs].reshape(-1, 1, 3))
                        out[ys, xs] = cv2.cvtColor(px, cv2.COLOR_LAB2BGR).reshape(-1, 3) * 255.0
                    else:
                        bgr_c = cv2.cvtColor(lab_c, cv2.COLOR_LAB2BGR) * 255.0
                        out[ys, xs] = bgr_c[ys, xs]
                    out8 = cv2.convertScaleAbs(out, alpha=1.0, beta=0.499)
            except Exception:
                pass

        # HARD INVARIANT: recolouring/fur/belt/shadow/noise may only change
        # pixels inside this person's garment mask (clean_s); nothing outside it
        # (background, laptop, skin, face, other people) is touched.
        changed_garment = np.any(out8 != roi_u8, axis=2)
        stray = changed_garment & (~clean_s)
        if bool(stray.any()):
            raise AssertionError(f"recolor changed {int(stray.sum())} pixels outside the garment mask")

        # ---- debug / acceptance statistics (actual output pixels)
        if DEBUG_STATS:
            # ---- debug / acceptance statistics (actual output pixels)
            try:
                stat_mask = (soft >= SOFT_CHROMA_THR) & (prot_s > 0.5) & clean_s
                fabric_mask = stat_mask & (extras < 0.5)
                new_chroma_p95 = new_chroma_max = orig_chroma_p95 = 0.0
                if int(fabric_mask.sum()) >= 10:
                    lab_new_img = cv2.cvtColor(out8, cv2.COLOR_BGR2LAB).astype(np.float32)
                    L_new = lab_new_img[..., 0] * (100.0 / 255.0)
                    new_mean = float(L_new[fabric_mask].mean())
                    ch_new = np.hypot(lab_new_img[..., 1] - 128.0, lab_new_img[..., 2] - 128.0)
                    lab_orig_img = cv2.cvtColor(roi_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
                    L_orig = lab_orig_img[..., 0] * (100.0 / 255.0)
                    orig_mean = float(L_orig[fabric_mask].mean())
                    ch_orig = np.hypot(lab_orig_img[..., 1] - 128.0, lab_orig_img[..., 2] - 128.0)
                    new_chroma_p95 = float(np.percentile(ch_new[fabric_mask], 95.0))
                    new_chroma_max = float(ch_new[fabric_mask].max())
                    orig_chroma_p95 = float(np.percentile(ch_orig[fabric_mask], 95.0))
                else:
                    orig_mean = new_mean = 0.0
                # halo: added chroma where soft mask < 0.6 (compare before/after)
                hsv_o = cv2.cvtColor(roi_u8, cv2.COLOR_BGR2HSV)
                hsv_n = cv2.cvtColor(out8, cv2.COLOR_BGR2HSV)
                chroma_o = hsv_o[..., 1].astype(np.float32) * hsv_o[..., 2].astype(np.float32) / 255.0
                chroma_n = hsv_n[..., 1].astype(np.float32) * hsv_n[..., 2].astype(np.float32) / 255.0
                changed = np.any(out8 != roi_u8, axis=2)
                halo_mask = (soft < SOFT_CHROMA_THR) & ((chroma_n > chroma_o + 1.5) | changed)
                halo_n = int(halo_mask.sum())
                # red-dominant pixels newly added on skin / face / background
                of = out8.astype(np.float32)
                b_, g_, r_ = of[..., 0], of[..., 1], of[..., 2]
                red_now = (r_ > g_ + 14.0) & (r_ > b_ + 10.0) & (r_ > 45.0) & changed
                face_mask = prot_s < 0.5
                skin_mask = skin_s > 0.5
                bg_mask = ~clean_s
                red_skin = int((red_now & skin_mask).sum())
                red_face = int((red_now & face_mask).sum())
                red_bg = int((red_now & bg_mask).sum())
                hues = hsv_n[..., 0].astype(np.float32) * 2.0
                hred = ((fabric_mask) & (hsv_n[..., 1] > 60) & (hsv_n[..., 2] > 35)
                        & ((hues <= 15.0) | (hues >= 345.0)))
                if int(hred.sum()) >= 5:
                    hh_ = hues[hred]
                    hh_ = np.where(hh_ > 180.0, hh_ - 360.0, hh_)
                    hue_deg = float(np.median(hh_))
                else:
                    hue_deg = 0.0
                state.debug = {
                    "bbox": (int(fx0), int(fy0), int(bw), int(bh)),
                    "soft": soft,
                    "soft_lt06_changed": halo_n,
                    "red_on_skin": red_skin,
                    "red_on_face": red_face,
                    "red_on_bg": red_bg,
                    "orig_mean_L": orig_mean,
                    "new_mean_L": new_mean,
                    "hue_deg": hue_deg,
                    "ring_mean_L": ring_L,
                    "scene_ring_mean_L": float(scene.get("ring_L_mean", scene["scene_L"])),
                    "dark": bool(orig_mean < DARK_MEAN_L),
                    "back_view": bool(back_view),
                    "shirtless": bool(shirtless),
                    "placket_drawn": bool(placket_drawn),
                    "seated": bool(seated),
                    "waist_found": bool(waist is not None),
                    "belt_drawn": bool(belt_drawn),
                    "buckle_drawn": bool(belt_drawn and not back_view),
                    "belt_follows_boundary": bool(seated and belt_drawn and waist is not None),
                    "hem_drawn": bool(hem_drawn),
                    "hat": hat_dbg,
                    "collar_added": int(collar_added),
                    "pose_gate": bool(pose_gate),
                    "non_upright": bool(non_upright),
                    "garment_mask": (int(fx0), int(fy0), clean_s.copy()),
                    "changed_mask": (int(fx0), int(fy0), changed_garment.copy()),
                    "fabric_mask": (int(fx0), int(fy0),
                                    ((alpha_red >= 0.85) & (extras < 0.05) & clean_s & (soft >= 0.90))),
                    "skin_mask": (int(fx0), int(fy0), (skin_s > 0.5)),
                    "scene_chroma_p99": float(scene.get("chroma_p99", 0.0)),
                    "scene_chroma_cap": float(scene.get("chroma_p99", 0.0)) * 1.3,
                    "new_chroma_p95": new_chroma_p95,
                    "new_chroma_max": new_chroma_max,
                    "orig_chroma_p95": orig_chroma_p95,
                    "fur_pixels": int(fur_px_accum),
                    "belt_pixels": int(belt_px),
                    "belt_geom_px": int(getattr(state, "_tmp_belt_geom", 0)),
                    "belt_span": float(getattr(state, "_tmp_belt_span", 0.0)),
                    "plk_cov": float(plk_cov),
                    "hem_cov": float(hem_cov),
                    "scene_L_p97": float(scene.get("L_p97", 0.0)),
                    # centre-stripe geometry for the round-5 pixel check
                    "stripe_geom": (float(hip_mid[0]), float(hip_mid[1]),
                                    float(up_vec[0]), float(up_vec[1]),
                                    float(right_vec[0]), float(right_vec[1]),
                                    float(sw), float(np.hypot(*up_vec))),
                }
                if waist is not None:
                    wc = waist["center"]
                    vc = waist["valid_cols"]
                    state.debug["waist_center"] = [float(wc[0] + fx0), float(wc[1] + fy0)]
                    state.debug["waist_span"] = [int(vc.min() + fx0), int(vc.max() + fx0)]
                    state.debug["waist_yrange"] = [float(np.nanmin(waist["boundary"][vc]) + fy0),
                                                   float(np.nanmax(waist["boundary"][vc]) + fy0)]
                    state.debug["hip_mid"] = [float(hip_mid[0]), float(hip_mid[1])]
            except Exception:
                state.debug = {"error": True, "back_view": bool(back_view), "seated": bool(seated)}

        else:
            state.debug = {"back_view": bool(back_view), "seated": bool(seated),
                           "shirtless": bool(shirtless)}
            if suit_cfg is not None:
                state.debug["suit_skip_reason"] = "drawn"

        if suit_cfg is not None:
            state.suit_drawn = True
            state.suit_reason = "drawn"
            state.suit_path = "drawn"
        else:
            state.suit_drawn = False
            state.suit_reason = "no_suit"
            state.suit_path = "no_suit"

        img[fy0:fy0 + bh, fx0:fx0 + bw] = out8
        if not DEBUG_STATS:
            state.empty_cache_ver = None
            rn_c = frame.get("right_n")
            if rn_c is None:
                rn_c = _unit(right_vec)
            active_c = np.asarray(sc, dtype=np.float32) > 0.3
            kp_rel_c = np.asarray(kp, dtype=np.float32) - np.asarray(hip_mid, dtype=np.float32)[None, :]
            state.render_cache = {
                "seg_version": state.seg_version,
                "hip": [float(hip_mid[0]), float(hip_mid[1])],
                "sw": float(sw),
                "up": np.asarray(up_n, dtype=np.float32).copy(),
                "right": np.asarray(rn_c, dtype=np.float32).copy(),
                "pose_gate": bool(pose_gate),
                "non_upright": bool(non_upright),
                "scene_sig": self._scene_sig(scene),
                "scene": {
                    "bright": float(scene.get("bright", 1.0)),
                    "L_p97": float(scene.get("L_p97", 0.0)),
                    "chroma_p99": float(scene.get("chroma_p99", 0.0)),
                    "cast_blue": float(scene.get("cast_blue", 0.0)),
                    "noise": float(scene.get("noise", 0.0)),
                    "wb_eff": np.asarray(scene.get("wb_eff", (1.0, 1.0, 1.0)), dtype=np.float32).copy(),
                },
                "active": active_c.copy(),
                "kp_rel": kp_rel_c.copy(),
                "x0": int(fx0), "y0": int(fy0),
                "work": out8.copy(),
                "mask": np.any(out8 != roi_u8, axis=2).astype(np.uint8) * 255,
                "hat_head": state.hat_head,
                "back_view": bool(back_view),
                "seated": bool(seated),
                "suit_drawn": bool(state.suit_drawn),
                "suit_reason": str(state.suit_reason),
                "suit_path": str(getattr(state, "suit_path", "drawn")),
                "suit_clean_px": int(state.suit_clean_px),
                "suit_mean_L": float(state.suit_mean_L),
                "suit_mask_prob": float(getattr(state, "suit_mask_prob", 0.0) or 0.0),
            }

    # ---- belt builder (works on a small belt sub-bbox)
    def _belt_blend(self, out, painted, fx0, fy0, bw, bh, xs, ys, hip_mid, belt_dir, up_n,
                    clean_s, combo_f, belt_h, gray, greyL, med_low, bright, wb_eff, prot_s,
                    belt_half_span=None, state=None, buckle=True):
        half_h = 0.5 * belt_h
        cxr = xs - hip_mid[0]
        cyr = ys - hip_mid[1]
        s_n = cxr * up_n[0] + cyr * up_n[1]
        band_mask = clean_s & (np.abs(s_n) <= half_h)
        if int(band_mask.sum()) < 8:
            return 0
        s_t = cxr * belt_dir[0] + cyr * belt_dir[1]
        if belt_half_span is not None and belt_half_span > 2.0:
            # Stable span from the smoothed body width, inset 12% so mask-edge
            # jitter does not repeatedly clip the belt and flicker its count.
            span = float(belt_half_span) * 0.88
            if state is not None:
                s_t_b = s_t[band_mask]
                raw_half = 0.5 * (float(np.percentile(s_t_b, 99.5)) - float(np.percentile(s_t_b, 0.5)))
                if state.belt_span_ema is None:
                    state.belt_span_ema = raw_half
                else:
                    state.belt_span_ema += 0.12 * (raw_half - state.belt_span_ema)
                span = min(span, 0.90 * float(state.belt_span_ema))
            lo, hi = -span, span
        else:
            s_t_b = s_t[band_mask]
            lo, hi = float(np.percentile(s_t_b, 0.5)), float(np.percentile(s_t_b, 99.5))
        if hi - lo < 2.0 * belt_h:
            return 0
        # Require the belt centre line to lie inside the garment mask (occluded
        # lap/desk/arm -> no belt at all, rather than flickering scraps).
        span_n = max(8, int(round(hi - lo)))
        ss = np.linspace(lo, hi, span_n)
        for off_n in (-0.75 * half_h, 0.0, 0.75 * half_h):
            bx_ = hip_mid[0] + ss * belt_dir[0] + off_n * up_n[0] - fx0
            by_ = hip_mid[1] + ss * belt_dir[1] + off_n * up_n[1] - fy0
            bix = np.clip(np.round(bx_).astype(np.int32), 0, bw - 1)
            biy = np.clip(np.round(by_).astype(np.int32), 0, bh - 1)
            if float((combo_f[biy, bix] > 0.5).mean()) < 0.95:
                return 0
        # belt sub-bbox in sub-bbox pixel coords
        bh_half = max(half_h, BUCKLE_HALF_FRAC * belt_h) + 2.0
        rows = np.abs(ys[:, 0] - hip_mid[1]) <= bh_half + 0.6 * abs(up_n[1]) * belt_h
        cols = np.abs(xs[0, :] - hip_mid[0]) <= (0.5 * (hi - lo) + bh_half)
        ry = np.nonzero(rows)[0]
        cx = np.nonzero(cols)[0]
        if len(ry) < 2 or len(cx) < 2:
            return 0
        sn_b = s_n[np.ix_(ry, cx)]
        st_b0 = s_t[np.ix_(ry, cx)]
        keep_r = (np.abs(sn_b) <= bh_half).any(axis=1)
        keep_c = ((np.abs(sn_b) <= bh_half) & (st_b0 >= lo - 2.0) & (st_b0 <= hi + 2.0)).any(axis=0)
        ry = ry[keep_r]
        cx = cx[keep_c]
        if len(ry) < 2 or len(cx) < 2:
            return 0
        y0b, y1b = int(ry[0]), int(ry[-1]) + 1
        x0b, x1b = int(cx[0]), int(cx[-1]) + 1
        sn = s_n[y0b:y1b, x0b:x1b]
        st_b = s_t[y0b:y1b, x0b:x1b]
        cf = combo_f[y0b:y1b, x0b:x1b]
        Lb_s = greyL[gray[y0b:y1b, x0b:x1b]]

        d_n = np.abs(sn)
        band_a = np.clip((half_h - d_n) / max(1.0, 0.35 * belt_h) + 0.5, 0.0, 1.0)
        band_a *= ((st_b >= lo) & (st_b <= hi)).astype(np.float32)
        geom_px = int((band_a * prot_s[y0b:y1b, x0b:x1b] > 0.25).sum())
        if state is not None:
            state._tmp_belt_geom = geom_px
            state._tmp_belt_span = float(hi - lo)
        band_a *= cf * prot_s[y0b:y1b, x0b:x1b]
        if float(band_a.max()) < 0.02:
            return 0
        # Heavily occluded belt (arm/laptop/desk cuts away >25% of the band):
        # skip it cleanly instead of drawing flickering scraps across occluders.
        vis_px = int((band_a > 0.25).sum())
        if geom_px > 0 and vis_px < 0.75 * geom_px:
            return 0
        L_belt = np.clip(BELT_L_BASE * bright + BELT_L_GAIN * (Lb_s - med_low), 3.0, 30.0)
        grey = _grey_from_L100(L_belt)
        col = grey[..., None] * (255.0 * (0.5 + 0.5 * wb_eff))[None, None, :]
        out_a = band_a.copy()

        bh_k = BUCKLE_HALF_FRAC * belt_h
        if buckle and bh_k >= 2.0:
            d_sq = np.maximum(np.abs(st_b), np.abs(sn))
            bk_a = np.clip((bh_k - d_sq) + 0.5, 0.0, 1.0) * cf
            if float(bk_a.max()) > 0.02:
                inner = np.clip((bh_k * 0.66 - d_sq) + 0.5, 0.0, 1.0)
                top = np.clip((0.15 * bh_k - sn) * 0.5 + 0.5, 0.0, 1.0)
                Lg = np.clip((52.0 + 16.0 * top) * bright + 0.20 * (Lb_s - med_low), 18.0, 86.0)
                Lg *= 0.80 + 0.20 * inner
                glab = np.empty((y1b - y0b, x1b - x0b, 3), np.float32)
                glab[..., 0] = Lg
                glab[..., 1] = 34.0 * (0.75 + 0.25 * inner)
                glab[..., 2] = 52.0 * (0.82 + 0.18 * inner)
                gold = cv2.cvtColor(glab, cv2.COLOR_LAB2BGR)
                np.clip(gold, 0.0, None, out=gold)
                gold *= 255.0 * wb_eff[None, None, :]
                edge = np.clip((1.0 - inner) * 1.2, 0.0, 1.0)
                gold *= (1.0 - 0.30 * edge)[..., None]
                col = col + bk_a[..., None] * (gold - col)
                out_a = out_a + bk_a * (1.0 - out_a)

        out[y0b:y1b, x0b:x1b] += out_a[..., None] * (np.clip(col, 0.0, 255.0) - out[y0b:y1b, x0b:x1b])
        painted[y0b:y1b, x0b:x1b] += out_a * (1.0 - painted[y0b:y1b, x0b:x1b])
        return int((out_a > 0.25).sum())

    def _belt_blend_boundary(self, out, painted, extras, xs, ys, waist, gate, gray, greyL,
                             med_low, bright, wb_eff, prot_s, belt_h, buckle=True):
        """Seated belt: follows the actual visible upper/lower garment boundary
        column by column, clipped to the clothes mask/gate; no extrapolated lap line."""
        boundary = waist["boundary"]
        cols = waist["valid_cols"]
        half_h = 0.5 * belt_h
        bh, bw = gray.shape
        ys1 = ys[:, 0]
        band_a = np.zeros((bh, bw), dtype=np.float32)
        for x in cols:
            yb = float(boundary[x])
            if not math.isfinite(yb):
                continue
            d = np.abs(ys1 - yb)
            band_a[:, x] = np.clip((half_h - d) / max(1.0, 0.35 * belt_h) + 0.5, 0.0, 1.0)
        band_a *= gate * prot_s
        if float(band_a.max()) < 0.02:
            return 0
        Lb_s = greyL[gray]
        L_belt = np.clip(BELT_L_BASE * bright + BELT_L_GAIN * (Lb_s - med_low), 3.0, 30.0)
        grey = _grey_from_L100(L_belt)
        col = grey[..., None] * (255.0 * (0.5 + 0.5 * wb_eff))[None, None, :]
        out_a = band_a.copy()

        bh_k = BUCKLE_HALF_FRAC * belt_h
        bxc, byc = waist["center"]
        tang = waist["tangent"]
        norm = np.array([-tang[1], tang[0]], dtype=np.float64)
        if buckle and bh_k >= 2.0:
            dx = xs - float(bxc)
            dy = ys - float(byc)
            st = dx * float(tang[0]) + dy * float(tang[1])
            sn = dx * float(norm[0]) + dy * float(norm[1])
            d_sq = np.maximum(np.abs(st), np.abs(sn))
            bk_a = np.clip((bh_k - d_sq) + 0.5, 0.0, 1.0) * gate * prot_s
            if float(bk_a.max()) > 0.02:
                inner = np.clip((bh_k * 0.66 - d_sq) + 0.5, 0.0, 1.0)
                top = np.clip((0.15 * bh_k - sn) * 0.5 + 0.5, 0.0, 1.0)
                Lg = np.clip((52.0 + 16.0 * top) * bright + 0.20 * (Lb_s - med_low), 18.0, 86.0)
                Lg *= 0.80 + 0.20 * inner
                glab = np.empty((bh, bw, 3), np.float32)
                glab[..., 0] = Lg
                glab[..., 1] = 34.0 * (0.75 + 0.25 * inner)
                glab[..., 2] = 52.0 * (0.82 + 0.18 * inner)
                gold = cv2.cvtColor(glab, cv2.COLOR_LAB2BGR)
                np.clip(gold, 0.0, None, out=gold)
                gold *= 255.0 * wb_eff[None, None, :]
                edge = np.clip((1.0 - inner) * 1.2, 0.0, 1.0)
                gold *= (1.0 - 0.30 * edge)[..., None]
                col = col + bk_a[..., None] * (gold - col)
                out_a = out_a + bk_a * (1.0 - out_a)

        out += out_a[..., None] * (np.clip(col, 0.0, 255.0) - out)
        painted += out_a * (1.0 - painted)
        extras += out_a * (1.0 - extras)
        return int((out_a > 0.25).sum())

# --------------------------------------------------------------------------- module API
_RENDERER = None


def get_renderer(workers=DEFAULT_WORKERS):
    global _RENDERER
    if _RENDERER is None or _RENDERER.workers != int(workers):
        if _RENDERER is not None:
            _RENDERER.close()
        _RENDERER = RecolorRenderer(workers=int(workers))
    return _RENDERER


def close_renderer():
    global _RENDERER
    if _RENDERER is not None:
        _RENDERER.close()
        _RENDERER = None


def draw_frame(img, people, scale=1.0, now=None, stats=None, workers=DEFAULT_WORKERS):
    """Draw recoloured clothes + hat for every person in `people` (in place).

    Returns {"seg_ms", "seg_n", "recolor_ms"}; seg_ms is time spent in
    synchronous segmentation this frame (0 when segmentation runs in workers).
    """
    r = get_renderer(workers)
    return r.draw_frame(img, people, scale=scale, now=now, stats=stats)
