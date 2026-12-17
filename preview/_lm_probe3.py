import cv2, numpy as np, pickle, os, math, time
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision as mpv
opts = mpv.FaceLandmarkerOptions(
    base_options=mpp.BaseOptions(model_asset_path='models/face_landmarker.task'),
    running_mode=mpv.RunningMode.IMAGE, num_faces=1,
    min_face_detection_confidence=0.05, min_face_presence_confidence=0.05,
    output_face_blendshapes=True, output_facial_transformation_matrixes=True)
lm = mpv.FaceLandmarker.create_from_options(opts)
cache = pickle.load(open('preview/_r9_eval_poses.pkl', 'rb'))

def get(name):
    p = 'testimg/r9/' + name
    im = cv2.imread(p)
    k = f'{name}:{os.path.getsize(p)}:{int(os.stat(p).st_mtime)}'
    d = cache[k][0]
    return im, np.array(d['keypoints'], float), np.array(d['scores'], float), np.array(d['bbox'], float)

def run(patch, gamma=1.0):
    if gamma != 1.0:
        patch = np.clip(255.0 * (patch.astype(np.float32) / 255.0) ** gamma, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(cv2.resize(patch, (256, 256), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    return bool(res.face_landmarks)

for name in ['grey_hoodie_warm.png', 'grey_hoodie_cool.png', 'seated_front34_cool.png', 'seated_back34_warm.png', 'seated_back34_cool.png', 'profile_woman_cool.png', 'shorts_tee_cool.png', 'side_desk_warm.png', 'dark_coat_cool.png', 'shorts_tee_warm.png', 'side_desk_cool.png', 'profile_woman_warm.png']:
    im, kp, sc, bbox = get(name)
    H, W = im.shape[:2]
    x1, y1, x2, y2 = bbox
    # search crops: centre candidates around keypoint mean and bbox top, sides
    kpc = np.mean(kp[:5], axis=0)
    cands = []
    for cc in (kpc, np.array([0.5 * (x1 + x2), y1 + 0.14 * (y2 - y1)]), np.array([0.5 * (x1 + x2), y1 + 0.20 * (y2 - y1)])):
        for side in (110, 140, 170, 200, 240):
            for gam in (1.0, 0.6):
                cands.append((cc, side, gam))
    hits = []
    for cc, side, gam in cands:
        cx, cy = cc
        xa = int(cx - side / 2); ya = int(cy - side / 2); xb = xa + int(side); yb = ya + int(side)
        if xa < 0 or ya < 0 or xb > W or yb > H:
            continue
        if run(im[ya:yb, xa:xb], gam):
            hits.append((int(cc[0]), int(cc[1]), side, gam))
    print('==', name, 'bbox', np.round(bbox).astype(int).tolist(), 'kpc', np.round(kpc).astype(int).tolist())
    print('   hits', len(hits), hits[:8])
