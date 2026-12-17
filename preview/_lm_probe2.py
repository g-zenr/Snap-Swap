import cv2, numpy as np, pickle, os, math
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision as mpv
opts = mpv.FaceLandmarkerOptions(
    base_options=mpp.BaseOptions(model_asset_path='models/face_landmarker.task'),
    running_mode=mpv.RunningMode.IMAGE, num_faces=1,
    min_face_detection_confidence=0.1, min_face_presence_confidence=0.1,
    output_face_blendshapes=True, output_facial_transformation_matrixes=True)
lm = mpv.FaceLandmarker.create_from_options(opts)
cache = pickle.load(open('preview/_r9_eval_poses.pkl', 'rb'))

def get(name):
    p = 'testimg/r9/' + name
    im = cv2.imread(p)
    k = f'{name}:{os.path.getsize(p)}:{int(os.stat(p).st_mtime)}'
    d = cache[k][0]
    return im, np.array(d['keypoints'], float), np.array(d['scores'], float), np.array(d['bbox'], float)

def run(patch):
    rgb = cv2.cvtColor(cv2.resize(patch, (256, 256), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks:
        return None
    L = np.array([[q.x, q.y, q.z] for q in res.face_landmarks[0]], float)
    M = np.array(res.facial_transformation_matrixes[0]).reshape(4, 4)
    R = M[:3, :3]
    yaw = math.degrees(math.atan2(-R[2, 0], R[2, 2]))
    pitch = math.degrees(math.asin(max(-1, min(1, R[2, 1]))))
    roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return L, (yaw, pitch, roll)

for name in ['seated_front34_warm.png', 'shorts_tee_warm.png', 'dark_coat_warm.png', 'grey_hoodie_warm.png', 'profile_woman_warm.png', 'side_desk_cool.png', 'wide_room_6p.png']:
    im, kp, sc, bbox = get(name)
    H, W = im.shape[:2]
    print('==', name, 'bbox', np.round(bbox), 'kp0-4', np.round(kp[:5]).astype(int).tolist(), 'scores', np.round(sc[:7], 2).tolist())
    eye = np.hypot(*(kp[2] - kp[1])); ear = np.hypot(*(kp[4] - kp[3]))
    print('   eye', round(eye, 1), 'ear', round(ear, 1))
    # try a grid of crop centres/sizes around keypoint centre
    cen = np.mean(kp[:5], axis=0)
    for mult in (2.4, 3.2, 4.2, 5.5):
        for dy in (-0.1, 0.0, 0.15, 0.3):
            side = max(eye, ear * 0.55, 30) * mult
            cx = cen[0]; cy = cen[1] + dy * side
            x0 = int(cx - side / 2); y0 = int(cy - side / 2)
            x1 = int(cx + side / 2); y1 = int(cy + side / 2)
            if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
                continue
            patch = im[y0:y1, x0:x1]
            r = run(patch)
            if r:
                print(f'   HIT mult={mult} dy={dy} side={side:.0f} yaw/pit/roll={tuple(round(v) for v in r[1])}')
