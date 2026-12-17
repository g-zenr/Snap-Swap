import time, cv2, numpy as np, pickle, os, math, sys
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision as mpv
opts = mpv.FaceLandmarkerOptions(
    base_options=mpp.BaseOptions(model_asset_path='models/face_landmarker.task'),
    running_mode=mpv.RunningMode.IMAGE, num_faces=1,
    min_face_detection_confidence=0.25, min_face_presence_confidence=0.25,
    output_face_blendshapes=True, output_facial_transformation_matrixes=True)
lm = mpv.FaceLandmarker.create_from_options(opts)
cache = pickle.load(open('preview/_r9_eval_poses.pkl', 'rb'))


def crop_for(im, kp, sc):
    H, W = im.shape[:2]
    vis = [i for i in range(5) if sc[i] > 0.2]
    pts = kp[:5].astype(float)
    eye = np.hypot(*(pts[2] - pts[1])) if (1 in vis and 2 in vis) else 0
    ear = np.hypot(*(pts[4] - pts[3])) if (3 in vis and 4 in vis) else 0
    if eye > 4:
        cen = 0.5 * (pts[1] + pts[2]); side = eye * 3.4
    elif ear > 4:
        cen = 0.5 * (pts[3] + pts[4]); side = ear * 2.0
    else:
        cen = pts[0]; side = 40
    side = max(side, 24)
    cx, cy = cen[0], cen[1] + 0.10 * side
    x0 = int(round(cx - side / 2)); y0 = int(round(cy - side / 2))
    x1 = x0 + int(side); y1 = y0 + int(side)
    px0 = max(0, -x0); py0 = max(0, -y0); px1 = max(0, x1 - W); py1 = max(0, y1 - H)
    patch = im[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    if patch.size == 0:
        return None
    if px0 or py0 or px1 or py1:
        patch = cv2.copyMakeBorder(patch, py0, py1, px0, px1, cv2.BORDER_REPLICATE)
    S = 256
    rgb = cv2.cvtColor(cv2.resize(patch, (S, S), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    return rgb, (x0, y0, side)


for name in ['wide_room_6p.png', 'seated_front34_warm.png', 'seated_front34_cool.png', 'shorts_tee_warm.png',
             'grey_hoodie_warm.png', 'profile_woman_warm.png', 'side_desk_cool.png', 'dark_coat_warm.png',
             'back_hoodie_warm.png', 'seated_back34_warm.png', 'wide_room_5p.png']:
    p = 'testimg/r9/' + name
    im = cv2.imread(p); H, W = im.shape[:2]
    k = f'{name}:{os.path.getsize(p)}:{int(os.stat(p).st_mtime)}'
    dets = cache.get(k)
    if dets is None:
        print('nocache', name); continue
    out = []
    for d in dets:
        kp = np.array(d['keypoints'], float); sc = np.array(d['scores'], float)
        r = crop_for(im, kp, sc)
        if r is None:
            out.append('NOCROP'); continue
        rgb, (x0, y0, side) = r
        t = time.perf_counter()
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        ms = (time.perf_counter() - t) * 1000
        if res.face_landmarks:
            L = np.array([[q.x, q.y, q.z] for q in res.face_landmarks[0]], float)
            M = np.array(res.facial_transformation_matrixes[0]).reshape(4, 4)
            R = M[:3, :3]
            yaw = math.degrees(math.atan2(-R[2, 0], R[2, 2]))
            pitch = math.degrees(math.asin(max(-1, min(1, R[2, 1]))))
            roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
            bs = {c.category_name: c.score for c in res.face_blendshapes[0]}
            nx = L[1, 0] * side + x0; ny = L[1, 1] * side + y0
            ex = np.hypot((L[33, 0] - L[263, 0]) * side, (L[33, 1] - L[263, 1]) * side)
            # which image eye is left? index 33 = right eye outer in image (person's right eye?)
            print('   raw yaw', yaw, 'e0', L[33, :2] * side + (x0, y0), 'e1', L[263, :2] * side + (x0, y0), 'kpeyes', kp[1], kp[2])
            out.append(f'OK yaw={yaw:+.0f} pit={pitch:+.0f} roll={roll:+.0f} jaw={bs.get("jawOpen", 0):.2f} bl={bs.get("eyeBlinkLeft", 0):.1f}/{bs.get("eyeBlinkRight", 0):.1f} nose=({nx:.0f},{ny:.0f}) eye={ex:.0f} {ms:.0f}ms')
        else:
            out.append(f'NO {ms:.0f}ms')
    print(name, ' | '.join(out[:3]))
