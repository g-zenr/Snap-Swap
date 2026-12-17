import cv2, numpy as np, pickle, os, math, time
cache = pickle.load(open('preview/_r9_eval_poses.pkl', 'rb'))
det = cv2.FaceDetectorYN.create('models/face_detection_yunet_2023mar.onnx', '', (320, 320), 0.35)


def get(name):
    p = 'testimg/r9/' + name
    im = cv2.imread(p)
    k = f'{name}:{os.path.getsize(p)}:{int(os.stat(p).st_mtime)}'
    d = cache[k][0]
    return im, np.array(d['keypoints'], float), np.array(d['scores'], float), np.array(d['bbox'], float)


for name in ['wide_room_6p.png', 'seated_front34_warm.png', 'seated_front34_cool.png', 'shorts_tee_warm.png', 'shorts_tee_cool.png',
             'dark_coat_warm.png', 'dark_coat_cool.png', 'grey_hoodie_warm.png', 'grey_hoodie_cool.png', 'profile_woman_warm.png',
             'profile_woman_cool.png', 'side_desk_warm.png', 'side_desk_cool.png', 'seated_back34_warm.png', 'seated_back34_cool.png',
             'back_shorts_warm.png', 'back_hoodie_cool.png', 'back_hoodie_warm.png']:
    im, kp, sc, bbox = get(name)
    H, W = im.shape[:2]
    dets = cache[f'{name}:{os.path.getsize("testimg/r9/" + name)}:{int(os.stat("testimg/r9/" + name).st_mtime)}']
    res = []
    for d in dets[:2]:
        kp = np.array(d['keypoints'], float); sc = np.array(d['scores'], float); bbox = np.array(d['bbox'], float)
        x1, y1, x2, y2 = bbox
        kpc = np.mean(kp[:5], axis=0)
        hit = None
        for side in (60, 90, 120, 160, 220, 300):
            cx = int(kpc[0]); cy = int(kpc[1] + 0.05 * side)
            xa = max(0, cx - side // 2); ya = max(0, cy - side // 2); xb = min(W, xa + side); yb = min(H, ya + side)
            if xb - xa < side or yb - ya < side:
                continue
            patch = im[ya:yb, xa:xb]
            S = 320
            patch = cv2.resize(patch, (S, S), interpolation=cv2.INTER_LINEAR)
            det.setInputSize((S, S))
            _, faces = det.detect(patch)
            if faces is not None and len(faces):
                f = faces[int(np.argmax(faces[:, 14]))]
                s = side / float(S)
                pts = f[4:14].reshape(5, 2) * s + (xa, ya)
                hit = (side, round(float(f[14]), 2), np.round(pts[1:3]).astype(int).tolist(), np.round(pts[3]).astype(int).tolist(), int(round(f[2] * s)), np.round(pts[:2]).astype(int).tolist())
                break
        res.append(hit)
    print(name, 'kp_eye>>', [(np.round(np.array(d['keypoints'])[1:3]).astype(int).tolist()) for d in dets[:2]], '=>', res)
