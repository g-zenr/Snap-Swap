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
im = cv2.imread('testimg/r9/wide_room_6p.png')
H,W = im.shape[:2]
# person0 in wide_room_6p: kpc (541,244), side 124
cx,cy,side = 541,244,166
xa=int(cx-side/2); ya=int(cy-side/2)
patch = im[ya:ya+side, xa:xa+side]
for S in (192,256):
    rgb = cv2.cvtColor(cv2.resize(patch,(S,S),interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    t=time.perf_counter()
    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks:
        print(S,'miss'); continue
    print('S',S,'ms',(time.perf_counter()-t)*1000, 'nlm', len(res.face_landmarks[0]), 'nbs', len(res.face_blendshapes[0]) if res.face_blendshapes else 0)
    L = res.face_landmarks[0]
    pts = np.array([[p.x, p.y, p.z] for p in L])
    def P(i): return (round(float(pts[i,0]*side+xa),1), round(float(pts[i,1]*side+ya),1), round(float(pts[i,2]*side),3))
    for nm,i in [('1',1),('4',4),('2',2),('168',168),('152',152),('234',234),('454',454),('10',10),('468',468),('473',473),('33',33),('263',263),('61',61),('291',291),('13',13),('14',14),('17',17),('0',0)]:
        print(' ',nm,P(i))
    M = np.array(res.facial_transformation_matrixes[0])
    print(' M shape', M.shape, np.round(M,3).tolist()[:3])
    bs = {c.category_name: round(float(c.score),3) for c in res.face_blendshapes[0]}
    print(' bs', {k:v for k,v in bs.items() if k in ('jawOpen','eyeBlinkLeft','eyeBlinkRight','mouthSmileLeft','mouthSmileRight')})
    if S==256: break
