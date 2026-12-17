import cv2, numpy as np, math, time
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision as mpv
opts = mpv.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path='models/face_landmarker.task'), running_mode=mpv.RunningMode.IMAGE, num_faces=1, min_face_detection_confidence=0.05, min_face_presence_confidence=0.05, output_face_blendshapes=True, output_facial_transformation_matrixes=True)
lm = mpv.FaceLandmarker.create_from_options(opts)
import pickle
cache = pickle.load(open('preview/_r9_eval_poses.pkl','rb'))
import glob
for nm in ['shorts_tee_warm','seated_front34_warm','wide_room_6p','dark_coat_warm','side_desk_warm']:
    im = cv2.imread(f'testimg/r9/{nm}.png')
    key = [k for k in cache if k.split(':')[0]==nm+'.png']
    det = cache[key[0]][0]
    kp = np.array(det['keypoints']); sc=np.array(det['scores'])
    vis=[i for i in range(5) if sc[i]>0.3]
    kpc = kp[:5].mean(axis=0)
    side=160
    xa=int(kpc[0]-side/2); ya=int(kpc[1]-side/2)
    patch=im[max(0,ya):ya+side, max(0,xa):xa+side]
    rgb=cv2.cvtColor(cv2.resize(patch,(256,256)),cv2.COLOR_BGR2RGB)
    t=time.perf_counter()
    res=lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
    ms=(time.perf_counter()-t)*1000
    if not res.face_landmarks:
        print(nm,'miss'); continue
    L=res.face_landmarks[0]; pts=np.array([[p.x,p.y] for p in L])
    M=np.array(res.facial_transformation_matrixes[0]); R=M[:3,:3]
    print(nm,'ms',round(ms,1),'nlm',len(L),'R',np.round(R,2).tolist(),'yaw',round(math.degrees(math.atan2(-R[2,0],R[2,2])),1),'pitch',round(math.degrees(math.asin(np.clip(R[2,1],-1,1))),1),'rollM',round(math.degrees(math.atan2(R[1,0],R[0,0])),1))
    er,el=pts[468],pts[473]
    print('  eye roll',round(math.degrees(math.atan2(el[1]-er[1],el[0]-er[0])),1),'eye dx',round(float(el[0]-er[0]),3),'fw',round(float(np.hypot(*(pts[454]-pts[234]))),3),'eye_d',round(float(np.hypot(*(el-er))),3))
    bs={c.category_name:round(float(c.score),2) for c in res.face_blendshapes[0]}
    print('  bs',bs.get('jawOpen'),bs.get('eyeBlinkLeft'),bs.get('eyeBlinkRight'))
