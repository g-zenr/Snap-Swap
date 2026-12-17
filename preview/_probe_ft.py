import cv2, numpy as np, math, time, pickle, sys
sys.path.insert(0,'.')
import facetrace as ft, recolor
cache = pickle.load(open('preview/_r9_eval_poses.pkl','rb'))
for nm in ['shorts_tee_warm','shorts_tee_cool','seated_front34_warm','wide_room_6p','dark_coat_warm','dark_coat_cool','side_desk_warm','profile_woman_warm']:
    im = cv2.imread(f'testimg/r9/{nm}.png'); H,W=im.shape[:2]
    key = [k for k in cache if k.split(':')[0]==nm+'.png']
    det = cache[key[0]][0]
    kp=np.array(det['keypoints'],dtype=np.float32); sc=np.array(det['scores'],dtype=np.float32); bbox=np.array(det['bbox'],dtype=np.float32)
    hw = 40.0
    try:
        hi = __import__('outfit')._head_info(kp*1.0, sc, type('P',(),{'bbox':bbox,'keypoints':kp})(), 1.0, 1.0)
        if hi is not None: hw=float(hi[2])
    except Exception as e: pass
    kpc = ft._kp_face_centre(kp, sc)
    bbox_src = recolor._keypoint_bbox(kp, sc, type('P',(),{'bbox':bbox})(), 1.0, 1.0)
    cands = ft.FaceTracer._crop_candidates(kp, sc, bbox_src, hw)
    print(nm,'kpc',np.round(kpc,1),'hw',round(hw,1),'bbox',np.round(bbox_src,1),'cands',[(round(c[0]),round(c[1]),round(c[2])) for c in cands])
    for (cx,cy,side) in cands[:3]:
        p,x0,y0 = ft._crop_square(im, cx, cy, side)
        t=time.perf_counter(); r=ft._lm_detect(p,256); ms=(time.perf_counter()-t)*1000
        if r is None: print('   cand',round(cx),round(cy),round(side),'miss',round(ms,1)); continue
        pts_n,bs,M = r
        pts_src=np.empty((len(pts_n),2)); pts_src[:,0]=x0+pts_n[:,0]*side; pts_src[:,1]=y0+pts_n[:,1]*side
        tr=ft.trace_from_landmarks(pts_src,bs,M,0.0)
        Mx=np.array(M)[:3,:3]
        print('   cand',round(cx),round(cy),round(side),'HIT',round(ms,1),'eye',np.round(tr.eye_mid,1),'fw',round(tr.fw,1),'yaw',round(tr.yaw,1),'pitch',round(tr.pitch,1),'roll',round(math.degrees(tr.roll),1),'open',round(tr.mouth_open,2),'blink',round(tr.blink_L,2),round(tr.blink_R,2),'R02',round(float(Mx[0,2]),2),'R20',round(float(Mx[2,0]),2))
        break
    else:
        p,x0,y0=ft._crop_square(im, kpc[0], kpc[1]+0.05*hw, 2.9*hw)
        f=ft._yunet_detect(p); print('   yunet', None if f is None else f[:4])
