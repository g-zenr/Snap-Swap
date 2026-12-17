import cv2, numpy as np, math, time, sys
sys.path.insert(0,'.')
import facetrace as ft
im = cv2.imread('testimg/r9/shorts_tee_warm.png')
h,w = im.shape[:2]; print(w,h)
crop = im[150:450, 480:800]
cv2.imwrite('preview/_probe_crop.png', crop)
# test various crops
for cx,cy,side in [(625,300,160),(625,305,200),(625,310,240),(600,300,200),(650,300,180),(625,280,140)]:
    p,x0,y0=ft._crop_square(im,cx,cy,side)
    t=time.perf_counter(); r=ft._lm_detect(p,256); ms=(time.perf_counter()-t)*1000
    if r is None: print(cx,cy,side,'miss',round(ms,1)); continue
    pts,bs,M=r
    pts_src=np.empty((len(pts),2)); pts_src[:,0]=x0+pts[:,0]*side; pts_src[:,1]=y0+pts[:,1]*side
    tr=ft.trace_from_landmarks(pts_src,bs,M,0.0)
    print(cx,cy,side,'HIT',round(ms,1),'eye',np.round(tr.eye_mid,1),'fw',round(tr.fw,1),'yaw',round(tr.yaw,1),'pitch',round(tr.pitch,1),'roll',round(math.degrees(tr.roll),1))
