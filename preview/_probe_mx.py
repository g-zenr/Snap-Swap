import cv2, numpy as np, math, sys
sys.path.insert(0,'.')
import facetrace as ft
im = cv2.imread('testimg/r9/wide_room_6p.png')
p,x0,y0=ft._crop_square(im,538,231,260)
r=ft._lm_detect(p,256); pts,bs,M=r
pts_src=np.empty((len(pts),2)); pts_src[:,0]=x0+pts[:,0]*260; pts_src[:,1]=y0+pts[:,1]*260
def stats(tag, patch, x0,y0, side):
    import mediapipe as mp
    rgb=cv2.cvtColor(cv2.resize(patch,(256,256)),cv2.COLOR_BGR2RGB)
    res=ft._load_landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
    if not res.face_landmarks: print(tag,'miss'); return
    L=np.array([[q.x,q.y] for q in res.face_landmarks[0]])
    Ls=np.empty_like(L); Ls[:,0]=x0+L[:,0]*side; Ls[:,1]=y0+L[:,1]*side
    Mx=np.array(res.facial_transformation_matrixes[0])[:3,:3]
    er,el=Ls[468],Ls[473]
    eroll=math.degrees(math.atan2(el[1]-er[1],el[0]-er[0]))
    em=0.5*(er+el)
    print(tag,'eye',np.round(em,1),'eye_roll',round(eroll,1),'M rows',np.round(Mx,2).tolist())
    for nm,R in [('M',Mx),('MT',Mx.T)]:
        print('   ',nm,'yaw',round(math.degrees(math.atan2(-R[2,0],R[2,2])),1),'pitch',round(math.degrees(math.asin(np.clip(R[2,1],-1,1))),1),'roll',round(math.degrees(math.atan2(R[1,0],R[0,0])),1))
    # nose offset rel face sides
    fw=np.hypot(*(Ls[454]-Ls[234])); 
    across=(Ls[454]-Ls[234])/max(fw,1e-6); down=np.array([-across[1],across[0]])
    print('    fw',round(fw,1),'nose_u',round(float(np.dot(Ls[4]-0.5*(Ls[234]+Ls[454]),across))/fw,3),'nose_v',round(float(np.dot(Ls[4]-em,down))/fw,3),'jawOpen',round([c.score for c in res.face_blendshapes[0] if c.category_name=='jawOpen'][0],2))
# baseline crop
stats('base', p, x0,y0,260)
# rotate +25
for ang in (-30, 30):
    Mrot=cv2.getRotationMatrix2D((float(0.5*(x0+pts[:,0].mean()*260)), float(0.5*(y0+pts[:,1].mean()*260))), ang, 1.0)
    rot=cv2.warpAffine(im,Mrot,(im.shape[1],im.shape[0]))
    q,xa,ya=ft._crop_square(rot,538,231,260)
    stats(f'rot{ang}',q,xa,ya,260)
