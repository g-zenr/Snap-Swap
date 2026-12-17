import cv2, numpy as np, math, time, sys
sys.path.insert(0,'.')
import facetrace as ft
im = cv2.imread('testimg/r9/shorts_tee_warm.png')
p,x0,y0=ft._crop_square(im,625,305,200)
r=ft._lm_detect(p,256)
pts,bs,M=r
for nm,i in [('33',33),('263',263),('468',468),('473',473),('1',1),('4',4),('61',61),('291',291),('152',152),('234',234),('454',454),('10',10)]:
    print(nm, round(x0+pts[i,0]*200,1), round(y0+pts[i,1]*200,1))
print('bs open', round(bs.get('jawOpen',0),2))
# yunet tests on several crops
import itertools
for nm,path in [('shorts_warm','testimg/r9/shorts_tee_warm.png'),('shorts_cool','testimg/r9/shorts_tee_cool.png'),('seated_warm','testimg/r9/seated_front34_warm.png'),('side_desk_warm','testimg/r9/side_desk_warm.png'),('profile_w','testimg/r9/profile_woman_warm.png'),('dark_cool','testimg/r9/dark_coat_cool.png')]:
    im=cv2.imread(path)
    best=None
    for cx,cy,side in [(625,305,200),(625,305,240),(610,300,160),(600,220,160),(580,220,200),(640,300,200),(660,300,180),(690,300,180),(700,290,180),(700,330,200),(650,360,180)]:
        p,x0,y0=ft._crop_square(im,cx,cy,side)
        f=ft._yunet_detect(p)
        if f is not None:
            print(nm,'yunet hit',cx,cy,side,'score',round(float(f[14]),2),'bbox',[round(v) for v in f[:4]])
            break
    else:
        print(nm,'yunet miss all')
