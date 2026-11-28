import os
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
from PIL import Image, ImageDraw
SP=HERE
IDS=np.arange(28,43)
C=np.array([[1003.3,1059.2,1270.3],[1003.7,1066.4,1267.2],[1010.5,1072.7,1246.1],[1007.9,1063.3,1246.5],[968.8,1088.3,1342.7],[1010.3,1072.8,1246.3],[1008.7,1064.4,1248.5],[1004.5,1145.1,1557.9],[1001.2,1138.8,1536.8],[987.6,1125.3,1520.3],[986.5,1124.3,1519.4],[987.9,1117.4,1497.0],[994.2,1101.4,1356.2],[981.6,1089.0,1343.9],[980.1,1087.5,1342.4]])
R=C-C.min(0)
pc=lambda W: W@C.T
ra=lambda W: np.max(W[:,None,:]*R[None,:,:],axis=2)
l2a=lambda W: np.sqrt((W**2)@(R**2).T)       # ||w*r||2 (proyecto)
l2b=lambda W: np.sqrt(W@(R**2).T)            # sqrt(sum w r^2)
def stab(W):
    a=IDS[np.argmin(pc(W),1)]; b=IDS[np.argmin(ra(W),1)]; return np.where(a==b,a,0)
def overlay(page,box,cal,rules,name):
    crop=Image.open(f"{SP}/pg-{page}.png").convert("L").crop(box); g=np.asarray(crop)
    x0,y0,ytop,xr=cal; outs=[]
    for title,fn in rules:
        H,Wd=g.shape; yy,xx=np.mgrid[0:H,0:Wd]; w2=(xx-x0)/(xr-x0); w1=(y0-yy)/(y0-ytop)
        ins=(w1>=0)&(w2>=0)&(w1+w2<=1)
        Wm=np.column_stack([w1[ins],w2[ins],1-w1[ins]-w2[ins]]); v=fn(Wm)
        lab=np.full(g.shape,-1); lab[ins]=IDS[np.argmin(v,1)] if v.ndim==2 else v
        e=np.zeros_like(ins); e[:-1]|=(lab[:-1]!=lab[1:])&ins[:-1]&ins[1:]; e[:,:-1]|=(lab[:,:-1]!=lab[:,1:])&ins[:,:-1]&ins[:,1:]
        a=np.stack([g]*3,-1).copy(); a[e]=[230,0,0]; im=Image.fromarray(a); d=ImageDraw.Draw(im)
        for s in np.unique(lab[ins]):
            ys,xs=np.nonzero(lab==s)
            if len(xs)>30: d.text((int(np.median(xs))+8,int(np.median(ys))+8),str(s),fill=(230,0,0))
        d.text((5,5),title,fill=(0,0,200)); outs.append(im)
    cv=Image.new("RGB",(sum(i.width for i in outs)+10*(len(outs)-1),outs[0].height),"white"); x=0
    for im in outs: cv.paste(im,(x,0)); x+=im.width+10
    cv.save(f"{SP}/overlay_{name}.png")
overlay(6,(431,199,1165,770),(24,551,17,722),[("Fig8 vs PC==RA (0 = desacuerdo)",stab)],"fig8")
overlay(5,(412,1620,1075,2180),(75.5,511,30,625),[("Fig5 vs ||w*r||2 (proyecto)",l2a),("Fig5 vs sqrt(sum w r^2)",l2b)],"fig5b")
