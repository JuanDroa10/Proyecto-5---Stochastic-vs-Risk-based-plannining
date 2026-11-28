"""Robustez de los conjuntos de etiquetas a perturbaciones pequenas de los costos
(ruido uniforme +-delta en PTE x10^6; la tabla esta redondeada a 0,1)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np
rng=np.random.default_rng(12345)
IDS=np.arange(28,43)
C0=np.array([[1003.3,1059.2,1270.3],[1003.7,1066.4,1267.2],[1010.5,1072.7,1246.1],[1007.9,1063.3,1246.5],[968.8,1088.3,1342.7],[1010.3,1072.8,1246.3],[1008.7,1064.4,1248.5],[1004.5,1145.1,1557.9],[1001.2,1138.8,1536.8],[987.6,1125.3,1520.3],[986.5,1124.3,1519.4],[987.9,1117.4,1497.0],[994.2,1101.4,1356.2],[981.6,1089.0,1343.9],[980.1,1087.5,1342.4]])
N=200; i,j=np.meshgrid(np.arange(N),np.arange(N),indexing="ij"); up,dn=(i+j)<=N-1,(i+j)<=N-2
w1=np.concatenate([(3*i[up]+1)/(3*N),(3*i[dn]+2)/(3*N)]); w2=np.concatenate([(3*j[up]+1)/(3*N),(3*j[dn]+2)/(3*N)])
W=np.column_stack([w1,w2,1-w1-w2])
def sets(C):
    R=C-C.min(0)
    pc=IDS[np.argmin(np.einsum('ik,nk->in',C,W),0)]
    ra=IDS[np.argmin(np.max(R[:,None,:]*W[None],2),0)]
    return pc,ra
for d in (0.05,0.25,0.5,1.0):
    cntp={}; cntr={}; eqp=eqr=0; share42=[]; share33=[]
    for _ in range(300):
        pc,ra=sets(C0+rng.uniform(-d,d,C0.shape))
        sp,sr=set(pc.tolist()),set(ra.tolist())
        for s in sp: cntp[s]=cntp.get(s,0)+1
        for s in sr: cntr[s]=cntr.get(s,0)+1
        eqp+=sp=={28,30,31,32}; eqr+=sr=={28,29,30,31,32,33,42}
        share42.append(np.mean(ra==42)); share33.append(np.mean(ra==33))
    f=lambda c:{int(k):round(v/3) for k,v in sorted(c.items())}
    print(f"delta=+-{d}: PC set==Fig4 en {eqp/3:.0f}% | RA set==Fig7 en {eqr/3:.0f}% | "
          f"RA area 42: mediana {100*np.median(share42):.1f}% [p5 {100*np.percentile(share42,5):.1f}, p95 {100*np.percentile(share42,95):.1f}] | "
          f"RA area 33 mediana {100*np.median(share33):.3f}%")
    print(f"     % de corridas en que aparece cada sol. -> PC {f(cntp)}  RA {f(cntr)}")
