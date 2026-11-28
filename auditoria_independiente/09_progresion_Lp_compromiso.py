"""Progresion del conjunto de compromiso (Zeleny): distancia L_p al ideal en el
espacio de regrets ponderados x_k = w_k r_k, de p=1 (PC) a p=inf (RA)."""
import numpy as np
IDS=np.arange(28,43)
C=np.array([[1003.3,1059.2,1270.3],[1003.7,1066.4,1267.2],[1010.5,1072.7,1246.1],[1007.9,1063.3,1246.5],[968.8,1088.3,1342.7],[1010.3,1072.8,1246.3],[1008.7,1064.4,1248.5],[1004.5,1145.1,1557.9],[1001.2,1138.8,1536.8],[987.6,1125.3,1520.3],[986.5,1124.3,1519.4],[987.9,1117.4,1497.0],[994.2,1101.4,1356.2],[981.6,1089.0,1343.9],[980.1,1087.5,1342.4]])
R=C-C.min(0)
N=300; i,j=np.meshgrid(np.arange(N),np.arange(N),indexing="ij"); up,dn=(i+j)<=N-1,(i+j)<=N-2
w1=np.concatenate([(3*i[up]+1)/(3*N),(3*i[dn]+2)/(3*N)]); w2=np.concatenate([(3*j[up]+1)/(3*N),(3*j[dn]+2)/(3*N)])
W=np.column_stack([w1,w2,1-w1-w2]); X=R[:,None,:]*W[None]
for p in [1,1.5,2,3,5,10,20,np.inf]:
    obj = X.max(2) if np.isinf(p) else (X**p).sum(2)
    win=IDS[np.argmin(obj,0)]; u,c=np.unique(win,return_counts=True)
    print(f"p={p:<5} n={len(u)} " + " ".join(f"{a}:{100*b/len(W):.1f}%" for a,b in zip(u,c)))
