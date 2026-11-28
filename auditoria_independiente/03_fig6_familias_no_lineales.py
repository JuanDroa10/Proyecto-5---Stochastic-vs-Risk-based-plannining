"""Figura 6: ?existe una funcion de regret no lineal (creciente, convexa, con
tramo lineal cerca de 0 como la Fig. 2) que haga aparecer la solucion 42 en
PC no lineal  min_i sum_k w_k g(r_ik) ?  Objetivo: conjunto de etiquetas de
la Fig. 6 = {28,29,30,31,32,42}."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np

IDS = np.arange(28, 43)
C = np.array([
    [1003.3, 1059.2, 1270.3], [1003.7, 1066.4, 1267.2], [1010.5, 1072.7, 1246.1],
    [1007.9, 1063.3, 1246.5], [968.8, 1088.3, 1342.7], [1010.3, 1072.8, 1246.3],
    [1008.7, 1064.4, 1248.5], [1004.5, 1145.1, 1557.9], [1001.2, 1138.8, 1536.8],
    [987.6, 1125.3, 1520.3], [986.5, 1124.3, 1519.4], [987.9, 1117.4, 1497.0],
    [994.2, 1101.4, 1356.2], [981.6, 1089.0, 1343.9], [980.1, 1087.5, 1342.4]])
R = C - C.min(0)
TARGET = {28, 29, 30, 31, 32, 42}

# centroides de igual area (N=400 -> 160k puntos)
N = 400
i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
up, dn = (i + j) <= N - 1, (i + j) <= N - 2
w1 = np.concatenate([(3*i[up]+1)/(3*N), (3*i[dn]+2)/(3*N)])
w2 = np.concatenate([(3*j[up]+1)/(3*N), (3*j[dn]+2)/(3*N)])
W = np.column_stack([w1, w2, 1-w1-w2])


def run(G):
    win = IDS[np.argmin(G @ W.T, axis=0)]
    u, c = np.unique(win, return_counts=True)
    return {int(a): 100*b/len(W) for a, b in zip(u, c)}, win


def fmt(sh):
    return " ".join(f"{s}:{v:.2f}" for s, v in sh.items())


print("F1  g(r)=r^p")
for p in [1, 1.5, 2, 2.5, 2.8, 3, 3.5, 4, 5, 6]:
    sh, _ = run(R**p)
    print(f"  p={p:<4} 42={sh.get(42,0):6.2f}%  set==Fig6:{set(sh)==TARGET!s:5}  {fmt(sh)}")

print("\nF2  g(r)= r si r<T ;  r + k (r-T)^2 si r>=T   (r en PTE x10^6; continua, convexa)")
hits = []
for T in [0, 5, 10, 15, 20, 25, 28, 30, 40]:
    for k in [0.05, 0.2, 1, 5]:
        G = np.where(R < T, R, R + k*(R-T)**2)
        sh, _ = run(G)
        ok = set(sh) == TARGET
        if ok:
            hits.append((T, k, sh))
        print(f"  T={T:<3} k={k:<5} 42={sh.get(42,0):6.2f}% 30={sh.get(30,0):5.2f}% "
              f"set==Fig6:{ok!s:5} {sorted(sh)}")

print("\nF3  ec.(3) literal con cambio de unidad u (r/u): r/u<1 lineal, si no (r/u)^2")
for u in [0.1, 1, 5, 10, 20, 30, 50, 100]:
    x = R/u
    sh, _ = run(np.where(x < 1, x, x**2))
    print(f"  u={u:<5} 42={sh.get(42,0):6.2f}% set={sorted(sh)}")

print("\nF4  g(r)=exp(r/tau)-1")
for tau in [5, 10, 15, 20, 30, 50, 100]:
    sh, _ = run(np.expm1(R/tau))
    print(f"  tau={tau:<4} 42={sh.get(42,0):6.2f}% 30={sh.get(30,0):5.2f}% "
          f"set==Fig6:{set(sh)==TARGET!s:5} {sorted(sh)}")

print("\nParametros F2 que reproducen EXACTAMENTE el conjunto de etiquetas de la Fig. 6:")
for T, k, sh in hits:
    print(f"  T={T}, k={k}: {fmt(sh)}")

# Prueba analitica para p=3 con w3=0 (borde w_SC1 + w_SC2 = 1):
p = 3
lo = R[42-28, 1]**p / (R[28-28, 0]**p - R[42-28, 0]**p)       # 42 vence a 28
hi = (R[32-28, 1]**p - R[42-28, 1]**p) / R[42-28, 0]**p        # 42 vence a 32
print(f"\np=3, w3=0: 42 vence a 28 si w1/w2>{lo:.3f}; vence a 32 si w1/w2<{hi:.3f}"
      f" -> intervalo w1 en ({lo/(1+lo):.3f}, {hi/(1+hi):.3f}) (no vacio)")
