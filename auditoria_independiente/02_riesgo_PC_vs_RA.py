"""Afirmacion 3 del articulo: 'PC tiende a recomendar decisiones mas riesgosas'.
Se compara, en TODO el simplex (centroides de igual area), la decision PC vs la
decision RA bajo varias medidas de riesgo que NO son la funcion objetivo de
ninguno de los dos metodos (para evitar tautologias)."""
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
N = 1200  # centroides de sub-triangulos de igual area
i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
up, dn = (i + j) <= N - 1, (i + j) <= N - 2
w1 = np.concatenate([(3*i[up]+1)/(3*N), (3*i[dn]+2)/(3*N)])
w2 = np.concatenate([(3*j[up]+1)/(3*N), (3*j[dn]+2)/(3*N)])
W = np.column_stack([w1, w2, 1 - w1 - w2])
pc = np.argmin(np.einsum("ik,nk->in", C, W), axis=0)
ra = np.argmin(np.max(R[:, None, :] * W[None, :, :], axis=2), axis=0)
diff = pc != ra
n = len(W)
print(f"PC y RA difieren en {100*diff.mean():.2f}% del area")

rp, rr = R[pc], R[ra]           # vectores de regret de la decision elegida
Wd, rpd, rrd = W[diff], rp[diff], rr[diff]


def cmp(name, a, b):
    """a=metrica PC, b=metrica RA, solo donde difieren. Menor = menos riesgo."""
    worse = np.mean(a > b + 1e-12) * 100
    better = np.mean(a < b - 1e-12) * 100
    print(f"  {name:58s} PC peor en {worse:6.2f}% | PC mejor en {better:6.2f}% "
          f"| media PC {a.mean():7.2f} vs RA {b.mean():7.2f}")


print("\nZona de desacuerdo (porcentajes sobre esa zona):")
cmp("E[regret] = sum w r   (objetivo PC: tautologico)", (Wd*rpd).sum(1), (Wd*rrd).sum(1))
cmp("max_k w r             (objetivo RA: tautologico)", (Wd*rpd).max(1), (Wd*rrd).max(1))
cmp("max_k r  (minimax regret clasico, SIN pesos)", rpd.max(1), rrd.max(1))
cmp("regret si ocurre el escenario MENOS probable", rpd[np.arange(len(Wd)), Wd.argmin(1)],
    rrd[np.arange(len(Wd)), Wd.argmin(1)])
kstar = Wd.argmax(1)
mask = np.ones_like(Wd, bool); mask[np.arange(len(Wd)), kstar] = False
cmp("max regret fuera del escenario MAS probable", np.where(mask, rpd, -1).max(1),
    np.where(mask, rrd, -1).max(1))
cmp("desv. estandar del regret (ponderada)",
    np.sqrt((Wd*(rpd - (Wd*rpd).sum(1, keepdims=True))**2).sum(1)),
    np.sqrt((Wd*(rrd - (Wd*rrd).sum(1, keepdims=True))**2).sum(1)))

# Tabla de pares (PC->RA) en la zona de desacuerdo
print("\nPares (PC elige, RA elige) en zona de desacuerdo, % del area total:")
pairs, cnt = np.unique(np.column_stack([IDS[pc[diff]], IDS[ra[diff]]]), axis=0, return_counts=True)
for (a, b), c in sorted(zip(map(tuple, pairs), cnt), key=lambda x: -x[1]):
    print(f"  PC {a} -> RA {b}: {100*c/n:6.2f}%   max r: {R[a-28].max():6.1f} vs {R[b-28].max():6.1f}"
          f"   r_PC={R[a-28]}  r_RA={R[b-28]}")

print("\nMinimax regret clasico (sin pesos):", {int(s): float(R[i].max()) for i, s in enumerate(IDS) if R[i].max() < 50})
print("  -> elige siempre", IDS[np.argmin(R.max(1))], "(independiente de w)")
