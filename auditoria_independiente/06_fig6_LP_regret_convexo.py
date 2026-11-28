"""?Existe ALGUNA funcion de regret g creciente y convexa (forma de la Fig. 2),
aplicada a los regrets defuzzificados de la tabla, tal que PC no lineal
min_i sum_k w_k g(r_ik) reproduzca las regiones de la Fig. 6?
Se muestrean puntos del interior de cada region del escaneo y se plantea un
LP en los valores de g. Control: mismo procedimiento con la Fig. 4 (g lineal
debe ser factible)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linprog

SP = HERE
IDS = np.arange(28, 43)
C = np.array([
    [1003.3, 1059.2, 1270.3], [1003.7, 1066.4, 1267.2], [1010.5, 1072.7, 1246.1],
    [1007.9, 1063.3, 1246.5], [968.8, 1088.3, 1342.7], [1010.3, 1072.8, 1246.3],
    [1008.7, 1064.4, 1248.5], [1004.5, 1145.1, 1557.9], [1001.2, 1138.8, 1536.8],
    [987.6, 1125.3, 1520.3], [986.5, 1124.3, 1519.4], [987.9, 1117.4, 1497.0],
    [994.2, 1101.4, 1356.2], [981.6, 1089.0, 1343.9], [980.1, 1087.5, 1342.4]])
R = np.round(C - C.min(0), 1)
V = np.unique(R)                       # nodos donde se define g
idx = np.searchsorted(V, R)            # R[i,k] = V[idx[i,k]]
M = len(V)


def sample_regions(page, box, cal, seeds, erode=8, step=5):
    g = np.asarray(Image.open(f"{SP}/pg-{page}.png").convert("L").crop(box))
    x0, y0, ytop, xr = cal
    H, Wd = g.shape
    yy, xx = np.mgrid[0:H, 0:Wd]
    w2 = (xx - x0) / (xr - x0)
    w1 = (y0 - yy) / (y0 - ytop)
    inside = (w1 > 0.004) & (w2 > 0.004) & (w1 + w2 < 0.996)
    free = inside & ~ndimage.binary_dilation(g < 150, iterations=2)
    lab, n = ndimage.label(free)
    pts, labels = [], []
    for sol, (s2, s1) in seeds.items():
        # pixel libre mas cercano a la semilla
        px = np.array([x0 + s2 * (xr - x0), y0 - s1 * (y0 - ytop)])
        cand = np.argwhere(free)
        yx = cand[np.argmin(((cand[:, ::-1] - px) ** 2).sum(1))]
        comp = lab == lab[yx[0], yx[1]]
        core = ndimage.binary_erosion(comp, iterations=(1 if sol == 30 else erode))
        sel = core & (yy % (1 if sol == 30 else step) == 0) & (xx % (1 if sol == 30 else step) == 0)
        ww = np.column_stack([w1[sel], w2[sel], 1 - w1[sel] - w2[sel]])
        pts.append(ww); labels += [sol] * len(ww)
    return np.vstack(pts), np.array(labels)


def lp_fit(Wp, lab, convex=True, soft=False):
    """Variables: g(V_0..V_{M-1}) [, eps | slacks]. g(0)=0, g(96.6)=1."""
    nS = len(Wp)
    rows, rhs = [], []
    nv = M + (nS if soft else 1)
    # restricciones de region: sum_k w_k (g(r_jk) - g(r_ik)) >= eps  (o >= -slack_s)
    for s in range(nS):
        i = int(lab[s] - 28)
        for j in range(15):
            if j == i:
                continue
            a = np.zeros(nv)
            for k in range(3):
                a[idx[j, k]] -= Wp[s, k]
                a[idx[i, k]] += Wp[s, k]
            if soft:
                a[M + s] = -1.0           # w.(Gi-Gj) - slack <= 0
                rows.append(a); rhs.append(0.0)
            else:
                a[M] = 1.0                # w.(Gi-Gj) + eps <= 0
                rows.append(a); rhs.append(0.0)
    # monotonia
    for m in range(M - 1):
        a = np.zeros(nv); a[m] = 1; a[m + 1] = -1
        rows.append(a); rhs.append(0.0)
    # convexidad: (g_{m+1}-g_m)/dv1 >= (g_m-g_{m-1})/dv0
    if convex:
        for m in range(1, M - 1):
            d0, d1 = V[m] - V[m - 1], V[m + 1] - V[m]
            a = np.zeros(nv)
            a[m - 1] += -1 / d0; a[m] += 1 / d0 + 1 / d1; a[m + 1] += -1 / d1
            rows.append(a); rhs.append(0.0)
    Aeq = np.zeros((2, nv)); Aeq[0, 0] = 1; Aeq[1, np.searchsorted(V, 96.6)] = 1
    beq = [0, 1]
    bounds = [(0, None)] * M + ([(0, None)] * nS if soft else [(None, 1)])
    c = np.zeros(nv)
    if soft:
        c[M:] = 1.0
    else:
        c[M] = -1.0
    res = linprog(c, A_ub=np.array(rows), b_ub=rhs, A_eq=Aeq, b_eq=beq,
                  bounds=bounds, method="highs")
    return res


def accuracy(gvals, Wp, lab):
    G = gvals[idx]
    pred = IDS[np.argmin(Wp @ G.T, 1)]
    return np.mean(pred == lab), pred


# ---- Fig. 6 (pag. 5) ----
cal6 = (54.5, 481.5, 9, 625)
seeds6 = {32: (0.06, 0.86), 42: (0.45, 0.51), 28: (0.55, 0.30), 29: (0.30, 0.37),
          31: (0.30, 0.12), 30: (0.115, 0.012)}
W6, L6 = sample_regions(5, (412, 2343, 1075, 2860), cal6, seeds6, erode=6)
print("Fig6 muestras por region:", {int(s): int((L6 == s).sum()) for s in np.unique(L6)})

for desc, mask in [("todas las regiones", np.ones(len(L6), bool)),
                   ("sin la region 30", L6 != 30)]:
    for convex in (True, False):
        r = lp_fit(W6[mask], L6[mask], convex=convex)
        print(f"  Fig6 {desc:20s} convexa={convex!s:5}: status={r.status} "
              f"eps_max={(-r.fun if r.status == 0 else float('nan')):.5f}")

rs = lp_fit(W6, L6, convex=True, soft=True)
g_fit = rs.x[:M]
acc, pred = accuracy(g_fit, W6, L6)
print(f"  Ajuste blando (g convexa): exactitud {100*acc:.1f}% de las muestras")
for s in np.unique(L6):
    m = L6 == s
    u, c = np.unique(pred[m], return_counts=True)
    print(f"    region {s}: clasificada como {dict(zip(u.tolist(), c.tolist()))}")
print("  g ajustada (r: g):", {float(v): round(float(x), 4) for v, x in zip(V, g_fit)
                           if v <= 100})

# ---- Control: Fig. 4 con g libre (deberia ser factible: g lineal) ----
cal4 = (65 + 2, 462 + 2, 14 + 2, 602 - 2)
seeds4 = {32: (0.08, 0.85), 28: (0.6, 0.3), 31: (0.3, 0.3), 30: (0.01, 0.03)}
W4, L4 = sample_regions(5, (412, 973, 1060, 1490), cal4, seeds4, erode=6)
print("\nControl Fig4 muestras:", {int(s): int((L4 == s).sum()) for s in np.unique(L4)})
r = lp_fit(W4, L4, convex=True)
print(f"  Fig4 g convexa: status={r.status} eps_max={(-r.fun if r.status==0 else float('nan')):.5f}")
glin = V / 96.6
acc4, _ = accuracy(glin, W4, L4)
print(f"  Fig4 con g lineal (PC puro): exactitud {100*acc4:.2f}% de las muestras")
np.save(f"{SP}/g_fit_fig6.npy", np.column_stack([V, g_fit]))
