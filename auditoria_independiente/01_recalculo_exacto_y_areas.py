"""Verificacion independiente (no reutiliza codigo del proyecto).

1) Regrets y dominancia con aritmetica exacta (Fraction).
2) Regiones PC lineal como poligonos exactos (recorte de semiplanos) -> areas exactas.
3) Fracciones de AREA (muestreo en centroides de sub-triangulos iguales) para
   PC, L2, RA y PC no lineal literal, frente a las fracciones de PUNTOS de malla
   que reporta el proyecto.
4) Estabilidad PC==RA (Fig. 8) en area.
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))

from fractions import Fraction as F
import numpy as np

IDS = list(range(28, 43))
RAW = {
    28: ("1003.3", "1059.2", "1270.3"), 29: ("1003.7", "1066.4", "1267.2"),
    30: ("1010.5", "1072.7", "1246.1"), 31: ("1007.9", "1063.3", "1246.5"),
    32: ("968.8", "1088.3", "1342.7"), 33: ("1010.3", "1072.8", "1246.3"),
    34: ("1008.7", "1064.4", "1248.5"), 35: ("1004.5", "1145.1", "1557.9"),
    36: ("1001.2", "1138.8", "1536.8"), 37: ("987.60", "1125.3", "1520.3"),
    38: ("986.5", "1124.3", "1519.4"), 39: ("987.9", "1117.4", "1497.0"),
    40: ("994.2", "1101.4", "1356.2"), 41: ("981.6", "1089.0", "1343.9"),
    42: ("980.1", "1087.5", "1342.4"),
}
Cq = {s: [F(x) for x in RAW[s]] for s in IDS}
ideal = [min(Cq[s][k] for s in IDS) for k in range(3)]
Rq = {s: [Cq[s][k] - ideal[k] for k in range(3)] for s in IDS}
print("Ideales:", [float(x) for x in ideal],
      "argmin:", [min(IDS, key=lambda s: Cq[s][k]) for k in range(3)])
print("Regrets:")
for s in IDS:
    print(f"  {s}: {[float(x) for x in Rq[s]]}")

# --- Dominancia estricta (costos) ---
dom = {s: [t for t in IDS if t != s and all(Cq[t][k] <= Cq[s][k] for k in range(3))
           and any(Cq[t][k] < Cq[s][k] for k in range(3))] for s in IDS}
nd = [s for s in IDS if not dom[s]]
print("No dominadas:", nd)
print("Dominadas:", {s: dom[s] for s in IDS if dom[s]})


# --- Poligonos exactos de PC lineal en coordenadas (w2, w1) ---
def clip(poly, a, b, c):
    """Mantiene a*x + b*y + c <= 0 (x=w2, y=w1). Exacto con Fraction."""
    out = []
    n = len(poly)
    for idx in range(n):
        P, Q = poly[idx], poly[(idx + 1) % n]
        fP = a * P[0] + b * P[1] + c
        fQ = a * Q[0] + b * Q[1] + c
        if fP <= 0:
            out.append(P)
        if (fP < 0 < fQ) or (fQ < 0 < fP):
            t = fP / (fP - fQ)
            out.append((P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1])))
    # quitar duplicados consecutivos
    ded = []
    for p in out:
        if not ded or ded[-1] != p:
            ded.append(p)
    if len(ded) > 1 and ded[0] == ded[-1]:
        ded.pop()
    return ded


def area(poly):
    if len(poly) < 3:
        return F(0)
    s = F(0)
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2


TRI = [(F(0), F(0)), (F(1), F(0)), (F(0), F(1))]  # (w2,w1): origen = SC3
pc_poly = {}
for s in IDS:
    poly = TRI[:]
    for t in IDS:
        if t == s:
            continue
        d = [Cq[s][k] - Cq[t][k] for k in range(3)]  # w.d <= 0
        # w1*d0 + w2*d1 + (1-w1-w2)*d2 <= 0  ->  (d1-d2)*w2 + (d0-d2)*w1 + d2 <= 0
        poly = clip(poly, d[1] - d[2], d[0] - d[2], d[2])
        if not poly:
            break
    pc_poly[s] = poly
print("\nPC lineal: areas EXACTAS (fraccion del triangulo) y vertices (w2,w1):")
tot = F(0)
for s in IDS:
    a = area(pc_poly[s]) / F(1, 2)
    tot += a
    if a > 0:
        print(f"  {s}: {float(a)*100:.4f}%  vertices="
              f"{[(round(float(x),4), round(float(y),4)) for x,y in pc_poly[s]]}")
print("  suma areas =", float(tot))

# --- Muestreo por centroides (cada sub-triangulo tiene igual area) ---
N = 1200
i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
up = (i + j) <= N - 1
dn = (i + j) <= N - 2
w1 = np.concatenate([(3 * i[up] + 1) / (3 * N), (3 * i[dn] + 2) / (3 * N)])
w2 = np.concatenate([(3 * j[up] + 1) / (3 * N), (3 * j[dn] + 2) / (3 * N)])
w3 = 1 - w1 - w2
W = np.column_stack([w1, w2, w3])
assert np.all(W > 0) and np.allclose(W.sum(1), 1)
C = np.array([[float(x) for x in Cq[s]] for s in IDS])
R = np.array([[float(x) for x in Rq[s]] for s in IDS])
print(f"\nCentroides: {len(W)} (N={N})")


def g3(x):
    return np.where(x < 1.0, x, x ** 2)


def winners(obj):
    return np.asarray(IDS)[np.argmin(obj, axis=0)]


with np.errstate(all="raise"):
    obj = {
        "PC lineal  sum w C": np.einsum("ik,nk->in", C, W),
        "L2 ||w*r||2": np.sqrt(np.einsum("ik,nk->in", R ** 2, W ** 2)),
        "RA max(w*r)": np.max(R[:, None, :] * W[None, :, :], axis=2),
        "PC-NL sum w g(r) (ec.3 literal)": np.einsum("ik,nk->in", g3(R), W),
    }
WIN = {k: winners(v) for k, v in obj.items()}
proj = {  # porcentajes de puntos de malla reportados por el proyecto (Tabla 6)
    "PC lineal  sum w C": {28: 15.51, 30: 0.58, 31: 67.28, 32: 16.64},
    "L2 ||w*r||2": {28: 22.70, 29: 6.81, 30: 0.14, 31: 51.80, 32: 18.55},
    "RA max(w*r)": {28: 40.37, 29: 5.23, 30: 0.04, 31: 34.19, 32: 4.92, 33: 0.02, 42: 15.23},
    "PC-NL sum w g(r) (ec.3 literal)": {28: 23.12, 29: 10.09, 30: 0.0016, 31: 59.70, 32: 7.10},
}
print("\nFraccion de AREA (centroides) vs fraccion de PUNTOS (proyecto):")
for name, w in WIN.items():
    u, cnt = np.unique(w, return_counts=True)
    row = ", ".join(f"{s}: {100*c/len(W):.2f}% (proy {proj[name].get(int(s), 0):.2f}%)"
                    for s, c in zip(u, cnt))
    print(f"  {name}: {row}")
    assert set(int(s) for s in u) == set(proj[name]), name

stab = WIN["PC lineal  sum w C"] == WIN["RA max(w*r)"]
u, cnt = np.unique(WIN["PC lineal  sum w C"][stab], return_counts=True)
print(f"\nEstabilidad PC==RA (area): {100*stab.mean():.3f}%  por sol: "
      f"{dict((int(a), round(100*b/len(W), 3)) for a, b in zip(u, cnt))}")

# Coherencia float (proyecto obtenia warnings de matmul): comparar float vs exacto
Q = np.rint(W * 3 * N).astype(np.int64)  # centroides son multiplos de 1/(3N)
C10 = np.rint(C * 10).astype(np.int64)
exact_pc = np.asarray(IDS)[np.argmin(C10 @ Q.T, axis=0)]
print("PC float == PC exacto en todos los centroides:",
      bool(np.all(exact_pc == WIN["PC lineal  sum w C"])))
