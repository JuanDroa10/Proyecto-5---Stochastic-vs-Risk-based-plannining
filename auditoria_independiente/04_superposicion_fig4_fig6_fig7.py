"""Superpone las fronteras calculadas (rojo) sobre las figuras escaneadas 4-8
del articulo, calibrando automaticamente los ejes del triangulo."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))

import sys
import subprocess
import numpy as np
from PIL import Image, ImageDraw

SP = HERE
PDF = sys.argv[1]
IDS = np.arange(28, 43)
C = np.array([
    [1003.3, 1059.2, 1270.3], [1003.7, 1066.4, 1267.2], [1010.5, 1072.7, 1246.1],
    [1007.9, 1063.3, 1246.5], [968.8, 1088.3, 1342.7], [1010.3, 1072.8, 1246.3],
    [1008.7, 1064.4, 1248.5], [1004.5, 1145.1, 1557.9], [1001.2, 1138.8, 1536.8],
    [987.6, 1125.3, 1520.3], [986.5, 1124.3, 1519.4], [987.9, 1117.4, 1497.0],
    [994.2, 1101.4, 1356.2], [981.6, 1089.0, 1343.9], [980.1, 1087.5, 1342.4]])
R = C - C.min(0)

for pg in (5, 6):
    subprocess.run(["pdftoppm", "-r", "300", "-png", "-gray", "-f", str(pg), "-l", str(pg),
                    PDF, f"{SP}/pg"], check=True)


def pc(W): return W @ C.T
def l2(W): return np.sqrt((W**2) @ (R**2).T)
def ra(W): return np.max(W[:, None, :] * R[None, :, :], axis=2)
def pcnl_lit(W): return W @ np.where(R < 1, R, R**2).T
def pcnl_T(T, k):
    G = np.where(R < T, R, R + k*(R-T)**2)
    return lambda W: W @ G.T
def stab(W):  # 1 si PC==RA
    a = IDS[np.argmin(pc(W), 1)]; b = IDS[np.argmin(ra(W), 1)]
    return np.where(a == b, a, 0)


def find_axes(g):
    """g: array gris recortado. Devuelve x0 (eje vertical), y0 (eje horiz.),
    ytop (vertice w1=1), xright (vertice w2=1)."""
    dark = g < 110
    h, w = dark.shape
    # columna con la corrida vertical continua mas larga
    best = (0, 0, 0)
    for x in range(w):
        col = dark[:, x]; run = 0; mx = 0; end = 0
        for y in range(h):
            run = run + 1 if col[y] else 0
            if run > mx: mx, end = run, y
        if mx > best[0]: best = (mx, x, end)
    L, x0, yb = best
    y0, ytop = yb, yb - L + 1
    # fila con la corrida horizontal mas larga cerca de y0
    best = (0, 0, 0)
    for y in range(max(0, y0-6), min(h, y0+6)):
        row = dark[y]; run = 0; mx = 0; end = 0
        for x in range(w):
            run = run + 1 if row[x] else 0
            if run > mx: mx, end = run, x
        if mx > best[0]: best = (mx, y, end)
    _, y0, xright = best
    return x0, y0, ytop, xright


def overlay(page, box, rules, name):
    img = Image.open(f"{SP}/pg-{page}.png").convert("L")
    crop = img.crop(box)
    g = np.asarray(crop)
    x0, y0, ytop, xr = find_axes(g)
    out = []
    for title, fn in rules:
        rgb = crop.convert("RGB")
        H, Wd = g.shape
        yy, xx = np.mgrid[0:H, 0:Wd]
        w2 = (xx - x0) / (xr - x0)
        w1 = (y0 - yy) / (y0 - ytop)
        inside = (w1 >= 0) & (w2 >= 0) & (w1 + w2 <= 1)
        Wm = np.column_stack([w1[inside], w2[inside], 1 - w1[inside] - w2[inside]])
        val = fn(Wm)
        lab = np.full(g.shape, -1)
        lab[inside] = IDS[np.argmin(val, 1)] if val.ndim == 2 else val
        edge = np.zeros_like(inside)
        edge[:-1] |= (lab[:-1] != lab[1:]) & inside[:-1] & inside[1:]
        edge[:, :-1] |= (lab[:, :-1] != lab[:, 1:]) & inside[:, :-1] & inside[:, 1:]
        arr = np.asarray(rgb).copy()
        arr[edge] = [230, 0, 0]
        im = Image.fromarray(arr)
        d = ImageDraw.Draw(im)
        for s in np.unique(lab[inside]):
            ys, xs = np.nonzero(lab == s)
            if len(xs) > 30:
                d.text((int(np.median(xs)) + 8, int(np.median(ys)) + 8), str(s), fill=(230, 0, 0))
        d.text((5, 5), title, fill=(0, 0, 200))
        out.append(im)
    W_ = sum(i.width for i in out) + 10 * (len(out) - 1)
    canvas = Image.new("RGB", (W_, out[0].height), "white")
    x = 0
    for im in out:
        canvas.paste(im, (x, 0)); x += im.width + 10
    canvas.save(f"{SP}/overlay_{name}.png")
    print(name, "ejes px:", dict(x0=x0, y0=y0, ytop=ytop, xright=xr))


overlay(5, (412, 973, 1060, 1490), [("Fig4 vs PC lineal", pc)], "fig4")
overlay(5, (412, 2343, 1075, 2860),
        [("Fig6 vs ec.3 literal", pcnl_lit), ("Fig6 vs T=10,k=1", pcnl_T(10, 1)),
         ("Fig6 vs T=15,k=1", pcnl_T(15, 1))], "fig6")
overlay(5, (1485, 214, 2165, 780), [("Fig7 vs RA max(w r)", ra)], "fig7")
