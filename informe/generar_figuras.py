"""Genera las figuras del informe del Proyecto 5 en ./figuras/.

Requiere: python3 con numpy, scipy, matplotlib y pillow; pdftoppm (poppler) para
renderizar las paginas 5 y 6 del articulo (superposiciones sobre las figuras
originales). Ejecutar desde cualquier carpeta:  python3 generar_figuras.py
"""
import os
import subprocess
import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import to_rgba
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figuras")
os.makedirs(OUT, exist_ok=True)
PDF = os.path.join(HERE, "..", "Why risk analysis outperforms probabilistic choice as the "
                   "effective decision support paradigm for power system planning.pdf")

# ---------------------------------------------------------------- datos (p. 646)
IDS = np.arange(28, 43)
C = np.array([
    [1003.3, 1059.2, 1270.3], [1003.7, 1066.4, 1267.2], [1010.5, 1072.7, 1246.1],
    [1007.9, 1063.3, 1246.5], [968.8, 1088.3, 1342.7], [1010.3, 1072.8, 1246.3],
    [1008.7, 1064.4, 1248.5], [1004.5, 1145.1, 1557.9], [1001.2, 1138.8, 1536.8],
    [987.6, 1125.3, 1520.3], [986.5, 1124.3, 1519.4], [987.9, 1117.4, 1497.0],
    [994.2, 1101.4, 1356.2], [981.6, 1089.0, 1343.9], [980.1, 1087.5, 1342.4]])
R = C - C.min(axis=0)

# Paleta categorica validada (asignacion que separa toda pareja de regiones
# vecinas: CVD dE >= 9.2, vision normal dE >= 19.6). Identidad tambien por etiqueta.
COL = {28: "#eda100", 29: "#e87ba4", 30: "#eb6834", 31: "#2a78d6",
       32: "#008300", 33: "#1baf7a", 42: "#6250d6"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
RED = "#d62020"

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.8,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "pdf.fonttype": 42,
    "savefig.dpi": 300, "font.family": "DejaVu Sans",
})
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]


# ---------------------------------------------------------------- reglas
def pc(W):  return W @ C.T
def l2(W):  return np.sqrt((W ** 2) @ (R ** 2).T)                 # ||w (.) r||_2
def l2b(W): return np.sqrt(W @ (R ** 2).T)                        # sqrt(sum w r^2)
def ra(W):  return np.max(W[:, None, :] * R[None, :, :], axis=2)  # max_k w_k r_k
def pcnl(W): return W @ np.where(R < 1, R, R ** 2).T               # ec. (3) literal


def g_tk(T, k):
    G = np.where(R < T, R, R + k * (R - T) ** 2)
    return lambda W: W @ G.T


# g convexa de mejor ajuste a la Fig. 6 (LP, auditoria_independiente/06), g(96,6)=1
GFIT = np.array([
    [0.0, 0.0], [0.2, 0.00016], [0.4, 0.00031], [2.4, 0.00186], [4.1, 0.00318],
    [5.2, 0.00404], [7.2, 0.00559], [11.3, 0.00877], [12.8, 0.00994], [13.5, 0.01048],
    [13.6, 0.01056], [17.7, 0.03185], [18.8, 0.0401], [19.1, 0.04235], [21.1, 0.05736],
    [24.2, 0.08062], [25.4, 0.09586], [28.3, 0.13269], [29.1, 0.14285], [29.8, 0.15174],
    [32.4, 0.18475], [34.5, 0.21142], [34.9, 0.2165], [35.7, 0.22666], [39.1, 0.26983],
    [39.9, 0.27999], [41.5, 0.30031], [41.7, 0.30285], [42.2, 0.3092], [58.2, 0.51238],
    [65.1, 0.6], [66.1, 0.61269], [79.6, 0.78412], [85.9, 0.86413], [96.3, 0.99619],
    [96.6, 1.0], [97.8, 1.01524], [110.1, 1.17143], [250.9, 2.95939], [273.3, 3.24384],
    [274.2, 3.25527], [290.7, 3.46479], [311.8, 3.73273]])


def g_fit(W):
    G = np.interp(R, GFIT[:, 0], GFIT[:, 1])
    return W @ G.T


def winners(fn, W):
    v = fn(W)
    return IDS[np.argmin(v, axis=1)] if v.ndim == 2 else v


# ---------------------------------------------------------------- mapas
def raster(fn, n=600):
    jj, ii = np.meshgrid(np.arange(n), np.arange(n))
    w2 = (jj + 0.5) / n
    w1 = (n - 1 - ii + 0.5) / n
    inside = w1 + w2 <= 1.0
    W = np.column_stack([w1[inside], w2[inside], 1 - w1[inside] - w2[inside]])
    lab = np.zeros((n, n), dtype=int)
    lab[inside] = winners(fn, W)
    return lab, inside


def draw_map(ax, lab, inside, title, labels_out=None, gray_zero=False):
    n = lab.shape[0]
    rgba = np.zeros((n, n, 4))
    for s in np.unique(lab[inside]):
        rgba[(lab == s) & inside] = to_rgba(GRID if (s == 0 and gray_zero) else COL[int(s)])
    edge = np.zeros_like(inside)
    edge[:-1] |= (lab[:-1] != lab[1:]) & inside[:-1] & inside[1:]
    edge[:, :-1] |= (lab[:, :-1] != lab[:, 1:]) & inside[:, :-1] & inside[:, 1:]
    rgba[edge] = to_rgba("white")
    ax.imshow(rgba, extent=(0, 1, 0, 1), origin="upper", interpolation="nearest")
    ax.plot([0, 1, 0, 0], [0, 0, 1, 0], color=INK2, lw=0.6)
    labels_out = labels_out or {}
    for s in np.unique(lab[inside]):
        s = int(s)
        mask = (lab == s) & inside
        dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        txt = "Desacuerdo" if s == 0 else str(s)
        if s in labels_out:   # region diminuta: etiqueta externa con flecha
            ys, xs = np.nonzero(mask)
            tx, ty = labels_out[s]
            ax.annotate(txt, xy=((xs.mean() + .5) / n, 1 - (ys.mean() + .5) / n),
                        xytext=(tx, ty), fontsize=6.8, ha="center", va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2))
            continue
        if dist.max() < 0.018 * n:
            continue
        y, x = np.unravel_index(np.argmax(dist), dist.shape)
        ax.text((x + .5) / n, 1 - (y + .5) / n, txt, ha="center", va="center",
                fontsize=7 if s else 6.3, fontweight="bold" if s else "normal",
                color=INK, path_effects=HALO)
    ax.set_xlim(-0.04, 1.03); ax.set_ylim(-0.17, 1.03)
    ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.tick_params(length=2, pad=1)
    ax.set_xlabel(r"$w_{SC2}$", labelpad=1); ax.set_ylabel(r"$w_{SC1}$", labelpad=1)
    if title:
        ax.set_title(title, pad=3)


# Tamanos pensados para el ancho final en LaTeX (\textwidth = 6,77 in), de modo
# que el texto de cada imagen quede a escala ~1:1 al ubicarlas en una sola fila.
def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=400)
    plt.close(fig)


def fig_mapas():
    rules = [("fig1a_pc_lineal.png", pc), ("fig1b_euclidiana.png", l2),
             ("fig1c_ra.png", ra), ("fig1d_pc_no_lineal.png", pcnl)]
    for name, fn in rules:
        fig, ax = plt.subplots(figsize=(1.66, 1.78))
        lab, ins = raster(fn)
        out = {30: (0.20, -0.12)}
        if 33 in np.unique(lab[ins]):
            out = {30: (0.24, -0.12), 33: (-0.0, -0.12)}
        draw_map(ax, lab, ins, None, labels_out=out)
        fig.subplots_adjust(left=0.2, right=0.98, top=0.99, bottom=0.18)
        save(fig, name)


# ---------------------------------------------------------------- superposiciones
def render_pages(tmp):
    for pg in (5, 6):
        subprocess.run(["pdftoppm", "-r", "300", "-png", "-gray", "-f", str(pg), "-l", str(pg),
                        PDF, os.path.join(tmp, "pg")], check=True)


CROPS = {  # pagina, recorte (px a 300 dpi), calibracion (x0, y0, y_tope, x_der)
    "fig4": (5, (412, 973, 1060, 1490), (67, 464, 16, 600)),
    "fig5": (5, (412, 1620, 1075, 2180), (75.5, 511, 30, 625)),
    "fig6": (5, (412, 2343, 1075, 2860), (54.5, 481.5, 9, 625)),
    "fig7": (5, (1485, 214, 2165, 780), (75, 483, 21, 648)),
    "fig8": (6, (431, 199, 1165, 770), (24, 551, 17, 722)),
}


def overlay(ax, tmp, key, fn):
    page, box, (x0, y0, yt, xr) = CROPS[key]
    g = np.asarray(Image.open(os.path.join(tmp, f"pg-{page}.png")).convert("L").crop(box))
    H, Wd = g.shape
    yy, xx = np.mgrid[0:H, 0:Wd]
    w2 = (xx - x0) / (xr - x0)
    w1 = (y0 - yy) / (y0 - yt)
    ins = (w1 >= 0) & (w2 >= 0) & (w1 + w2 <= 1)
    lab = np.full(g.shape, -1)
    lab[ins] = winners(fn, np.column_stack([w1[ins], w2[ins], 1 - w1[ins] - w2[ins]]))
    e = np.zeros_like(ins)
    e[:-1] |= (lab[:-1] != lab[1:]) & ins[:-1] & ins[1:]
    e[:, :-1] |= (lab[:, :-1] != lab[:, 1:]) & ins[:, :-1] & ins[:, 1:]
    e = ndimage.binary_dilation(e, iterations=1)
    ax.imshow(g, cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
    rgba = np.zeros((H, Wd, 4)); rgba[e] = to_rgba(RED)
    ax.imshow(rgba, interpolation="nearest")
    ax.set_axis_off()
    # leyenda compacta en la esquina superior derecha (zona vacia del triangulo)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=INK, lw=1.4, label="Original"),
                       Line2D([], [], color=RED, lw=1.4, label="Calculada")],
              loc="upper right", frameon=False, fontsize=6.2, handlelength=1.3,
              borderaxespad=0.1, labelspacing=0.25)


def single_overlay(tmp, key, fn, name, size):
    fig, ax = plt.subplots(figsize=size)
    overlay(ax, tmp, key, fn)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    save(fig, name)


def fig_superposiciones(tmp):
    for key, fn, name in [("fig4", pc, "fig2a_fig4_pc.png"), ("fig5", l2, "fig2b_fig5_l2.png"),
                          ("fig7", ra, "fig2c_fig7_ra.png")]:
        single_overlay(tmp, key, fn, name, (2.17, 1.8))
    stab = lambda W: np.where(winners(pc, W) == winners(ra, W), winners(pc, W), 0)
    single_overlay(tmp, "fig5", l2b, "figA1a_fig5_alternativa.png", (2.6, 2.2))
    single_overlay(tmp, "fig8", stab, "figA1b_fig8_estabilidad.png", (2.6, 2.2))


def fig_no_lineal(tmp):
    fig, ax = plt.subplots(figsize=(2.3, 1.8))
    r = np.linspace(0, 100, 600)
    lit = np.where(r < 1, r, r ** 2) / 96.6 ** 2
    tk = np.where(r < 10, r, r + (r - 10) ** 2); tk = tk / (96.6 + 86.6 ** 2)
    fit = np.interp(r, GFIT[:, 0], GFIT[:, 1])
    for name, y, c in [("(A3) literal", lit, "#2a78d6"), ("Umbral T=10, k=1", tk, "#eb6834"),
                       ("Mejor g convexa", fit, "#1baf7a")]:
        ax.plot(r, y, color=c, lw=1.5, label=name)
    for v in (11.3, 28.3, 29.1, 34.5, 96.3):
        ax.axvline(v, color=GRID, lw=0.6, zorder=0)
    ax.set_xlim(0, 100); ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"Arrepentimiento $r$ (PTE$\times10^6$)", labelpad=1)
    ax.set_ylabel(r"$g(r)/g(96{,}6)$", labelpad=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.legend(loc="upper left", frameon=False, handlelength=1.3, fontsize=6.2,
              labelspacing=0.3, borderaxespad=0.1)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.97, bottom=0.21)
    save(fig, "fig3a_funciones_g.png")
    single_overlay(tmp, "fig6", pcnl, "fig3b_fig6_literal.png", (2.1, 1.8))
    single_overlay(tmp, "fig6", g_fit, "fig3c_fig6_convexa.png", (2.1, 1.8))


# ---------------------------------------------------------------- compromiso y estabilidad
def centroids(N=300):
    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    up, dn = (i + j) <= N - 1, (i + j) <= N - 2
    w1 = np.concatenate([(3 * i[up] + 1) / (3 * N), (3 * i[dn] + 2) / (3 * N)])
    w2 = np.concatenate([(3 * j[up] + 1) / (3 * N), (3 * j[dn] + 2) / (3 * N)])
    return np.column_stack([w1, w2, 1 - w1 - w2])


def fig_compromiso():
    W = centroids()
    X = R[:, None, :] * W[None]
    ps = [1, 1.5, 2, 3, 5, 10, np.inf]
    order = [31, 28, 29, 42, 32, 33, 30]
    shares = []
    for p in ps:
        obj = X.max(2) if np.isinf(p) else (X ** p).sum(2)
        win = IDS[np.argmin(obj, 0)]
        shares.append({s: 100 * np.mean(win == s) for s in order})
    fig, ax = plt.subplots(figsize=(4.0, 2.15))
    ylab = [r"$L_1$ (PC)", r"$L_{1,5}$", r"$L_2$", r"$L_3$", r"$L_5$", r"$L_{10}$", r"$L_\infty$ (RA)"]
    for k, sh in enumerate(shares):
        left = 0.0
        for s in order:
            v = sh[s]
            if v <= 0:
                continue
            ax.barh(k, v, left=left, height=0.72, color=COL[s], edgecolor="white", linewidth=0.8)
            if v >= 7:
                ax.text(left + v / 2, k, f"{v:.0f}", ha="center", va="center", fontsize=6.3,
                        color=INK, path_effects=HALO)
            left += v
    ax.set_yticks(range(len(ps))); ax.set_yticklabels(ylab)
    ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("Participación en el área del simplex (%)", labelpad=1)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COL[s], label=str(s)) for s in order], ncol=7,
              loc="upper center", bbox_to_anchor=(0.45, -0.2), frameon=False,
              handlelength=1.0, columnspacing=0.9)
    fig.subplots_adjust(left=0.15, right=0.965, top=0.98, bottom=0.27)
    save(fig, "fig4a_progresion_lp.png")

    fig, ax = plt.subplots(figsize=(2.45, 2.15))
    lab, ins = raster(lambda Wm: np.where(winners(pc, Wm) == winners(ra, Wm), winners(pc, Wm), 0))
    draw_map(ax, lab, ins, None, labels_out={30: (0.2, -0.12)}, gray_zero=True)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.99, bottom=0.15)
    save(fig, "fig4b_estabilidad.png")


if __name__ == "__main__":
    for f in os.listdir(OUT):   # limpia salidas previas de este script
        if f.startswith("fig") and f.endswith((".png", ".pdf")):
            os.remove(os.path.join(OUT, f))
    fig_mapas()
    fig_compromiso()
    with tempfile.TemporaryDirectory() as tmp:
        render_pages(tmp)
        fig_superposiciones(tmp)
        fig_no_lineal(tmp)
    print("Figuras generadas en", OUT)
    for f in sorted(os.listdir(OUT)):
        print("  ", f)
