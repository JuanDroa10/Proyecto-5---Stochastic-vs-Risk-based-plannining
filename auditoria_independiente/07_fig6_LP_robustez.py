import os
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
exec(open(os.path.join(HERE, '06_fig6_LP_regret_convexo.py')).read().split('# ---- Fig. 6')[0])
cal6 = (54.5, 481.5, 9, 625)
seeds6 = {32: (0.06, 0.86), 42: (0.45, 0.51), 28: (0.55, 0.30), 29: (0.30, 0.37), 31: (0.30, 0.12)}
cal4 = (67, 464, 16, 600); seeds4 = {32: (0.08, 0.85), 28: (0.6, 0.3), 31: (0.3, 0.3)}
for er in (6, 10, 14, 18):
    W6, L6 = sample_regions(5, (412, 2343, 1075, 2860), cal6, seeds6, erode=er)
    W4, L4 = sample_regions(5, (412, 973, 1060, 1490), cal4, seeds4, erode=er)
    r6c = lp_fit(W6, L6, convex=True); r6m = lp_fit(W6, L6, convex=False); r4 = lp_fit(W4, L4, convex=True)
    print(f"erosion {er:2d}px (~{100*er/570:.1f}% del lado): Fig6 convexa eps={-r6c.fun:+.4f} | "
          f"Fig6 monotona eps={-r6m.fun:+.4f} | control Fig4 convexa eps={-r4.fun:+.4f} | n42={int((L6==42).sum())}")
