"""Reproducible audit of Miranda & Proenca (1998), using only Table values
for solutions 28--42 reproduced from the supplied PDF (printed p. 646).

Outputs: LP support classification, decision-region counts, CSV summaries,
and a four-panel triangular map under ./figuras_validacion/.
"""
from pathlib import Path
import csv
from math import lcm
import numpy as np
from scipy.optimize import linprog
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figuras_validacion"
OUT.mkdir(exist_ok=True)
IDS = np.arange(28, 43)
# Costs in PTE x 10^6, transcribed from the table on printed page 646.
C = np.array([
    [1003.3, 1059.2, 1270.3],  # 28
    [1003.7, 1066.4, 1267.2],  # 29
    [1010.5, 1072.7, 1246.1],  # 30
    [1007.9, 1063.3, 1246.5],  # 31
    [968.8, 1088.3, 1342.7],  # 32
    [1010.3, 1072.8, 1246.3],  # 33
    [1008.7, 1064.4, 1248.5],  # 34
    [1004.5, 1145.1, 1557.9],  # 35
    [1001.2, 1138.8, 1536.8],  # 36
    [987.6, 1125.3, 1520.3],   # 37
    [986.5, 1124.3, 1519.4],   # 38
    [987.9, 1117.4, 1497.0],   # 39
    [994.2, 1101.4, 1356.2],   # 40
    [981.6, 1089.0, 1343.9],   # 41
    [980.1, 1087.5, 1342.4],   # 42
], dtype=float)
IDEAL = C.min(axis=0)
R = C - IDEAL
N_GRID = 500


def g_piecewise(x):
    """Literal Eq. (3): x for x<1, x^2 otherwise."""
    x = np.asarray(x, dtype=float)
    return np.where(x < 1.0, x, x**2)


def simplex_grid(n):
    """All nonnegative scenario weights (w1,w2,w3) summing to 1."""
    pairs = [(a, b) for a in range(n + 1) for b in range(n - a + 1)]
    ab = np.asarray(pairs, dtype=float)
    a, b = ab[:, 0], ab[:, 1]
    return np.column_stack((a, b, n - a - b)) / n


def pareto_dominators(costs):
    """Return strict componentwise dominators for each candidate row."""
    result = {}
    for i, sol in enumerate(IDS):
        dom = []
        for j, other in enumerate(IDS):
            if i != j and np.all(costs[j] <= costs[i] + 1e-10) \
                    and np.any(costs[j] < costs[i] - 1e-10):
                dom.append(int(other))
        result[int(sol)] = dom
    return result


def support_lp(costs, i, positive_floor=None):
    """Find w>=0 with sum(w)=1 where i minimizes w.C.

    The margin LP also tests if i is the unique minimizer on a nonzero region.
    """
    others = [j for j in range(len(costs)) if j != i]
    D = np.asarray([costs[i] - costs[j] for j in others])
    bounds_w = (0.0, None) if positive_floor is None else (positive_floor, 1.0)
    feasible = linprog(
        np.zeros(3), A_ub=D, b_ub=np.zeros(len(D)),
        A_eq=np.ones((1, 3)), b_eq=[1.0], bounds=[bounds_w] * 3,
        method="highs",
    )
    # Maximize t such that w.C_i + t <= w.C_j for every other j.
    D_margin = np.column_stack((D, np.ones(len(D))))
    b_margin = np.zeros(len(D))
    eq_margin = np.array([[1.0, 1.0, 1.0, 0.0]])
    margin_bounds = [bounds_w] * 3 + [(0.0, None)]
    margin = linprog(
        [0.0, 0.0, 0.0, -1.0], A_ub=D_margin, b_ub=b_margin,
        A_eq=eq_margin, b_eq=[1.0], bounds=margin_bounds, method="highs",
    )
    unique = bool(margin.success and margin.x[3] > 1e-7)
    return feasible, margin, unique


def convex_combo_of_others(costs, i):
    """Test whether point i belongs to conv(other points), via LP."""
    others = [j for j in range(len(costs)) if j != i]
    Aeq = np.vstack((costs[others].T, np.ones(len(others))))
    beq = np.r_[costs[i], 1.0]
    res = linprog(np.zeros(len(others)), A_eq=Aeq, b_eq=beq,
                  bounds=[(0.0, None)] * len(others), method="highs")
    return res


def winner_counts(objectives):
    winners = np.argmin(objectives, axis=0)
    counts = np.bincount(winners, minlength=len(IDS))
    return winners, counts


def minimum_ties(objectives, Q):
    """List grid numerators and all alternatives tied at the minimum."""
    minima = objectives.min(axis=0)
    tied = []
    for j in np.flatnonzero((objectives == minima[None, :]).sum(axis=0) > 1):
        winners = IDS[np.flatnonzero(objectives[:, j] == minima[j])].tolist()
        tied.append((Q[j].tolist(), winners))
    return tied


def pc_linear(W):
    return C @ W.T


def l2_weighted_coordinates(W):
    # Interpretation used for the primary Figure 5 comparison: x_k=w_k*r_k.
    return np.linalg.norm(R[:, :, None] * W.T[None, :, :], axis=1)


def l2_weighted_squares(W):
    # Alternative: scenario weights as coefficients of squared regrets.
    return np.sqrt(np.sum((R[:, :, None] ** 2) * W.T[None, :, :], axis=1))


def ra_weighted_max(W):
    # Eq. (4): min_i max_k (w_k * regret_ik).
    return np.max(R[:, :, None] * W.T[None, :, :], axis=1)


def pc_nonlinear_literal(W):
    return g_piecewise(R) @ W.T


def ra_nonlinear_before_weights(W):
    return np.max(g_piecewise(R)[:, :, None] * W.T[None, :, :], axis=1)


def nonlinear_variant_objectives(Q):
    """Plausible Eq. (3) scaling/order interpretations for sensitivity."""
    C10 = np.rint(C * 10.0).astype(np.int64)
    R10 = C10 - C10.min(axis=0)
    per_scenario_max = R10.max(axis=0)
    global_max = int(R10.max())
    Gnum = np.where(R10 < 10, 10 * R10, R10**2)
    Q_T = Q.T
    relative_den = lcm(*(int(x) for x in C10.min(axis=0)))
    relative_num = R10 * (relative_den // C10.min(axis=0))
    scenario_den = lcm(*(int(x) for x in per_scenario_max))
    scenario_num = R10 * (scenario_den // per_scenario_max)
    weighted_regret = R10[:, :, None] * Q_T[None, :, :]
    return {
        "literal_table_units_sum_w_g_r": Gnum @ Q_T,
        # For any positive tabulated regret, 10^6*r exceeds one and is squared;
        # the common positive factor 10^10 is omitted from the objective.
        "native_PTE_units_sum_w_g_r": (R10**2) @ Q_T,
        # These two normalized inputs lie in [0,1], so g is the identity.
        "relative_to_conditional_ideal": relative_num @ Q_T,
        "normalize_each_scenario_max": scenario_num @ Q_T,
        # Global normalization is the same argmin as linear expected regret.
        "normalize_global_max": R10 @ Q_T,
        # g(w*r) has common denominator 25,000,000 when w=q/500,r=R10/10.
        "transform_weighted_regret_sum_g_wr": np.where(
            weighted_regret < 5000,
            5000 * weighted_regret,
            weighted_regret**2,
        ).sum(axis=1),
    }


def save_region_map(plot_n=120):
    """Plot winner regions for four article rules on the 15-row subset."""
    W = simplex_grid(plot_n)
    tri = mtri.Triangulation(W[:, 1], W[:, 0])  # x=w_SC2, y=w_SC1
    triangles = tri.triangles
    W_centroid = W[triangles].mean(axis=1)
    objectives = {
        "PC lineal": pc_linear(W_centroid),
        "L2 ponderada: ||w r||2": l2_weighted_coordinates(W_centroid),
        "RA: max(w r)": ra_weighted_max(W_centroid),
        "PC no lineal: sum w g(r)": pc_nonlinear_literal(W_centroid),
    }
    active = set()
    results = {}
    for label, obj in objectives.items():
        face_winners = np.argmin(obj, axis=0)
        results[label] = face_winners
        active.update(int(IDS[j]) for j in np.unique(face_winners))

    # Stable solution-to-color mapping across all four panels.
    color_values = plt.get_cmap("tab20").colors[:len(IDS)]
    cmap = ListedColormap(color_values)
    norm = BoundaryNorm(np.arange(-0.5, len(IDS) + 0.5, 1), cmap.N)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.5), constrained_layout=True)
    for ax, (label, face_winners) in zip(axes.flat, results.items()):
        ax.tripcolor(tri, facecolors=face_winners, cmap=cmap, norm=norm,
                     shading="flat", edgecolors="none", rasterized=True)
        ax.plot([0, 1, 0, 0], [0, 0, 1, 0], color="#202020", lw=0.8)
        ax.set_xlim(-0.025, 1.025)
        ax.set_ylim(-0.025, 1.025)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(r"$w_{SC2}$")
        ax.set_ylabel(r"$w_{SC1}$")
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.grid(alpha=0.2, linewidth=0.4)
        ax.set_title(label, fontsize=10)
    handles = [Patch(facecolor=color_values[int(s - IDS[0])],
                     label=str(s), edgecolor="none") for s in sorted(active)]
    fig.legend(handles=handles, title="Solución", ncol=len(active),
               loc="lower center", bbox_to_anchor=(0.5, -0.025), frameon=False)
    fig.suptitle("Regiones de elección en las 15 soluciones tabuladas\n"
                 "Malla gráfica: paso 1/120; costos de la p. 646", fontsize=12)
    fig.savefig(OUT / "regiones_15_soluciones.png", dpi=260, bbox_inches="tight")
    fig.savefig(OUT / "regiones_15_soluciones.pdf", bbox_inches="tight")
    plt.close(fig)


def write_csvs(dominators, support_rows, results, sensitivity_results, W):
    with (OUT / "soporte_y_dominancia.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["solution", "dominators", "supported_weak", "unique_supported",
                         "positive_interior_witness", "convex_combo_of_others"])
        for i, sol in enumerate(IDS):
            feasible, margin, unique, witness, combo = support_rows[i]
            writer.writerow([int(sol), ";".join(map(str, dominators[int(sol)])),
                             feasible.success, unique,
                             ";".join(f"{x:.6f}" for x in witness) if witness is not None else "",
                             combo.success])
    total = len(W)
    with (OUT / "conteos_malla.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "solution", "grid_points", "share_percent"])
        for name, (_, counts) in results.items():
            for j in np.flatnonzero(counts):
                writer.writerow([name, int(IDS[j]), int(counts[j]),
                                 100.0 * counts[j] / total])
        for name, (_, counts) in sensitivity_results.items():
            for j in np.flatnonzero(counts):
                writer.writerow([name, int(IDS[j]), int(counts[j]),
                                 100.0 * counts[j] / total])


def main():
    W = simplex_grid(N_GRID)
    Q = np.rint(W * N_GRID).astype(np.int64)
    C10 = np.rint(C * 10.0).astype(np.int64)
    R10 = C10 - C10.min(axis=0)
    Gnum = np.where(R10 < 10, 10 * R10, R10**2)
    G_literal = g_piecewise(R)
    assert len(W) == (N_GRID + 1) * (N_GRID + 2) // 2 == 125751
    assert np.allclose(W.sum(axis=1), 1.0)
    assert np.all(W >= 0.0)
    assert np.allclose(IDEAL, [968.8, 1059.2, 1246.1])
    assert np.array_equal(IDS[np.argmin(C, axis=0)], [32, 28, 30])
    assert np.all(R >= 0.0) and np.allclose(R.min(axis=0), 0.0)

    # Exact pairwise certificate for the missing region of plan 42 under the
    # literal printed g(r), in the table's PTE x 10^6 units.
    g28, g32, g42 = G_literal[28 - IDS[0]], G_literal[32 - IDS[0]], G_literal[42 - IDS[0]]
    need_w1_lower = min(g42[1] - g28[1], g42[2] - g28[2]) / (
        g28[0] - g42[0] + min(g42[1] - g28[1], g42[2] - g28[2])
    )
    need_w1_upper = max(g32[1] - g42[1], g32[2] - g42[2]) / (
        g42[0] - g32[0] + max(g32[1] - g42[1], g32[2] - g42[2])
    )
    assert np.allclose(g28, [1190.25, 0.0, 585.64])
    assert np.allclose(g32, [0.0, 846.81, 9331.56])
    assert np.allclose(g42, [127.69, 800.89, 9273.69])
    assert need_w1_lower > need_w1_upper
    literal_42_feasible, _, _ = support_lp(G_literal, int(42 - IDS[0]))
    assert not literal_42_feasible.success

    dominators = pareto_dominators(C)
    support_rows = {}
    for i, sol in enumerate(IDS):
        feasible, margin, unique = support_lp(C, i)
        interior_feas, interior_margin, interior_unique = support_lp(C, i, positive_floor=1e-3)
        combo = convex_combo_of_others(C, i)
        witness = interior_margin.x[:3] if interior_unique else None
        support_rows[i] = (feasible, margin, unique, witness, combo)
    nondominated = [s for s in IDS if not dominators[int(s)]]
    supported = [int(IDS[i]) for i, row in support_rows.items() if row[2]]
    unsupported_efficient = [int(s) for s in nondominated if int(s) not in supported]
    assert nondominated == [28, 29, 30, 31, 32, 33, 42]
    assert supported == [28, 30, 31, 32]
    assert unsupported_efficient == [29, 33, 42]
    assert dominators[34] == [31]
    assert all(32 in dominators[int(s)] for s in range(35, 42))

    objectives = {
        # Integers represent costs/regrets in tenths and weights in 1/N units;
        # omitted positive common factors do not change argmins.
        "PC_linear": C10 @ Q.T,
        "L2_weighted_coordinates": np.sum(
            (R10[:, :, None] * Q.T[None, :, :])**2, axis=1
        ),
        "L2_weighted_squares": np.sum(
            (R10[:, :, None]**2) * Q.T[None, :, :], axis=1
        ),
        "L2_unweighted_regrets": np.repeat(
            np.sum(R10**2, axis=1)[:, None], len(W), axis=1
        ),
        "L2_weighted_costs_from_zero": np.sum(
            (C10[:, :, None] * Q.T[None, :, :])**2, axis=1
        ),
        "RA_weighted_max": np.max(
            R10[:, :, None] * Q.T[None, :, :], axis=1
        ),
        "RA_nonlinear_before_weights": np.max(
            Gnum[:, :, None] * Q.T[None, :, :], axis=1
        ),
        "PC_nonlinear_literal": Gnum @ Q.T,
    }
    results = {name: winner_counts(value) for name, value in objectives.items()}
    expected_sets = {
        "PC_linear": [28, 30, 31, 32],
        "L2_weighted_coordinates": [28, 29, 30, 31, 32],
        "L2_weighted_squares": [28, 29, 30, 31, 32],
        "L2_unweighted_regrets": [31],
        "L2_weighted_costs_from_zero": [28, 30, 31, 32],
        "RA_weighted_max": [28, 29, 30, 31, 32, 33, 42],
        "RA_nonlinear_before_weights": [28, 29, 30, 31, 32, 42],
        "PC_nonlinear_literal": [28, 29, 30, 31, 32],
    }
    for name, expected in expected_sets.items():
        _, counts = results[name]
        actual = IDS[np.flatnonzero(counts)].tolist()
        assert actual == expected, (name, actual, expected)

    # Enumerate exact weighted-objective ties; np.argmin resolves ties by ID
    # order because IDS is sorted from low to high.
    pc_ties = minimum_ties(objectives["PC_linear"], Q)
    ra_ties = minimum_ties(objectives["RA_weighted_max"], Q)
    assert pc_ties == [([34, 10, 456], [30, 31]), ([85, 340, 75], [28, 31])]
    assert ra_ties == [([321, 64, 115], [28, 42])]

    sensitivity_results = {}
    sensitivity_objectives = nonlinear_variant_objectives(Q)
    for name, value in sensitivity_objectives.items():
        sensitivity_results[name] = winner_counts(value)
        assert sensitivity_results[name][1][int(42 - IDS[0])] == 0, name
    global_scaled_winners, global_scaled_counts = winner_counts(
        g_piecewise(R / R.max()) @ W.T
    )
    # The global normalization is a positive common scaling of linear regret.
    # At exact boundary ties, floating-point order may move one grid node.
    pc_counts = results["PC_linear"][1]
    assert IDS[np.flatnonzero(global_scaled_counts)].tolist() == [28, 30, 31, 32]
    assert np.max(np.abs(global_scaled_counts - pc_counts)) <= 1

    # Scan a broad common scale range with an exact LP support test for plan 42.
    scale_logs = np.linspace(-8.0, 8.0, 801)
    unique_42_scales = 0
    for log_scale in scale_logs:
        transformed = g_piecewise((10.0 ** log_scale) * R)
        # A common positive rescaling leaves the support set unchanged and
        # keeps the LP's numerical margin test scale-independent.
        transformed = transformed / transformed.max()
        _, _, unique = support_lp(transformed, int(42 - IDS[0]))
        unique_42_scales += int(unique)
    assert unique_42_scales == 0

    # Figure 8 stability calculation: same selected plan under linear PC and RA.
    pc_winners = results["PC_linear"][0]
    ra_winners = results["RA_weighted_max"][0]
    stable = pc_winners == ra_winners
    stable_counts = np.bincount(pc_winners[stable], minlength=len(IDS))
    assert stable.sum() == 64101
    assert IDS[np.flatnonzero(stable_counts)].tolist() == [28, 30, 31, 32]
    assert [int(stable_counts[int(s - IDS[0])]) for s in [28, 30, 31, 32]] == [15712, 52, 42145, 6192]
    pc_counts = results["PC_linear"][1]
    ra_counts = results["RA_weighted_max"][1]
    independent_marginal_agreement = int(np.dot(pc_counts, ra_counts)) / len(W)**2

    figure_labels = {
        "Figure_4_PC": {28, 30, 31, 32},
        "Figure_5_L2": {28, 29, 30, 31, 32},
        "Figure_6_PC_nonlinear": {28, 29, 30, 31, 32, 42},
        "Figure_7_RA": {28, 29, 30, 31, 32, 33, 42},
    }
    model_labels = {
        "Figure_4_PC": set(IDS[np.flatnonzero(results["PC_linear"][1])].tolist()),
        "Figure_5_L2": set(IDS[np.flatnonzero(results["L2_weighted_coordinates"][1])].tolist()),
        "Figure_6_PC_nonlinear": set(IDS[np.flatnonzero(results["PC_nonlinear_literal"][1])].tolist()),
        "Figure_7_RA": set(IDS[np.flatnonzero(results["RA_weighted_max"][1])].tolist()),
    }
    assert model_labels["Figure_4_PC"] == figure_labels["Figure_4_PC"]
    assert model_labels["Figure_5_L2"] == figure_labels["Figure_5_L2"]
    assert model_labels["Figure_6_PC_nonlinear"] == {28, 29, 30, 31, 32}
    assert model_labels["Figure_7_RA"] == figure_labels["Figure_7_RA"]

    # Equal weights; verify mean costs and maximum raw regrets.
    w_equal = np.array([1/3, 1/3, 1/3])
    mean_cost = C @ w_equal
    pc31_mean = mean_cost[int(31 - IDS[0])]
    ra28_mean = mean_cost[int(28 - IDS[0])]
    max_r31 = R[int(31 - IDS[0])].max()
    max_r28 = R[int(28 - IDS[0])].max()
    assert np.isclose(pc31_mean, 1105.9)
    assert np.isclose(ra28_mean, 1110.9333333333334)
    assert np.isclose(max_r31, 39.1) and np.isclose(max_r28, 34.5)

    print("IDEALS", IDEAL.tolist())
    print("NONDOMINATED", nondominated)
    print("UNIQUELY_SUPPORTED", supported)
    print("UNSUPPORTED_EFFICIENT", unsupported_efficient)
    print("SCALE_SCAN_42_UNIQUE_SUPPORT", unique_42_scales, "/", len(scale_logs))
    print("LITERAL_G_28_G_32_G_42", g28.tolist(), g32.tolist(), g42.tolist())
    print("PLAN42_REQUIRED_W1_INTERVAL", need_w1_lower, need_w1_upper,
          "(incompatible necessary bounds to beat 28 and 32)")
    print("EXACT_MINIMUM_TIES_PC", pc_ties)
    print("EXACT_MINIMUM_TIES_RA", ra_ties)
    print("EQUAL_WEIGHT mean31,mean28,maxreg31,maxreg28",
          pc31_mean, ra28_mean, max_r31, max_r28)
    print("FIG8_STABILITY", int(stable.sum()), "/", len(W),
          f"({100*stable.mean():.6f}%)")
    print("FIG8_STABILITY_BY_SOLUTION", {
        int(IDS[j]): int(stable_counts[j]) for j in np.flatnonzero(stable_counts)
    })
    print("FIG8_INDEPENDENT_MARGINAL_BASELINE",
          f"{100*independent_marginal_agreement:.6f}%")
    print("FIGURE_LABEL_SET_JACCARD", {
        name: len(model_labels[name] & figure_labels[name]) /
        len(model_labels[name] | figure_labels[name]) for name in figure_labels
    })

    all_results = {**results, **sensitivity_results}
    for name, (_, counts) in all_results.items():
        winners = [(int(IDS[j]), int(counts[j]), 100*counts[j]/len(W))
                   for j in np.flatnonzero(counts)]
        print(name, winners)

    write_csvs(dominators, support_rows, results, sensitivity_results, W)
    save_region_map()
    print("OUTPUT_DIR", OUT)


if __name__ == "__main__":
    main()
