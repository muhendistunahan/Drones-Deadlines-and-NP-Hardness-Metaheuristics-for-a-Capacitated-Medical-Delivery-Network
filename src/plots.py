"""
Plotting functions for all figures included in the CMP 3005 report and slides.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_medidrone_instance(inst, out_path):
    """Figure 1: Spatial layout of the MediDrone Istanbul instance (seed=6640)."""
    fig, ax = plt.subplots(figsize=(7.5, 5.8), dpi=180)
    ax.axvspan(0, 500, color="#EEF4FA", alpha=0.6, zorder=0)
    ax.axvspan(500, 1000, color="#FDF2E9", alpha=0.6, zorder=0)
    ax.axvline(500, color="#1F4E79", linestyle="--", linewidth=1.8, zorder=2)

    eu_pts = [(inst.coords[i], inst.demands[i]) for i in range(1, inst.n + 1) if inst.sides[i] == "EU"]
    as_pts = [(inst.coords[i], inst.demands[i]) for i in range(1, inst.n + 1) if inst.sides[i] == "AS"]

    ax.scatter(
        [p[0][0] for p in eu_pts], [p[0][1] for p in eu_pts],
        s=[20 + 3.5 * p[1] for p in eu_pts], c="#2B6CB0", alpha=0.82,
        edgecolors="white", linewidth=0.6,
        label=f"European Side ({len(eu_pts)} clinics, demand={sum(p[1] for p in eu_pts)})", zorder=3,
    )
    ax.scatter(
        [p[0][0] for p in as_pts], [p[0][1] for p in as_pts],
        s=[20 + 3.5 * p[1] for p in as_pts], c="#DD6B20", alpha=0.82,
        edgecolors="white", linewidth=0.6,
        label=f"Asian Side ({len(as_pts)} clinics, demand={sum(p[1] for p in as_pts)})", zorder=3,
    )
    ax.scatter(
        [inst.coords[0][0]], [inst.coords[0][1]], s=200, c="#C53030", marker="*",
        edgecolors="black", linewidth=0.8, label="Central Lab / Depot (500, 500)", zorder=5,
    )

    ax.text(500, 80, "Bosphorus (x = 500)\nPenalty P = 150", ha="center", va="center",
            fontsize=8.5, color="#1F4E79", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#1F4E79"))
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 1000)
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")
    ax.set_title(f"MediDrone Istanbul Instance (Seed=6640, n={inst.n}, Q={inst.capacity}, K={inst.num_vehicles})")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_convergence(conv_data, bks, inst_name, time_limit, out_path):
    """Figure 2: Convergence curves (best cost vs time) for GA and TS."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=180)
    t_grid = np.linspace(0.05, time_limit, 200)

    def interp_curve(runs):
        mat = []
        for pts in runs:
            if not pts:
                continue
            ts = [p[0] for p in pts]
            cs = [p[1] for p in pts]
            vals = []
            idx = 0
            for tg in t_grid:
                while idx + 1 < len(ts) and ts[idx + 1] <= tg:
                    idx += 1
                vals.append(cs[idx])
            mat.append(vals)
        arr = np.array(mat)
        return arr.mean(axis=0), arr.std(axis=0), arr.min(axis=0)

    ga_mean, ga_std, ga_best = interp_curve(conv_data["GA"])
    ts_mean, ts_std, ts_best = interp_curve(conv_data["TS"])

    ax.plot(t_grid, ga_mean, color="#2B6CB0", linewidth=2.0, label="GA (mean over 10 seeds)")
    ax.fill_between(t_grid, ga_mean - ga_std, ga_mean + ga_std, color="#2B6CB0", alpha=0.16)
    ax.plot(t_grid, ga_best, color="#2B6CB0", linewidth=1.1, linestyle=":", label="GA (best run)")

    ax.plot(t_grid, ts_mean, color="#C53030", linewidth=2.0, label="TS (mean over 10 seeds)")
    ax.fill_between(t_grid, ts_mean - ts_std, ts_mean + ts_std, color="#C53030", alpha=0.16)
    ax.plot(t_grid, ts_best, color="#C53030", linewidth=1.1, linestyle=":", label="TS (best run)")

    if bks is not None:
        ax.axhline(bks, color="#2F855A", linestyle="--", linewidth=1.6, label=f"CVRPLIB BKS = {bks}")

    ax.set_xlabel("Wall-clock Time (seconds)")
    ax.set_ylabel("Best Feasible Distance")
    ax.set_title(f"Convergence Curves on {inst_name} (10 seeds, {int(time_limit)}s budget)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_medidrone_routes(inst_p150, routes_p150, stats_p150, inst_p0, routes_p0, stats_p0, out_path):
    """Figure 3: Side-by-side route visualization with P=150 vs P=0."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=180)
    cmap = plt.colormaps.get_cmap("tab20")

    panels = [
        (axes[0], inst_p150, routes_p150, stats_p150,
         f"With Bosphorus Penalty (P = 150)\nCost = {stats_p150['cost']:.1f} | {len(routes_p150)} routes | {stats_p150['cross_routes']} crossing routes ({stats_p150['cross_edges']} edges)"),
        (axes[1], inst_p0, routes_p0, stats_p0,
         f"Without Bosphorus Penalty (P = 0)\nCost = {stats_p0['cost']:.1f} | {len(routes_p0)} routes | {stats_p0['cross_routes']} crossing routes ({stats_p0['cross_edges']} edges)"),
    ]

    for ax, inst, routes, _, title in panels:
        ax.axvspan(0, 500, color="#EEF4FA", alpha=0.55, zorder=0)
        ax.axvspan(500, 1000, color="#FDF2E9", alpha=0.55, zorder=0)
        ax.axvline(500, color="#1F4E79", linestyle="--", linewidth=1.6, zorder=1)

        dx, dy = inst.coords[0]
        for r_idx, r in enumerate(routes):
            color = cmap(r_idx % 20)
            xs = [dx] + [inst.coords[c][0] for c in r] + [dx]
            ys = [dy] + [inst.coords[c][1] for c in r] + [dy]
            ax.plot(xs, ys, color=color, linewidth=1.35, alpha=0.85, zorder=2)
            ax.scatter(xs[1:-1], ys[1:-1], color=color, s=22, edgecolors="white", linewidth=0.4, zorder=3)

        ax.scatter([dx], [dy], s=180, c="#C53030", marker="*", edgecolors="black", linewidth=0.8, zorder=5)
        ax.set_xlim(0, 1000)
        ax.set_ylim(0, 1000)
        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")
        ax.set_title(title, fontsize=9.5)
        ax.grid(True, linestyle=":", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_complexity_scaling(scaling_data, out_path):
    """Figure 4: Log-log scaling plot with fitted empirical slopes."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=180)

    ns = np.array(scaling_data["n"], dtype=float)
    series = [
        ("GA (1 generation, Split DP)", np.array(scaling_data["ga_gen_ms"]), "#2B6CB0", "o"),
        ("TS (1 iter, O(1) delta eval)", np.array(scaling_data["ts_delta_ms"]), "#C53030", "s"),
        ("TS (1 iter, full O(n) re-eval)", np.array(scaling_data["ts_full_ms"]), "#6B46C1", "^"),
    ]

    slopes = {}
    for label, ys, color, marker in series:
        valid = ys > 0
        xv = ns[valid]
        yv = ys[valid]
        slope, intercept = np.polyfit(np.log10(xv), np.log10(yv), 1)
        slopes[label] = float(slope)
        ax.loglog(xv, yv, marker=marker, color=color, linewidth=1.8, markersize=6,
                  label=f"{label}  (slope = {slope:.2f})")
        fit_y = 10 ** (intercept + slope * np.log10(xv))
        ax.loglog(xv, fit_y, color=color, linestyle="--", linewidth=1.0, alpha=0.6)

    ax.set_xlabel("Number of Customers n (log scale)")
    ax.set_ylabel("Measured Time per Iteration / Generation in ms (log scale)")
    ax.set_title("Empirical Time Complexity Validation (Log-Log Scale)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return slopes


def plot_sensitivity(sens_data, out_path):
    """Figure 5: Parameter sensitivity plots for TS tenure and GA mutation rate on A-n45-k6."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=180)

    # Panel A: Tabu tenure
    tenures = sens_data["ts_tenure"]["values"]
    ts_mean = sens_data["ts_tenure"]["mean_gap"]
    ts_best = sens_data["ts_tenure"]["best_gap"]
    axes[0].plot(tenures, ts_mean, marker="o", color="#C53030", linewidth=2.0, label="Mean Gap (%)")
    axes[0].plot(tenures, ts_best, marker="s", color="#E53E3E", linestyle="--", linewidth=1.4, label="Best Gap (%)")
    axes[0].set_xlabel("Tabu Tenure (fixed iterations)")
    axes[0].set_ylabel("Gap to BKS (%)")
    axes[0].set_title("Tabu Search Sensitivity: Tenure vs. Gap (A-n45-k6)")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend(fontsize=8.5)

    # Panel B: GA mutation rate
    muts = sens_data["ga_mutation"]["values"]
    ga_mean = sens_data["ga_mutation"]["mean_gap"]
    ga_best = sens_data["ga_mutation"]["best_gap"]
    axes[1].plot(muts, ga_mean, marker="o", color="#2B6CB0", linewidth=2.0, label="Mean Gap (%)")
    axes[1].plot(muts, ga_best, marker="s", color="#4299E1", linestyle="--", linewidth=1.4, label="Best Gap (%)")
    axes[1].set_xlabel("GA Mutation Rate")
    axes[1].set_ylabel("Gap to BKS (%)")
    axes[1].set_title("GA Sensitivity: Mutation Rate vs. Gap (A-n45-k6)")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_benchmark_gaps(summary, out_path):
    """Figure 6: Grouped bar chart of Gap (%) to BKS across Augerat Set A."""
    names = ["A-n32-k5", "A-n45-k6", "A-n60-k9", "A-n80-k10"]
    cw_gaps = [summary["benchmarks"][k]["CW"]["gap_pct"] for k in names]
    ga_mean = [summary["benchmarks"][k]["GA"]["mean_gap_pct"] for k in names]
    ts_mean = [summary["benchmarks"][k]["TS"]["mean_gap_pct"] for k in names]

    x = np.arange(len(names))
    w = 0.25

    fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=180)
    b1 = ax.bar(x - w, cw_gaps, width=w, color="#718096", label="Clarke-Wright (baseline)")
    b2 = ax.bar(x, ga_mean, width=w, color="#2B6CB0", label="Memetic GA (10-seed mean)")
    b3 = ax.bar(x + w, ts_mean, width=w, color="#C53030", label="Tabu Search (10-seed mean)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.2, f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Gap to Published BKS (%)")
    ax.set_title("Benchmark Comparison on CVRPLIB Augerat Set A")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
