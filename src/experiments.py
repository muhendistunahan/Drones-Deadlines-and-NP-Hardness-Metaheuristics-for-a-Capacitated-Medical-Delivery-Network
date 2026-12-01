"""
Full experimental pipeline for CMP 3005 Term Project:
- Tiny ground-truth verification (n = 7, 8, 9)
- Main benchmark & MediDrone comparison (10 seeds, equal wall-clock time budgets)
- MediDrone Bosphorus penalty impact (P = 150 vs P = 0)
- Memetic GA vs Standard GA comparison on A-n45-k6
- Task 6 complexity scaling (GA gen, TS O(1) delta, TS full O(n) re-evaluation)
- Task 7 parameter sensitivity (Tabu tenure and GA mutation rate)
- Bonus Wilcoxon signed-rank test (paired 10-seed comparison)
- Independent feasibility validation of every single reported solution
- Saves raw CSV, summary JSON, best solutions JSON, and all figures.
"""

import csv
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

from .instance import (
    parse_vrp_file,
    generate_medidrone,
    generate_tiny_instances,
    generate_scaling_instance,
)
from .solution import check_feasibility, count_bosphorus_crossings
from .exact_solver import solve_exact_cvrp
from .clarke_wright import clarke_wright_savings
from .genetic_algorithm import run_genetic_algorithm
from .tabu_search import run_tabu_search
from .plots import (
    plot_medidrone_instance,
    plot_convergence,
    plot_medidrone_routes,
    plot_complexity_scaling,
    plot_sensitivity,
    plot_benchmark_gaps,
)

SEEDS = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
MAX_WORKERS = 4  # Matches 4 Apple M2 Performance cores for consistent per-run timing


def _worker_run(args):
    algo, inst, time_limit, seed, kwargs = args
    if algo == "GA":
        res = run_genetic_algorithm(inst, time_limit=time_limit, seed=seed, **kwargs)
    elif algo == "TS":
        res = run_tabu_search(inst, time_limit=time_limit, seed=seed, **kwargs)
    else:
        raise ValueError(algo)

    ok, rec_cost, errs = check_feasibility(inst, res["routes"], res["cost"])
    cross_r, cross_e = count_bosphorus_crossings(inst, res["routes"])
    return {
        "instance": inst.name,
        "algo": algo,
        "seed": seed,
        "cost": res["cost"],
        "recomputed_cost": rec_cost,
        "feasible": ok,
        "errors": errs,
        "runtime": res["runtime"],
        "num_routes": len([r for r in res["routes"] if r]),
        "cross_routes": cross_r,
        "cross_edges": cross_e,
        "steps": res.get("generations", res.get("iterations", 0)),
        "routes": res["routes"],
        "convergence": res.get("convergence", []),
    }


def _gap_pct(cost, bks):
    if bks is None:
        return None
    return 100.0 * (cost - bks) / bks


def _summarize_runs(runs, bks=None):
    costs = [r["cost"] for r in runs]
    times = [r["runtime"] for r in runs]
    best_run = min(runs, key=lambda r: r["cost"])
    mean_c = float(np.mean(costs))
    std_c = float(np.std(costs, ddof=1)) if len(costs) > 1 else 0.0
    out = {
        "best_cost": best_run["cost"],
        "mean_cost": round(mean_c, 2),
        "std_cost": round(std_c, 2),
        "mean_runtime_s": round(float(np.mean(times)), 2),
        "all_feasible": all(r["feasible"] for r in runs),
        "best_num_routes": best_run["num_routes"],
        "best_cross_routes": best_run["cross_routes"],
        "best_cross_edges": best_run["cross_edges"],
        "mean_steps": round(float(np.mean([r["steps"] for r in runs])), 1),
    }
    if bks is not None:
        out["best_gap_pct"] = round(_gap_pct(best_run["cost"], bks), 2)
        out["mean_gap_pct"] = round(_gap_pct(mean_c, bks), 2)
    return out, best_run


def run_complexity_scaling():
    """Task 6: Measure ms per iteration/generation vs n for GA, TS-delta, TS-full."""
    ns = [20, 35, 50, 70, 90, 120, 150]
    ga_ms = []
    ts_delta_ms = []
    ts_full_ms = []

    for n in ns:
        inst = generate_scaling_instance(n, seed=6640)

        # GA: 5 generations (pure Split DP, use_memetic=False to isolate O(P * n * L) Split cost)
        t0 = time.perf_counter()
        run_genetic_algorithm(inst, seed=42, pop_size=30, use_memetic=False, max_generations=6)
        ga_ms.append(round(1000.0 * (time.perf_counter() - t0) / 6.0, 3))

        # TS with O(1) delta eval: 10 iterations
        t0 = time.perf_counter()
        run_tabu_search(inst, seed=42, max_iterations=10, use_delta=True)
        ts_delta_ms.append(round(1000.0 * (time.perf_counter() - t0) / 10.0, 3))

        # TS with full O(n) re-evaluation: 2 iterations (up to n=90 so it stays quick)
        if n <= 90:
            t0 = time.perf_counter()
            run_tabu_search(inst, seed=42, max_iterations=2, use_delta=False)
            ts_full_ms.append(round(1000.0 * (time.perf_counter() - t0) / 2.0, 3))
        else:
            ts_full_ms.append(0.0)

        print(f"  [Scaling n={n:3d}] GA_gen={ga_ms[-1]:.2f}ms | TS_delta={ts_delta_ms[-1]:.2f}ms | TS_full={ts_full_ms[-1]:.2f}ms", flush=True)

    return {"n": ns, "ga_gen_ms": ga_ms, "ts_delta_ms": ts_delta_ms, "ts_full_ms": ts_full_ms}


def run_parameter_sensitivity(inst_a45):
    """Task 7: Sensitivity study on A-n45-k6 for Tabu Tenure and GA Mutation Rate."""
    sens_seeds = [201, 202, 203, 204, 205]
    budget = 4.0

    # 1. Tabu tenure sensitivity
    tenures = [5, 10, 15, 25, 40]
    ts_mean_gaps, ts_best_gaps = [], []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for ten in tenures:
            tasks = [
                ("TS", inst_a45, budget, s, {"tenure_min": ten, "tenure_max": ten})
                for s in sens_seeds
            ]
            runs = list(pool.map(_worker_run, tasks))
            costs = [r["cost"] for r in runs]
            ts_mean_gaps.append(round(_gap_pct(float(np.mean(costs)), inst_a45.bks), 2))
            ts_best_gaps.append(round(_gap_pct(min(costs), inst_a45.bks), 2))
            print(f"  [Sens TS tenure={ten:2d}] mean_gap={ts_mean_gaps[-1]:.2f}%, best_gap={ts_best_gaps[-1]:.2f}%", flush=True)

    # 2. GA mutation rate sensitivity
    muts = [0.05, 0.10, 0.20, 0.35, 0.50]
    ga_mean_gaps, ga_best_gaps = [], []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for mr in muts:
            tasks = [
                ("GA", inst_a45, budget, s, {"mutation_rate": mr, "use_memetic": True})
                for s in sens_seeds
            ]
            runs = list(pool.map(_worker_run, tasks))
            costs = [r["cost"] for r in runs]
            ga_mean_gaps.append(round(_gap_pct(float(np.mean(costs)), inst_a45.bks), 2))
            ga_best_gaps.append(round(_gap_pct(min(costs), inst_a45.bks), 2))
            print(f"  [Sens GA mut={mr:.2f}] mean_gap={ga_mean_gaps[-1]:.2f}%, best_gap={ga_best_gaps[-1]:.2f}%", flush=True)

    return {
        "ts_tenure": {"values": tenures, "mean_gap": ts_mean_gaps, "best_gap": ts_best_gaps},
        "ga_mutation": {"values": muts, "mean_gap": ga_mean_gaps, "best_gap": ga_best_gaps},
    }


def run_all_experiments(project_root):
    root = Path(project_root)
    data_dir = root / "data"
    bench_dir = data_dir / "benchmarks"
    res_dir = root / "results"
    fig_dir = root / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    t_global = time.perf_counter()

    # Load all instances
    benchmarks = [
        parse_vrp_file(bench_dir / "A-n32-k5.vrp"),
        parse_vrp_file(bench_dir / "A-n45-k6.vrp"),
        parse_vrp_file(bench_dir / "A-n60-k9.vrp"),
        parse_vrp_file(bench_dir / "A-n80-k10.vrp"),
    ]
    medidrone_p150 = generate_medidrone(seed=6640, bosphorus_penalty=150.0, save_dir=data_dir)
    medidrone_p0 = generate_medidrone(seed=6640, bosphorus_penalty=0.0, save_dir=None)
    tiny_instances = generate_tiny_instances(seed=6640, save_dir=data_dir / "tiny")

    # Figure 1: MediDrone instance map
    plot_medidrone_instance(medidrone_p150, fig_dir / "fig1_medidrone_instance.png")

    raw_csv_rows = []
    best_solutions = {}
    summary = {
        "hardware": {
            "cpu": platform.processor() or platform.machine(),
            "system": platform.platform(),
            "python": platform.python_version(),
        },
        "seeds": SEEDS,
        "tiny": {},
        "benchmarks": {},
        "medidrone": {},
        "ga_ablation_a45": {},
        "wilcoxon": {},
    }

    # ------------------------------------------------------------------
    # 1. Tiny instances (Exact ground truth + 10 runs of GA & TS)
    # ------------------------------------------------------------------
    print("\n=== 1. Tiny Instances (Exact DP + 10 seeds GA/TS) ===", flush=True)
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for ti in tiny_instances:
            t0 = time.perf_counter()
            opt_routes, opt_cost = solve_exact_cvrp(ti)
            opt_time = time.perf_counter() - t0
            ok_opt, _, errs = check_feasibility(ti, opt_routes, opt_cost)
            assert ok_opt, f"Exact solver infeasible on {ti.name}: {errs}"

            t0 = time.perf_counter()
            cw_r, cw_c = clarke_wright_savings(ti)
            cw_time = time.perf_counter() - t0

            ga_runs = list(pool.map(_worker_run, [("GA", ti, 0.5, s, {"use_memetic": True}) for s in SEEDS]))
            ts_runs = list(pool.map(_worker_run, [("TS", ti, 0.5, s, {}) for s in SEEDS]))

            ga_hits = sum(1 for r in ga_runs if r["feasible"] and r["cost"] == opt_cost)
            ts_hits = sum(1 for r in ts_runs if r["feasible"] and r["cost"] == opt_cost)

            summary["tiny"][ti.name] = {
                "n": ti.n,
                "K": ti.num_vehicles,
                "Q": ti.capacity,
                "exact_opt": opt_cost,
                "exact_time_ms": round(opt_time * 1000, 2),
                "cw_cost": cw_c,
                "ga_best": min(r["cost"] for r in ga_runs),
                "ga_opt_hits": ga_hits,
                "ts_best": min(r["cost"] for r in ts_runs),
                "ts_opt_hits": ts_hits,
            }
            print(f"  {ti.name}: Exact={opt_cost} ({opt_time*1000:.1f}ms) | CW={cw_c} | GA_hits={ga_hits}/10 | TS_hits={ts_hits}/10", flush=True)

            for r in ga_runs + ts_runs:
                raw_csv_rows.append({
                    "group": "tiny", "instance": ti.name, "algo": r["algo"], "seed": r["seed"],
                    "cost": r["cost"], "bks": opt_cost, "gap_pct": round(_gap_pct(r["cost"], opt_cost), 3),
                    "runtime_s": round(r["runtime"], 4), "feasible": r["feasible"],
                    "num_routes": r["num_routes"], "cross_routes": 0, "cross_edges": 0, "steps": r["steps"],
                })

    # ------------------------------------------------------------------
    # 2. Main CVRPLIB Benchmarks (10 seeds each, equal wall-clock budget)
    # ------------------------------------------------------------------
    print("\n=== 2. CVRPLIB Augerat Set A Benchmarks ===", flush=True)
    conv_a45 = {"GA": [], "TS": []}

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for inst in benchmarks:
            budget = 10.0 if inst.n <= 50 else 15.0
            rec_conv = (inst.name == "A-n45-k6")

            # Clarke-Wright baseline
            t0 = time.perf_counter()
            cw_r, cw_c = clarke_wright_savings(inst)
            cw_time = time.perf_counter() - t0
            cw_ok, _, _ = check_feasibility(inst, cw_r, cw_c)

            ga_tasks = [
                ("GA", inst, budget, s, {"use_memetic": True, "record_convergence": rec_conv})
                for s in SEEDS
            ]
            ts_tasks = [
                ("TS", inst, budget, s, {"record_convergence": rec_conv})
                for s in SEEDS
            ]

            ga_runs = list(pool.map(_worker_run, ga_tasks))
            ts_runs = list(pool.map(_worker_run, ts_tasks))

            if rec_conv:
                conv_a45["GA"] = [r["convergence"] for r in ga_runs]
                conv_a45["TS"] = [r["convergence"] for r in ts_runs]

            ga_sum, ga_best = _summarize_runs(ga_runs, inst.bks)
            ts_sum, ts_best = _summarize_runs(ts_runs, inst.bks)

            # Wilcoxon signed-rank test on paired seeds
            ga_costs = [r["cost"] for r in ga_runs]
            ts_costs = [r["cost"] for r in ts_runs]
            diffs = [g - t for g, t in zip(ga_costs, ts_costs)]
            if all(abs(d) < 1e-9 for d in diffs):
                w_stat, p_val = 0.0, 1.0
            else:
                w_res = wilcoxon(ga_costs, ts_costs)
                w_stat, p_val = float(w_res.statistic), float(w_res.pvalue)

            summary["benchmarks"][inst.name] = {
                "n": inst.n, "K": inst.num_vehicles, "Q": inst.capacity,
                "bks": inst.bks, "budget_s": budget,
                "CW": {
                    "cost": cw_c, "gap_pct": round(_gap_pct(cw_c, inst.bks), 2),
                    "runtime_ms": round(cw_time * 1000, 2), "feasible": cw_ok, "num_routes": len(cw_r),
                },
                "GA": ga_sum,
                "TS": ts_sum,
            }
            summary["wilcoxon"][inst.name] = {"statistic": round(w_stat, 3), "p_value": round(p_val, 5)}

            best_solutions[inst.name] = {
                "CW": {"cost": cw_c, "routes": cw_r},
                "GA": {"cost": ga_best["cost"], "routes": ga_best["routes"]},
                "TS": {"cost": ts_best["cost"], "routes": ts_best["routes"]},
            }

            print(
                f"  {inst.name} (BKS={inst.bks}, {int(budget)}s): CW={cw_c} ({_gap_pct(cw_c, inst.bks):.2f}%) | "
                f"GA best={ga_sum['best_cost']} mean={ga_sum['mean_cost']} ({ga_sum['mean_gap_pct']:.2f}%) | "
                f"TS best={ts_sum['best_cost']} mean={ts_sum['mean_cost']} ({ts_sum['mean_gap_pct']:.2f}%) | p={p_val:.4f}",
                flush=True,
            )

            for r in ga_runs + ts_runs:
                raw_csv_rows.append({
                    "group": "benchmark", "instance": inst.name, "algo": r["algo"], "seed": r["seed"],
                    "cost": r["cost"], "bks": inst.bks, "gap_pct": round(_gap_pct(r["cost"], inst.bks), 3),
                    "runtime_s": round(r["runtime"], 4), "feasible": r["feasible"],
                    "num_routes": r["num_routes"], "cross_routes": 0, "cross_edges": 0, "steps": r["steps"],
                })

    # Also compare Standard GA (no local search) vs Memetic GA on A-n45-k6 (bonus ablation)
    print("\n=== 2b. Standard GA vs Memetic GA Ablation on A-n45-k6 ===", flush=True)
    inst_a45 = benchmarks[1]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        std_ga_runs = list(pool.map(
            _worker_run,
            [("GA", inst_a45, 10.0, s, {"use_memetic": False}) for s in SEEDS[:5]],
        ))
    std_sum, _ = _summarize_runs(std_ga_runs, inst_a45.bks)
    summary["ga_ablation_a45"] = {"standard_GA_5seeds": std_sum, "memetic_GA_10seeds": summary["benchmarks"]["A-n45-k6"]["GA"]}
    print(f"  Standard GA (A-n45-k6): best={std_sum['best_cost']} mean={std_sum['mean_cost']} ({std_sum['mean_gap_pct']:.2f}%)", flush=True)

    # ------------------------------------------------------------------
    # 3. MediDrone Istanbul Instance (P=150 main 10 seeds + P=0 comparison)
    # ------------------------------------------------------------------
    print("\n=== 3. MediDrone Istanbul Instance (Seed=6640, P=150 vs P=0) ===", flush=True)
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        # P = 150 (10 seeds, 15s budget)
        t0 = time.perf_counter()
        cw150_r, cw150_c = clarke_wright_savings(medidrone_p150)
        cw150_time = time.perf_counter() - t0
        cw150_ok, _, _ = check_feasibility(medidrone_p150, cw150_r, cw150_c)
        cw150_cr, cw150_ce = count_bosphorus_crossings(medidrone_p150, cw150_r)

        ga150_runs = list(pool.map(_worker_run, [("GA", medidrone_p150, 15.0, s, {"use_memetic": True}) for s in SEEDS]))
        ts150_runs = list(pool.map(_worker_run, [("TS", medidrone_p150, 15.0, s, {}) for s in SEEDS]))

        ga150_sum, ga150_best = _summarize_runs(ga150_runs)
        ts150_sum, ts150_best = _summarize_runs(ts150_runs)

        w_md = wilcoxon([r["cost"] for r in ga150_runs], [r["cost"] for r in ts150_runs])
        summary["wilcoxon"]["MediDrone-n100-P150"] = {
            "statistic": round(float(w_md.statistic), 3),
            "p_value": round(float(w_md.pvalue), 5),
        }

        # P = 0 comparison (5 seeds, 15s budget)
        cw0_r, cw0_c = clarke_wright_savings(medidrone_p0)
        cw0_cr, cw0_ce = count_bosphorus_crossings(medidrone_p0, cw0_r)
        ts0_runs = list(pool.map(_worker_run, [("TS", medidrone_p0, 15.0, s, {}) for s in SEEDS[:5]]))
        ts0_sum, ts0_best = _summarize_runs(ts0_runs)

        overall_p150_best = ga150_best if ga150_best["cost"] < ts150_best["cost"] else ts150_best
        summary["medidrone"] = {
            "P150": {
                "budget_s": 15.0,
                "CW": {
                    "cost": round(cw150_c, 2), "runtime_ms": round(cw150_time * 1000, 2),
                    "feasible": cw150_ok, "num_routes": len(cw150_r),
                    "cross_routes": cw150_cr, "cross_edges": cw150_ce,
                },
                "GA": ga150_sum,
                "TS": ts150_sum,
                "overall_best_algo": overall_p150_best["algo"],
                "overall_best_cost": round(overall_p150_best["cost"], 2),
            },
            "P0": {
                "CW": {"cost": round(cw0_c, 2), "num_routes": len(cw0_r), "cross_routes": cw0_cr, "cross_edges": cw0_ce},
                "TS": ts0_sum,
            },
        }
        best_solutions["MediDrone-n100-P150"] = {
            "CW": {"cost": round(cw150_c, 2), "routes": cw150_r},
            "GA": {"cost": round(ga150_best["cost"], 2), "routes": ga150_best["routes"]},
            "TS": {"cost": round(ts150_best["cost"], 2), "routes": ts150_best["routes"]},
        }
        best_solutions["MediDrone-n100-P0"] = {
            "TS": {"cost": round(ts0_best["cost"], 2), "routes": ts0_best["routes"]},
        }

        print(
            f"  MediDrone P=150: CW={cw150_c:.1f} ({cw150_cr} cross) | "
            f"GA best={ga150_sum['best_cost']:.1f} mean={ga150_sum['mean_cost']:.1f} ({ga150_best['cross_routes']} cross) | "
            f"TS best={ts150_sum['best_cost']:.1f} mean={ts150_sum['mean_cost']:.1f} ({ts150_best['cross_routes']} cross)",
            flush=True,
        )
        print(
            f"  MediDrone P=0  : CW={cw0_c:.1f} ({cw0_cr} cross) | "
            f"TS best={ts0_sum['best_cost']:.1f} ({ts0_best['cross_routes']} cross, {ts0_best['cross_edges']} edges)",
            flush=True,
        )

        for r in ga150_runs + ts150_runs:
            raw_csv_rows.append({
                "group": "medidrone", "instance": medidrone_p150.name, "algo": r["algo"], "seed": r["seed"],
                "cost": round(r["cost"], 2), "bks": "", "gap_pct": "",
                "runtime_s": round(r["runtime"], 4), "feasible": r["feasible"],
                "num_routes": r["num_routes"], "cross_routes": r["cross_routes"],
                "cross_edges": r["cross_edges"], "steps": r["steps"],
            })

    # ------------------------------------------------------------------
    # 4. Task 6: Complexity Scaling
    # ------------------------------------------------------------------
    print("\n=== 4. Complexity Scaling Experiment (Task 6) ===", flush=True)
    scaling_data = run_complexity_scaling()
    slopes = plot_complexity_scaling(scaling_data, fig_dir / "fig4_complexity_loglog.png")
    summary["scaling"] = {"data": scaling_data, "loglog_slopes": {k: round(v, 3) for k, v in slopes.items()}}

    # ------------------------------------------------------------------
    # 5. Task 7: Parameter Sensitivity
    # ------------------------------------------------------------------
    print("\n=== 5. Parameter Sensitivity Study (Task 7) ===", flush=True)
    sens_data = run_parameter_sensitivity(inst_a45)
    summary["sensitivity"] = sens_data

    # ------------------------------------------------------------------
    # 6. Generate Remaining Figures & Save Outputs
    # ------------------------------------------------------------------
    plot_convergence(conv_a45, inst_a45.bks, inst_a45.name, 10.0, fig_dir / "fig2_convergence_A_n45_k6.png")
    plot_medidrone_routes(
        medidrone_p150, overall_p150_best["routes"], overall_p150_best,
        medidrone_p0, ts0_best["routes"], ts0_best,
        fig_dir / "fig3_medidrone_routes_comparison.png",
    )
    plot_sensitivity(sens_data, fig_dir / "fig5_parameter_sensitivity.png")
    plot_benchmark_gaps(summary, fig_dir / "fig6_benchmark_comparison.png")

    # Save raw CSV
    csv_path = res_dir / "raw_runs.csv"
    fieldnames = [
        "group", "instance", "algo", "seed", "cost", "bks", "gap_pct",
        "runtime_s", "feasible", "num_routes", "cross_routes", "cross_edges", "steps",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(raw_csv_rows)

    with (res_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with (res_dir / "best_solutions.json").open("w", encoding="utf-8") as f:
        json.dump(best_solutions, f, indent=2)

    # Final independent verification pass on every stored best solution
    print("\n=== 6. Independent Feasibility Verification of All Best Solutions ===", flush=True)
    inst_map = {b.name: b for b in benchmarks}
    inst_map[medidrone_p150.name] = medidrone_p150
    inst_map[medidrone_p0.name] = medidrone_p0
    for iname, algos in best_solutions.items():
        inst = inst_map[iname]
        for aname, sol in algos.items():
            ok, rec, errs = check_feasibility(inst, sol["routes"], sol["cost"], tol=0.05)
            status = "OK" if ok else f"FAIL ({errs})"
            print(f"  Verify {iname:20s} {aname:3s}: cost={sol['cost']} recomputed={rec} -> {status}")

    print(f"\nAll experiments finished in {time.perf_counter() - t_global:.1f}s.", flush=True)
    return summary
