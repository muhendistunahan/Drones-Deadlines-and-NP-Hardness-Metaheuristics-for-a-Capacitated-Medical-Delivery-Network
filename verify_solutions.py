"""
Standalone independent feasibility checker for all stored best solutions.
Usage:
    python3 verify_solutions.py
"""

import json
from pathlib import Path
from src.instance import parse_vrp_file, generate_medidrone
from src.solution import check_feasibility, count_bosphorus_crossings


def main():
    root = Path(__file__).resolve().parent
    sol_path = root / "results" / "best_solutions.json"
    with sol_path.open("r", encoding="utf-8") as f:
        solutions = json.load(f)

    instances = {}
    for name in ("A-n32-k5", "A-n45-k6", "A-n60-k9", "A-n80-k10"):
        instances[name] = parse_vrp_file(root / "data" / "benchmarks" / f"{name}.vrp")
    instances["MediDrone-n100-P150"] = generate_medidrone(seed=6640, bosphorus_penalty=150.0)
    instances["MediDrone-n100-P0"] = generate_medidrone(seed=6640, bosphorus_penalty=0.0)

    all_metaheuristics_ok = True
    for inst_name, algos in solutions.items():
        inst = instances[inst_name]
        for algo_name, entry in algos.items():
            ok, rec_cost, errs = check_feasibility(inst, entry["routes"], entry["cost"], tol=0.05)
            cr, ce = count_bosphorus_crossings(inst, entry["routes"])
            extra = f" | crossings: {cr} routes ({ce} edges)" if inst.sides else ""
            status = "PASS" if ok else f"INFEASIBLE ({'; '.join(errs)})"
            print(f"[{status}] {inst_name:20s} | {algo_name:3s} | routes={len(entry['routes']):2d}/{inst.num_vehicles} | cost={rec_cost}{extra}")
            if not ok and algo_name in ("GA", "TS"):
                all_metaheuristics_ok = False

    if not all_metaheuristics_ok:
        raise SystemExit(1)
    print("\nAll reported GA and TS solutions passed independent feasibility checks.")


if __name__ == "__main__":
    main()
