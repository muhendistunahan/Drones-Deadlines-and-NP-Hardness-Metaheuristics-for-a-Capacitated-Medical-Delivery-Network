MediDrone CVRP (GA & Tabu Search)



## Project Overview
This repository contains the complete implementation, data, experimental results, report, and slides for the MediDrone Istanbul Capacitated Vehicle Routing Problem (CVRP) term project.

Implemented algorithms (all written from scratch without external VRP/metaheuristic libraries):
- Exact tiny-instance solver (`src/exact_solver.py`): Held-Karp subset DP + set-partitioning DP for exact ground truth on `n = 7, 8, 9`.
- Clarke-Wright Savings baseline (`src/clarke_wright.py`): `O(n^2 log n)` deterministic constructive heuristic.
- Genetic Algorithm (`src/genetic_algorithm.py`): Giant Tour + Split DP (`O(n * L)`), Order Crossover (OX), swap/inversion/insertion mutation, elitism, duplicate rejection, and memetic 2-opt/relocate/swap local search.
- Tabu Search (`src/tabu_search.py`): Route-based TS starting from Clarke-Wright with Relocate, Swap, 2-opt, and 2-opt* moves, `O(1)` delta evaluation, adaptive overload penalty, random tabu tenure, and aspiration criterion.
- Independent Feasibility Checker (`src/solution.py` & `verify_solutions.py`): Independently validates route count (`<= K`), capacity (`<= Q`), exact-once customer coverage, and recomputes distance from scratch.

## Folder Structure
- `data/benchmarks/`: CVRPLIB Augerat Set A instances (`A-n32-k5.vrp`, `A-n45-k6.vrp`, `A-n60-k9.vrp`, `A-n80-k10.vrp`).
- `data/medidrone_seed6640.{csv,json}`: Team-specific MediDrone Istanbul instance (`seed = 6640`, last four digits of student ID `2366640`).
- `data/tiny/`: Three tiny ground-truth instances (`tiny_n7.json`, `tiny_n8.json`, `tiny_n9.json`).
- `src/`: Modular Python implementation (`instance.py`, `solution.py`, `exact_solver.py`, `clarke_wright.py`, `genetic_algorithm.py`, `tabu_search.py`, `experiments.py`, `plots.py`).
- `results/`: Raw 10-seed CSV (`raw_runs.csv`), summary metrics (`summary.json`), and best routes (`best_solutions.json`).
- `figures/`: All plots included in the report and presentation.
- `2366640_CMP3005_Report.docx` / `2366640_CMP3005_Report.pdf`: Final report (with Appendix A and Appendix B).
- `2366640_CMP3005_Presentation.pptx`: Oral defense slides.

## Requirements
Python 3.10+ with `numpy`, `scipy`, and `matplotlib`:
```bash
pip install numpy scipy matplotlib
```

## How to Reproduce All Tables and Figures
Run the full experimental suite (tiny exact optima, 10-seed benchmark & MediDrone runs, Bosphorus penalty comparison, standard vs. memetic GA ablation, Task 6 log-log complexity scaling, Task 7 parameter sensitivity, Wilcoxon tests, and all 6 plots):
```bash
python3 run_all.py
```

Independently verify every stored best solution in `results/best_solutions.json`:
```bash
python3 verify_solutions.py
```

## Note on External Code & Attribution
All algorithms (parser, feasibility checker, exact DP solver, Clarke-Wright, GA + Split DP, Tabu Search with O(1) delta evaluation) were written by Tunahan Demirtaş from scratch based on the classical formulations cited in the report (Clarke & Wright 1964, Prins 2004, Glover & Laguna 1997). Benchmark `.vrp` files are from CVRPLIB (Augerat Set A).
