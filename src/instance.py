"""
Instance loading and generation for CVRP benchmarks, MediDrone Istanbul,
and tiny exact-opt instances.
"""

import csv
import json
import math
import re
from pathlib import Path
import numpy as np


# Official published optimal BKS values from CVRPLIB (Augerat Set A)
CVRPLIB_BKS = {
    "A-n32-k5": 784,
    "A-n45-k6": 944,
    "A-n60-k9": 1354,
    "A-n80-k10": 1763,
}


class CVRPInstance:
    def __init__(self, name, coords, demands, capacity, num_vehicles,
                 round_distances=True, bosphorus_penalty=0.0, sides=None, bks=None):
        """
        coords: list of (x, y), index 0 is depot, 1..n are customers
        demands: list of ints, demands[0] == 0
        """
        self.name = name
        self.coords = coords
        self.demands = demands
        self.n = len(coords) - 1  # number of customers
        self.capacity = capacity
        self.num_vehicles = num_vehicles
        self.round_distances = round_distances
        self.bosphorus_penalty = bosphorus_penalty
        self.sides = sides  # list of 'EU'/'AS' or None
        self.bks = bks
        self.dist = self._build_distance_matrix()

    def _build_distance_matrix(self):
        size = self.n + 1
        mat = [[0.0] * size for _ in range(size)]
        for i in range(size):
            xi, yi = self.coords[i]
            for j in range(i + 1, size):
                xj, yj = self.coords[j]
                d = math.hypot(xi - xj, yi - yj)
                if self.bosphorus_penalty > 0.0 and self.sides is not None:
                    if self.sides[i] != self.sides[j]:
                        d += self.bosphorus_penalty
                if self.round_distances:
                    # Standard TSPLIB EUC_2D nearest-integer rounding
                    d = int(d + 0.5)
                mat[i][j] = d
                mat[j][i] = d
        return mat


def parse_vrp_file(filepath):
    """Parse a TSPLIB/CVRPLIB .vrp file (1-based indices -> 0-based with depot at 0)."""
    filepath = Path(filepath)
    name = filepath.stem
    dimension = 0
    capacity = 0
    trucks = 0
    raw_coords = {}
    raw_demands = {}
    depot_id = 1
    section = None

    with filepath.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("NAME"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("DIMENSION"):
                dimension = int(line.split(":", 1)[1].strip())
            elif line.startswith("CAPACITY"):
                capacity = int(line.split(":", 1)[1].strip())
            elif line.startswith("TRUCKS"):
                trucks = int(line.split(":", 1)[1].strip())
            elif line.startswith("NODE_COORD_SECTION"):
                section = "COORD"
            elif line.startswith("DEMAND_SECTION"):
                section = "DEMAND"
            elif line.startswith("DEPOT_SECTION"):
                section = "DEPOT"
            elif line == "EOF":
                break
            elif section == "COORD":
                parts = line.split()
                if len(parts) >= 3:
                    idx = int(parts[0])
                    raw_coords[idx] = (float(parts[1]), float(parts[2]))
            elif section == "DEMAND":
                parts = line.split()
                if len(parts) >= 2:
                    raw_demands[int(parts[0])] = int(parts[1])
            elif section == "DEPOT":
                val = int(line.split()[0])
                if val > 0:
                    depot_id = val

    if trucks == 0:
        m = re.search(r"-k(\d+)", name)
        if m:
            trucks = int(m.group(1))

    # Put depot at index 0, remaining customers at 1..n in sorted original ID order
    ordered_ids = [depot_id] + [i for i in sorted(raw_coords.keys()) if i != depot_id]
    coords = [raw_coords[i] for i in ordered_ids]
    demands = [raw_demands[i] for i in ordered_ids]
    bks = CVRPLIB_BKS.get(name)

    return CVRPInstance(
        name=name,
        coords=coords,
        demands=demands,
        capacity=capacity,
        num_vehicles=trucks,
        round_distances=True,
        bosphorus_penalty=0.0,
        sides=None,
        bks=bks,
    )


def generate_medidrone(seed=6640, bosphorus_penalty=150.0, save_dir=None):
    """
    Generate the team-specific MediDrone Istanbul instance (matches Milestone 1).
    Student ID: 2366640 -> seed = 6640.
    100 customers: 80 clustered (5 Gaussian clusters: 3 EU, 2 AS) + 20 uniform random.
    """
    rng = np.random.default_rng(seed)
    depot = (500.0, 500.0)
    domain = 1000.0
    n_customers = 100
    n_clustered = 80
    n_random = 20
    capacity_q = 100

    eu_centers = [
        (rng.uniform(110, 420), rng.uniform(120, 340)),
        (rng.uniform(110, 420), rng.uniform(420, 620)),
        (rng.uniform(110, 420), rng.uniform(700, 890)),
    ]
    as_centers = [
        (rng.uniform(580, 890), rng.uniform(150, 450)),
        (rng.uniform(580, 890), rng.uniform(560, 880)),
    ]
    centers = eu_centers + as_centers
    cluster_std = 55.0

    points = []
    clusters = []
    per_cluster = n_clustered // len(centers)  # 16 each

    for c_idx, (cx, cy) in enumerate(centers, start=1):
        cnt = 0
        while cnt < per_cluster:
            x = float(rng.normal(cx, cluster_std))
            y = float(rng.normal(cy, cluster_std))
            if 10.0 <= x <= domain - 10.0 and 10.0 <= y <= domain - 10.0:
                if math.hypot(x - depot[0], y - depot[1]) > 15.0:
                    points.append((round(x, 2), round(y, 2)))
                    clusters.append(c_idx)
                    cnt += 1

    cnt = 0
    while cnt < n_random:
        x = float(rng.uniform(10.0, domain - 10.0))
        y = float(rng.uniform(10.0, domain - 10.0))
        if math.hypot(x - depot[0], y - depot[1]) > 15.0:
            points.append((round(x, 2), round(y, 2)))
            clusters.append(0)
            cnt += 1

    cust_demands = rng.integers(1, 31, size=n_customers).tolist()
    total_demand = sum(cust_demands)
    fleet_k = math.ceil(total_demand / capacity_q) + 1

    coords = [depot] + points
    demands = [0] + [int(q) for q in cust_demands]
    sides = ["AS"] + ["EU" if x < 500.0 else "AS" for (x, _) in points]

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        nodes = []
        for idx in range(len(coords)):
            nodes.append({
                "id": idx,
                "x": coords[idx][0],
                "y": coords[idx][1],
                "demand": demands[idx],
                "side": sides[idx],
                "cluster": -1 if idx == 0 else clusters[idx - 1],
                "role": "depot" if idx == 0 else ("clustered" if clusters[idx - 1] > 0 else "uniform_random"),
            })
        csv_path = save_dir / f"medidrone_seed{seed}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "x", "y", "demand", "side", "cluster", "role"])
            writer.writeheader()
            writer.writerows(nodes)

        json_path = save_dir / f"medidrone_seed{seed}.json"
        with json_path.open("w", encoding="utf-8") as f:
            json.dump({
                "name": f"MediDrone-n100-seed{seed}",
                "seed": seed,
                "n": n_customers,
                "Q": capacity_q,
                "K": fleet_k,
                "P": bosphorus_penalty,
                "total_demand": total_demand,
                "nodes": nodes,
            }, f, indent=2)

    suffix = f"P{int(bosphorus_penalty)}"
    return CVRPInstance(
        name=f"MediDrone-n100-{suffix}",
        coords=coords,
        demands=demands,
        capacity=capacity_q,
        num_vehicles=fleet_k,
        round_distances=False,
        bosphorus_penalty=bosphorus_penalty,
        sides=sides,
        bks=None,
    )


def generate_tiny_instances(seed=6640, save_dir=None):
    """Generate three tiny CVRP instances (n = 7, 8, 9) for exact ground-truth testing."""
    instances = []
    for n in (7, 8, 9):
        rng = np.random.default_rng(seed + n * 100)
        coords = [(50.0, 50.0)]
        for _ in range(n):
            coords.append((round(float(rng.uniform(5, 95)), 1),
                           round(float(rng.uniform(5, 95)), 1)))
        demands = [0] + [int(x) for x in rng.integers(10, 36, size=n)]
        cap = 65
        k = math.ceil(sum(demands) / cap) + 1
        inst = CVRPInstance(
            name=f"tiny-n{n}-k{k}",
            coords=coords,
            demands=demands,
            capacity=cap,
            num_vehicles=k,
            round_distances=True,
            bosphorus_penalty=0.0,
            sides=None,
            bks=None,
        )
        instances.append(inst)

        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            with (save_dir / f"tiny_n{n}.json").open("w", encoding="utf-8") as f:
                json.dump({
                    "name": inst.name,
                    "n": n,
                    "Q": cap,
                    "K": k,
                    "coords": coords,
                    "demands": demands,
                }, f, indent=2)
    return instances


def generate_scaling_instance(n, seed=6640):
    """Generate a synthetic CVRP instance of size n for complexity scaling measurements."""
    rng = np.random.default_rng(seed + n)
    coords = [(500.0, 500.0)] + [
        (round(float(rng.uniform(10, 990)), 1), round(float(rng.uniform(10, 990)), 1))
        for _ in range(n)
    ]
    demands = [0] + [int(x) for x in rng.integers(5, 26, size=n)]
    cap = 100
    k = math.ceil(sum(demands) / cap) + 2
    return CVRPInstance(
        name=f"scale-n{n}",
        coords=coords,
        demands=demands,
        capacity=cap,
        num_vehicles=k,
        round_distances=True,
    )
