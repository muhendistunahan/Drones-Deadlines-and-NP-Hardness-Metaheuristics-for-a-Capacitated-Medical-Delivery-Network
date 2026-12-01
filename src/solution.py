"""
Solution evaluation helpers and independent feasibility checker.
Routes are represented as lists of customer IDs (1..n), with depot 0 implied at both ends.
"""


def route_cost(inst, route):
    if not route:
        return 0
    dist = inst.dist
    total = dist[0][route[0]]
    for i in range(len(route) - 1):
        total += dist[route[i]][route[i + 1]]
    total += dist[route[-1]][0]
    return total


def route_load(inst, route):
    demands = inst.demands
    return sum(demands[c] for c in route)


def solution_cost(inst, routes):
    return sum(route_cost(inst, r) for r in routes if r)


def count_bosphorus_crossings(inst, routes):
    """
    Returns (crossing_routes, total_crossing_edges) for instances with EU/AS side labels.
    """
    if inst.sides is None:
        return 0, 0
    sides = inst.sides
    crossing_routes = 0
    crossing_edges = 0
    for r in routes:
        if not r:
            continue
        edges_in_route = 0
        prev = 0
        for c in r:
            if sides[prev] != sides[c]:
                edges_in_route += 1
            prev = c
        if sides[prev] != sides[0]:
            edges_in_route += 1
        if edges_in_route > 0:
            crossing_routes += 1
            crossing_edges += edges_in_route
    return crossing_routes, crossing_edges


def check_feasibility(inst, routes, claimed_cost=None, tol=1e-6):
    """
    Independent feasibility checker.
    Verifies:
      1. Non-empty route count <= K
      2. Every customer 1..n is visited exactly once
      3. Every route load <= Q
      4. Recomputed distance matches claimed_cost (if given)
    Returns (is_valid, recomputed_cost, errors_list).
    """
    errors = []
    clean_routes = [r for r in routes if r]

    if len(clean_routes) > inst.num_vehicles:
        errors.append(f"Too many routes: {len(clean_routes)} > K={inst.num_vehicles}")

    seen = {}
    recomputed_cost = 0.0
    for r_idx, r in enumerate(clean_routes):
        load = 0
        prev = 0
        for c in r:
            if not (1 <= c <= inst.n):
                errors.append(f"Invalid customer id {c} in route {r_idx}")
                continue
            seen[c] = seen.get(c, 0) + 1
            load += inst.demands[c]
            recomputed_cost += inst.dist[prev][c]
            prev = c
        recomputed_cost += inst.dist[prev][0]
        if load > inst.capacity:
            errors.append(f"Route {r_idx} exceeds capacity: {load} > Q={inst.capacity}")

    missing = [c for c in range(1, inst.n + 1) if c not in seen]
    dups = [c for c, cnt in seen.items() if cnt > 1]
    if missing:
        errors.append(f"Missing customers: {missing[:10]}")
    if dups:
        errors.append(f"Duplicate customers: {dups[:10]}")

    if inst.round_distances:
        recomputed_cost = int(round(recomputed_cost))

    if claimed_cost is not None and abs(recomputed_cost - claimed_cost) > tol:
        errors.append(f"Cost mismatch: claimed={claimed_cost}, recomputed={recomputed_cost}")

    return len(errors) == 0, recomputed_cost, errors
