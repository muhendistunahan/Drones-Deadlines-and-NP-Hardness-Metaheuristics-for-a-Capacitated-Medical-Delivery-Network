"""
Genetic Algorithm for CVRP using Prins's Giant Tour + Split DP representation
(Task 4, plus optional Memetic local search bonus).
"""

import math
import random
import time

from .clarke_wright import clarke_wright_savings
from .solution import route_cost, route_load, solution_cost


def split_giant_tour(inst, tour):
    """
    Exact shortest-path Split DP on the giant tour DAG (Prins, 2004).
    Nodes: 0, 1, ..., n.
    Arc (i, j) exists iff sum of demands of tour[i..j-1] <= Q.
    Arc cost: d(0, tour[i]) + sum_{m=i}^{j-2} d(tour[m], tour[m+1]) + d(tour[j-1], 0).
    Time complexity: O(n * L) where L is max customers per route (O(n^2) worst case).
    Returns (routes, total_distance).
    """
    n = len(tour)
    dist = inst.dist
    demands = inst.demands
    cap = inst.capacity

    INF = math.inf
    V = [INF] * (n + 1)
    pred = [0] * (n + 1)
    V[0] = 0.0

    for i in range(n):
        base = V[i]
        if base == INF:
            continue
        load = 0
        cost = 0.0
        prev = 0
        for j in range(i, n):
            cust = tour[j]
            load += demands[cust]
            if load > cap:
                break
            if j == i:
                cost = dist[0][cust]
            else:
                cost += dist[prev][cust]
            total = base + cost + dist[cust][0]
            if total < V[j + 1]:
                V[j + 1] = total
                pred[j + 1] = i
            prev = cust

    # Reconstruct routes by walking pred[] backward
    routes = []
    cur = n
    while cur > 0:
        prev_idx = pred[cur]
        routes.append(tour[prev_idx:cur])
        cur = prev_idx
    routes.reverse()

    total_dist = V[n]
    if inst.round_distances:
        total_dist = int(round(total_dist))
    return routes, total_dist


def split_giant_tour_k_limited(inst, tour):
    """
    Fleet-limited Split DP enforcing at most K routes: O(K * n * L).
    Called only when unconstrained Split returns > K routes.
    Returns (routes, cost) or (None, inf) if this giant tour cannot fit in K routes.
    """
    n = len(tour)
    k_max = inst.num_vehicles
    dist = inst.dist
    demands = inst.demands
    cap = inst.capacity
    INF = math.inf

    # Precompute feasible arcs from each position i
    arcs = [[] for _ in range(n)]
    for i in range(n):
        load = 0
        cost = 0.0
        prev = 0
        for j in range(i, n):
            cust = tour[j]
            load += demands[cust]
            if load > cap:
                break
            if j == i:
                cost = dist[0][cust]
            else:
                cost += dist[prev][cust]
            arcs[i].append((j + 1, cost + dist[cust][0]))
            prev = cust

    dp = [[INF] * (n + 1) for _ in range(k_max + 1)]
    pred = [[-1] * (n + 1) for _ in range(k_max + 1)]
    dp[0][0] = 0.0

    for k in range(k_max):
        row = dp[k]
        nxt_row = dp[k + 1]
        nxt_pred = pred[k + 1]
        for i in range(n):
            base = row[i]
            if base == INF:
                continue
            for j_end, arc_c in arcs[i]:
                cand = base + arc_c
                if cand < nxt_row[j_end]:
                    nxt_row[j_end] = cand
                    nxt_pred[j_end] = i

    best_k = min(range(1, k_max + 1), key=lambda k: dp[k][n])
    if dp[best_k][n] == INF:
        return None, INF

    routes = []
    cur = n
    k = best_k
    while k > 0 and cur > 0:
        prev_idx = pred[k][cur]
        routes.append(tour[prev_idx:cur])
        cur = prev_idx
        k -= 1
    routes.reverse()

    total_dist = dp[best_k][n]
    if inst.round_distances:
        total_dist = int(round(total_dist))
    return routes, total_dist


def decode_chromosome(inst, tour):
    """
    Decode giant tour using fast O(n*L) Split; if routes > K, fall back to
    K-limited Split, or apply a large excess-vehicle penalty if still > K.
    Returns (routes, raw_distance, fitness, is_feasible).
    """
    routes, raw_cost = split_giant_tour(inst, tour)
    if len(routes) <= inst.num_vehicles:
        return routes, raw_cost, float(raw_cost), True

    # Try exact K-limited Split
    k_routes, k_cost = split_giant_tour_k_limited(inst, tour)
    if k_routes is not None:
        return k_routes, k_cost, float(k_cost), True

    # Soft penalty if even K-limited Split cannot pack this permutation in K routes
    excess = len(routes) - inst.num_vehicles
    penalty = excess * 10000.0
    return routes, raw_cost, float(raw_cost) + penalty, False


def two_opt_route(inst, route):
    """Fast first-improvement 2-opt inside a single route."""
    m = len(route)
    if m < 3:
        return route
    dist = inst.dist
    r = list(route)
    improved = True
    while improved:
        improved = False
        for i in range(m - 1):
            a = 0 if i == 0 else r[i - 1]
            b = r[i]
            for j in range(i + 1, m):
                c = r[j]
                d_node = 0 if j == m - 1 else r[j + 1]
                delta = (dist[a][c] + dist[b][d_node]) - (dist[a][b] + dist[c][d_node])
                if delta < -1e-9:
                    r[i:j + 1] = reversed(r[i:j + 1])
                    improved = True
                    break
            if improved:
                break
    return r


def memetic_local_search(inst, routes):
    """
    Memetic local search on decoded routes (Prins-style):
    Applies intra-route 2-opt, inter-route Relocate, and inter-route Swap
    until no capacity-feasible improving move remains.
    """
    dist = inst.dist
    demands = inst.demands
    cap = inst.capacity

    routes = [two_opt_route(inst, r) for r in routes if r]
    loads = [route_load(inst, r) for r in routes]

    for _ in range(8):
        improved = False

        # 1. Inter-route Relocate (best target for first improving customer)
        for r1 in range(len(routes)):
            route1 = routes[r1]
            len1 = len(route1)
            if len1 == 0:
                continue
            for i in range(len1):
                u = route1[i]
                du = demands[u]
                prev1 = 0 if i == 0 else route1[i - 1]
                next1 = 0 if i == len1 - 1 else route1[i + 1]
                rem_delta = dist[prev1][next1] - dist[prev1][u] - dist[u][next1]

                best_delta = -1e-9
                best_target = None
                for r2 in range(len(routes)):
                    if r2 == r1 or loads[r2] + du > cap:
                        continue
                    route2 = routes[r2]
                    len2 = len(route2)
                    for j in range(len2 + 1):
                        prev2 = 0 if j == 0 else route2[j - 1]
                        next2 = 0 if j == len2 else route2[j]
                        ins_delta = dist[prev2][u] + dist[u][next2] - dist[prev2][next2]
                        delta = rem_delta + ins_delta
                        if delta < best_delta:
                            best_delta = delta
                            best_target = (r2, j)
                if best_target is not None:
                    r2, j = best_target
                    route1.pop(i)
                    routes[r2].insert(j, u)
                    loads[r1] -= du
                    loads[r2] += du
                    improved = True
                    break
            if improved:
                break

        # 2. Inter-route Swap (first improving swap)
        if not improved:
            for r1 in range(len(routes) - 1):
                route1 = routes[r1]
                len1 = len(route1)
                if len1 == 0:
                    continue
                for r2 in range(r1 + 1, len(routes)):
                    route2 = routes[r2]
                    len2 = len(route2)
                    if len2 == 0:
                        continue
                    for i in range(len1):
                        u = route1[i]
                        du = demands[u]
                        prev1 = 0 if i == 0 else route1[i - 1]
                        next1 = 0 if i == len1 - 1 else route1[i + 1]
                        old1 = dist[prev1][u] + dist[u][next1]
                        for j in range(len2):
                            v = route2[j]
                            dv = demands[v]
                            if loads[r1] - du + dv > cap or loads[r2] - dv + du > cap:
                                continue
                            prev2 = 0 if j == 0 else route2[j - 1]
                            next2 = 0 if j == len2 - 1 else route2[j + 1]
                            old2 = dist[prev2][v] + dist[v][next2]
                            delta = (dist[prev1][v] + dist[v][next1] + dist[prev2][u] + dist[u][next2]) - (old1 + old2)
                            if delta < -1e-9:
                                route1[i], route2[j] = v, u
                                loads[r1] = loads[r1] - du + dv
                                loads[r2] = loads[r2] - dv + du
                                improved = True
                                break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break

        if not improved:
            break

        # Re-polish modified routes with 2-opt
        routes = [two_opt_route(inst, r) for r in routes if r]
        loads = [route_load(inst, r) for r in routes]

    return routes


def order_crossover(p1, p2, rng):
    """Order Crossover (OX) preserving relative permutation order."""
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [0] * n
    child[a:b + 1] = p1[a:b + 1]
    in_seg = set(p1[a:b + 1])

    pos = (b + 1) % n
    for gene in p2[b + 1:] + p2[:b + 1]:
        if gene not in in_seg:
            child[pos] = gene
            pos = (pos + 1) % n
    return child


def mutate_tour(tour, rng):
    """Apply swap, inversion, or insertion mutation on a giant tour."""
    n = len(tour)
    if n < 2:
        return tour
    t = list(tour)
    choice = rng.random()
    i, j = sorted(rng.sample(range(n), 2))
    if choice < 0.34:
        # Swap two customers
        t[i], t[j] = t[j], t[i]
    elif choice < 0.67:
        # Inversion (reverses sub-segment)
        t[i:j + 1] = reversed(t[i:j + 1])
    else:
        # Insertion (relocate one customer)
        gene = t.pop(j)
        t.insert(i, gene)
    return t


def run_genetic_algorithm(
    inst,
    time_limit=15.0,
    seed=42,
    pop_size=60,
    crossover_rate=0.9,
    mutation_rate=0.2,
    elitism=2,
    use_memetic=True,
    ls_prob=0.25,
    max_generations=None,
    record_convergence=False,
):
    """
    Runs the Giant-Tour + Split DP Genetic Algorithm within time_limit (or max_generations).
    Returns a dict with best feasible routes, cost, runtime, generations, and convergence log.
    """
    rng = random.Random(seed)
    start_time = time.perf_counter()
    n = inst.n

    # Initialize population: seed with Clarke-Wright + perturbed CW + random tours
    cw_routes, _ = clarke_wright_savings(inst)
    cw_tour = [c for r in cw_routes for c in r]

    # Helper to evaluate an individual -> dict
    def eval_tour(tour, apply_ls=False):
        routes, raw_c, fit, feas = decode_chromosome(inst, tour)
        if apply_ls and use_memetic and feas:
            routes = memetic_local_search(inst, routes)
            tour = [c for r in routes for c in r]
            raw_c = solution_cost(inst, routes)
            fit = float(raw_c)
            feas = (len(routes) <= inst.num_vehicles)
            if not feas:
                fit += (len(routes) - inst.num_vehicles) * 10000.0
        return {
            "tour": tour,
            "routes": routes,
            "cost": raw_c,
            "fitness": fit,
            "feasible": feas,
        }

    population = []
    seen_fits = set()

    # Add Clarke-Wright individual (with memetic polish if enabled)
    cw_ind = eval_tour(cw_tour, apply_ls=use_memetic)
    population.append(cw_ind)
    seen_fits.add(round(cw_ind["fitness"], 4))

    # Add a few perturbed versions of Clarke-Wright (25% of pop)
    num_cw_variants = max(2, pop_size // 4)
    for _ in range(num_cw_variants):
        t = mutate_tour(cw_tour, rng)
        if rng.random() < 0.5:
            t = mutate_tour(t, rng)
        ind = eval_tour(t, apply_ls=False)
        population.append(ind)

    # Fill remaining with random permutations
    base_customers = list(range(1, n + 1))
    while len(population) < pop_size:
        t = list(base_customers)
        rng.shuffle(t)
        population.append(eval_tour(t, apply_ls=False))

    population.sort(key=lambda ind: ind["fitness"])

    best = None
    for ind in population:
        if ind["feasible"]:
            best = ind
            break
    if best is None:
        best = population[0]

    convergence = []
    if record_convergence and best["feasible"]:
        convergence.append((time.perf_counter() - start_time, float(best["cost"])))

    gen = 0
    while True:
        elapsed = time.perf_counter() - start_time
        if max_generations is not None:
            if gen >= max_generations:
                break
        elif elapsed >= time_limit:
            break

        gen += 1
        next_pop = population[:elitism]
        next_fits = {round(ind["fitness"], 4) for ind in next_pop}

        attempts = 0
        max_attempts = pop_size * 4

        while len(next_pop) < pop_size and attempts < max_attempts:
            attempts += 1
            if max_generations is None and (time.perf_counter() - start_time) >= time_limit:
                break

            # Binary tournament selection
            a1, a2 = rng.sample(population, 2)
            p1 = a1 if a1["fitness"] <= a2["fitness"] else a2
            b1, b2 = rng.sample(population, 2)
            p2 = b1 if b1["fitness"] <= b2["fitness"] else b2

            if rng.random() < crossover_rate and n >= 2:
                child_tour = order_crossover(p1["tour"], p2["tour"], rng)
            else:
                child_tour = list(p1["tour"])

            if rng.random() < mutation_rate:
                child_tour = mutate_tour(child_tour, rng)

            do_ls = use_memetic and (rng.random() < ls_prob)
            child = eval_tour(child_tour, apply_ls=do_ls)

            # Reject duplicate fitness to preserve diversity (allow if attempts get high)
            f_key = round(child["fitness"], 4)
            if f_key in next_fits and attempts < pop_size * 2:
                continue

            next_fits.add(f_key)
            next_pop.append(child)

            if child["feasible"] and (not best["feasible"] or child["cost"] < best["cost"]):
                best = child
                if record_convergence:
                    convergence.append((time.perf_counter() - start_time, float(best["cost"])))

        # If time ran out mid-generation, top up from previous population
        if len(next_pop) < pop_size:
            for ind in population:
                if len(next_pop) >= pop_size:
                    break
                next_pop.append(ind)

        next_pop.sort(key=lambda ind: ind["fitness"])
        population = next_pop

        if population[0]["feasible"] and (not best["feasible"] or population[0]["cost"] < best["cost"]):
            best = population[0]
            if record_convergence:
                convergence.append((time.perf_counter() - start_time, float(best["cost"])))

    total_time = time.perf_counter() - start_time
    if record_convergence and best["feasible"]:
        convergence.append((total_time, float(best["cost"])))

    return {
        "routes": [list(r) for r in best["routes"]],
        "cost": best["cost"],
        "feasible": best["feasible"],
        "runtime": total_time,
        "generations": gen,
        "convergence": convergence,
    }
