"""
Tabu Search for CVRP operating directly on route-based solutions (Task 5).
Moves implemented: Relocate, Swap, 2-opt (intra-route), and 2-opt* (inter-route tail exchange).
Uses O(1) delta evaluation by default, with an option (use_delta=False) to benchmark
full O(n) re-evaluation for Task 6 complexity comparison.
"""

import math
import random
import time

from .clarke_wright import clarke_wright_savings
from .solution import route_load, solution_cost


def _total_overload(loads, cap):
    return sum(max(0, ld - cap) for ld in loads)


def _fleet_excess(routes, k_max):
    active = sum(1 for r in routes if r)
    return max(0, active - k_max)


def run_tabu_search(
    inst,
    time_limit=15.0,
    seed=42,
    tenure_min=10,
    tenure_max=20,
    init_penalty=10.0,
    max_iterations=None,
    use_delta=True,
    record_convergence=False,
):
    """
    Runs route-based Tabu Search starting from Clarke-Wright Savings.
    Capacity violations are allowed during search with adaptive penalty lambda * overload.
    """
    rng = random.Random(seed)
    start_time = time.perf_counter()

    dist = inst.dist
    demands = inst.demands
    cap = inst.capacity
    k_max = inst.num_vehicles

    # Initial solution from Clarke-Wright Savings
    routes, cur_dist = clarke_wright_savings(inst)
    routes = [list(r) for r in routes if r]
    # Add one empty route slot if below K so Relocate can open a route when helpful
    if len(routes) < k_max:
        routes.append([])

    loads = [route_load(inst, r) for r in routes]
    cur_overload = _total_overload(loads, cap)
    cur_fleet_ex = _fleet_excess(routes, k_max)

    lam = float(init_penalty)
    fleet_pen = 5000.0

    best_feas_routes = None
    best_feas_cost = math.inf
    if cur_overload == 0 and cur_fleet_ex == 0:
        best_feas_routes = [list(r) for r in routes if r]
        best_feas_cost = cur_dist

    convergence = []
    if record_convergence and best_feas_cost < math.inf:
        convergence.append((time.perf_counter() - start_time, float(best_feas_cost)))

    # Tabu list maps (customer_id, route_idx) -> iteration number until which move is tabu
    tabu_until = {}
    stagnation = 0
    stagnation_limit = max(120, inst.n * 3)

    iteration = 0
    while True:
        elapsed = time.perf_counter() - start_time
        if max_iterations is not None:
            if iteration >= max_iterations:
                break
        elif elapsed >= time_limit:
            break

        iteration += 1
        num_r = len(routes)

        # Precompute prefix loads for O(1) 2-opt* load updates
        prefix_loads = []
        for r in routes:
            pl = [0] * (len(r) + 1)
            acc = 0
            for idx, c in enumerate(r):
                acc += demands[c]
                pl[idx + 1] = acc
            prefix_loads.append(pl)

        best_move = None
        best_move_score = math.inf
        best_move_new_dist = math.inf
        best_move_new_ov = 0
        best_move_new_fx = 0

        cur_active = sum(1 for r in routes if r)

        def eval_full_override(move_type, params):
            """Slow O(n) full re-evaluation used only when use_delta=False (Task 6 benchmark)."""
            cand_routes = [list(r) for r in routes]
            _apply_move(cand_routes, move_type, params)
            cand_loads = [route_load(inst, r) for r in cand_routes]
            nd = solution_cost(inst, cand_routes)
            nov = _total_overload(cand_loads, cap)
            nfx = _fleet_excess(cand_routes, k_max)
            return nd, nov, nfx

        def consider(move_type, params, new_dist, new_ov, new_fx, tabu_keys):
            nonlocal best_move, best_move_score, best_move_new_dist, best_move_new_ov, best_move_new_fx
            if not use_delta:
                new_dist, new_ov, new_fx = eval_full_override(move_type, params)

            is_feas = (new_ov == 0 and new_fx == 0)
            is_tabu = any(tabu_until.get(tk, 0) >= iteration for tk in tabu_keys)

            # Aspiration criterion: override tabu if it beats overall best feasible cost
            if is_tabu and not (is_feas and new_dist < best_feas_cost - 1e-9):
                return

            score = new_dist + lam * new_ov + fleet_pen * new_fx
            if score < best_move_score - 1e-9:
                best_move_score = score
                best_move = (move_type, params, tabu_keys)
                best_move_new_dist = new_dist
                best_move_new_ov = new_ov
                best_move_new_fx = new_fx

        # ------------------------------------------------------------------
        # Move 1: RELOCATE (move customer u from r1[i] to r2[j])
        # ------------------------------------------------------------------
        for r1 in range(num_r):
            route1 = routes[r1]
            len1 = len(route1)
            if len1 == 0:
                continue
            ov1_old = max(0, loads[r1] - cap)
            for i in range(len1):
                u = route1[i]
                du = demands[u]
                prev1 = 0 if i == 0 else route1[i - 1]
                next1 = 0 if i == len1 - 1 else route1[i + 1]
                rem_delta = dist[prev1][next1] - dist[prev1][u] - dist[u][next1]
                new_load1 = loads[r1] - du
                ov1_new = max(0, new_load1 - cap)
                r1_becomes_empty = (len1 == 1)

                for r2 in range(num_r):
                    route2 = routes[r2]
                    len2 = len(route2)
                    if r1 == r2:
                        if len1 <= 1:
                            continue
                        # Intra-route relocate: try inserting at each position j != i, i+1
                        for j in range(len1 + 1):
                            if j == i or j == i + 1:
                                continue
                            prev2 = 0 if j == 0 else route2[j - 1]
                            next2 = 0 if j == len1 else route2[j]
                            ins_delta = dist[prev2][u] + dist[u][next2] - dist[prev2][next2]
                            consider(
                                "relocate", (r1, i, r2, j),
                                cur_dist + rem_delta + ins_delta,
                                cur_overload, cur_fleet_ex,
                                [(u, r1)],
                            )
                    else:
                        if r1_becomes_empty and len2 == 0:
                            continue
                        ov2_old = max(0, loads[r2] - cap)
                        ov2_new = max(0, loads[r2] + du - cap)
                        new_ov = cur_overload - ov1_old - ov2_old + ov1_new + ov2_new
                        new_active = cur_active - (1 if r1_becomes_empty else 0) + (1 if len2 == 0 else 0)
                        new_fx = max(0, new_active - k_max)

                        for j in range(len2 + 1):
                            prev2 = 0 if j == 0 else route2[j - 1]
                            next2 = 0 if j == len2 else route2[j]
                            ins_delta = dist[prev2][u] + dist[u][next2] - dist[prev2][next2]
                            consider(
                                "relocate", (r1, i, r2, j),
                                cur_dist + rem_delta + ins_delta,
                                new_ov, new_fx,
                                [(u, r2)],
                            )

        # ------------------------------------------------------------------
        # Move 2: SWAP (exchange u at r1[i] and v at r2[j])
        # ------------------------------------------------------------------
        for r1 in range(num_r):
            route1 = routes[r1]
            len1 = len(route1)
            if len1 == 0:
                continue
            ov1_old = max(0, loads[r1] - cap)
            for r2 in range(r1, num_r):
                route2 = routes[r2]
                len2 = len(route2)
                if len2 == 0:
                    continue
                if r1 == r2:
                    # Intra-route swap
                    for i in range(len1 - 1):
                        u = route1[i]
                        prev1 = 0 if i == 0 else route1[i - 1]
                        next1 = route1[i + 1]
                        for j in range(i + 1, len1):
                            v = route1[j]
                            prev2 = route1[j - 1]
                            next2 = 0 if j == len1 - 1 else route1[j + 1]
                            if j == i + 1:
                                delta = (dist[prev1][v] + dist[u][next2]) - (dist[prev1][u] + dist[v][next2])
                            else:
                                delta = (
                                    (dist[prev1][v] + dist[v][next1] + dist[prev2][u] + dist[u][next2])
                                    - (dist[prev1][u] + dist[u][next1] + dist[prev2][v] + dist[v][next2])
                                )
                            consider(
                                "swap", (r1, i, r2, j),
                                cur_dist + delta,
                                cur_overload, cur_fleet_ex,
                                [(u, r1), (v, r1)],
                            )
                else:
                    # Inter-route swap
                    ov2_old = max(0, loads[r2] - cap)
                    for i in range(len1):
                        u = route1[i]
                        du = demands[u]
                        prev1 = 0 if i == 0 else route1[i - 1]
                        next1 = 0 if i == len1 - 1 else route1[i + 1]
                        old1 = dist[prev1][u] + dist[u][next1]
                        for j in range(len2):
                            v = route2[j]
                            dv = demands[v]
                            prev2 = 0 if j == 0 else route2[j - 1]
                            next2 = 0 if j == len2 - 1 else route2[j + 1]
                            old2 = dist[prev2][v] + dist[v][next2]

                            new1 = dist[prev1][v] + dist[v][next1]
                            new2 = dist[prev2][u] + dist[u][next2]
                            delta = (new1 + new2) - (old1 + old2)

                            ov1_new = max(0, loads[r1] - du + dv - cap)
                            ov2_new = max(0, loads[r2] - dv + du - cap)
                            new_ov = cur_overload - ov1_old - ov2_old + ov1_new + ov2_new
                            consider(
                                "swap", (r1, i, r2, j),
                                cur_dist + delta,
                                new_ov, cur_fleet_ex,
                                [(u, r2), (v, r1)],
                            )

        # ------------------------------------------------------------------
        # Move 3: 2-OPT (intra-route segment reversal route[i..j])
        # ------------------------------------------------------------------
        for r1 in range(num_r):
            route1 = routes[r1]
            len1 = len(route1)
            if len1 < 3:
                continue
            for i in range(len1 - 1):
                a = 0 if i == 0 else route1[i - 1]
                b = route1[i]
                for j in range(i + 1, len1):
                    c = route1[j]
                    d_node = 0 if j == len1 - 1 else route1[j + 1]
                    delta = (dist[a][c] + dist[b][d_node]) - (dist[a][b] + dist[c][d_node])
                    consider(
                        "2opt", (r1, i, j),
                        cur_dist + delta,
                        cur_overload, cur_fleet_ex,
                        [(b, r1), (c, r1)],
                    )

        # ------------------------------------------------------------------
        # Move 4: 2-OPT* (inter-route tail exchange between r1[i:] and r2[j:])
        # ------------------------------------------------------------------
        for r1 in range(num_r - 1):
            route1 = routes[r1]
            len1 = len(route1)
            if len1 == 0:
                continue
            pl1 = prefix_loads[r1]
            ov1_old = max(0, loads[r1] - cap)
            for r2 in range(r1 + 1, num_r):
                route2 = routes[r2]
                len2 = len(route2)
                if len2 == 0:
                    continue
                pl2 = prefix_loads[r2]
                ov2_old = max(0, loads[r2] - cap)

                for i in range(len1 + 1):
                    u1 = 0 if i == 0 else route1[i - 1]
                    v1 = 0 if i == len1 else route1[i]
                    head1_load = pl1[i]
                    tail1_load = loads[r1] - head1_load
                    for j in range(len2 + 1):
                        # Skip trivial moves (swapping both full routes or both empty tails)
                        if (i == 0 and j == 0) or (i == len1 and j == len2):
                            continue
                        u2 = 0 if j == 0 else route2[j - 1]
                        v2 = 0 if j == len2 else route2[j]
                        head2_load = pl2[j]
                        tail2_load = loads[r2] - head2_load

                        delta = (dist[u1][v2] + dist[u2][v1]) - (dist[u1][v1] + dist[u2][v2])
                        new_load1 = head1_load + tail2_load
                        new_load2 = head2_load + tail1_load
                        ov1_new = max(0, new_load1 - cap)
                        ov2_new = max(0, new_load2 - cap)
                        new_ov = cur_overload - ov1_old - ov2_old + ov1_new + ov2_new

                        new_len1 = i + (len2 - j)
                        new_len2 = j + (len1 - i)
                        new_active = cur_active - (1 if new_len1 == 0 else 0) - (1 if new_len2 == 0 else 0)
                        new_fx = max(0, new_active - k_max)

                        t_keys = []
                        if v1 != 0:
                            t_keys.append((v1, r2))
                        if v2 != 0:
                            t_keys.append((v2, r1))
                        consider(
                            "2opt_star", (r1, i, r2, j),
                            cur_dist + delta,
                            new_ov, new_fx,
                            t_keys,
                        )

        if best_move is None:
            break

        move_type, params, _ = best_move
        # Record reverse attributes in tabu list before applying the move
        tenure = rng.randint(tenure_min, tenure_max)
        _record_tabu(routes, move_type, params, tabu_until, iteration + tenure)

        _apply_move(routes, move_type, params)

        # Clean up extra empty routes while keeping at most 1 empty slot if < K
        routes = [r for r in routes if r]
        if len(routes) < k_max:
            routes.append([])

        loads = [route_load(inst, r) for r in routes]
        cur_dist = solution_cost(inst, routes)
        cur_overload = _total_overload(loads, cap)
        cur_fleet_ex = _fleet_excess(routes, k_max)

        # Update adaptive overload penalty lambda
        if cur_overload > 0:
            lam = min(lam * 1.15, 1000.0)
        else:
            lam = max(lam / 1.15, 1.0)

        if cur_overload == 0 and cur_fleet_ex == 0 and cur_dist < best_feas_cost - 1e-9:
            best_feas_cost = cur_dist
            best_feas_routes = [list(r) for r in routes if r]
            stagnation = 0
            if record_convergence:
                convergence.append((time.perf_counter() - start_time, float(best_feas_cost)))
        else:
            stagnation += 1

        # Mild perturbation kick if stuck in a local optimum for too long
        if stagnation >= stagnation_limit and max_iterations is None:
            stagnation = 0
            non_empty = [idx for idx, r in enumerate(routes) if len(r) >= 1]
            if len(non_empty) >= 2:
                for _ in range(3):
                    ra, rb = rng.sample(non_empty, 2)
                    if routes[ra] and routes[rb]:
                        ia = rng.randrange(len(routes[ra]))
                        ib = rng.randrange(len(routes[rb]))
                        routes[ra][ia], routes[rb][ib] = routes[rb][ib], routes[ra][ia]
                loads = [route_load(inst, r) for r in routes]
                cur_dist = solution_cost(inst, routes)
                cur_overload = _total_overload(loads, cap)
                cur_fleet_ex = _fleet_excess(routes, k_max)
                tabu_until.clear()

    total_time = time.perf_counter() - start_time
    if record_convergence and best_feas_cost < math.inf:
        convergence.append((total_time, float(best_feas_cost)))

    if best_feas_routes is None:
        best_feas_routes = [list(r) for r in routes if r]
        best_feas_cost = cur_dist
        feasible = False
    else:
        feasible = True

    if inst.round_distances and best_feas_cost < math.inf:
        best_feas_cost = int(round(best_feas_cost))

    return {
        "routes": best_feas_routes,
        "cost": best_feas_cost,
        "feasible": feasible,
        "runtime": total_time,
        "iterations": iteration,
        "convergence": convergence,
    }


def _record_tabu(routes, move_type, params, tabu_until, expire_iter):
    if move_type == "relocate":
        r1, i, r2, _ = params
        u = routes[r1][i]
        # Forbid moving u right back to r1
        tabu_until[(u, r1)] = expire_iter
    elif move_type == "swap":
        r1, i, r2, j = params
        u = routes[r1][i]
        v = routes[r2][j]
        tabu_until[(u, r1)] = expire_iter
        tabu_until[(v, r2)] = expire_iter
    elif move_type == "2opt":
        r1, i, j = params
        tabu_until[(routes[r1][i], r1)] = expire_iter
        tabu_until[(routes[r1][j], r1)] = expire_iter
    elif move_type == "2opt_star":
        r1, i, r2, j = params
        if i < len(routes[r1]):
            tabu_until[(routes[r1][i], r1)] = expire_iter
        if j < len(routes[r2]):
            tabu_until[(routes[r2][j], r2)] = expire_iter


def _apply_move(routes, move_type, params):
    if move_type == "relocate":
        r1, i, r2, j = params
        u = routes[r1].pop(i)
        if r1 == r2 and j > i:
            j -= 1
        routes[r2].insert(j, u)
    elif move_type == "swap":
        r1, i, r2, j = params
        routes[r1][i], routes[r2][j] = routes[r2][j], routes[r1][i]
    elif move_type == "2opt":
        r1, i, j = params
        routes[r1][i:j + 1] = reversed(routes[r1][i:j + 1])
    elif move_type == "2opt_star":
        r1, i, r2, j = params
        tail1 = routes[r1][i:]
        tail2 = routes[r2][j:]
        routes[r1] = routes[r1][:i] + tail2
        routes[r2] = routes[r2][:j] + tail1
