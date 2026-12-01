"""
Exact CVRP solver for tiny instances (n <= 12) using Held-Karp subset DP
followed by set-partitioning DP into at most K routes.
Used to compute exact ground-truth optima for Task 2(c).
"""

import math


def solve_exact_cvrp(inst):
    n = inst.n
    cap = inst.capacity
    k_max = inst.num_vehicles
    dist = inst.dist
    demands = inst.demands
    full_mask = (1 << n) - 1

    # Step 1: Held-Karp DP to find the shortest single route for every
    # capacity-feasible non-empty subset of customers.
    # dp_tsp[mask][last] = min distance starting at depot 0, visiting subset 'mask', ending at 'last'
    INF = math.inf
    subset_load = [0] * (1 << n)
    for mask in range(1, 1 << n):
        lsb = mask & -mask
        bit = lsb.bit_length() - 1
        subset_load[mask] = subset_load[mask ^ lsb] + demands[bit + 1]

    best_route_cost = [INF] * (1 << n)
    best_route_nodes = [None] * (1 << n)

    dp_tsp = {}
    parent_tsp = {}

    for i in range(n):
        m = 1 << i
        if subset_load[m] <= cap:
            dp_tsp[(m, i)] = dist[0][i + 1]
            parent_tsp[(m, i)] = -1

    for mask in range(1, 1 << n):
        if subset_load[mask] > cap:
            continue
        for last in range(n):
            if not (mask & (1 << last)):
                continue
            cur = dp_tsp.get((mask, last), INF)
            if cur == INF:
                continue
            # Closing this route back to depot 0
            closed = cur + dist[last + 1][0]
            if closed < best_route_cost[mask]:
                best_route_cost[mask] = closed
                # Reconstruct path
                path = []
                cm, cl = mask, last
                while cl != -1:
                    path.append(cl + 1)
                    pl = parent_tsp[(cm, cl)]
                    cm ^= (1 << cl)
                    cl = pl
                path.reverse()
                best_route_nodes[mask] = path

            # Extend subset by one unvisited customer
            rem = full_mask ^ mask
            while rem:
                lsb = rem & -rem
                nxt = lsb.bit_length() - 1
                rem ^= lsb
                nmask = mask | lsb
                if subset_load[nmask] <= cap:
                    ncost = cur + dist[last + 1][nxt + 1]
                    if ncost < dp_tsp.get((nmask, nxt), INF):
                        dp_tsp[(nmask, nxt)] = ncost
                        parent_tsp[(nmask, nxt)] = last

    # Step 2: Partition full_mask into at most k_max feasible subsets
    # part[r][mask] = min total distance using exactly r routes to cover 'mask'
    part = [[INF] * (1 << n) for _ in range(k_max + 1)]
    choice = [[0] * (1 << n) for _ in range(k_max + 1)]
    part[0][0] = 0

    for r in range(1, k_max + 1):
        for mask in range(1, 1 << n):
            # Force the lowest set bit of mask to belong to the new route to avoid duplicates
            lsb = mask & -mask
            sub = mask
            best = INF
            best_sub = 0
            while sub:
                if (sub & lsb) and best_route_cost[sub] < INF:
                    prev = part[r - 1][mask ^ sub]
                    if prev < INF:
                        cand = prev + best_route_cost[sub]
                        if cand < best:
                            best = cand
                            best_sub = sub
                sub = (sub - 1) & mask
            part[r][mask] = best
            choice[r][mask] = best_sub

    best_r = min(range(1, k_max + 1), key=lambda r: part[r][full_mask])
    opt_cost = part[best_r][full_mask]

    # Reconstruct optimal routes
    routes = []
    cur_mask = full_mask
    r = best_r
    while r > 0 and cur_mask > 0:
        sub = choice[r][cur_mask]
        routes.append(list(best_route_nodes[sub]))
        cur_mask ^= sub
        r -= 1

    if inst.round_distances:
        opt_cost = int(round(opt_cost))
    return routes, opt_cost
