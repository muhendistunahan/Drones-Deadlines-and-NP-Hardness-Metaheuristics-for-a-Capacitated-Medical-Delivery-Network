"""
Clarke-Wright parallel savings algorithm (Task 3 constructive baseline).
Time complexity: O(n^2 log n) due to computing and sorting n(n-1)/2 savings pairs.
"""

from .solution import solution_cost


def clarke_wright_savings(inst):
    n = inst.n
    dist = inst.dist
    demands = inst.demands
    cap = inst.capacity

    # Start with one route per customer: 0 -> i -> 0
    routes = {i: [i] for i in range(1, n + 1)}
    loads = {i: demands[i] for i in range(1, n + 1)}
    # Track which route each customer currently belongs to
    route_of = {i: i for i in range(1, n + 1)}

    # Compute all pairwise savings s(i, j) = d(0, i) + d(0, j) - d(i, j)
    savings = []
    for i in range(1, n + 1):
        d0i = dist[0][i]
        for j in range(i + 1, n + 1):
            s = d0i + dist[0][j] - dist[i][j]
            if s > 0:
                savings.append((s, i, j))

    # Sort descending by saving: O(n^2 log n)
    savings.sort(key=lambda x: x[0], reverse=True)

    for _, i, j in savings:
        ri = route_of[i]
        rj = route_of[j]
        if ri == rj:
            continue

        route_i = routes[ri]
        route_j = routes[rj]

        # Only merge if i and j are endpoints (first or last) of their routes
        i_is_start = (route_i[0] == i)
        i_is_end = (route_i[-1] == i)
        j_is_start = (route_j[0] == j)
        j_is_end = (route_j[-1] == j)

        if not ((i_is_start or i_is_end) and (j_is_start or j_is_end)):
            continue

        if loads[ri] + loads[rj] > cap:
            continue

        # Orient routes so that i is at the end of route_i and j is at the start of route_j
        if i_is_start and not i_is_end:
            route_i.reverse()
        if j_is_end and not j_is_start:
            route_j.reverse()

        merged = route_i + route_j
        routes[ri] = merged
        loads[ri] += loads[rj]
        for c in route_j:
            route_of[c] = ri
        del routes[rj]
        del loads[rj]

    result_routes = list(routes.values())
    cost = solution_cost(inst, result_routes)
    return result_routes, cost
