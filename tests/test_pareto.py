"""Route 4 (NSGA-II Pareto routes) on hand-built graphs where the true Pareto front is known
by brute force (every simple path enumerated)."""
import math

import networkx as nx
import numpy as np
import pytest

from src import pareto as P
from src.routes import haversine

STEP = 0.002  # degrees ~ 222 m


@pytest.fixture
def grid():
    """4 x 4 two-way grid. Roads differ in speed, pollution and hazards, so the four objectives
    conflict: the fast roads are polluted, the clean roads have potholes."""
    G = nx.DiGraph()
    n = 4
    for i in range(n):
        for j in range(n):
            G.add_node((i, j), lat=i * STEP, lon=j * STEP)
    rng = np.random.default_rng(7)
    for i in range(n):
        for j in range(n):
            for di, dj in ((0, 1), (1, 0)):
                a, b = (i, j), (i + di, j + dj)
                if b not in G:
                    continue
                L = haversine(G, a, b)
                speed = float(rng.choice([5.0, 10.0, 20.0]))           # m/s
                air = float(rng.uniform(0, 1.5)) * L                    # green_cost - length
                risk = float(rng.choice([0, 0, 0, 1000.0]))             # a pothole: 1 km
                for u, v in ((a, b), (b, a)):
                    G.add_edge(u, v, length=L, travel_time=L / speed, green_cost=L + air,
                               safe_cost=L + risk)
    return G


def brute_front(G, s, t):
    paths = list(nx.all_simple_paths(G, s, t))
    F = np.array([[sum(P.edge_objectives(G[u][v])[k] for u, v in zip(p[:-1], p[1:]))
                   for k in range(4)] for p in paths])
    front = P.fast_non_dominated_sort(F)[0]
    return paths, F, front


def test_non_dominated_sort_and_crowding():
    F = np.array([[1, 5], [2, 3], [4, 1], [3, 4], [5, 5]], dtype=float)
    fronts = P.fast_non_dominated_sort(F)
    assert sorted(fronts[0]) == [0, 1, 2]
    assert fronts[1] == [3] and fronts[2] == [4]
    cd = P.crowding_distance(F[[0, 1, 2]])
    assert math.isinf(cd[0]) and math.isinf(cd[2]) and np.isfinite(cd[1])


def test_constrained_domination():
    good, bad = np.array([5.0, 5.0]), np.array([1.0, 1.0])
    assert P.dominates(good, bad, 0.0, 2.0)          # feasible beats infeasible
    assert not P.dominates(bad, good, 2.0, 0.0)
    assert P.dominates(good, bad, 1.0, 2.0)          # smaller violation wins


def test_remove_loops():
    assert P.remove_loops([1, 2, 3, 2, 4]) == [1, 2, 4]
    assert P.remove_loops([1, 2, 3, 4, 1, 5]) == [1, 5]
    assert P.remove_loops([1, 2, 3]) == [1, 2, 3]


def test_operators_keep_paths_valid(grid):
    s, t = (0, 0), (3, 3)
    C = P.build_corridor(grid, s, t, detour=10, margin_m=5000)
    rng = np.random.default_rng(0)
    paths = list(nx.all_simple_paths(grid, s, t))
    scale = np.ones(4)
    for _ in range(200):
        a, b = (paths[int(i)] for i in rng.integers(len(paths), size=2))
        for c in P.crossover(a, b, rng):
            assert P.is_valid(C, c)
        assert P.is_valid(C, P.mutate(C, a, rng, scale))


def test_corridor_astar_is_optimal(grid):
    s, t = (0, 0), (3, 3)
    C = P.build_corridor(grid, s, t, detour=10, margin_m=5000)
    for w in [(1, 0, 0, 0), (0.2, 1, 0, 0), (1, 0, 1, 0), (1, 0, 0, 1), (0.3, 0.5, 2, 1)]:
        p = P.corridor_astar(C, s, t, w)
        cost = float(np.dot(P.evaluate(C, p), w))
        for k, (u, v, d) in enumerate(grid.edges(data=True)):
            d["_w"] = float(np.dot(P.edge_objectives(d), w))
        best = nx.dijkstra_path_length(grid, s, t, weight="_w")
        assert cost == pytest.approx(best, rel=1e-9)


def test_nsga2_front_is_pareto_optimal_and_finds_most_of_it(grid):
    s, t = (0, 0), (3, 3)
    paths, F, true_front = brute_front(grid, s, t)
    C = P.build_corridor(grid, s, t, detour=10, margin_m=5000)
    seeds = [("Route 1: shortest", P.corridor_astar(C, s, t, (1, 0, 0, 0))),
             ("Route 2: greenest", P.corridor_astar(C, s, t, (1, 0, 1, 0))),
             ("Route 3: safest", P.corridor_astar(C, s, t, (1, 0, 0, 1)))]
    res = P.nsga2(C, seeds, {"population": 20, "generations": 25, "max_detour": 10,
                             "random_seed": 1, "hv_samples": 4000})
    true_F = F[true_front]
    for sol in res.front:
        assert P.is_valid(C, sol.path)
        # no route at all (brute force) dominates a route NSGA-II reports
        assert not any(P.dominates(f, sol.f) for f in F)
    found = sum(any(np.allclose(sol.f, f) for sol in res.front) for f in true_F)
    assert found / len(true_F) >= 0.8, f"found {found} of {len(true_F)} Pareto-optimal routes"
    # Routes 1-3 minimise weighted sums, so they are on the front
    assert all(x["status"] == "on the front" for x in P.seed_status(res))
    # elitist archive: the front only improves
    hv = [h["hypervolume"] for h in res.history]
    assert all(b >= a - 1e-9 for a, b in zip(hv, hv[1:]))
    assert res.hv_front >= res.hv_seeds


def test_recommend_and_representatives():
    F = np.array([[1.0, 10.0, 0, 0], [2.0, 2.0, 0, 0], [10.0, 1.0, 0, 0]])
    assert P.recommend(F) == 1                                   # the balanced compromise
    assert P.recommend(F, {"dist_km": 10, "time_min": 1}) == 0   # distance matters most
    sols = [P.Solution([0, i], f, 0.0, "x") for i, f in enumerate(F)]
    reps = dict(P.representatives(sols, 1))
    assert reps["Recommended"] == 1
    assert reps["Shortest + Cleanest air + Safest"] == 0    # ties on air and risk: best on the rest
    assert reps["Fastest"] == 2


def test_detour_limit_is_a_constraint(grid):
    s, t = (0, 0), (3, 3)
    C = P.build_corridor(grid, s, t, detour=10, margin_m=5000)
    seeds = [("Route 1: shortest", P.corridor_astar(C, s, t, (1, 0, 0, 0)))]
    res = P.nsga2(C, seeds, {"population": 16, "generations": 10, "max_detour": 1.2,
                             "random_seed": 3, "hv_samples": 2000})
    d_min = P.evaluate(C, seeds[0][1])[0]
    assert all(x.f[0] <= 1.2 * d_min + 1e-9 for x in res.front)
