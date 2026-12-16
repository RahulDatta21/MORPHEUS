"""Correctness tests on the real Bengaluru drive graph."""
import json
import math

import networkx as nx
import pytest

from src.benchmark import generate_od_pairs
from src.road_network import PROJECT_ROOT
from src.routes import astar, dijkstra, haversine, shortest

TOL_M = 1e-6


@pytest.fixture(scope="module")
def pairs200(G):
    return generate_od_pairs(G, 200, 0, seed=12345)


@pytest.fixture(scope="module")
def dijkstra200(G, pairs200):
    return [dijkstra(G, s, t) for s, t in pairs200]


@pytest.fixture(scope="module")
def astar200(G, pairs200):
    return [astar(G, s, t) for s, t in pairs200]


def test_graph_is_strongly_connected_simple_digraph(G):
    assert isinstance(G, nx.DiGraph) and not G.is_multigraph()
    assert nx.is_strongly_connected(G)
    for _, _, d in G.edges(data=True):
        assert d["length"] > 0 and d["travel_time"] > 0 and d["speed_kph"] > 0


def test_own_dijkstra_matches_networkx_50_pairs(G):
    pairs = generate_od_pairs(G, 50, 0, seed=777)
    worst = 0.0
    for s, t in pairs:
        ref = nx.dijkstra_path_length(G, s, t, weight="length")
        mine = dijkstra(G, s, t).distance_m
        worst = max(worst, abs(mine - ref))
        assert mine == pytest.approx(ref, abs=TOL_M), (s, t, mine, ref)
    print(f"\n[dijkstra vs networkx] 50 pairs, max |diff| = {worst:.3e} m")


def test_astar_equals_dijkstra_200_pairs(dijkstra200, astar200):
    diffs = [abs(a.distance_m - d.distance_m) for a, d in zip(astar200, dijkstra200)]
    bad = [(i, x) for i, x in enumerate(diffs) if x > TOL_M]
    print(f"\n[astar vs dijkstra] 200 pairs, max |diff| = {max(diffs):.3e} m, "
          f"pairs > {TOL_M} m: {len(bad)}")
    assert not bad


def test_heuristic_admissible_200_pairs(G, pairs200, dijkstra200):
    """h(s, t) <= true shortest distance d(s, t); also check every edge on each path."""
    slacks, violations = [], []
    for (s, t), r in zip(pairs200, dijkstra200):
        slack = r.distance_m - haversine(G, s, t)
        slacks.append(slack)
        if slack < -TOL_M:
            offending = [(u, v, G[u][v]["length"], haversine(G, u, v)) for u, v in r.edges
                         if G[u][v]["length"] < haversine(G, u, v) - TOL_M]
            violations.append({"origin": s, "destination": t, "slack_m": slack,
                               "edges": offending})
    # Consistency over EVERY edge in the graph: length(u, v) >= h(u, v)
    edge_slack = min(((d["length"] - haversine(G, u, v)), u, v) for u, v, d in G.edges(data=True))
    report = {"pairs": len(pairs200), "min_pair_slack_m": min(slacks),
              "pair_violations": violations,
              "min_edge_slack_m": edge_slack[0], "min_edge_slack_edge": [edge_slack[1], edge_slack[2]]}
    (PROJECT_ROOT / "results").mkdir(exist_ok=True)
    (PROJECT_ROOT / "results" / "admissibility_report.json").write_text(json.dumps(report, indent=2))
    print(f"\n[admissibility] 200 pairs: min slack d(s,t) - h(s,t) = {min(slacks):.6f} m, "
          f"violations = {len(violations)}")
    print(f"[consistency] all {G.number_of_edges()} edges: min length - h = {edge_slack[0]:.3e} m "
          f"on edge {edge_slack[1]} -> {edge_slack[2]}")
    assert not violations
    assert edge_slack[0] >= -TOL_M


def test_route_edges_consecutive_and_directed(G, pairs200, astar200):
    for (s, t), r in zip(pairs200, astar200):
        assert r.path[0] == s and r.path[-1] == t
        assert len(r.edges) == len(r.path) - 1
        assert len(set(r.path)) == len(r.path), "path revisits a node"
        for i, (u, v) in enumerate(r.edges):
            assert (u, v) == (r.path[i], r.path[i + 1])
            assert G.has_edge(u, v), f"edge {u}->{v} not in graph in this direction"
            if i:
                assert r.edges[i - 1][1] == u


def test_totals_recomputed_from_edges_match(G, astar200, dijkstra200):
    for r in astar200 + dijkstra200:
        dist = math.fsum(G.edges[u, v]["length"] for u, v in r.edges)
        tt = math.fsum(G.edges[u, v]["travel_time"] for u, v in r.edges)
        assert r.distance_m == pytest.approx(dist, abs=TOL_M)
        assert r.time_s == pytest.approx(tt, abs=TOL_M)
        assert r.search_cost == pytest.approx(dist, abs=TOL_M)  # cost tracked inside search


def test_shortest_is_astar_on_length(G, pairs200):
    for s, t in pairs200[:20]:
        a, r = astar(G, s, t), shortest(G, s, t)
        assert r.path == a.path and r.distance_m == a.distance_m and r.weight == "length"


def test_astar_travel_time_matches_dijkstra(G):
    for s, t in generate_od_pairs(G, 20, 2000, seed=99):
        a = astar(G, s, t, weight="travel_time")
        d = dijkstra(G, s, t, weight="travel_time")
        assert a.time_s == pytest.approx(d.time_s, abs=TOL_M)


def test_identical_and_unreachable_on_real_graph(G):
    n = next(iter(G.nodes))
    r = shortest(G, n, n)
    assert r.path == [n] and r.distance_m == 0.0
    ghost = -1
    nd = G.nodes[n]
    G.add_node(ghost, lat=nd["lat"], lon=nd["lon"], x=nd["x"], y=nd["y"])
    try:
        r = shortest(G, n, ghost)
        assert not r.found and math.isinf(r.distance_m)
        assert r.nodes_expanded == G.number_of_nodes() - 1  # whole SCC searched, no crash
    finally:
        G.remove_node(ghost)


def test_same_seed_same_pairs(G):
    a = generate_od_pairs(G, 200, 2000, seed=42)
    b = generate_od_pairs(G, 200, 2000, seed=42)
    c = generate_od_pairs(G, 200, 2000, seed=43)
    assert a == b
    assert a != c
    assert all(haversine(G, s, t) >= 2000 for s, t in a)
