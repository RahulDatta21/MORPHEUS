"""Hand-built DiGraph with a known answer, including a one-way edge that forces a detour.

Layout (~111 m between neighbours, at the equator):

        B(0,1) ---- C(1,1)
          |           |
        A(0,0) <--- D(1,0)        D -> A is ONE-WAY (no A -> D)
                                  E: isolated node (unreachable)

All other edges are two-way. Edge length = exact haversine between endpoints.
A -> D must detour A -> B -> C -> D (3 units); D -> A uses the one-way edge (1 unit).
"""
import math

import networkx as nx
import pytest

from src.routes import RouteResult, astar, dijkstra, haversine, path_totals, shortest

STEP = 0.001  # degrees ~ 111 m


@pytest.fixture
def toy():
    G = nx.DiGraph()
    coords = {"A": (0, 0), "B": (0, 1), "C": (1, 1), "D": (1, 0), "E": (5, 5)}
    for n, (x, y) in coords.items():
        G.add_node(n, lat=y * STEP, lon=x * STEP)
    two_way = [("A", "B"), ("B", "C"), ("C", "D")]
    one_way = [("D", "A")]
    edges = two_way + [(v, u) for u, v in two_way] + one_way
    for u, v in edges:
        G.add_edge(u, v, length=0.0, travel_time=0.0)
    for u, v in edges:
        L = haversine(G, u, v)
        G[u][v]["length"] = L
        G[u][v]["travel_time"] = L / 10.0  # 36 km/h
    return G


@pytest.mark.parametrize("algo", [dijkstra, astar])
def test_one_way_forces_detour(toy, algo):
    r = algo(toy, "A", "D")
    assert r.path == ["A", "B", "C", "D"]
    assert r.edges == [("A", "B"), ("B", "C"), ("C", "D")]
    unit = haversine(toy, "A", "B")
    assert r.distance_m == pytest.approx(3 * unit, rel=1e-9)
    assert r.time_s == pytest.approx(3 * unit / 10.0, rel=1e-9)


@pytest.mark.parametrize("algo", [dijkstra, astar])
def test_one_way_used_in_allowed_direction(toy, algo):
    r = algo(toy, "D", "A")
    assert r.path == ["D", "A"]
    assert r.distance_m == pytest.approx(haversine(toy, "D", "A"), rel=1e-9)


def test_toy_matches_networkx(toy):
    for s in "ABCD":
        for t in "ABCD":
            ref = nx.dijkstra_path_length(toy, s, t, weight="length")
            assert dijkstra(toy, s, t).distance_m == pytest.approx(ref, abs=1e-9)
            assert astar(toy, s, t).distance_m == pytest.approx(ref, abs=1e-9)


@pytest.mark.parametrize("algo", [dijkstra, astar, shortest])
def test_unreachable_returns_empty_result(toy, algo):
    r = algo(toy, "A", "E")
    assert isinstance(r, RouteResult)
    assert not r.found and r.path == [] and r.edges == []
    assert math.isinf(r.distance_m) and math.isinf(r.time_s)
    assert r.nodes_expanded == 4  # explored A, B, C, D then gave up


@pytest.mark.parametrize("algo", [dijkstra, astar, shortest])
def test_identical_origin_destination(toy, algo):
    r = algo(toy, "B", "B")
    assert r.found and r.path == ["B"] and r.edges == []
    assert r.distance_m == 0.0 and r.time_s == 0.0 and r.nodes_expanded == 1


def test_missing_node_raises_clear_error(toy):
    with pytest.raises(nx.NodeNotFound):
        shortest(toy, "A", "Z")


def test_path_totals_rejects_wrong_direction(toy):
    with pytest.raises(KeyError):
        path_totals(toy, ["A", "D"])  # A -> D does not exist (one-way)
