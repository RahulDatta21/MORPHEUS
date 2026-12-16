"""Routing on a directed road graph: own Dijkstra and A* (heapq), plus the stable shortest() API.

Every route function returns a RouteResult. Later milestones (greenest, safest, optimal) must
return the same dataclass so the CLI, maps and benchmarks keep working unchanged.

Graph requirements (satisfied by src.road_network.load_graph):
    * nx.DiGraph (no parallel edges)
    * edge attributes ``length`` (metres) and ``travel_time`` (seconds, inferred)
    * node attributes ``lat`` / ``lon`` in degrees (falls back to ``y`` / ``x``)
"""
from __future__ import annotations

import heapq
import math
import time
import weakref
from dataclasses import dataclass, field
from itertools import count
from typing import Callable, Hashable

import networkx as nx

# Same mean Earth radius OSMnx uses for edge lengths (osmnx.distance.great_circle),
# so the straight-line distance between two nodes can never exceed the edge length
# computed from the same coordinates -> the heuristic is admissible and consistent.
EARTH_RADIUS_M = 6_371_009.0

Node = Hashable


@dataclass
class RouteResult:
    origin: Node
    destination: Node
    path: list = field(default_factory=list)          # node ids, origin ... destination
    edges: list = field(default_factory=list)         # [(u, v), ...] consecutive, directed
    distance_m: float = math.inf
    time_s: float = math.inf                          # INFERRED travel time
    algorithm: str = ""
    weight: str = "length"
    nodes_expanded: int = 0
    runtime_s: float = 0.0
    search_cost: float = math.inf                     # g(t) as computed inside the search


    @property
    def found(self) -> bool:
        return len(self.path) > 0

    @property
    def cost(self) -> float:
        return self.distance_m if self.weight == "length" else self.time_s

    def summary(self) -> str:
        if not self.found:
            return f"{self.algorithm}: no route {self.origin} -> {self.destination}"
        return (f"{self.algorithm}: {self.distance_m / 1000:.3f} km, "
                f"{self.time_s / 60:.1f} min (inferred), {len(self.path)} nodes, "
                f"expanded {self.nodes_expanded}, {self.runtime_s * 1000:.1f} ms")


# --------------------------------------------------------------------------- helpers
def path_totals(G: nx.DiGraph, path: list) -> tuple[float, float]:
    """Recompute (distance_m, time_s) independently by summing edge attributes along path."""
    if not path:
        return math.inf, math.inf
    dist = tt = 0.0
    for u, v in zip(path[:-1], path[1:]):
        d = G[u][v]                     # KeyError if the edge (in this direction) is missing
        dist += d["length"]
        tt += d["travel_time"]
    return dist, tt


_coord_cache: "weakref.WeakKeyDictionary[nx.DiGraph, dict]" = weakref.WeakKeyDictionary()


def _coords(G: nx.DiGraph) -> dict:
    """{node: (lat_rad, lon_rad, cos_lat)}, computed once per graph object."""
    c = _coord_cache.get(G)
    if c is None or len(c) != G.number_of_nodes():
        c = {}
        for n, d in G.nodes(data=True):
            lat = math.radians(float(d.get("lat", d.get("y"))))
            lon = math.radians(float(d.get("lon", d.get("x"))))
            c[n] = (lat, lon, math.cos(lat))
        _coord_cache[G] = c
    return c


def _hav(a: tuple, b: tuple) -> float:
    dlat = b[0] - a[0]
    dlon = b[1] - a[1]
    h = math.sin(dlat / 2) ** 2 + a[2] * b[2] * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(h)))


def haversine(G: nx.DiGraph, a: Node, b: Node) -> float:
    """Great-circle distance in metres between nodes a and b."""
    c = _coords(G)
    return _hav(c[a], c[b])


def _reconstruct(parent: dict, t: Node) -> list:
    path = [t]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    path.reverse()
    return path


def _result(G, s, t, path, algorithm, weight, expanded, t0, search_cost=math.inf) -> RouteResult:
    runtime = time.perf_counter() - t0
    r = RouteResult(origin=s, destination=t, algorithm=algorithm, weight=weight,
                    nodes_expanded=expanded, runtime_s=runtime, search_cost=search_cost)
    if path:
        r.path = path
        r.edges = list(zip(path[:-1], path[1:]))
        r.distance_m, r.time_s = path_totals(G, path)
    return r


def _check_nodes(G, s, t):
    for n in (s, t):
        if n not in G:
            raise nx.NodeNotFound(f"node {n!r} is not in the graph")


# --------------------------------------------------------------------------- Dijkstra
def dijkstra(G: nx.DiGraph, s: Node, t: Node, weight: str = "length") -> RouteResult:
    """Own Dijkstra (binary heap, lazy deletion). nodes_expanded = nodes settled (popped)."""
    _check_nodes(G, s, t)
    t0 = time.perf_counter()
    adj = G._adj
    dist = {s: 0.0}
    parent = {s: None}
    closed = set()
    tie = count()
    heap = [(0.0, next(tie), s)]
    expanded = 0
    while heap:
        d, _, u = heapq.heappop(heap)
        if u in closed:
            continue
        closed.add(u)
        expanded += 1
        if u == t:
            return _result(G, s, t, _reconstruct(parent, t), "dijkstra", weight, expanded, t0, d)
        for v, e in adj[u].items():
            if v in closed:
                continue
            nd = d + e[weight]
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                parent[v] = u
                heapq.heappush(heap, (nd, next(tie), v))
    return _result(G, s, t, [], "dijkstra", weight, expanded, t0)


# --------------------------------------------------------------------------- A*
def _default_heuristic(G: nx.DiGraph, t: Node, weight: str) -> Callable[[Node], float]:
    c = _coords(G)
    ct = c[t]
    if weight == "length":
        return lambda n: _hav(c[n], ct)
    if weight == "travel_time":
        # time >= length / v_max >= straight-line / v_max  -> admissible
        vmax = max(d["length"] / d["travel_time"] for _, _, d in G.edges(data=True) if d["travel_time"] > 0)
        return lambda n: _hav(c[n], ct) / vmax
    return lambda n: 0.0  # unknown weight: fall back to Dijkstra behaviour


def astar(G: nx.DiGraph, s: Node, t: Node, weight: str = "length",
          heuristic: Callable[[Node], float] | None = None) -> RouteResult:
    """Own A* (binary heap). Default heuristic: haversine distance to t (admissible for length).

    With a consistent heuristic each node is settled at most once, so the closed set is safe.
    nodes_expanded = nodes settled (popped from the heap and expanded).
    """
    _check_nodes(G, s, t)
    _coords(G)  # build the coordinate cache outside the timed region
    h_fn = heuristic or _default_heuristic(G, t, weight)
    t0 = time.perf_counter()
    adj = G._adj
    g = {s: 0.0}
    parent = {s: None}
    hcache = {}
    closed = set()
    tie = count()
    heap = [(h_fn(s), next(tie), s)]
    expanded = 0
    while heap:
        _, _, u = heapq.heappop(heap)
        if u in closed:
            continue
        closed.add(u)
        expanded += 1
        if u == t:
            return _result(G, s, t, _reconstruct(parent, t), "astar", weight, expanded, t0, g[t])
        gu = g[u]
        for v, e in adj[u].items():
            if v in closed:
                continue
            ng = gu + e[weight]
            if ng < g.get(v, math.inf):
                g[v] = ng
                parent[v] = u
                hv = hcache.get(v)
                if hv is None:
                    hv = hcache[v] = h_fn(v)
                heapq.heappush(heap, (ng + hv, next(tie), v))
    return _result(G, s, t, [], "astar", weight, expanded, t0)


# --------------------------------------------------------------------------- public API
def shortest(G: nx.DiGraph, s: Node, t: Node) -> RouteResult:
    """SHORTEST route by distance: A* on edge length with the haversine heuristic.

    Stable interface: later milestones add greenest(), safest(), optimal() with the same
    signature and the same RouteResult return type.
    """
    r = astar(G, s, t, weight="length")
    r.algorithm = "shortest(astar,length,haversine)"
    return r
