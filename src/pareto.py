"""Route 4: OPTIMAL routes. Pareto-optimal trade-offs between Routes 1-3, found with NSGA-II.

Routes 1-3 each minimise ONE cost:
    Route 1  shortest   length
    Route 2  greenest   length + pollution / grey-road penalty      (green_cost, src/green.py)
    Route 3  safest     length + pothole / crack / surface penalty  (safe_cost,  src/hazards.py)
A driver usually wants a bit of everything, and those wants conflict: the cleanest-air road may
be long, and the shortest may cross a pothole. Route 4 treats routing as a MULTI-OBJECTIVE
problem and returns every route that cannot be improved in one objective without getting worse
in another (the Pareto front). It then recommends the route closest to the ideal point.

Objectives, all minimised and additive over the edges of a route:
    dist_km   length / 1000                                   (what Route 1 minimises)
    time_min  travel_time / 60   (inferred free-flow, no traffic)
    air_km    (green_cost - length) / 1000  Route 2's penalty: AQI above clean_aqi, grey road,
              P(AQI > 100). km-equivalent, 0 = clean green road
    risk_km   (safe_cost - length) / 1000   Route 3's penalty: expected potholes, cracks and
              speed breakers x metres of detour each is worth, plus unpaved / poor surface
Constraint: dist_km <= max_detour x the shortest route (a 3x longer route is never wanted).

NSGA-II (Deb, Pratap, Agarwal & Meyarivan 2002), adapted to paths on a road graph:
    encoding     a chromosome is a loop-free node path origin -> destination
    population   seeded with the routes Routes 1-3 actually return (shortest, fastest, greenest
                 at every pollution strength, safest at every pothole level), plus routes for
                 random objective weights and routes through random waypoints
    crossover    one-point crossover at a junction both parents pass through
    mutation     re-route a random stretch of the path through a nearby random junction, or
                 with random objective weights (A* on the road corridor)
    repair       cut any loop the operators create, so every child is a valid simple path
    selection    binary tournament on (front rank, crowding distance)
    survival     elitist: parents + children -> fast non-dominated sort (Deb's constrained
                 domination) -> fill the next generation front by front, the last front by
                 crowding distance (keeps the front spread out)
The search runs on a corridor around the trip (an ellipse with the origin and destination as
foci) so each A* call is small; the corridor always contains the seed routes.

Every Route 1-3 answer minimises a non-negative weighted sum of these objectives, so it is
Pareto-optimal itself: the front contains them (or routes that match them), plus the
compromises between them that no single-cost planner returns.
"""
from __future__ import annotations

import heapq
import math
import time
import weakref
from dataclasses import dataclass, field
from itertools import count

import networkx as nx
import numpy as np

from src.routes import EARTH_RADIUS_M, RouteResult, astar, path_totals, shortest

OBJECTIVES = ("dist_km", "time_min", "air_km", "risk_km")
OBJ_LABEL = {"dist_km": "distance", "time_min": "travel time",
             "air_km": "air-pollution exposure", "risk_km": "road-hazard risk"}
OBJ_SHORT = {"dist_km": "Shortest", "time_min": "Fastest", "air_km": "Cleanest air",
             "risk_km": "Safest"}

DEFAULTS = {"population": 40, "generations": 30, "crossover_prob": 0.9, "mutation_prob": 0.4,
            "max_detour": 1.5, "corridor_detour": 1.5, "corridor_margin_m": 1500,
            "random_seed": 42, "preference": {k: 1.0 for k in OBJECTIVES}, "hv_samples": 20000}


def settings(cfg: dict | None) -> dict:
    """config.yaml `optimal:` section over the defaults."""
    s = {**DEFAULTS, **((cfg or {}).get("optimal") or {})}
    s["preference"] = {**DEFAULTS["preference"], **(s.get("preference") or {})}
    return s


# --------------------------------------------------------------------------- the road corridor
_node_arrays: "weakref.WeakKeyDictionary[nx.DiGraph, tuple]" = weakref.WeakKeyDictionary()


def _obj_array(items) -> np.ndarray:
    """1-D object array of node ids (np.array would split tuple ids into columns)."""
    items = list(items)
    a = np.empty(len(items), dtype=object)
    for i, x in enumerate(items):
        a[i] = x
    return a


def _arrays(G: nx.DiGraph):
    """(nodes, lat_rad, lon_rad) as numpy arrays, built once per graph."""
    a = _node_arrays.get(G)
    if a is None or len(a[0]) != G.number_of_nodes():
        nodes = _obj_array(G.nodes)
        lat = np.radians([float(G.nodes[n].get("lat", G.nodes[n].get("y"))) for n in nodes])
        lon = np.radians([float(G.nodes[n].get("lon", G.nodes[n].get("x"))) for n in nodes])
        a = _node_arrays[G] = (nodes, lat, lon)
    return a


def _hav_np(lat1, lon1, lat2, lon2):
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.minimum(1.0, h)))


@dataclass
class Corridor:
    """The road network around one trip, as plain dicts (fast to search in pure Python).

    adj[u][v] = (dist_km, time_min, air_km, risk_km) of the directed road u -> v."""
    s: object
    t: object
    adj: dict
    nodes: np.ndarray            # node ids, aligned with lat / lon
    lat: np.ndarray              # radians
    lon: np.ndarray
    vmax: float                  # fastest road in the corridor, km per minute (A* heuristic)
    has_air: bool
    has_risk: bool
    index: dict = field(default_factory=dict)   # node -> position in nodes

    def coord(self, n):
        i = self.index[n]
        return self.lat[i], self.lon[i]


def edge_objectives(d: dict) -> tuple[float, float, float, float]:
    L = float(d["length"])
    return (L / 1000.0, float(d["travel_time"]) / 60.0,
            max(float(d.get("green_cost", L)) - L, 0.0) / 1000.0,
            max(float(d.get("safe_cost", L)) - L, 0.0) / 1000.0)


def build_corridor(G: nx.DiGraph, s, t, seed_paths=(), detour: float = 1.5,
                   margin_m: float = 1500.0) -> Corridor:
    """Junctions n with  hav(s, n) + hav(n, t) <= detour * hav(s, t) + margin  (an ellipse with
    the origin and destination as foci), plus every junction of the seed routes."""
    nodes, lat, lon = _arrays(G)
    i_s = G.nodes[s]
    i_t = G.nodes[t]
    ls, os_ = math.radians(float(i_s["lat"])), math.radians(float(i_s["lon"]))
    lt, ot = math.radians(float(i_t["lat"])), math.radians(float(i_t["lon"]))
    D = float(_hav_np(ls, os_, lt, ot))
    keep = (_hav_np(ls, os_, lat, lon) + _hav_np(lat, lon, lt, ot)) <= detour * D + margin_m
    keep_set = set(nodes[keep].tolist())
    for p in seed_paths:
        keep_set.update(p)
    keep_set.update((s, t))
    adj, vmax = {}, 1e-9
    has_air = has_risk = False
    gadj = G._adj
    for u in keep_set:
        row = {}
        for v, d in gadj[u].items():
            if v in keep_set:
                o = edge_objectives(d)
                row[v] = o
                if o[1] > 0:
                    vmax = max(vmax, o[0] / o[1])
                has_air = has_air or o[2] > 0
                has_risk = has_risk or o[3] > 0
        adj[u] = row
    order = list(keep_set)
    pos = {n: i for i, n in enumerate(order)}
    sel = np.array([G.nodes[n].get("lat", G.nodes[n].get("y")) for n in order], dtype=float)
    sel_lon = np.array([G.nodes[n].get("lon", G.nodes[n].get("x")) for n in order], dtype=float)
    return Corridor(s, t, adj, _obj_array(order), np.radians(sel), np.radians(sel_lon),
                    vmax, has_air, has_risk, pos)


def corridor_astar(C: Corridor, a, b, w) -> list | None:
    """A* from a to b in the corridor on the scalar cost w . (dist, time, air, risk).

    Heuristic: straight-line km x (w_dist + w_time / vmax). Road length >= straight line and
    time >= length / vmax, and air, risk >= 0, so it never overestimates: A* is optimal."""
    if a == b:
        return [a]
    wd, wt, wa, wr = w
    hk = wd + wt / C.vmax
    lat_b, lon_b = C.coord(b)
    cb = math.cos(lat_b)
    idx, LAT, LON = C.index, C.lat, C.lon

    def h(n):
        i = idx[n]
        la, lo = LAT[i], LON[i]
        x = math.sin((lat_b - la) / 2) ** 2 + math.cos(la) * cb * math.sin((lon_b - lo) / 2) ** 2
        return 2 * EARTH_RADIUS_M / 1000.0 * math.asin(min(1.0, math.sqrt(x))) * hk

    adj = C.adj
    g = {a: 0.0}
    parent = {a: None}
    closed = set()
    tie = count()
    heap = [(h(a), next(tie), a)]
    while heap:
        _, _, u = heapq.heappop(heap)
        if u in closed:
            continue
        if u == b:
            path = [b]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            return path[::-1]
        closed.add(u)
        gu = g[u]
        for v, o in adj[u].items():
            if v in closed:
                continue
            ng = gu + wd * o[0] + wt * o[1] + wa * o[2] + wr * o[3]
            if ng < g.get(v, math.inf):
                g[v] = ng
                parent[v] = u
                heapq.heappush(heap, (ng + h(v), next(tie), v))
    return None


# --------------------------------------------------------------------------- chromosomes
def remove_loops(path: list) -> list:
    """Repair: when a node appears twice, cut the cycle between the two visits."""
    out, pos = [], {}
    for n in path:
        k = pos.get(n)
        if k is not None:
            for m in out[k + 1:]:
                del pos[m]
            del out[k + 1:]
        else:
            pos[n] = len(out)
            out.append(n)
    return out


def evaluate(C: Corridor, path: list) -> np.ndarray:
    f = np.zeros(4)
    adj = C.adj
    for u, v in zip(path[:-1], path[1:]):
        f += adj[u][v]
    return f


def is_valid(C: Corridor, path: list) -> bool:
    return (bool(path) and path[0] == C.s and path[-1] == C.t and len(set(path)) == len(path)
            and all(v in C.adj.get(u, ()) for u, v in zip(path[:-1], path[1:])))


def crossover(p1: list, p2: list, rng: np.random.Generator) -> tuple[list, list]:
    """One-point crossover at a junction both routes pass through: the head of one route joins
    the tail of the other there. No common junction: the parents are returned unchanged."""
    common = set(p1[1:-1]).intersection(p2[1:-1])
    if not common:
        return p1, p2
    c = sorted(common, key=str)[int(rng.integers(len(common)))]
    i, j = p1.index(c), p2.index(c)
    return remove_loops(p1[:i] + p2[j:]), remove_loops(p2[:j] + p1[i:])


def random_weights(rng: np.random.Generator, scale: np.ndarray, min_dist: float = 0.05) -> tuple:
    """Random point on the weight simplex, divided by each objective's typical size so that
    'equal weight' means 'equal importance'. A small share always goes to distance, so that the
    A* heuristic stays informative and routes stay drivable."""
    lam = rng.dirichlet(np.ones(4))
    lam[0] = max(lam[0], min_dist)
    lam /= lam.sum()
    return tuple(float(x) for x in lam / scale)


def mutate(C: Corridor, p: list, rng: np.random.Generator, scale: np.ndarray) -> list:
    """Re-route a random stretch p[i] -> p[j] of the route, either
       (a) through a random junction near the middle of the stretch (explores new roads), or
       (b) by A* with random objective weights (pulls towards another part of the front)."""
    n = len(p)
    if n < 3:
        return p
    span = int(rng.integers(2, max(3, n // 2) + 1))
    i = int(rng.integers(0, n - span)) if n - span > 0 else 0
    j = min(n - 1, i + span)
    a, b = p[i], p[j]
    if rng.random() < 0.5:
        la, oa = C.coord(a)
        lb, ob = C.coord(b)
        mid_lat, mid_lon = (la + lb) / 2, (oa + ob) / 2
        seg = float(_hav_np(la, oa, lb, ob))
        radius = max(300.0, 0.6 * seg)
        d = _hav_np(mid_lat, mid_lon, C.lat, C.lon)
        cand = np.flatnonzero(d <= radius)
        if len(cand) == 0:
            return p
        w = C.nodes[int(cand[int(rng.integers(len(cand)))])]
        dist_only = (1.0, 0.0, 0.0, 0.0)
        p1 = corridor_astar(C, a, w, dist_only)
        p2 = corridor_astar(C, w, b, dist_only) if p1 else None
        if not p1 or not p2:
            return p
        new = p1 + p2[1:]
    else:
        new = corridor_astar(C, a, b, random_weights(rng, scale))
        if not new:
            return p
    return remove_loops(p[:i] + new + p[j + 1:])


# --------------------------------------------------------------------------- NSGA-II core
def dominates(fa, fb, va: float = 0.0, vb: float = 0.0) -> bool:
    """Deb's constrained domination: a feasible solution beats an infeasible one; of two
    infeasible ones the smaller violation wins; two feasible ones compare by Pareto dominance
    (no worse in every objective, strictly better in at least one)."""
    if va > 0 or vb > 0:
        return va < vb
    return bool(np.all(fa <= fb + 1e-12) and np.any(fa < fb - 1e-12))


def fast_non_dominated_sort(F: np.ndarray, V: np.ndarray | None = None) -> list[list[int]]:
    """Fronts of indices: front 0 is non-dominated, front 1 is dominated only by front 0, ..."""
    n = len(F)
    V = np.zeros(n) if V is None else V
    S = [[] for _ in range(n)]
    dom_count = np.zeros(n, dtype=int)
    fronts = [[]]
    for p in range(n):
        for q in range(p + 1, n):
            if dominates(F[p], F[q], V[p], V[q]):
                S[p].append(q)
                dom_count[q] += 1
            elif dominates(F[q], F[p], V[q], V[p]):
                S[q].append(p)
                dom_count[p] += 1
    fronts[0] = [p for p in range(n) if dom_count[p] == 0]
    k = 0
    while fronts[k]:
        nxt = []
        for p in fronts[k]:
            for q in S[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    nxt.append(q)
        k += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(F: np.ndarray) -> np.ndarray:
    """Per solution of one front: sum over objectives of the normalised gap between its two
    neighbours. Boundary solutions get infinity, so the extremes are always kept."""
    n, m = F.shape
    cd = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for k in range(m):
        order = np.argsort(F[:, k], kind="stable")
        lo, hi = F[order[0], k], F[order[-1], k]
        cd[order[0]] = cd[order[-1]] = np.inf
        if hi - lo <= 1e-12:
            continue
        cd[order[1:-1]] += (F[order[2:], k] - F[order[:-2], k]) / (hi - lo)
    return cd


def hypervolume_mc(F: np.ndarray, ref: np.ndarray, lo: np.ndarray, samples: int,
                   rng: np.random.Generator) -> float:
    """Share of the box [lo, ref] dominated by the points F (Monte Carlo; 4 objectives make the
    exact computation awkward). Larger = a better and wider front."""
    if len(F) == 0:
        return 0.0
    span = np.where(ref - lo > 1e-12, ref - lo, 1.0)
    X = lo + rng.random((samples, F.shape[1])) * span
    dom = np.zeros(samples, dtype=bool)
    for f in F:
        dom |= np.all(X >= f, axis=1)
    return float(dom.mean())


@dataclass
class Solution:
    path: list
    f: np.ndarray
    violation: float
    origin: str               # "Route 1: shortest", "random weights", "crossover", ...


@dataclass
class ParetoResult:
    front: list                     # list[Solution], sorted by distance
    recommended: int                # index into front
    representatives: list           # [(label, index into front)]
    seeds: list                     # [(label, Solution)]
    history: list                   # per generation: front size, hypervolume
    hv_seeds: float                 # hypervolume of the Route 1-3 routes alone
    hv_front: float                 # hypervolume of the final NSGA-II front
    evaluations: int
    runtime_s: float
    corridor_nodes: int
    settings: dict


class Archive:
    """External Pareto archive: keeps every feasible route no other evaluated route dominates.

    NSGA-II's population is capped at N; once more than N routes are non-dominated, crowding
    distance has to drop some, and a dropped route can be better than what survives in one
    objective. The archive keeps them all, so the reported front (and its hypervolume) can only
    improve from one generation to the next."""

    def __init__(self):
        self.sols: list[Solution] = []
        self.F = np.zeros((0, len(OBJECTIVES)))

    def add(self, sol: Solution) -> bool:
        f = sol.f
        if len(self.sols):
            A = self.F
            if np.any(np.all(A <= f + 1e-12, axis=1) & np.any(A < f - 1e-12, axis=1)):
                return False                                    # dominated: not on the front
            if np.any(np.all(np.abs(A - f) <= 1e-12, axis=1)):
                return False                                    # same objectives as a member
            keep = ~(np.all(f <= A + 1e-12, axis=1) & np.any(f < A - 1e-12, axis=1))
            self.sols = [x for x, k in zip(self.sols, keep) if k]
            A = A[keep]
            self.F = np.vstack([A, f])
        else:
            self.F = f[None, :].copy()
        self.sols.append(sol)
        return True


def _select_next(pop: list, N: int) -> tuple[list, np.ndarray, np.ndarray]:
    F = np.array([x.f for x in pop])
    V = np.array([x.violation for x in pop])
    fronts = fast_non_dominated_sort(F, V)
    rank = np.zeros(len(pop), dtype=int)
    crowd = np.zeros(len(pop))
    chosen = []
    for r, fr in enumerate(fronts):
        cd = crowding_distance(F[fr])
        for i, c in zip(fr, cd):
            rank[i], crowd[i] = r, c
        if len(chosen) + len(fr) <= N:
            chosen += fr
        else:
            order = np.argsort(-cd, kind="stable")
            chosen += [fr[k] for k in order[:N - len(chosen)]]
            break
    return [pop[i] for i in chosen], rank[chosen], crowd[chosen]


def _tournament(rng, rank, crowd) -> int:
    a, b = (int(x) for x in rng.integers(0, len(rank), 2))
    if rank[a] != rank[b]:
        return a if rank[a] < rank[b] else b
    return a if crowd[a] >= crowd[b] else b


def nsga2(C: Corridor, seeds: list[tuple[str, list]], opts: dict | None = None,
          log=None) -> ParetoResult:
    """Run NSGA-II on corridor C. seeds: [(label, path)] from Routes 1-3 (first one = shortest)."""
    o = settings({"optimal": opts or {}})
    rng = np.random.default_rng(int(o["random_seed"]))
    N, n_gen = int(o["population"]), int(o["generations"])
    t0 = time.perf_counter()
    cache: dict[tuple, np.ndarray] = {}
    archive = Archive()     # every non-dominated feasible route met so far (the reported front)

    def make(path, origin) -> Solution | None:
        if not path or not is_valid(C, path):
            return None
        key = tuple(path)
        new = key not in cache
        if new:
            cache[key] = evaluate(C, path)
        f = cache[key]
        sol = Solution(list(path), f, max(0.0, f[0] - limit), origin)
        if new and sol.violation == 0:
            archive.add(sol)
        return sol

    seed_sol = []
    d_min = min(evaluate(C, p)[0] for _, p in seeds if p)
    limit = float(o["max_detour"]) * d_min
    for label, p in seeds:
        s = make(p, label)
        if s is not None:
            seed_sol.append((label, s))
    # typical size of each objective (for random weights and normalising)
    Fs = np.array([s.f for _, s in seed_sol])
    scale = np.maximum(Fs.max(axis=0), 1e-3)

    # ---- initial population: Routes 1-3, then random-weight and random-waypoint routes
    pop, seen = [], set()

    def add(sol):
        if sol is not None and tuple(sol.path) not in seen:
            seen.add(tuple(sol.path))
            pop.append(sol)

    for _, s in seed_sol:
        add(s)
    tries = 0
    while len(pop) < N and tries < 4 * N:
        tries += 1
        if tries % 2:
            add(make(corridor_astar(C, C.s, C.t, random_weights(rng, scale)), "random weights"))
        else:
            add(make(remove_loops(mutate(C, pop[int(rng.integers(len(pop)))].path, rng, scale)),
                     "random waypoint"))

    # ---- reference box for the hypervolume, fixed from the start so generations compare:
    # from the best value of each objective in the initial population to 10 % of its range
    # beyond the worst (a box sized by the values themselves would be mostly empty: the air
    # penalty is ~25 on every route of a 10 km trip and differs by ~1 between them)
    F0 = np.array([x.f for x in pop if x.violation == 0] or [x.f for x in pop])
    lo = F0.min(axis=0)
    ref = F0.max(axis=0) + 0.1 * (F0.max(axis=0) - lo) + 1e-6
    hv_samples = int(o["hv_samples"])

    def front_of(sols):
        F = np.array([x.f for x in sols])
        V = np.array([x.violation for x in sols])
        return [sols[i] for i in fast_non_dominated_sort(F, V)[0] if sols[i].violation == 0]

    seed_front = front_of([s for _, s in seed_sol])
    hv_seeds = hypervolume_mc(np.array([x.f for x in seed_front]), ref, lo, hv_samples,
                              np.random.default_rng(12345))

    pop, rank, crowd = _select_next(pop, N)
    history = []
    pc, pm = float(o["crossover_prob"]), float(o["mutation_prob"])
    for gen in range(1, n_gen + 1):
        children, attempts = [], 0
        while len(children) < N and attempts < 10 * N:
            attempts += 1
            a = pop[_tournament(rng, rank, crowd)]
            b = pop[_tournament(rng, rank, crowd)]
            if rng.random() < pc:
                ca, cb = crossover(a.path, b.path, rng)
                how = "crossover"
            else:
                ca, cb, how = a.path, b.path, "copy"
            for c in (ca, cb):
                h = how
                if rng.random() < pm or (h == "copy"):
                    c = mutate(C, c, rng, scale)
                    h = "mutation" if h == "copy" else "crossover+mutation"
                sol = make(c, h)
                if sol is not None:
                    children.append(sol)
        merged, keys = [], set()
        for x in pop + children:                       # duplicates would crowd the front
            k = tuple(x.path)
            if k not in keys:
                keys.add(k)
                merged.append(x)
        pop, rank, crowd = _select_next(merged, N)
        hv = hypervolume_mc(archive.F, ref, lo, hv_samples, np.random.default_rng(12345))
        history.append({"generation": gen, "front_size": len(archive.sols),
                        "population_front": int((rank == 0).sum()), "hypervolume": round(hv, 4),
                        "evaluations": len(cache)})
        if log:
            log(f"  gen {gen:3d}: {len(archive.sols):3d} routes on the Pareto front, hypervolume "
                f"{hv:.3f}, {len(cache)} routes evaluated")
    front = sorted(archive.sols, key=lambda x: tuple(x.f))
    hv_front = history[-1]["hypervolume"] if history else hv_seeds
    rec = recommend(np.array([x.f for x in front]), o["preference"])
    return ParetoResult(front=front, recommended=rec, representatives=representatives(front, rec),
                        seeds=seed_sol, history=history, hv_seeds=round(hv_seeds, 4),
                        hv_front=hv_front, evaluations=len(cache),
                        runtime_s=time.perf_counter() - t0, corridor_nodes=len(C.adj), settings=o)


# --------------------------------------------------------------------------- choosing one route
def recommend(F: np.ndarray, preference: dict | None = None) -> int:
    """The front's compromise route: scale each objective to 0 (best on the front) .. 1 (worst
    on the front), then take the route closest (weighted Euclidean) to the ideal point (0,0,0,0),
    i.e. the route that gives up the least, in total, against the best possible on each goal."""
    if len(F) == 1:
        return 0
    pref = preference or {}
    w = np.array([float(pref.get(k, 1.0)) for k in OBJECTIVES])
    lo, hi = F.min(axis=0), F.max(axis=0)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    Z = (F - lo) / span
    return int(np.argmin(np.sqrt(((w * Z) ** 2).sum(axis=1))))


def representatives(front: list, rec: int) -> list[tuple[str, int]]:
    """The recommended route and the best route on the front for each objective (merged when
    one route is best at several)."""
    F = np.array([x.f for x in front])
    picks: dict[int, list[str]] = {rec: ["Recommended"]}
    for k, name in enumerate(OBJECTIVES):
        best = np.flatnonzero(np.isclose(F[:, k], F[:, k].min(), rtol=1e-9, atol=1e-9))
        i = int(min(best, key=lambda j: tuple(F[j])))   # ties: the one best on the rest
        picks.setdefault(i, []).append(OBJ_SHORT[name])
    out = [(" + ".join(v) if v[0] != "Recommended" else
            "Recommended" + (f" (also {', '.join(v[1:]).lower()})" if v[1:] else ""), i)
           for i, v in picks.items()]
    out.sort(key=lambda x: (x[1] != rec, x[1]))
    return out


# --------------------------------------------------------------------------- whole pipeline
def seed_routes(G: nx.DiGraph, s, t, green_attrs=("green_cost",),
                safe_attrs=("safe_cost",)) -> list[tuple[str, RouteResult]]:
    """The routes Routes 1-3 return for this trip, on the full graph: the starting population."""
    from src.green import greenest
    from src.hazards import safest
    out = [("Route 1: shortest", shortest(G, s, t)),
           ("fastest", astar(G, s, t, weight="travel_time"))]
    e = next(iter(G.edges(data=True)))[2]
    for a in green_attrs:
        if a in e:
            lvl = a.replace("green_cost", "").strip("_") or "balanced"
            out.append((f"Route 2: greenest ({lvl})", greenest(G, s, t, weight=a)))
    for a in safe_attrs:
        if a in e:
            lvl = a.replace("safe_cost", "").strip("_") or "normal"
            out.append((f"Route 3: safest ({lvl})", safest(G, s, t, cost=a)))
    return [(k, r) for k, r in out if r.found]


def optimal_routes(G: nx.DiGraph, s, t, opts: dict | None = None, green_attrs=("green_cost",),
                   safe_attrs=("safe_cost",), log=None) -> ParetoResult:
    """Route 4 end to end: seeds from Routes 1-3, corridor, NSGA-II, recommended route."""
    o = settings({"optimal": opts or {}})
    t0 = time.perf_counter()
    seeds = seed_routes(G, s, t, green_attrs, safe_attrs)
    if not seeds:
        raise nx.NetworkXNoPath(f"no route from {s} to {t}")
    t_seed = time.perf_counter() - t0
    C = build_corridor(G, s, t, [r.path for _, r in seeds], o["corridor_detour"],
                       o["corridor_margin_m"])
    if log:
        log(f"  {len(seeds)} seed routes from Routes 1-3 ({t_seed:.1f} s); corridor "
            f"{len(C.adj):,} junctions; air data {'yes' if C.has_air else 'NO'}, hazard data "
            f"{'yes' if C.has_risk else 'none on these roads'}")
    res = nsga2(C, [(k, r.path) for k, r in seeds], o, log=log)
    res.runtime_s = time.perf_counter() - t0
    return res


def to_route(G: nx.DiGraph, sol: Solution, name: str = "optimal") -> RouteResult:
    """A front member as the RouteResult every other route returns (maps, directions...)."""
    p = sol.path
    r = RouteResult(origin=p[0], destination=p[-1], path=list(p), edges=list(zip(p[:-1], p[1:])),
                    algorithm=f"optimal(nsga2,{name})", weight="pareto")
    r.distance_m, r.time_s = path_totals(G, p)
    r.search_cost = float(sol.f.sum())
    return r


def objectives_dict(f) -> dict:
    return {k: round(float(v), 4) for k, v in zip(OBJECTIVES, f)}


def describe(G: nx.DiGraph, sol: Solution) -> dict:
    """What a driver gets on a front route: distance, time, mean AQI, green share, hazards."""
    from src.green import route_features
    from src.hazards import route_safety
    r = to_route(G, sol)
    out = {**objectives_dict(sol.f)}
    e = G[r.edges[0][0]][r.edges[0][1]] if r.edges else {}
    if "aqi_pred" in e:
        gf = route_features(G, r)
        out.update(mean_aqi=gf["mean_aqi"], max_aqi=gf["max_aqi"], green_share=gf["green_share"],
                   over_km=gf["over_km"])
    if "hz_pothole" in e:
        sf = route_safety(G, r)
        out.update(pothole=sf["pothole"], crack=sf["crack"], speed_breaker=sf["speed_breaker"],
                   unpaved_km=sf["unpaved_km"], photo_coverage=sf["photo_coverage"])
    return out


def seed_status(res: ParetoResult) -> list[dict]:
    """For each Route 1-3 seed: is it on the final front (or has a front route with exactly the
    same four costs), or is it dominated, and by which front route?"""
    out = []
    keys = {tuple(x.path): i for i, x in enumerate(res.front)}
    for label, s in res.seeds:
        i = keys.get(tuple(s.path))
        if i is None:
            i = next((k for k, x in enumerate(res.front) if np.allclose(x.f, s.f, atol=1e-9)), None)
        if i is not None:
            st = "on the front"
        else:
            i = next((k for k, x in enumerate(res.front) if dominates(x.f, s.f, x.violation,
                                                                     s.violation)), None)
            st = "dominated" if i is not None else ("over the detour limit" if s.violation > 0
                                                    else "on the front")
        out.append({"route": label, "status": st, "front_index": i, **objectives_dict(s.f)})
    return out


# --------------------------------------------------------------------------- graph with every cost
def prepare_city_graph(cfg: dict, log=print):
    """Bengaluru Urban graph with ALL the costs Route 4 trades off, the same way the web app
    builds them: hazard layer (Route 3, every pothole level) and air quality / green cover from
    the same models as Route 2 (scripts/build_city_green_edges.py; learned weights and road
    flags from the feedback loop). Returns (G, hazard points, info)."""
    import pandas as pd

    from src import air_quality as aq
    from src import feedback as fb
    from src import hazards as hz
    from src import ml_model as ml
    from src.city_graph import load_city_graph
    from src.green import add_cost_variant, attach_green_attributes
    from src.road_network import PROJECT_ROOT

    t0 = time.perf_counter()
    G = load_city_graph(cfg)
    pts = hz.apply_layer(G, cfg)
    safe_attrs = ["safe_cost"]
    for name, pen in (cfg["safety"].get("pothole_avoidance") or {}).items():
        if name != "normal":
            hz.add_safety_variant(G, f"safe_cost_{name}", pen, cfg["safety"]["surface_penalty"])
            safe_attrs.append(f"safe_cost_{name}")
    log(f"Bengaluru Urban graph: {G.number_of_nodes():,} junctions, {G.number_of_edges():,} roads, "
        f"hazard layer applied ({time.perf_counter() - t0:.0f} s)")
    path = PROJECT_ROOT / cfg["green"].get("edges_city_out", "data/processed/green_edges_city.csv.gz")
    green_attrs, info = [], {"aq_model": None}
    if path.exists():
        edges = pd.read_csv(path)
        lur = aq.load_model(PROJECT_ROOT / cfg["green"]["model_out"])
        ml_path = PROJECT_ROOT / "data/processed/ml_aq_model.joblib"
        aqi = p_over = None
        name = "land-use regression"
        if ml_path.exists():
            bundle = ml.load_bundle(ml_path)
            aqi, p_over = ml.predict_places(bundle, edges,
                                            ml.period_day_features(aq.load_daily(cfg), None))
            name = f"ML: {bundle['regressor_name']} (AQI) + {bundle['classifier_name']} (class)"
        weights, source = fb.current_weights(cfg)
        info = attach_green_attributes(G, cfg, lur, edges, weights=weights,
                                       edge_flags=fb.edge_flag_scores(cfg), aqi=aqi, p_over=p_over)
        info["aq_model"], info["weights_source"] = name, source
        G.graph["aq_model"] = name
        green_attrs.append("green_cost")
        for k, p in (cfg["green"].get("strength_presets") or {}).items():
            if k != "balanced":
                add_cost_variant(G, f"green_cost_{k}", p, p.get("clean_aqi", cfg["green"].get("clean_aqi", 0)))
                green_attrs.append(f"green_cost_{k}")
        log(f"air quality on {len(edges):,} roads ({name}; weights {weights}, {source}) "
            f"({time.perf_counter() - t0:.0f} s)")
    else:
        log(f"WARNING: {path.name} missing (scripts/build_city_green_edges.py): "
            "air-pollution objective is 0 everywhere")
    info.update(green_attrs=green_attrs, safe_attrs=safe_attrs)
    return G, pts, info
