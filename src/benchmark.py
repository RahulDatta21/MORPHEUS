"""Benchmark own A* vs own Dijkstra, with networkx.dijkstra_path as an independent oracle."""
from __future__ import annotations

import random
import time

import networkx as nx
import numpy as np
import pandas as pd

from src.routes import astar, dijkstra, haversine, path_totals


def generate_od_pairs(G: nx.DiGraph, n_pairs: int, min_straight_line_m: float,
                      seed: int) -> list[tuple]:
    """Seeded random (origin, destination) node pairs at least min_straight_line_m apart."""
    rng = random.Random(seed)
    nodes = sorted(G.nodes)             # sorted -> independent of graph insertion order
    pairs, tries = [], 0
    while len(pairs) < n_pairs:
        tries += 1
        if tries > 1000 * n_pairs:
            raise RuntimeError("could not find enough OD pairs; lower min_straight_line_m")
        s, t = rng.choice(nodes), rng.choice(nodes)
        if s != t and haversine(G, s, t) >= min_straight_line_m:
            pairs.append((s, t))
    return pairs


def run_benchmark(G: nx.DiGraph, pairs: list[tuple], weight: str = "length",
                  tol: float = 1e-6, progress: bool = True) -> pd.DataFrame:
    rows = []
    for i, (s, t) in enumerate(pairs):
        a = astar(G, s, t, weight=weight)
        d = dijkstra(G, s, t, weight=weight)
        t0 = time.perf_counter()
        nx_path = nx.dijkstra_path(G, s, t, weight=weight)
        nx_rt = time.perf_counter() - t0
        nx_dist, nx_time = path_totals(G, nx_path)
        nx_cost = nx_dist if weight == "length" else nx_time
        rows.append({
            "pair": i, "origin": s, "destination": t,
            "straight_line_m": haversine(G, s, t),
            "astar_cost": a.cost, "dijkstra_cost": d.cost, "nx_cost": nx_cost,
            "astar_distance_m": a.distance_m, "astar_time_s": a.time_s,
            "astar_runtime_s": a.runtime_s, "dijkstra_runtime_s": d.runtime_s,
            "nx_runtime_s": nx_rt,
            "astar_nodes_expanded": a.nodes_expanded,
            "dijkstra_nodes_expanded": d.nodes_expanded,
            "astar_path_nodes": len(a.path),
            "cost_diff_astar_dijkstra": abs(a.cost - d.cost),
            "cost_diff_dijkstra_nx": abs(d.cost - nx_cost),
        })
        if progress and (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(pairs)} pairs done", flush=True)
    df = pd.DataFrame(rows)
    df["costs_differ"] = (df["cost_diff_astar_dijkstra"] > tol) | (df["cost_diff_dijkstra_nx"] > tol)
    return df


def summarize(df: pd.DataFrame) -> dict:
    def q(col, p):
        return float(np.percentile(df[col], p))
    s = {"n_pairs": len(df)}
    for alg in ("astar", "dijkstra", "nx"):
        s[f"{alg}_runtime_ms_median"] = 1000 * q(f"{alg}_runtime_s", 50)
        s[f"{alg}_runtime_ms_p95"] = 1000 * q(f"{alg}_runtime_s", 95)
    for alg in ("astar", "dijkstra"):
        s[f"{alg}_expanded_median"] = q(f"{alg}_nodes_expanded", 50)
        s[f"{alg}_expanded_p95"] = q(f"{alg}_nodes_expanded", 95)
    s["speedup_median_of_per_pair_ratios"] = float(np.median(df.dijkstra_runtime_s / df.astar_runtime_s))
    s["speedup_ratio_of_medians"] = s["dijkstra_runtime_ms_median"] / s["astar_runtime_ms_median"]
    s["expansion_reduction_median_ratio"] = float(
        np.median(df.dijkstra_nodes_expanded / df.astar_nodes_expanded))
    s["pairs_costs_differ"] = int(df["costs_differ"].sum())
    s["max_cost_diff_astar_dijkstra_m"] = float(df.cost_diff_astar_dijkstra.max())
    s["max_cost_diff_dijkstra_nx_m"] = float(df.cost_diff_dijkstra_nx.max())
    return s
