"""GREENEST route: A* on a pollution- and greenery-aware edge cost.

Per edge (from scripts/build_green_model.py -> data/processed/green_edges.csv.gz):
    aqi_pred     estimated AQI near the road for the chosen date/month (src.air_quality model)
    green_local  share of green cover (parks, trees, water...) within 100 m of the road, 0..1

Edge cost (metres-equivalent):
    green_cost = length * (1 + alpha * max(0, aqi_pred - clean_aqi)/100 + beta * (1 - green_local)
                             + gamma * P(aqi_pred > aqi_threshold))

clean_aqi (config green.clean_aqi, default 0): only AQI above it costs extra, so roads that differ
from each other in AQI also differ clearly in cost.

Every factor is >= 1, so green_cost >= length >= straight-line distance and the haversine
heuristic stays admissible: A* returns the optimal route for this cost.

alpha, beta, gamma come from config.yaml (defaults) or, once users have given feedback, from
src.feedback (learned from their route choices).
"""
from __future__ import annotations

import math

import networkx as nx
import numpy as np
import pandas as pd

from src import air_quality as aq
from src.road_network import PROJECT_ROOT
from src.routes import RouteResult, _coords, _hav, astar

FEATURE_KEYS = ("dist_km", "pollution_km", "grey_km", "over_km")


def load_edge_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / cfg["green"]["edges_out"])


def edge_classes(aqi: np.ndarray, green: np.ndarray, cfg: dict) -> np.ndarray:
    """'green' (clean air AND green cover), 'non_green' (AQI over threshold), else 'standard'."""
    thr, gthr = cfg["green"]["aqi_threshold"], cfg["green"]["green_cover_threshold"]
    return np.where(aqi > thr, "non_green", np.where(green >= gthr, "green", "standard"))


def attach_green_attributes(G: nx.DiGraph, cfg: dict, model: dict | None, edges: pd.DataFrame,
                            when: str | None = None, weights: dict | None = None,
                            edge_flags: dict | None = None, aqi: np.ndarray | None = None,
                            p_over: np.ndarray | None = None) -> dict:
    """Write aqi_pred, p_over, green_local, green_class and green_cost onto every edge of G.

    when: 'YYYY-MM-DD', 'YYYY-MM' or None (annual mean city level).
    edge_flags: {(u, v): net score in [-1, 1]} from user reports (+ = greener than mapped).
    aqi, p_over: per-edge predictions aligned with `edges` rows (from the ML model, see
        src.ml_model.predict_places). Without them the land-use regression `model` is used and
        p_over is the hard indicator AQI > threshold.
    """
    w = dict(cfg["green"]["weights"])
    if weights:
        w.update({k: float(weights[k]) for k in ("alpha", "beta", "gamma") if k in weights})
    if aqi is None:
        concs = {p: aq.level_for(model, p, when) * np.exp(edges[f"lr_{p}"].to_numpy())
                 for p in model["pollutants"]}
        aqi = aq.aqi_from(concs)
    aqi = np.asarray(aqi, dtype=float).copy()
    green = edges["green_local"].clip(0, 1).to_numpy().copy()
    clean = float(cfg["green"].get("clean_aqi", 0))
    if edge_flags:
        net = np.array([edge_flags.get((u, v), 0.0) for u, v in zip(edges.u, edges.v)])
        green = np.clip(green + 0.5 * net, 0, 1)        # users saw more / less greenery
        aqi = aqi * (1 - 0.3 * net)                      # and cleaner / dirtier air
        if p_over is not None:
            p_over = np.clip(np.asarray(p_over) * (1 - 0.3 * net), 0, 1)
    # gamma term: probability the road is "Moderate or worse" (classifier) or the hard indicator
    over = (np.asarray(p_over, float) if p_over is not None
            else (aqi > cfg["green"]["aqi_threshold"]).astype(float))
    cls = edge_classes(np.where(over > 0.5, np.inf, np.minimum(aqi, cfg["green"]["aqi_threshold"])),
                       green, cfg)
    pollution = np.maximum(aqi - clean, 0.0) / 100.0
    factor = 1 + w["alpha"] * pollution + w["beta"] * (1 - green) + w["gamma"] * over

    missing = 0
    lookup = {(u, v): i for i, (u, v) in enumerate(zip(edges.u, edges.v))}
    for u, v, d in G.edges(data=True):
        i = lookup.get((u, v))
        if i is None:                                    # edge not in table: neutral, still valid
            missing += 1
            d.update(aqi_pred=float(np.nan), p_over=0.0, green_local=0.0, green_class="standard",
                     green_cost=d["length"] * (1 + w["alpha"] * max(100.0 - clean, 0.0) / 100
                                               + w["beta"]))
            continue
        d["aqi_pred"] = float(aqi[i])
        d["p_over"] = float(over[i])
        d["green_local"] = float(green[i])
        d["green_class"] = str(cls[i])
        d["green_cost"] = d["length"] * float(factor[i])
    G.graph["green_weights"] = w
    G.graph["green_when"] = when or "annual mean"
    G.graph["aqi_threshold"] = float(cfg["green"]["aqi_threshold"])
    G.graph["clean_aqi"] = clean
    return {"weights": w, "when": when or "annual mean", "edges_missing": missing,
            "aqi_mean": float(np.mean(aqi)), "class_share":
            pd.Series(cls).value_counts(normalize=True).round(3).to_dict()}


def add_cost_variant(G: nx.DiGraph, attr: str, weights: dict, clean_aqi: float) -> None:
    """Write another green cost onto every edge, e.g. for a stronger or weaker pollution
    avoidance (config green.strength_presets). Uses the per-edge values attach_green_attributes
    stored (aqi_pred, green_local, p_over; user flags already applied), with the same formula,
    so every factor is >= 1 and the haversine heuristic stays admissible.
    An edge without an estimate (aqi_pred NaN) counts as AQI 100, as in attach_green_attributes."""
    a, b, g = (float(weights[k]) for k in ("alpha", "beta", "gamma"))
    for _, _, d in G.edges(data=True):
        aqi = d.get("aqi_pred", math.nan)
        aqi = 100.0 if not math.isfinite(aqi) else aqi
        d[attr] = d["length"] * (1 + a * max(aqi - clean_aqi, 0.0) / 100
                                 + b * (1 - d.get("green_local", 0.0)) + g * d.get("p_over", 0.0))


def greenest(G: nx.DiGraph, s, t, weight: str = "green_cost") -> RouteResult:
    """GREENEST route: A* on green_cost (or a variant from add_cost_variant) with the haversine
    heuristic (admissible, factor >= 1).

    Call attach_green_attributes(G, ...) first."""
    c = _coords(G)
    ct = c[t]
    r = astar(G, s, t, weight=weight, heuristic=lambda n: _hav(c[n], ct))
    r.algorithm = f"greenest(astar,{weight},haversine)"
    return r


def route_features(G: nx.DiGraph, route: RouteResult) -> dict:
    """Additive route features. With the current weights,
    sum(green_cost)/1000 == dist_km + alpha*pollution_km + beta*grey_km + gamma*over_km."""
    if not route.found:
        return {}
    L = np.array([G[u][v]["length"] for u, v in route.edges])
    aqi = np.array([G[u][v].get("aqi_pred", np.nan) for u, v in route.edges], dtype=float)
    aqi = np.where(np.isnan(aqi), 100.0, aqi)
    green = np.array([G[u][v].get("green_local", 0.0) for u, v in route.edges])
    cls = [G[u][v].get("green_class", "standard") for u, v in route.edges]
    over = np.array([G[u][v].get("p_over", 0.0) for u, v in route.edges], dtype=float)
    w = G.graph.get("green_weights", {})
    clean = G.graph.get("clean_aqi", 0.0)
    km = L.sum() / 1000
    return {
        "dist_km": float(km),
        "pollution_km": float((L * np.maximum(aqi - clean, 0) / 100).sum() / 1000),  # AQI above clean_aqi
        "grey_km": float((L * (1 - green)).sum() / 1000),
        "over_km": float((L * over).sum() / 1000),
        "mean_aqi": float((L * aqi).sum() / L.sum()),
        "max_aqi": float(aqi.max()),
        "green_share": float(L[np.array(cls) == "green"].sum() / L.sum()),
        "non_green_share": float(L[np.array(cls) == "non_green"].sum() / L.sum()),
        "mean_green_cover": float((L * green).sum() / L.sum()),
        "time_min": route.time_s / 60,
        "weights": w,
    }


def nearest_edge(edges: pd.DataFrame, x: float, y: float) -> tuple:
    """(u, v, distance_m) of the edge whose midpoint is closest to projected point (x, y)."""
    d = np.hypot(edges.x.to_numpy() - x, edges.y.to_numpy() - y)
    i = int(np.argmin(d))
    return int(edges.u.iat[i]), int(edges.v.iat[i]), float(d[i])


def detour_ratio(fast: RouteResult, green: RouteResult) -> float:
    return green.distance_m / fast.distance_m if fast.found and fast.distance_m > 0 else math.nan


def prepare_graph(G: nx.DiGraph, cfg: dict, when: str | None = None, model: str = "auto",
                  weights: dict | None = None, edge_flags: dict | None = None) -> dict:
    """Load the air-quality model and write green attributes on G for a period.

    model: 'ml' (data/processed/ml_aq_model.joblib), 'lur' (land-use regression) or 'auto'
    (ml if trained). Returns attach_green_attributes' summary plus 'aq_model'."""
    from src import ml_model as ml
    lur = aq.load_model(PROJECT_ROOT / cfg["green"]["model_out"])
    edges = load_edge_table(cfg)
    ml_path = PROJECT_ROOT / "data/processed/ml_aq_model.joblib"
    use_ml = model == "ml" or (model == "auto" and ml_path.exists())
    aqi = p_over = None
    if use_ml:
        bundle = ml.load_bundle(ml_path)
        aqi, p_over = ml.predict_places(bundle, edges,
                                        ml.period_day_features(aq.load_daily(cfg), when))
        name = f"ML: {bundle['regressor_name']} (AQI) + {bundle['classifier_name']} (class)"
    else:
        name = "land-use regression"
    info = attach_green_attributes(G, cfg, lur, edges, when=when, weights=weights,
                                   edge_flags=edge_flags, aqi=aqi, p_over=p_over)
    G.graph["aq_model"] = name
    return {**info, "aq_model": name}
