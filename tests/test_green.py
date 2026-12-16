"""Tests for the green route: AQI maths, greenest() on a toy graph, the feedback learner, and
(when the built model exists) the real Bengaluru graph."""
import math

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from src import air_quality as aq
from src import feedback as fb
from src.green import attach_green_attributes, greenest, route_features
from src.road_network import PROJECT_ROOT
from src.routes import haversine, shortest

STEP = 0.001


# --------------------------------------------------------------------------- AQI
def test_cpcb_sub_index_breakpoints():
    assert aq.sub_index("pm10", 50) == pytest.approx(50)
    assert aq.sub_index("pm10", 100) == pytest.approx(100)
    assert aq.sub_index("pm10", 250) == pytest.approx(200)
    assert aq.sub_index("pm25", 60) == pytest.approx(100)
    assert aq.sub_index("no2", 80) == pytest.approx(100)
    assert aq.sub_index("pm10", 175) == pytest.approx(150)    # linear inside a band


def test_aqi_is_worst_sub_index():
    a = aq.aqi_from({"pm10": [40, 300], "pm25": [45, 10]})
    assert a[0] == pytest.approx(75)       # PM2.5 45 -> 75 beats PM10 40 -> 40
    assert a[1] == pytest.approx(250)      # PM10 300 -> 250


# --------------------------------------------------------------------------- toy graph
@pytest.fixture
def toy():
    """A -> B -> D is short (2 units) but polluted; A -> C -> D is longer (3 units) and clean.

        B(1,1)                      C sits further out so its path is longer
       /      \\
    A(0,0)    D(2,0)
       \\      /
        C(1,-2)
    """
    G = nx.DiGraph()
    coords = {"A": (0, 0), "B": (1, 1), "C": (1, -2), "D": (2, 0)}
    for i, (n, (x, y)) in enumerate(coords.items()):
        G.add_node(n, lat=y * STEP, lon=x * STEP)
    edges = [("A", "B"), ("B", "D"), ("A", "C"), ("C", "D")]
    for u, v in edges + [(v, u) for u, v in edges]:
        G.add_edge(u, v, length=0.0, travel_time=0.0)
    for u, v in G.edges:
        L = haversine(G, u, v)
        G[u][v].update(length=L, travel_time=L / 10)
    rows = []
    for u, v in G.edges:
        dirty = "B" in (u, v)
        rows.append({"u": u, "v": v, "x": 0.0, "y": 0.0,
                     "green_local": 0.0 if dirty else 0.8,
                     "lr_pm10": math.log(2.5) if dirty else math.log(0.5)})  # PM10 250 vs 50
    model = {"pollutants": {"pm10": {"city_level": {"2026-01-01": 100.0}}}}
    cfg = {"green": {"weights": {"alpha": 1.0, "beta": 0.5, "gamma": 1.0},
                     "aqi_threshold": 100, "green_cover_threshold": 0.2}}
    return G, pd.DataFrame(rows), model, cfg


def test_greenest_avoids_polluted_short_path(toy):
    G, E, model, cfg = toy
    info = attach_green_attributes(G, cfg, model, E)
    assert G["A"]["B"]["aqi_pred"] == pytest.approx(200)
    assert G["A"]["C"]["aqi_pred"] == pytest.approx(50)
    assert G["A"]["B"]["green_class"] == "non_green"
    assert G["A"]["C"]["green_class"] == "green"
    assert info["edges_missing"] == 0
    rs, rg = shortest(G, "A", "D"), greenest(G, "A", "D")
    assert rs.path == ["A", "B", "D"]
    assert rg.path == ["A", "C", "D"]
    assert rg.distance_m > rs.distance_m


def test_zero_weights_make_greenest_equal_shortest(toy):
    G, E, model, cfg = toy
    attach_green_attributes(G, cfg, model, E, weights={"alpha": 0, "beta": 0, "gamma": 0})
    assert greenest(G, "A", "D").path == shortest(G, "A", "D").path


def test_route_cost_decomposes_into_features(toy):
    G, E, model, cfg = toy
    attach_green_attributes(G, cfg, model, E)
    r = greenest(G, "A", "D")
    f = route_features(G, r)
    w = cfg["green"]["weights"]
    expect = f["dist_km"] + w["alpha"] * f["pollution_km"] + w["beta"] * f["grey_km"] + w["gamma"] * f["over_km"]
    assert r.search_cost / 1000 == pytest.approx(expect, rel=1e-9)


def test_clean_aqi_baseline_keeps_decomposition_and_charges_only_excess(toy):
    G, E, model, cfg = toy
    cfg["green"]["clean_aqi"] = 50
    attach_green_attributes(G, cfg, model, E)
    w = cfg["green"]["weights"]
    # AC is AQI 50 = the baseline: no pollution charge, only the grey-cover term (green 0.8)
    assert G["A"]["C"]["green_cost"] == pytest.approx(G["A"]["C"]["length"] * (1 + w["beta"] * 0.2))
    r = greenest(G, "A", "D")
    f = route_features(G, r)
    expect = f["dist_km"] + w["alpha"] * f["pollution_km"] + w["beta"] * f["grey_km"] + w["gamma"] * f["over_km"]
    assert r.search_cost / 1000 == pytest.approx(expect, rel=1e-9)
    assert r.path == ["A", "C", "D"]


def test_greenest_matches_networkx_on_green_cost(toy):
    G, E, model, cfg = toy
    attach_green_attributes(G, cfg, model, E)
    for s in G:
        for t in G:
            if s != t:
                ref = nx.dijkstra_path_length(G, s, t, weight="green_cost")
                assert greenest(G, s, t).search_cost == pytest.approx(ref)


def test_user_flags_shift_edge(toy):
    G, E, model, cfg = toy
    attach_green_attributes(G, cfg, model, E)
    before = G["A"]["B"]["green_cost"]
    attach_green_attributes(G, cfg, model, E, edge_flags={("A", "B"): 0.6})
    assert G["A"]["B"]["green_cost"] < before


# --------------------------------------------------------------------------- feedback learner
def test_preference_fit_recovers_known_weights():
    rng = np.random.default_rng(0)
    true = {"alpha": 2.0, "beta": 0.5, "gamma": 1.0}
    s_true = 3.0
    prefs = []
    for _ in range(3000):
        a = dict(zip(fb.PHI, rng.uniform(0, 3, 4)))
        b = dict(zip(fb.PHI, rng.uniform(0, 3, 4)))
        cost = lambda f: f["dist_km"] + true["alpha"] * f["pollution_km"] + true["beta"] * f["grey_km"] + true["gamma"] * f["over_km"]
        p_a = 1 / (1 + math.exp(-s_true * (cost(b) - cost(a))))
        prefs.append({"a": a, "b": b, "chosen": "a" if rng.random() < p_a else "b"})
    fit = fb.fit_weights(prefs, prior={"alpha": 1.0, "beta": 1.0, "gamma": 1.0}, l2=0.01)
    assert fit["converged"]
    assert fit["alpha"] == pytest.approx(2.0, abs=0.25)
    assert fit["beta"] == pytest.approx(0.5, abs=0.25)
    assert fit["gamma"] == pytest.approx(1.0, abs=0.25)
    assert fit["sharpness"] == pytest.approx(3.0, rel=0.25)


def test_preference_fit_stays_near_prior_with_little_data():
    prefs = [{"a": dict(zip(fb.PHI, [1, 1, 1, 0])), "b": dict(zip(fb.PHI, [1.1, 0.5, 0.5, 0])),
              "chosen": "b"}]
    prior = {"alpha": 1.0, "beta": 0.5, "gamma": 1.0}
    fit = fb.fit_weights(prefs, prior, l2=1.0)
    for k in prior:
        assert abs(fit[k] - prior[k]) < 1.0


def test_edge_flags_are_damped(tmp_path):
    cfg = {"green": {"feedback_dir": str(tmp_path)}}
    fb.record_edge_flag(cfg, 1, 2, "green")
    assert fb.edge_flag_scores(cfg)[(1, 2)] == pytest.approx(1 / 3)
    assert fb.edge_flag_scores(cfg)[(2, 1)] == pytest.approx(1 / 3)
    fb.record_edge_flag(cfg, 1, 2, "polluted")
    fb.record_edge_flag(cfg, 1, 2, "polluted")
    assert fb.edge_flag_scores(cfg)[(1, 2)] == pytest.approx(-1 / 5)


# --------------------------------------------------------------------------- real data
def _need(cfg, *keys):
    for k in keys:
        if not (PROJECT_ROOT / cfg["green"][k]).exists():
            pytest.skip(f"{cfg['green'][k]} missing: run the green build scripts first")


def test_extracted_station_data_reproduces_reported_aqi(cfg):
    _need(cfg, "station_csv")
    d = aq.load_daily(cfg).dropna(subset=["aqi"])
    pols = [p for p in aq.AQI_BREAKPOINTS if p in d.columns]
    subs = np.vstack([aq.sub_index(p, d[p].to_numpy()) for p in pols])
    calc = np.nanmax(subs, axis=0)
    ok = np.abs(calc - d.aqi.to_numpy()) <= 5
    assert ok.mean() > 0.99


def test_greenest_on_real_graph(G, cfg):
    _need(cfg, "model_out", "edges_out")
    from src.green import load_edge_table
    from src.road_network import snap_to_node
    model = aq.load_model(PROJECT_ROOT / cfg["green"]["model_out"])
    info = attach_green_attributes(G, cfg, model, load_edge_table(cfg))
    assert info["edges_missing"] == 0
    p = cfg["od_pairs"]["majestic_to_silk_board"]
    s, _ = snap_to_node(G, p["origin"]["lat"], p["origin"]["lon"])
    t, _ = snap_to_node(G, p["destination"]["lat"], p["destination"]["lon"])
    rs, rg = shortest(G, s, t), greenest(G, s, t)
    assert rg.found
    assert rg.distance_m >= rs.distance_m - 1e-6
    cost = lambda r: sum(G[u][v]["green_cost"] for u, v in r.edges)
    assert cost(rg) <= cost(rs) + 1e-6
    assert cost(rg) == pytest.approx(nx.dijkstra_path_length(G, s, t, weight="green_cost"))


def test_cost_variant_reproduces_green_cost_and_changes_route(toy):
    from src.green import add_cost_variant
    G, E, model, cfg = toy
    cfg["green"]["clean_aqi"] = 50
    attach_green_attributes(G, cfg, model, E)
    add_cost_variant(G, "same", cfg["green"]["weights"], 50)
    for _, _, d in G.edges(data=True):
        assert d["same"] == pytest.approx(d["green_cost"], rel=1e-12)
    add_cost_variant(G, "off", {"alpha": 0, "beta": 0, "gamma": 0}, 50)
    assert greenest(G, "A", "D", weight="off").path == shortest(G, "A", "D").path
    assert greenest(G, "A", "D", weight="same").path == ["A", "C", "D"]
