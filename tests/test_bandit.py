"""Tests for the Thompson-sampling feedback loop (src/bandit.py) on a small grid graph."""
import math

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from src import bandit as bd
from src import feedback as fb
from src.green import attach_green_attributes
from src.routes import haversine

PRIOR = {"alpha": 1.0, "beta": 0.5, "gamma": 1.0}
STEP = 0.001


@pytest.fixture
def grid():
    """6 x 6 grid; pollution high in the middle columns, green cover high on the edges, so
    different weights give different best routes."""
    G = nx.DiGraph()
    n = 6
    for i in range(n):
        for j in range(n):
            G.add_node((i, j), lat=j * STEP, lon=i * STEP)
    for i in range(n):
        for j in range(n):
            for di, dj in ((1, 0), (0, 1)):
                if i + di < n and j + dj < n:
                    for u, v in (((i, j), (i + di, j + dj)), ((i + di, j + dj), (i, j))):
                        G.add_edge(u, v, length=0.0, travel_time=0.0)
    rows = []
    for u, v in G.edges:
        L = haversine(G, u, v)
        G[u][v].update(length=L, travel_time=L / 10)
        x = (u[0] + v[0]) / 2
        rows.append({"u": u, "v": v, "x": 0.0, "y": 0.0,
                     "green_local": 0.9 if x in (0, 5) else 0.1,
                     "lr_pm10": math.log(2.4) if 1.5 <= x <= 3.5 else math.log(0.7)})
    model = {"pollutants": {"pm10": {"city_level": {"2026-01-01": 100.0}}}}
    cfg = {"green": {"weights": PRIOR, "aqi_threshold": 100, "green_cover_threshold": 0.2}}
    attach_green_attributes(G, cfg, model, pd.DataFrame(rows))
    return G


def test_prior_posterior_without_data():
    post = bd.fit_posterior([], PRIOR, l2=1.0)
    assert np.allclose(post.mean, [1.0, 0.5, 1.0])
    assert np.allclose(post.cov, np.eye(3) * 0.5)


def test_posterior_shrinks_with_data():
    rng = np.random.default_rng(0)
    true = np.array([3.0, 0.2, 2.0])
    prefs = []
    for _ in range(400):
        a = dict(zip(fb.PHI, rng.uniform(0, 3, 4)))
        b = dict(zip(fb.PHI, rng.uniform(0, 3, 4)))
        p_a = 1 / (1 + math.exp(-3 * (bd.true_cost(b, true) - bd.true_cost(a, true))))
        prefs.append({"a": a, "b": b, "chosen": "a" if rng.random() < p_a else "b"})
    small = bd.fit_posterior(prefs[:20], PRIOR)
    large = bd.fit_posterior(prefs, PRIOR)
    assert np.all(large.sd() < small.sd())
    assert np.linalg.norm(large.mean - true) < np.linalg.norm(small.mean - true)
    assert np.linalg.norm(large.mean - true) < 0.5


def test_edge_costs_match_attach(grid):
    """EdgeCosts.apply must give exactly the cost attach_green_attributes writes."""
    before = {e: grid.edges[e]["green_cost"] for e in grid.edges}
    costs = bd.EdgeCosts(grid)
    costs.apply([PRIOR["alpha"], PRIOR["beta"], PRIOR["gamma"]])
    for e, c in before.items():
        assert grid.edges[e]["green_cost"] == pytest.approx(c)


def test_route_cost_equals_true_cost(grid):
    costs = bd.EdgeCosts(grid)
    theta = np.array([2.0, 1.0, 0.5])
    r = costs.best_route((0, 0), (5, 5), theta)
    from src.green import route_features
    assert r.search_cost / 1000 == pytest.approx(bd.true_cost(route_features(grid, r), theta))


def test_thompson_proposes_two_different_routes_when_uncertain(grid):
    costs = bd.EdgeCosts(grid)
    post = bd.Posterior(np.array([1.0, 0.5, 1.0]), np.eye(3) * 4.0)
    p = bd.propose_pair(costs, post, (2, 0), (3, 5), np.random.default_rng(1))
    assert p is not None and p.a.path != p.b.path


def test_confident_posterior_asks_nothing_or_little(grid):
    costs = bd.EdgeCosts(grid)
    post = bd.Posterior(np.array([1.0, 0.5, 1.0]), np.eye(3) * 1e-10)
    p = bd.propose_pair(costs, post, (2, 0), (3, 5), np.random.default_rng(1))
    assert p is None or p.how == "thompson_vs_shortest"


def test_learning_loop_reduces_weight_error(grid):
    """End to end on the toy grid: after answering Thompson-sampled questions the learned
    weights are closer to the synthetic user's than the prior was."""
    costs = bd.EdgeCosts(grid)
    true = np.array([3.0, 0.2, 2.0])
    rng = np.random.default_rng(7)
    nodes = list(grid.nodes)
    prefs = []
    post = bd.fit_posterior([], PRIOR)
    err0 = np.linalg.norm(post.mean - true)
    for _ in range(80):
        s, t = (nodes[i] for i in rng.choice(len(nodes), 2, replace=False))
        p = bd.propose_pair(costs, post, s, t, rng)
        if p is None:
            continue
        prefs.append(bd.as_record(p, bd.simulated_choice(p, true, 3.0, rng)))
        post = bd.fit_posterior(prefs, PRIOR)
    assert len(prefs) >= 10
    assert np.linalg.norm(post.mean - true) < err0


def test_one_answer_does_not_make_sharpness_explode():
    a = dict(zip(fb.PHI, [10.0, 12.0, 10.0, 6.5]))
    b = dict(zip(fb.PHI, [10.1, 11.8, 9.8, 6.6]))
    fit = fb.fit_weights([{"a": a, "b": b, "chosen": "b"}], PRIOR)
    assert fit["sharpness"] < 3.0
