"""Exploration for the green-route feedback loop: a dueling contextual bandit.

src/feedback.py learns the route-cost weights theta = (alpha, beta, gamma) from pairwise choices
(Bradley-Terry). On its own that is passive: it learns from whatever pairs it happens to be
shown. Here the system also DECIDES which two routes to show, so each answer teaches it as much
as possible, and updates after every answer. That is reinforcement learning in its simplest
form, a contextual bandit:

    context  = trip (origin, destination) and period (day / month -> AQI on every road)
    action   = the pair of routes shown to the user
    feedback = which route the user picks (the reward signal)
    policy   = double Thompson sampling: draw two weight vectors from the posterior, plan the
               optimal route for each, show both. Where the posterior is uncertain the two
               draws disagree and the routes differ (exploration); as it concentrates they
               coincide and the user simply gets the best route (exploitation).

Posterior: Laplace approximation of the Bradley-Terry likelihood with the Gaussian prior that
feedback.fit_weights' L2 penalty implies, N(prior, I / (2 * l2)). Weights are clipped at 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from src import feedback as fb
from src.green import greenest, route_features
from src.routes import RouteResult, shortest

KEYS = fb.WEIGHT_KEYS


# --------------------------------------------------------------------------- posterior
@dataclass
class Posterior:
    mean: np.ndarray                    # MAP (alpha, beta, gamma)
    cov: np.ndarray                     # Laplace covariance
    sharpness: float = 1.0
    n: int = 0

    def weights(self, theta=None) -> dict:
        t = self.mean if theta is None else theta
        return {k: float(v) for k, v in zip(KEYS, t)}

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return np.clip(rng.multivariate_normal(self.mean, self.cov), 0.0, None)

    def sd(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))


def fit_posterior(prefs: list[dict], prior: dict, l2: float = 1.0) -> Posterior:
    """MAP fit (feedback.fit_weights) + analytic Laplace covariance for the weights."""
    w0 = np.array([prior[k] for k in KEYS], dtype=float)
    if not prefs:
        return Posterior(w0, np.eye(len(KEYS)) / (2 * l2), 1.0, 0)
    fit = fb.fit_weights(prefs, prior, l2=l2)
    w = np.array([fit[k] for k in KEYS])
    s = fit["sharpness"]
    D, _ = fb._design(prefs)
    z = s * (D[:, 0] + D[:, 1:] @ w)
    p = 1 / (1 + np.exp(-z))
    X = s * D[:, 1:]
    H = (X * (p * (1 - p))[:, None]).T @ X + 2 * l2 * np.eye(len(KEYS))
    return Posterior(w, np.linalg.inv(H), s, len(prefs))


# --------------------------------------------------------------------------- fast re-weighting
class EdgeCosts:
    """Re-weights green_cost on every edge for a given theta without recomputing the model.
    Needs attach_green_attributes(G, ...) to have run (aqi_pred, green_local, p_over)."""

    def __init__(self, G: nx.DiGraph):
        self.G = G
        self.dicts = [d for _, _, d in G.edges(data=True)]
        aqi = np.array([d.get("aqi_pred", np.nan) for d in self.dicts], dtype=float)
        self.L = np.array([d["length"] for d in self.dicts])
        self.pol = np.where(np.isnan(aqi), 100.0, aqi) / 100.0
        self.grey = 1 - np.array([d.get("green_local", 0.0) for d in self.dicts])
        self.over = np.array([d.get("p_over", 0.0) for d in self.dicts])

    def apply(self, theta) -> None:
        a, b, g = (float(x) for x in theta)
        cost = self.L * (1 + a * self.pol + b * self.grey + g * self.over)
        for d, c in zip(self.dicts, cost.tolist()):
            d["green_cost"] = c
        self.G.graph["green_weights"] = {"alpha": a, "beta": b, "gamma": g}

    def best_route(self, s, t, theta) -> RouteResult:
        self.apply(theta)
        return greenest(self.G, s, t)


def true_cost(feats: dict, theta) -> float:
    """Route cost in km-equivalents under weights theta (additive features)."""
    a, b, g = theta
    return feats["dist_km"] + a * feats["pollution_km"] + b * feats["grey_km"] + g * feats["over_km"]


# --------------------------------------------------------------------------- policy
@dataclass
class Proposal:
    a: RouteResult
    b: RouteResult
    feats_a: dict
    feats_b: dict
    thetas: list = field(default_factory=list)
    how: str = ""


def propose_pair(costs: EdgeCosts, post: Posterior, s, t, rng: np.random.Generator,
                 max_tries: int = 6) -> Proposal | None:
    """Double Thompson sampling. Returns None when every draw gives the same route (the
    posterior is confident for this trip: nothing to ask, just recommend)."""
    G = costs.G
    th1 = post.sample(rng)
    r1 = costs.best_route(s, t, th1)
    f1 = route_features(G, r1)
    for _ in range(max_tries):
        th2 = post.sample(rng)
        r2 = costs.best_route(s, t, th2)
        if r2.path != r1.path:
            return Proposal(r1, r2, f1, route_features(G, r2), [th1, th2], "thompson")
    # posterior agrees: compare with the plain shortest route as a last check
    rs = shortest(G, s, t)
    if rs.path != r1.path:
        costs.apply(th1)
        return Proposal(r1, rs, f1, route_features(G, rs), [th1], "thompson_vs_shortest")
    return None


def fixed_pair(costs: EdgeCosts, post: Posterior, s, t) -> Proposal | None:
    """Non-exploring baseline: always shortest vs greenest under the current best weights."""
    G = costs.G
    rg = costs.best_route(s, t, post.mean)
    fg = route_features(G, rg)
    rs = shortest(G, s, t)
    if rs.path == rg.path:
        return None
    return Proposal(rs, rg, route_features(G, rs), fg, [post.mean], "shortest_vs_greenest")


def simulated_choice(p: Proposal, theta_true, sharpness: float, rng) -> str:
    """A synthetic user who follows the Bradley-Terry model with known weights (for testing
    the learning loop only; never written to the real feedback file)."""
    ca, cb = true_cost(p.feats_a, theta_true), true_cost(p.feats_b, theta_true)
    p_a = 1 / (1 + np.exp(-sharpness * (cb - ca)))
    return "a" if rng.random() < p_a else "b"


def as_record(p: Proposal, chosen: str, context: dict | None = None) -> dict:
    return {"chosen": chosen, "a": {k: p.feats_a[k] for k in fb.PHI},
            "b": {k: p.feats_b[k] for k in fb.PHI}, "context": context or {}}
