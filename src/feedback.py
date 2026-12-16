"""Human feedback loop for the green route.

Two kinds of feedback, both appended to JSON-lines files in data/feedback/:

1. Route preferences (route_preferences.jsonl). A user is shown two routes for the same trip
   (e.g. shortest vs greenest) and picks one. Each route is summarised by additive features
       phi = (dist_km, pollution_km, grey_km, over_km)          (see src.green.route_features)
   and we assume users pick by a Bradley-Terry / logit model on the route cost
       P(A chosen over B) = sigmoid( s * (cost(B) - cost(A)) ),
       cost = dist_km + alpha*pollution_km + beta*grey_km + gamma*over_km.
   Fitting alpha, beta, gamma (>= 0) and the sharpness s by maximum likelihood is the
   reward-model step of RLHF: the learned cost is then used directly by greenest().
   An L2 pull towards the current weights keeps the fit stable when there is little feedback.

2. Road flags (edge_flags.jsonl). A user reports that a road is greener or more polluted than
   the map says (optionally with a photo, handled elsewhere). Votes per edge become a net score
   in [-1, 1] that src.green.attach_green_attributes uses to adjust that edge.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from src.road_network import PROJECT_ROOT

PHI = ("dist_km", "pollution_km", "grey_km", "over_km")
WEIGHT_KEYS = ("alpha", "beta", "gamma")


def _dir(cfg) -> Path:
    d = PROJECT_ROOT / cfg["green"]["feedback_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def _append(path: Path, rec: dict) -> None:
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **rec}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------------------- preferences
def record_preference(cfg: dict, feats_a: dict, feats_b: dict, chosen: str,
                      user: str = "anonymous", context: dict | None = None) -> None:
    if chosen not in ("a", "b"):
        raise ValueError("chosen must be 'a' or 'b'")
    _append(_dir(cfg) / "route_preferences.jsonl", {
        "user": user, "chosen": chosen,
        "a": {k: feats_a[k] for k in PHI}, "b": {k: feats_b[k] for k in PHI},
        "context": context or {}})


def load_preferences(cfg: dict) -> list[dict]:
    return _read(_dir(cfg) / "route_preferences.jsonl")


def _design(prefs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Rows: phi(B) - phi(A) (so a positive cost difference favours A); y = 1 if A chosen."""
    D = np.array([[p["b"][k] - p["a"][k] for k in PHI] for p in prefs], dtype=float)
    y = np.array([1.0 if p["chosen"] == "a" else 0.0 for p in prefs])
    return D, y


def fit_weights(prefs: list[dict], prior: dict, l2: float = 1.0, max_w: float = 20.0,
                sharpness_sd: float = 1.0) -> dict:
    """MAP alpha, beta, gamma (>= 0) and sharpness s from pairwise choices.

    Priors: weights ~ N(prior, 1/(2*l2)); log s ~ N(0, sharpness_sd²). Without the sharpness
    prior a handful of consistent answers drives s to its bound (a 'certain' user)."""
    if not prefs:
        raise ValueError("no preference records to fit")
    D, y = _design(prefs)
    w0 = np.array([prior[k] for k in WEIGHT_KEYS], dtype=float)

    def nll(theta):
        log_s, w = theta[0], theta[1:]
        z = math.exp(log_s) * (D[:, 0] + D[:, 1:] @ w)
        # -log sigmoid(z) for y=1, -log sigmoid(-z) for y=0, numerically stable
        ll = -(y * -np.logaddexp(0, -z) + (1 - y) * -np.logaddexp(0, z)).sum()
        return ll + l2 * np.sum((w - w0) ** 2) + 0.5 * (log_s / sharpness_sd) ** 2

    x0 = np.r_[0.0, w0]
    bounds = [(-5, 5)] + [(0.0, max_w)] * len(WEIGHT_KEYS)
    res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
    s, w = math.exp(res.x[0]), res.x[1:]
    z = s * (D[:, 0] + D[:, 1:] @ w)
    acc = float(np.mean((z > 0) == (y == 1)))
    return {**{k: float(v) for k, v in zip(WEIGHT_KEYS, w)}, "sharpness": s,
            "n_preferences": len(prefs), "train_accuracy": acc,
            "neg_log_lik": float(res.fun), "converged": bool(res.success), "prior": prior}


def save_weights(cfg: dict, fit: dict) -> Path:
    p = PROJECT_ROOT / cfg["green"]["learned_weights"]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({**fit, "fitted_at": datetime.now(timezone.utc).isoformat(
        timespec="seconds")}, indent=2))
    return p


def current_weights(cfg: dict) -> tuple[dict, str]:
    """Learned weights if they exist, else the config defaults. Returns (weights, source)."""
    p = PROJECT_ROOT / cfg["green"]["learned_weights"]
    if p.exists():
        d = json.loads(p.read_text())
        return {k: d[k] for k in WEIGHT_KEYS}, f"learned from {d['n_preferences']} user choices"
    return dict(cfg["green"]["weights"]), "config defaults (no feedback yet)"


# --------------------------------------------------------------------------- road flags
FLAG_LABELS = {"green": +1, "polluted": -1}


def record_edge_flag(cfg: dict, u: int, v: int, label: str, user: str = "anonymous",
                     note: str = "", lat: float | None = None, lon: float | None = None,
                     aqi: float | None = None, model_aqi: float | None = None) -> None:
    """aqi: the user's own reading (e.g. a portable monitor), kept for review next to the
    model's estimate model_aqi; only the label changes the route cost."""
    if label not in FLAG_LABELS:
        raise ValueError(f"label must be one of {list(FLAG_LABELS)}")
    if aqi is not None and not (0 <= float(aqi) <= 1000):
        raise ValueError("AQI reading must be between 0 and 1000")
    rec = {"user": user, "u": int(u), "v": int(v), "label": label, "note": note, "lat": lat, "lon": lon}
    if aqi is not None:
        rec["aqi"] = float(aqi)
    if model_aqi is not None:
        rec["model_aqi"] = round(float(model_aqi), 1)
    _append(_dir(cfg) / "edge_flags.jsonl", rec)


def load_edge_flags(cfg: dict) -> list[dict]:
    return _read(_dir(cfg) / "edge_flags.jsonl")


def edge_flag_scores(cfg: dict, both_directions: bool = True) -> dict:
    """{(u, v): (greens - polluteds) / (votes + 2)}; the +2 damps single reports."""
    votes: dict[tuple, list[int]] = {}
    for r in _read(_dir(cfg) / "edge_flags.jsonl"):
        keys = [(r["u"], r["v"])] + ([(r["v"], r["u"])] if both_directions else [])
        for k in keys:
            votes.setdefault(k, []).append(FLAG_LABELS[r["label"]])
    return {k: sum(v) / (len(v) + 2) for k, v in votes.items()}
