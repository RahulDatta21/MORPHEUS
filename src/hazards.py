"""Road-hazard layer for every road in Bengaluru Urban, and the safest route (Route 3).

Evidence ("observations") is appended to data/hazards/observations.jsonl, one JSON record each:
    {"id", "ts" (when observed, ISO), "lat", "lon", "cls" (pothole | crack | speed_breaker | None),
     "kind" ("hazard" | "clear"), "conf", "source", "image", "verified"}
Sources:
    osm            traffic_calming=bump/hump/table/... points from OpenStreetMap (speed breakers)
    cv_upload      the YOLO detector run on a photo a user uploaded (GPS from EXIF or given)
    cv_mapillary   the detector run on Mapillary street-level photos
    user_flag      a user reports a hazard without a photo
A "clear" observation is a photo of a road in which the detector found nothing; it is evidence
that an older pothole on that road has been repaired.

Per road (undirected), each class:
    1. snap every observation to the nearest road (<= snap_max_m), at a position along it;
    2. merge observations of the same class within DEDUPE_M along the road into one hazard
       (several frames of one pothole are one pothole);
    3. hazard weight = 1 - prod(1 - conf_i * decay_i)  (noisy-or: probability it is really there),
       decay = 0.5 ** (age / half_life) for potholes and cracks; speed breakers don't decay;
       every later 'clear' photo within DEDUPE_M multiplies a pothole/crack weight by clear_weight;
    4. hz_<cls> = sum of hazard weights on the road = expected number of that hazard.
Cost (metres-equivalent):
    safe_cost = length * (1 + surface_penalty) + sum_cls penalty_m[cls] * hz_<cls>
safe_cost >= length, so the haversine distance is an admissible A* heuristic.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.road_network import PROJECT_ROOT
from src.routes import RouteResult, _coords, _hav, astar

CLASSES = ("pothole", "crack", "speed_breaker")
COLOURS = {"pothole": "#dc2626", "crack": "#f59e0b", "speed_breaker": "#7c3aed"}
DEDUPE_M = 10.0
SAMPLE_M = 10.0
UNPAVED = {"unpaved", "gravel", "dirt", "ground", "compacted", "sand", "mud", "earth",
           "fine_gravel", "pebblestone", "grass", "rock", "stone"}
POOR = {"bad", "very_bad", "horrible", "very_horrible", "impassable"}
CALMING_BREAKERS = {"bump", "hump", "table", "cushion", "rumble_strip", "yes", "dip"}


# --------------------------------------------------------------------------- observations
def _dir(cfg) -> Path:
    d = PROJECT_ROOT / cfg["safety"]["hazards_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_obs(lat, lon, cls, conf, source, kind="hazard", ts=None, image=None, verified=None,
             **extra) -> dict:
    if kind == "hazard" and cls not in CLASSES:
        raise ValueError(f"unknown hazard class {cls!r}")
    return {"id": uuid.uuid4().hex[:12], "ts": ts or now_iso(), "lat": float(lat), "lon": float(lon),
            "cls": cls if kind == "hazard" else None, "kind": kind, "conf": float(conf),
            "source": source, "image": image, "verified": verified, **extra}


def append_observations(cfg, records: list[dict]) -> int:
    with open(_dir(cfg) / "observations.jsonl", "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return len(records)


def load_observations(cfg, include_osm: bool = True) -> list[dict]:
    """All observations, with reviewers' verdicts (reviews.jsonl) applied, plus OSM priors."""
    p = _dir(cfg) / "observations.jsonl"
    obs = []
    if p.exists():
        with open(p, encoding="utf-8") as f:
            obs = [json.loads(x) for x in f if x.strip()]
    verdicts = {}
    rp = _dir(cfg) / "reviews.jsonl"
    if rp.exists():
        with open(rp, encoding="utf-8") as f:
            for x in f:
                if x.strip():
                    r = json.loads(x)
                    verdicts[r["obs_id"]] = r["verified"]
    for o in obs:
        if o["id"] in verdicts:
            o["verified"] = verdicts[o["id"]]
    if include_osm:
        cache = _dir(cfg) / "osm_traffic_calming.json"
        if cache.exists():
            obs += json.loads(cache.read_text())
    return obs


def record_review(cfg, obs_id: str, verified: bool, user: str = "anonymous") -> None:
    with open(_dir(cfg) / "reviews.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": now_iso(), "obs_id": obs_id, "verified": bool(verified),
                            "user": user}) + "\n")


# --------------------------------------------------------------------------- OSM priors
def osm_speed_breakers(cfg, refresh: bool = False) -> list[dict]:
    """traffic_calming points for the whole district from OSM (cached), as observations."""
    import osmnx as ox
    from src.road_network import _configure_osmnx
    cache = _dir(cfg) / "osm_traffic_calming.json"
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())
    _configure_osmnx(cfg)
    from src.air_quality import _with_backoff  # Overpass is often busy: retry, doubling waits
    gdf = _with_backoff(lambda: ox.features_from_place(cfg["safety"]["place"],
                                                       {"traffic_calming": True}))
    gdf = gdf[gdf.geometry.geom_type == "Point"]
    recs = []
    for (_, osmid), row in gdf.iterrows():
        val = str(row.get("traffic_calming", "")).strip().lower()
        if val in CALMING_BREAKERS:
            recs.append(make_obs(row.geometry.y, row.geometry.x, "speed_breaker", 0.9, "osm",
                                 ts="2000-01-01T00:00:00+00:00", osm_id=int(osmid),
                                 osm_value=val, verified=True))
    cache.write_text(json.dumps(recs))
    return recs


def surface_flag(d: dict) -> str:
    """'unpaved', 'poor' or '' from an edge's OSM surface / smoothness / highway tags."""
    def vals(k):
        v = d.get(k)
        return {str(x).lower() for x in (v if isinstance(v, list) else [v]) if x is not None}
    if vals("surface") & UNPAVED or "track" in vals("highway"):
        return "unpaved"
    if vals("smoothness") & POOR:
        return "poor"
    return ""


# --------------------------------------------------------------------------- snapping
class EdgeIndex:
    """Points sampled every SAMPLE_M metres along every road (undirected) for nearest-road lookup.

    Works in the graph's projected CRS (UTM metres). Each sample keeps the road key (u, v) with
    u < v and its distance along the road."""

    def __init__(self, G: nx.DiGraph):
        xs, ys, eid, along = [], [], [], []
        self.keys: list[tuple] = []
        seen = set()
        for u, v, d in G.edges(data=True):
            k = (u, v) if str(u) <= str(v) else (v, u)
            if k in seen:
                continue
            seen.add(k)
            geom = d.get("geometry")
            if geom is not None and not isinstance(geom, str):
                coords = np.asarray(geom.coords)
            else:
                coords = np.array([[G.nodes[u]["x"], G.nodes[u]["y"]],
                                   [G.nodes[v]["x"], G.nodes[v]["y"]]])
            if k[0] != u:          # orient the samples from k[0] to k[1]
                coords = coords[::-1]
            seg = np.hypot(*np.diff(coords, axis=0).T)
            cum = np.r_[0, np.cumsum(seg)]
            L = cum[-1]
            pos = np.arange(0, L + 1e-9, SAMPLE_M) if L > 0 else np.array([0.0])
            if L > 0 and pos[-1] < L:
                pos = np.r_[pos, L]
            xs.append(np.interp(pos, cum, coords[:, 0]))
            ys.append(np.interp(pos, cum, coords[:, 1]))
            along.append(pos)
            eid.append(np.full(len(pos), len(self.keys)))
            self.keys.append(k)
        self.x, self.y = np.concatenate(xs), np.concatenate(ys)
        self.eid, self.along = np.concatenate(eid), np.concatenate(along)
        self.tree = cKDTree(np.c_[self.x, self.y])

    def snap(self, x, y):
        """Arrays: road key index, distance to road (m), position along road (m)."""
        d, i = self.tree.query(np.c_[np.atleast_1d(x), np.atleast_1d(y)])
        return self.eid[i], d, self.along[i]


def project_points(G, lats, lons):
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", G.graph["crs"], always_xy=True)
    return tr.transform(np.asarray(lons, float), np.asarray(lats, float))


# --------------------------------------------------------------------------- the layer
def _age_days(ts: str, now: datetime) -> float:
    t = datetime.fromisoformat(ts)
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return max(0.0, (now - t).total_seconds() / 86400)


def hazard_clusters(G, cfg, obs: list[dict], index: EdgeIndex | None = None,
                    now: datetime | None = None) -> tuple[pd.DataFrame, dict]:
    """Merge observations into distinct hazards per road.

    Returns (clusters, seen) where clusters has one row per hazard (edge key, class, weight,
    lat/lon, number of observations, sources) and seen maps road key -> number of photos."""
    sc = cfg["safety"]
    now = now or datetime.now(timezone.utc)
    index = index or EdgeIndex(G)
    cols = ["key", "cls", "weight", "lat", "lon", "n_obs", "sources", "last_seen", "along"]
    if not obs:
        return pd.DataFrame(columns=cols), {}
    df = pd.DataFrame(obs)
    x, y = project_points(G, df.lat, df.lon)
    e, dist, along = index.snap(x, y)
    df["key"] = [index.keys[i] for i in e]
    df["dist"], df["along"] = dist, along
    df = df[df.dist <= sc["snap_max_m"]]
    df = df[df.verified.fillna(True) != False]  # noqa: E712  rejected by a reviewer
    photo = df.source.str.startswith("cv_")
    seen = df[photo].groupby("key").size().to_dict()
    clears = df[df.kind == "clear"]
    clear_by_key = {k: g for k, g in clears.groupby("key")}
    hl = sc["half_life_days"]
    rows = []
    for (key, cls), g in df[df.kind == "hazard"].groupby(["key", "cls"]):
        g = g.sort_values("along")
        grp = (g.along.diff().fillna(0) > DEDUPE_M).cumsum()
        for _, c in g.groupby(grp):
            ages = np.array([_age_days(t, now) for t in c.ts])
            decay = 0.5 ** (ages / hl[cls]) if hl.get(cls) else np.ones(len(c))
            w = 1 - np.prod(1 - np.clip(c.conf.to_numpy() * decay, 0, 1))
            last = max(c.ts)
            if cls != "speed_breaker" and key in clear_by_key:
                cl = clear_by_key[key]
                near = cl[(cl.along >= c.along.min() - DEDUPE_M) &
                          (cl.along <= c.along.max() + DEDUPE_M) & (cl.ts > last)]
                w *= sc["clear_weight"] ** len(near)
            rows.append({"key": key, "cls": cls, "weight": float(w), "lat": float(c.lat.mean()),
                         "lon": float(c.lon.mean()), "n_obs": len(c),
                         "sources": ",".join(sorted(set(c.source))), "last_seen": last,
                         "along": float(c.along.mean())})
    return pd.DataFrame(rows, columns=cols), seen


def attach_hazards(G: nx.DiGraph, cfg: dict, obs: list[dict] | None = None,
                   index: EdgeIndex | None = None, now: datetime | None = None) -> pd.DataFrame:
    """Write hz_<cls>, hz_seen, surface_flag and safe_cost on every edge. Returns the clusters."""
    sc = cfg["safety"]
    obs = load_observations(cfg) if obs is None else obs
    clusters, seen = hazard_clusters(G, cfg, obs, index, now)
    per = {}
    for r in clusters.itertuples():
        per.setdefault(r.key, dict.fromkeys(CLASSES, 0.0))[r.cls] += r.weight
    pen, spen = sc["penalty_m"], sc["surface_penalty"]
    for u, v, d in G.edges(data=True):
        k = (u, v) if str(u) <= str(v) else (v, u)
        hz = per.get(k)
        for c in CLASSES:
            d[f"hz_{c}"] = hz[c] if hz else 0.0
        d["hz_seen"] = seen.get(k, 0)
        d["surface_flag"] = surface_flag(d)
        extra = sum(pen[c] * d[f"hz_{c}"] for c in CLASSES)
        d["safe_cost"] = d["length"] * (1 + spen.get(d["surface_flag"], 0.0)) + extra
    G.graph["hazard_clusters"] = len(clusters)
    return clusters


# --------------------------------------------------------------------------- routing
def _hav_heuristic(G, t):
    c = _coords(G)
    ct = c[t]
    return lambda n: _hav(c[n], ct)


def add_safety_variant(G: nx.DiGraph, attr: str, penalty_m: dict, surface_penalty: dict) -> None:
    """Write another safety cost onto every edge, e.g. a stronger pothole avoidance
    (config safety.pothole_avoidance). Same formula as apply_layer, from the hz_* values it
    stored: cost = length * (1 + surface penalty) + sum(penalty_m[c] * expected hazards c).
    Penalties are >= 0, so cost >= length and the haversine A* stays admissible."""
    for _, _, d in G.edges(data=True):
        d[attr] = d["length"] * (1 + surface_penalty.get(d.get("surface_flag", ""), 0.0)) + \
            sum(penalty_m.get(c, 0.0) * d.get(f"hz_{c}", 0.0) for c in CLASSES)


def safest(G: nx.DiGraph, s, t, cost: str = "safe_cost") -> RouteResult:
    """SAFEST route: A* on safe_cost (needs apply_layer / attach_hazards first), or on a
    variant written by add_safety_variant."""
    r = astar(G, s, t, weight=cost, heuristic=_hav_heuristic(G, t))
    r.algorithm = f"safest(astar,{cost},haversine)"
    return r


def route_safety(G: nx.DiGraph, r: RouteResult, clusters: pd.DataFrame | None = None,
                 cost: str = "safe_cost") -> dict:
    """What a driver meets on the route: expected hazards, rough-surface km, photo coverage."""
    out = {c: 0.0 for c in CLASSES}
    unpaved = poor = covered = hz_cost = 0.0
    keys = set()
    for u, v in r.edges:
        d = G[u][v]
        for c in CLASSES:
            out[c] += d.get(f"hz_{c}", 0.0)
        L = d["length"]
        unpaved += L * (d.get("surface_flag") == "unpaved")
        poor += L * (d.get("surface_flag") == "poor")
        covered += L * (d.get("hz_seen", 0) > 0)
        hz_cost += d.get(cost, L) - L
        keys.add((u, v) if str(u) <= str(v) else (v, u))
    km = r.distance_m / 1000
    flags = []
    if clusters is not None and len(clusters):
        flags = clusters[clusters.key.isin(keys) & (clusters.weight >= 0.05)].to_dict("records")
    return {"dist_km": km, "time_min": r.time_s / 60, **{c: round(out[c], 2) for c in CLASSES},
            "hazards": round(sum(out.values()), 2),
            "hazards_per_km": round(sum(out.values()) / km, 3) if km else 0.0,
            "unpaved_km": unpaved / 1000, "poor_surface_km": poor / 1000,
            "photo_coverage": covered / r.distance_m if r.distance_m else 0.0,
            "hazard_cost_m": hz_cost, "flags": flags}


def candidate_routes(G: nx.DiGraph, s, t, n_alternatives: int = 2,
                     overlap_penalty: float = 1.5, cost: str = "safe_cost") -> list[tuple[str, RouteResult]]:
    """Distinct candidate routes: shortest, fastest, safest, and alternatives found by making
    the roads of routes already found more expensive (penalty method)."""
    from src.routes import shortest
    cands = [("shortest", shortest(G, s, t)),
             ("fastest", astar(G, s, t, weight="travel_time")),
             ("safest", safest(G, s, t, cost))]
    used = {}
    for e in cands[-1][1].edges:
        used[e] = overlap_penalty
    for i in range(n_alternatives):
        for u, v, d in G.edges(data=True):
            d["alt_cost"] = d[cost] * used.get((u, v), 1.0)
        r = astar(G, s, t, weight="alt_cost", heuristic=_hav_heuristic(G, t))
        r.algorithm = f"alternative {i + 1}"
        cands.append((f"alternative {i + 1}", r))
        for e in r.edges:
            used[e] = used.get(e, 1.0) * overlap_penalty
    out, where = [], {}
    for name, r in cands:
        if not r.found:
            continue
        k = tuple(r.path)
        if k in where:  # same route found twice: one row, both names ("shortest = safest")
            i = where[k]
            out[i] = (f"{out[i][0]} = {name}", out[i][1])
        else:
            where[k] = len(out)
            out.append((name, r))
    return out


def rank_routes(G, cands, clusters=None, cost: str = "safe_cost") -> list[dict]:
    """Rank candidate routes by the cost the safest-route planner minimises:
    distance + hazard penalties (config safety.penalty_m: how many metres of detour one pothole,
    crack or speed breaker is worth) + rough-surface penalty. Rank 1 is therefore the planner's
    safest route; a longer route ranks higher only if the hazards it avoids are worth the extra
    distance."""
    rows = []
    for name, r in cands:
        f = route_safety(G, r, clusters, cost)
        rows.append({"name": name, "route": r, **f,
                     "safety_cost_km": (r.distance_m + f["hazard_cost_m"]) / 1000})
    rows.sort(key=lambda x: (round(x["safety_cost_km"], 6), x["dist_km"]))
    for i, x in enumerate(rows, 1):
        x["rank"] = i
    return rows


def apply_layer(G: nx.DiGraph, cfg: dict) -> pd.DataFrame:
    """Fast path for routing: read the layer the MapperAgent wrote (data/hazards/) instead of
    re-snapping every observation. Returns the hazard points (for map flags)."""
    d_ = _dir(cfg)
    layer_p, pts_p = d_ / "edge_hazards.csv.gz", d_ / "hazard_points.csv"
    if not layer_p.exists():
        raise FileNotFoundError("no hazard layer yet: run  python scripts/hazard_agents.py map")
    layer = pd.read_csv(layer_p, dtype={"surface_flag": str}).fillna({"surface_flag": ""})
    node_type = type(next(iter(G.nodes)))
    by = {(node_type(r.u), node_type(r.v)): r for r in layer.itertuples()}
    pen, spen = cfg["safety"]["penalty_m"], cfg["safety"]["surface_penalty"]
    for u, v, d in G.edges(data=True):
        r = by.get((u, v))
        for c in CLASSES:
            d[f"hz_{c}"] = float(getattr(r, f"hz_{c}")) if r is not None else 0.0
        d["hz_seen"] = int(r.hz_seen) if r is not None else 0
        d["surface_flag"] = r.surface_flag if r is not None else ""
        d["safe_cost"] = d["length"] * (1 + spen.get(d["surface_flag"], 0.0)) + \
            sum(pen[c] * d[f"hz_{c}"] for c in CLASSES)
    pts = pd.read_csv(pts_p) if pts_p.exists() and pts_p.stat().st_size > 10 else pd.DataFrame(
        columns=["u", "v", "cls", "weight", "lat", "lon", "n_obs", "sources", "last_seen"])
    pts["key"] = [(node_type(u), node_type(v)) for u, v in zip(pts.u, pts.v)]
    return pts
