"""Google-Maps-style web front end for the three Bengaluru route planners.

    .venv/Scripts/python web/server.py            # then open http://localhost:8000
    .venv/Scripts/python web/server.py --no-city  # skip the large Bengaluru Urban graph (no safest route)

Standard library HTTP server only (no Flask needed). Endpoints:
    GET /                      the map page (web/static/index.html)
    GET /api/places            every named place we have coordinates for (the autocomplete list)
    GET /api/status            which road graphs are loaded
    GET /api/route?from=..&to=..&mode=shortest|greenest|safest|optimal[&strength=low|balanced|strong]
                               strength: how hard the greenest route avoids pollution
                               avoid=normal|strong|maximum: how hard the safest route avoids potholes
                               prefer=balanced|air|safety|time: which compromise the optimal
                               route recommends from its Pareto front
                               from/to: a place name from /api/places, or "lat,lon"

Routes 1 and 2 (shortest, greenest) use the central graph (config.yaml study_area) and fall
back to the Bengaluru Urban graph for trips outside it (greenest there needs
data/processed/green_edges_city.csv.gz from scripts/build_city_green_edges.py). Route 3 (safest)
always uses the Bengaluru Urban graph with the hazard layer, exactly like scripts/run_safest.py.
Route 4 (optimal) runs NSGA-II on the Bengaluru Urban graph, which then carries every cost
(distance, time, Route 2's green_cost, Route 3's safe_cost), exactly like scripts/run_optimal.py.

Places: config.yaml pairs and stations, data/uploads/area_centres.json, and
data/processed/place_names.json (OSM bus stops, parks, lakes, industrial estates; built by
scripts/build_place_names.py).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import threading
import time
import traceback
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import PROJECT_ROOT, load_config  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
ASSETS = ROOT / "assets" / "web"
MAX_SNAP_M = 1500          # a point farther than this from the graph is "outside" that graph

CFG = load_config()
STATE = {"central": None, "city": None, "city_pts": None,
         "central_status": "loading", "city_status": "loading", "city_green_status": "loading",
         "errors": {}}
LOCKS = {"central": threading.Lock(), "city": threading.Lock()}
# Pollution-avoidance strengths (config green.strength_presets). "balanced" is the planner's own
# green_cost (config weights, or weights learned from feedback); the others are extra edge costs.
PRESETS = CFG["green"].get("strength_presets") or {}
STRENGTHS = ["balanced"] + [k for k in PRESETS if k != "balanced"]


# Pothole avoidance for the safest route (config safety.pothole_avoidance); "normal" = safe_cost.
POTHOLE_LEVELS = CFG["safety"].get("pothole_avoidance") or {}
AVOID = ["normal"] + [k for k in POTHOLE_LEVELS if k != "normal"]


# Route 4: which compromise to recommend from the Pareto front (config optimal.preference_presets)
OPT_PRESETS = (CFG.get("optimal") or {}).get("preference_presets") or {"balanced": {}}
PREFER = ["balanced"] + [k for k in OPT_PRESETS if k != "balanced"]
OPT_CACHE: dict = {}        # (s, t, cost version) -> ParetoResult; prefer only re-picks from it
OPT_VERSION = [0]           # bumped whenever green or hazard costs on the city graph change


def _safe_attr(avoid: str) -> str:
    return "safe_cost" if avoid == "normal" else f"safe_cost_{avoid}"


def _cost_attr(strength: str) -> str:
    return "green_cost" if strength == "balanced" else f"green_cost_{strength}"


def _add_variants(G):
    from src.green import add_cost_variant
    for name, p in PRESETS.items():
        if name != "balanced":
            add_cost_variant(G, _cost_attr(name), p, p.get("clean_aqi", CFG["green"].get("clean_aqi", 0)))


# --------------------------------------------------------------------------- places
def _clean(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip()


def build_places(cfg: dict) -> list[dict]:
    """All named places in the project's data, deduplicated by name (first source wins) and by
    identical coordinates (area_centres.json has some geocoding duplicates)."""
    out: dict[str, dict] = {}
    seen_xy: set = set()

    def add(name, lat, lon, kind):
        name = _clean(name)
        key = name.lower()
        xy = (round(float(lat), 5), round(float(lon), 5))
        if key in out or xy in seen_xy:
            return
        seen_xy.add(xy)
        out[key] = {"name": name, "lat": float(lat), "lon": float(lon), "kind": kind}

    for p in cfg.get("od_pairs", {}).values():
        for end in ("origin", "destination"):
            add(p[end]["name"], p[end]["lat"], p[end]["lon"], "area")
    areas = PROJECT_ROOT / "data" / "uploads" / "area_centres.json"
    if areas.exists():
        for name, (lat, lon) in json.loads(areas.read_text()).items():
            add(name, lat, lon, "area")
    for p in (cfg.get("safety", {}).get("demo_pairs") or {}).values():
        for end in ("origin", "destination"):
            add(p[end]["name"], p[end]["lat"], p[end]["lon"], "pothole demo")
    for s in cfg.get("aq_stations", {}).values():
        add(s["name"], s["lat"], s["lon"], "air-quality station")
    osm = PROJECT_ROOT / "data" / "processed" / "place_names.json"
    if osm.exists():
        for p in json.loads(osm.read_text(encoding="utf-8"))["places"]:
            add(p["name"], p["lat"], p["lon"], p["kind"])
    return sorted(out.values(), key=lambda p: p["name"].lower())


PLACES = build_places(CFG)
PLACE_BY_NAME = {p["name"].lower(): p for p in PLACES}


def resolve(text: str) -> tuple[str, float, float]:
    text = (text or "").strip()
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", text)
    if m:
        return f"{float(m[1]):.5f}, {float(m[2]):.5f}", float(m[1]), float(m[2])
    p = PLACE_BY_NAME.get(_clean(text).lower())
    if not p:
        raise ValueError(f"Unknown place {text!r}. Pick one from the suggestions.")
    return p["name"], p["lat"], p["lon"]


# --------------------------------------------------------------------------- graph loading
# Air-quality predictions per road depend only on the model and the period, not on the route
# weights or on user road flags. They are computed once per graph and cached here, so new
# weights or flags from the feedback loop are applied in seconds (apply_green).
GREEN_IN: dict = {}
CHOICES: dict = {}   # feedback_id -> route features of a shown shortest/greenest pair


def _green_inputs(edges_path) -> dict:
    from src import air_quality as aq
    from src import ml_model as ml
    import pandas as pd
    edges = pd.read_csv(edges_path)
    lur = aq.load_model(PROJECT_ROOT / CFG["green"]["model_out"])
    ml_path = PROJECT_ROOT / "data/processed/ml_aq_model.joblib"
    aqi = p_over = None
    name = "land-use regression"
    if ml_path.exists():
        bundle = ml.load_bundle(ml_path)
        aqi, p_over = ml.predict_places(bundle, edges, ml.period_day_features(aq.load_daily(CFG), None))
        name = f"ML: {bundle['regressor_name']} (AQI) + {bundle['classifier_name']} (class)"
    return {"edges": edges, "lur": lur, "aqi": aqi, "p_over": p_over, "name": name}


def apply_green(which: str) -> dict:
    """(Re)write green costs on a loaded graph with the current weights and road flags."""
    import copy
    from src import feedback as fb
    from src.green import attach_green_attributes
    G, gi = STATE[which], GREEN_IN[which]
    weights, source = fb.current_weights(CFG)
    with LOCKS[which]:
        info = attach_green_attributes(G, copy.deepcopy(CFG), gi["lur"], gi["edges"], weights=weights,
                                       edge_flags=fb.edge_flag_scores(CFG), aqi=gi["aqi"], p_over=gi["p_over"])
        G.graph["aq_model"] = gi["name"]
        G.graph["weights_source"] = source
        _add_variants(G)
        OPT_VERSION[0] += 1
    return info


def load_central():
    try:
        from src.road_network import load_graph
        t0 = time.perf_counter()
        G = load_graph(CFG)
        GREEN_IN["central"] = _green_inputs(PROJECT_ROOT / CFG["green"]["edges_out"])
        STATE["central"] = G
        apply_green("central")
        _snap(G, 12.97, 77.59)  # build the KD-tree now, not on the first request
        STATE["central"] = G
        STATE["central_status"] = "ready"
        print(f"[web] central graph ready ({time.perf_counter() - t0:.0f} s)", flush=True)
    except Exception as e:  # noqa: BLE001
        STATE["central_status"] = "error"
        STATE["errors"]["central"] = str(e)
        traceback.print_exc()


def load_city():
    try:
        from src import hazards as hz
        from src.city_graph import load_city_graph
        t0 = time.perf_counter()
        G = load_city_graph(CFG)
        STATE["city_pts"] = hz.apply_layer(G, CFG)
        for name, pen in POTHOLE_LEVELS.items():
            if name != "normal":
                hz.add_safety_variant(G, _safe_attr(name), pen, CFG["safety"]["surface_penalty"])
        _snap(G, 12.97, 77.59)
        STATE["city"] = G
        STATE["city_status"] = "ready"
        print(f"[web] Bengaluru Urban graph ready ({time.perf_counter() - t0:.0f} s)", flush=True)
    except Exception as e:  # noqa: BLE001
        STATE["city_status"] = "error"
        STATE["city_green_status"] = "error"
        STATE["errors"]["city"] = str(e)
        traceback.print_exc()
        return
    load_city_green(G)


def load_city_green(G):
    """Green attributes on the Bengaluru Urban graph (same models as the central graph)."""
    try:
        import copy
        from src import air_quality as aq
        from src import feedback as fb
        from src import ml_model as ml
        from src.green import attach_green_attributes
        import pandas as pd
        path = PROJECT_ROOT / CFG["green"].get("edges_city_out", "data/processed/green_edges_city.csv.gz")
        if not path.exists():
            raise FileNotFoundError(f"{path.name} missing: run scripts/build_city_green_edges.py")
        t0 = time.perf_counter()
        GREEN_IN["city"] = _green_inputs(path)   # slow part (ML on every edge): no lock held
        edges = GREEN_IN["city"]["edges"]
        apply_green("city")
        STATE["city_green_status"] = "ready"
        print(f"[web] green route on Bengaluru Urban ready ({time.perf_counter() - t0:.0f} s, "
              f"{len(edges):,} scored roads)", flush=True)
    except Exception as e:  # noqa: BLE001
        STATE["city_green_status"] = "error"
        STATE["errors"]["city_green"] = str(e)
        traceback.print_exc()


# --------------------------------------------------------------------------- routing
def _line(G, r) -> list[list[float]]:
    from src.visualization import route_latlon
    return [[round(a, 6), round(b, 6)] for a, b in route_latlon(G, r)]


_TREES: dict = {}


# --------------------------------------------------------------------------- turn-by-turn
COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]


def _street(d) -> str | None:
    """OSM street name of an edge: 'name', else 'ref' (e.g. NH 44); lists -> first entry."""
    import ast
    for key in ("name", "ref"):
        v = d.get(key)
        if isinstance(v, str) and v.startswith("["):
            try:
                v = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                pass
        if isinstance(v, (list, tuple)):
            v = v[0] if v else None
        if isinstance(v, str) and v.strip() and v.lower() != "nan":
            return v.strip()
    return None


def _ends_xy(G, u, v):
    """(start segment, end segment) of an edge as ((x0,y0),(x1,y1)) in the projected CRS."""
    d = G[u][v]
    geom = d.get("geometry")
    if geom is not None and hasattr(geom, "coords"):
        c = list(geom.coords)
        if len(c) >= 2:
            return (c[0], c[1]), (c[-2], c[-1])
    a = (G.nodes[u]["x"], G.nodes[u]["y"])
    b = (G.nodes[v]["x"], G.nodes[v]["y"])
    return (a, b), (a, b)


def _bearing(seg) -> float:
    (x0, y0), (x1, y1) = seg
    return math.degrees(math.atan2(x1 - x0, y1 - y0)) % 360


def _steps(G, r) -> list[dict]:
    """Google-style directions: consecutive edges on the same street are one step; the turn at
    each change comes from the bearing change between the two streets."""
    if not r.edges:
        return []
    groups = []
    for u, v in r.edges:
        d = G[u][v]
        name = _street(d)
        if groups and groups[-1]["name"] == name:
            g = groups[-1]
            g["edges"].append((u, v))
        else:
            groups.append({"name": name, "edges": [(u, v)]})
    for g in groups:
        g["m"] = sum(G[u][v]["length"] for u, v in g["edges"])
        g["s"] = sum(G[u][v].get("travel_time", G[u][v]["length"] / 8) for u, v in g["edges"])
    # a very short unnamed piece between two streets (slip road, junction) joins the next step
    merged = []
    for g in groups:
        if merged and g["name"] is None and g["m"] < 60:
            merged[-1]["edges"] += g["edges"]; merged[-1]["m"] += g["m"]; merged[-1]["s"] += g["s"]
        else:
            merged.append(g)
    out = []
    for i, g in enumerate(merged):
        u0 = g["edges"][0][0]
        first_seg = _ends_xy(G, *g["edges"][0])[0]
        road = g["name"] or "an unnamed road"
        if i == 0:
            text = f"Head {COMPASS[int((_bearing(first_seg) + 22.5) // 45) % 8]} on {road}"
            icon = "start"
        else:
            prev_seg = _ends_xy(G, *merged[i - 1]["edges"][-1])[1]
            delta = (_bearing(first_seg) - _bearing(prev_seg) + 540) % 360 - 180   # + = right
            a = abs(delta)
            side = "right" if delta > 0 else "left"
            if a < 25:
                text, icon = f"Continue onto {road}", "straight"
            elif a < 60:
                text, icon = f"Slight {side} onto {road}", f"slight-{side}"
            elif a < 150:
                text, icon = f"Turn {side} onto {road}", side
            else:
                text, icon = f"Make a U-turn onto {road}", "uturn"
        out.append({"text": text, "icon": icon, "dist_m": round(g["m"]), "time_s": round(g["s"]),
                    "lat": round(G.nodes[u0]["lat"], 6), "lon": round(G.nodes[u0]["lon"], 6)})
    t = r.edges[-1][1]
    out.append({"text": "Arrive at your destination", "icon": "arrive", "dist_m": 0, "time_s": 0,
                "lat": round(G.nodes[t]["lat"], 6), "lon": round(G.nodes[t]["lon"], 6)})
    return out


# --------------------------------------------------------------------------- what's here / layers
_AQI_SEG: dict = {}   # graph -> numpy arrays of road segments with an AQI estimate (layer cache)


def _hav_m(a_lat, a_lon, b_lat, b_lon) -> float:
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    h = (math.sin((p2 - p1) / 2) ** 2 +
         math.cos(p1) * math.cos(p2) * math.sin(math.radians(b_lon - a_lon) / 2) ** 2)
    return 2 * 6_371_009 * math.asin(math.sqrt(h))


def whats_here(lat: float, lon: float) -> dict:
    out = {"lat": lat, "lon": lon}
    which = "city" if STATE["city_status"] == "ready" else ("central" if STATE["central_status"] == "ready" else None)
    if which:
        G = STATE[which]
        node, dist = _snap(G, lat, lon)
        best = None
        for nb in list(G.successors(node)) + list(G.predecessors(node)):
            d = G[node][nb] if G.has_edge(node, nb) else G[nb][node]
            name = _street(d)
            if best is None or (name and not best[0]):
                best = (name, d)
        if best:
            name, d = best
            hw = d.get("highway")
            out.update(road=name, road_type=str(hw).replace("_", " ") if isinstance(hw, str) else None,
                       road_m=round(dist), speed_kph=_r(d.get("speed_kph"), 0))
    # AQI estimate: the green graph that covers the point
    for w in ("central", "city"):
        if w in GREEN_IN and STATE.get(w) is not None:
            G = STATE[w]
            node, dist = _snap(G, lat, lon)
            if dist > 300:
                continue
            vals = [G[node][nb].get("aqi_pred") for nb in G.successors(node)]
            vals = [x for x in vals if x is not None and math.isfinite(x)]
            gl = [G[node][nb].get("green_local", 0.0) for nb in G.successors(node)]
            if vals:
                a = sum(vals) / len(vals)
                band = ("Good" if a <= 50 else "Satisfactory" if a <= 100 else "Moderate" if a <= 200
                        else "Poor" if a <= 300 else "Very poor")
                out.update(aqi=round(a), aqi_band=band, green_cover=f"{100 * max(gl):.0f}%",
                           aqi_period=G.graph.get("green_when"))
                break
    pts = STATE.get("city_pts")
    if pts is not None and len(pts):
        near = {}
        for p in pts.itertuples():
            if abs(p.lat - lat) < 0.005 and abs(p.lon - lon) < 0.005 and _hav_m(lat, lon, p.lat, p.lon) <= 400:
                near[p.cls] = near.get(p.cls, 0) + 1
        out["hazards_400m"] = near
    best = min(PLACES, key=lambda p: _hav_m(lat, lon, p["lat"], p["lon"]))
    out["near_place"] = {"name": best["name"], "kind": best["kind"],
                         "m": round(_hav_m(lat, lon, best["lat"], best["lon"]))}
    return out


def layer_hazards() -> dict:
    pts = STATE.get("city_pts")
    if pts is None:
        raise BlockingIOError("The hazard layer is still loading.")
    from src import hazards as hz
    rows = [{"lat": round(p.lat, 6), "lon": round(p.lon, 6), "cls": p.cls, "weight": round(float(p.weight), 2),
             "n_obs": int(p.n_obs), "sources": str(p.sources), "last_seen": str(p.last_seen)[:10]}
            for p in pts.itertuples()]
    return {"points": rows, "colours": hz.COLOURS}


def _aqi_segments(which: str):
    import numpy as np
    G = STATE[which]
    key = (which, id(G), GREEN_APPLY.get("last", {}) and GREEN_APPLY["last"].get("at"))
    if _AQI_SEG.get(which, {}).get("key") == key:
        return _AQI_SEG[which]
    rows = []
    with LOCKS[which]:
        for u, v, d in G.edges(data=True):
            a = d.get("aqi_pred")
            if a is None or not math.isfinite(a) or (G.has_edge(v, u) and str(u) > str(v)):
                continue   # one direction of two-way roads is enough to draw
            nu, nv = G.nodes[u], G.nodes[v]
            rows.append((nu["lat"], nu["lon"], nv["lat"], nv["lon"], a, d["length"]))
    A = np.array(rows, dtype=float)
    _AQI_SEG[which] = {"key": key, "A": A, "mlat": (A[:, 0] + A[:, 2]) / 2, "mlon": (A[:, 1] + A[:, 3]) / 2}
    return _AQI_SEG[which]


def layer_aqi(q: dict) -> dict:
    """Road segments in the visible box coloured by estimated AQI (longest first if too many)."""
    import numpy as np
    which = "city" if STATE["city_green_status"] == "ready" else "central" if STATE["central_status"] == "ready" else None
    if not which:
        raise BlockingIOError("The air-quality model is still loading.")
    s_, w_, n_, e_ = (float(q[k]) for k in ("s", "w", "n", "e"))
    seg = _aqi_segments(which)
    m = (seg["mlat"] >= s_) & (seg["mlat"] <= n_) & (seg["mlon"] >= w_) & (seg["mlon"] <= e_)
    A = seg["A"][m]
    limit = 6000
    if len(A) > limit:
        A = A[np.argsort(-A[:, 5])[:limit]]
    return {"segments": np.round(A[:, :5], 5).tolist(), "total_in_view": int(m.sum()),
            "shown": len(A), "period": STATE[which].graph.get("green_when")}


def _snap(G, lat, lon):
    """Same result as snap_to_node, with the KD-tree built once per graph instead of per call."""
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    from src.routes import EARTH_RADIUS_M
    key = id(G)
    if key not in _TREES:
        nodes = list(G.nodes)
        xy = [(float(G.nodes[n]["x"]), float(G.nodes[n]["y"])) for n in nodes]
        _TREES[key] = (cKDTree(xy), nodes, Transformer.from_crs("EPSG:4326", G.graph["crs"], always_xy=True))
    tree, nodes, tr = _TREES[key]
    _, i = tree.query(tr.transform(lon, lat))
    node = nodes[int(i)]
    nd = G.nodes[node]
    p1, p2 = math.radians(lat), math.radians(nd["lat"])
    a = (math.sin((p2 - p1) / 2) ** 2 +
         math.cos(p1) * math.cos(p2) * math.sin(math.radians(nd["lon"] - lon) / 2) ** 2)
    return node, 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def _need(which: str):
    st = STATE[f"{which}_status"]
    if st == "ready":
        return STATE[which]
    if st == "disabled":
        raise LookupError("The Bengaluru Urban graph is switched off (server started with --no-city).")
    if st == "error":
        raise LookupError(f"Road graph failed to load: {STATE['errors'].get(which)}")
    raise BlockingIOError("The road graph is still loading. Try again in a moment.")


def _r(x, n=2):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), n)


def route_shortest(o, d) -> dict:
    from src.routes import shortest
    G, which = None, None
    if STATE["central_status"] == "ready":
        Gc = STATE["central"]
        s, ds = _snap(Gc, o[1], o[2])
        t, dt = _snap(Gc, d[1], d[2])
        if ds <= MAX_SNAP_M and dt <= MAX_SNAP_M:
            G, which = Gc, "central"
    if G is None:
        G, which = _need("city"), "city"
        s, ds = _snap(G, o[1], o[2])
        t, dt = _snap(G, d[1], d[2])
    with LOCKS[which]:
        r = shortest(G, s, t)
    return {"graph": which, "snap_m": [round(ds), round(dt)], "routes": [{
        "name": "Shortest", "colour": "#1a73e8", "dist_km": _r(r.distance_m / 1000),
        "time_min": _r(r.time_s / 60, 1), "line": _line(G, r), "steps": _steps(G, r), "stats": {}}]}


def route_greenest(o, d, strength: str = "balanced") -> dict:
    from src.green import greenest, route_features
    from src.routes import shortest
    G, which = None, None
    if STATE["central_status"] == "ready":
        Gc = STATE["central"]
        s, ds = _snap(Gc, o[1], o[2])
        t, dt = _snap(Gc, d[1], d[2])
        if ds <= MAX_SNAP_M and dt <= MAX_SNAP_M:
            G, which = Gc, "central"
    if G is None:   # outside the central box: the Bengaluru Urban graph with its own green scores
        st = STATE["city_green_status"]
        if STATE["city_status"] == "disabled":
            raise LookupError("This trip is outside central Bengaluru and the server was started "
                              "with --no-city, so the city-wide green route is off.")
        if st == "error":
            raise LookupError(f"City-wide green route unavailable: {STATE['errors'].get('city_green') or STATE['errors'].get('city')}")
        if st != "ready":
            raise BlockingIOError("The city-wide green route is still loading. Try again in a moment.")
        G, which = STATE["city"], "city"
        s, ds = _snap(G, o[1], o[2])
        t, dt = _snap(G, d[1], d[2])
    with LOCKS[which]:
        rs, rg = shortest(G, s, t), greenest(G, s, t, weight=_cost_attr(strength))
        scored = [sum(G[u][v]["length"] for u, v in r.edges if math.isfinite(G[u][v].get("aqi_pred", math.nan)))
                  / max(r.distance_m, 1) for r in (rg, rs)]
    out, feats = [], {}
    for name, colour, r in (("Greenest", "#188038", rg), ("Shortest", "#5f6368", rs)):
        f = route_features(G, r)
        feats[name.lower()] = f
        out.append({"name": name, "colour": colour, "dist_km": _r(f["dist_km"]),
                    "time_min": _r(f["time_min"], 1), "line": _line(G, r), "steps": _steps(G, r),
                    "stats": {"Mean AQI": _r(f["mean_aqi"], 0), "Max AQI": _r(f["max_aqi"], 0),
                              "Green driveway": f"{100 * f['green_share']:.0f}%",
                              "km over AQI 100": _r(f["over_km"])}})
    for x, sc in zip(out, scored):
        if sc < 0.995:
            x["stats"]["Air-quality data"] = f"{100 * sc:.0f}% of route"
    same = rs.path == rg.path
    note = ("The greenest route is the same as the shortest." if same else
            f"Greenest is {100 * (rg.distance_m / rs.distance_m - 1):+.1f}% distance for "
            f"{out[0]['stats']['Mean AQI'] - out[1]['stats']['Mean AQI']:+.0f} mean AQI.")
    if same:
        out = out[:1]
        out[0]["name"] = "Greenest = Shortest"
    # remembered so the user can say which route they would take (feedback loop, /api/green/choice)
    fid = None
    if not same:
        fid = f"{int(time.time() * 1000):x}{len(CHOICES)}"
        CHOICES[fid] = {"shortest": feats["shortest"], "greenest": feats["greenest"],
                        "context": {"from": o[0], "to": d[0], "strength": strength, "graph": which,
                                    "when": G.graph.get("green_when"),
                                    "weights_used": G.graph.get("green_weights")}}
        while len(CHOICES) > 500:
            CHOICES.pop(next(iter(CHOICES)))
    return {"graph": which, "snap_m": [round(ds), round(dt)], "routes": out, "note": note,
            "period": G.graph.get("green_when"), "model": G.graph.get("aq_model"), "strength": strength,
            "feedback_id": fid}


def route_safest(o, d, avoid: str = "normal") -> dict:
    from src import hazards as hz
    G = _need("city")
    s, ds = _snap(G, o[1], o[2])
    t, dt = _snap(G, d[1], d[2])
    with LOCKS["city"]:  # candidate_routes writes alt_cost on the shared graph
        cost = _safe_attr(avoid)
        ranked = hz.rank_routes(G, hz.candidate_routes(G, s, t, 2, cost=cost), STATE["city_pts"], cost=cost)
    colours = ["#e8710a", "#5f6368", "#1a73e8", "#9333ea", "#0891b2"]
    out, flags, seen = [], [], set()
    for i, x in enumerate(ranked):
        out.append({"name": f"#{x['rank']} {x['name']}", "colour": colours[i % len(colours)],
                    "dist_km": _r(x["dist_km"]), "time_min": _r(x["time_min"], 1),
                    "line": _line(G, x["route"]), "steps": _steps(G, x["route"]),
                    "stats": {"Potholes": _r(x["pothole"], 1), "Cracks": _r(x["crack"], 1),
                              "Speed breakers": _r(x["speed_breaker"], 1),
                              "Unpaved km": _r(x["unpaved_km"]),
                              "Photographed": f"{100 * x['photo_coverage']:.0f}%",
                              "Safety cost km": _r(x["safety_cost_km"])}})
        for f in x["flags"]:
            k = (round(f["lat"], 6), round(f["lon"], 6), f["cls"])
            if k not in seen:
                seen.add(k)
                flags.append({"lat": f["lat"], "lon": f["lon"], "cls": f["cls"],
                              "colour": hz.COLOURS[f["cls"]], "weight": _r(f["weight"])})
    return {"graph": "city", "snap_m": [round(ds), round(dt)], "routes": out, "hazards": flags,
            "avoid": avoid,
            "note": f"Rank 1 is the safest: lowest km + hazard penalties (one pothole = "
                    f"{(POTHOLE_LEVELS.get(avoid) or CFG['safety']['penalty_m'])['pothole'] / 1000:g} km of detour). "
                    "Unphotographed roads count as hazard-free."}



OPT_COLOURS = {"Recommended": "#7c3aed", "Shortest": "#5f6368", "Fastest": "#1a73e8",
               "Cleanest air": "#188038", "Safest": "#e8710a"}


def route_optimal(o, d, prefer: str = "balanced") -> dict:
    """Route 4: NSGA-II Pareto front over distance, time, air (Route 2) and hazards (Route 3),
    seeded with the routes Routes 1-3 return. Shows the recommended compromise and the best
    route on the front for each objective."""
    import numpy as np
    from src import hazards as hz
    from src import pareto as P
    G = _need("city")
    st = STATE["city_green_status"]
    if st == "error":
        raise LookupError("The optimal route needs the city-wide air-quality scores: "
                          f"{STATE['errors'].get('city_green')}")
    if st != "ready":
        raise BlockingIOError("The city-wide air-quality scores are still loading. Try again in a moment.")
    s, ds = _snap(G, o[1], o[2])
    t, dt = _snap(G, d[1], d[2])
    opts = dict(CFG.get("optimal") or {})
    key = (s, t, OPT_VERSION[0])
    res = OPT_CACHE.get(key)
    cached = res is not None
    if res is None:
        green_attrs = ["green_cost"] + [_cost_attr(k) for k in PRESETS if k != "balanced"]
        safe_attrs = [_safe_attr(k) for k in AVOID]
        o_ = P.settings({"optimal": opts})
        with LOCKS["city"]:      # costs must not change while the seeds and corridor are read
            seeds = P.seed_routes(G, s, t, green_attrs, safe_attrs)
            if not seeds:
                raise ValueError("No route between these places.")
            C = P.build_corridor(G, s, t, [r.path for _, r in seeds], o_["corridor_detour"],
                                 o_["corridor_margin_m"])
        res = P.nsga2(C, [(k, r.path) for k, r in seeds], opts)   # reads only the corridor copy
        OPT_CACHE[key] = res
        while len(OPT_CACHE) > 30:
            OPT_CACHE.pop(next(iter(OPT_CACHE)))
    pref = {**P.settings({"optimal": opts})["preference"], **OPT_PRESETS.get(prefer, {})}
    rec = P.recommend(np.array([x.f for x in res.front]), pref)
    reps = P.representatives(res.front, rec)
    out, flags, seen = [], [], set()
    pts = STATE["city_pts"]
    with LOCKS["city"]:
        for label, i in reps:
            sol = res.front[i]
            r = P.to_route(G, sol, label)
            dsc = P.describe(G, sol)
            base = "Recommended" if label.startswith("Recommended") else label.split(" + ")[0]
            stats = {"Mean AQI": _r(dsc.get("mean_aqi"), 0),
                     "Green driveway": f"{100 * dsc['green_share']:.0f}%" if "green_share" in dsc else None,
                     "Potholes": _r(dsc.get("pothole"), 1), "Speed breakers": _r(dsc.get("speed_breaker"), 1),
                     "Air penalty km": _r(dsc["air_km"]), "Hazard risk km": _r(dsc["risk_km"])}
            out.append({"name": label, "colour": OPT_COLOURS.get(base, "#0891b2"),
                        "dist_km": _r(dsc["dist_km"]), "time_min": _r(dsc["time_min"], 1),
                        "line": _line(G, r), "steps": _steps(G, r),
                        "stats": {k: v for k, v in stats.items() if v is not None}})
            keys = {(u, v) if str(u) <= str(v) else (v, u) for u, v in r.edges}
            if pts is not None and len(pts):
                for f in pts[pts.key.isin(keys) & (pts.weight >= 0.05)].to_dict("records"):
                    k = (round(f["lat"], 6), round(f["lon"], 6), f["cls"])
                    if k not in seen:
                        seen.add(k)
                        flags.append({"lat": f["lat"], "lon": f["lon"], "cls": f["cls"],
                                      "colour": hz.COLOURS[f["cls"]], "weight": _r(f["weight"])})
    on_front = sum(x["status"] == "on the front" for x in P.seed_status(res))
    note = (f"NSGA-II found <b>{len(res.front)} Pareto-optimal routes</b> (none beats another on "
            f"distance, time, air and hazards all at once) from {res.evaluations} routes evaluated. "
            f"{on_front} of {len(res.seeds)} Route 1–3 answers are on the front; it covers "
            f"{100 * res.hv_front:.0f}% of the trade-off space against {100 * res.hv_seeds:.0f}% "
            "for Routes 1–3 alone (hypervolume). Recommended = closest to the best on every goal"
            + ("" if prefer == "balanced" else f", with more weight on {dict(air='clean air', safety='safety', time='time').get(prefer, prefer)}")
            + ". Unphotographed roads count as hazard-free.")
    return {"graph": "city", "snap_m": [round(ds), round(dt)], "routes": out, "hazards": flags,
            "note": note, "prefer": prefer, "period": G.graph.get("green_when"),
            "pareto": {"size": len(res.front), "evaluations": res.evaluations,
                       "hypervolume": {"routes_1_3": res.hv_seeds, "nsga2": res.hv_front},
                       "generations": len(res.history), "cached": cached,
                       "front": [P.objectives_dict(x.f) for x in res.front],
                       "routes_1_3": P.seed_status(res)}}


# --------------------------------------------------------------------------- hazard review
# Mapillary detections reach the map only after a person confirms them (config
# safety.review_required_sources). The /review page is a click-through version of
# `hazard_agents.py review`; it calls the same ReviewAgent.decide.
REVIEW_LOCK = threading.Lock()
MAP_STATE = {"status": "idle", "reviewed_since_update": 0, "last": None, "error": None}


def _bb():
    from src import hazard_agents as ag
    return ag.Blackboard(CFG)


def review_queue() -> dict:
    from src import hazard_agents as ag
    bb = _bb()
    photos = bb.photos()
    todo = ag.ReviewAgent(bb).pending()
    arte = ag.camera_artefacts(photos, bb.detections())
    items = []
    for d in todo:
        p = photos[d["image_id"]]
        boxes = [{**{k: b[k] for k in ("cls", "conf", "xywhn")},
                  "artefact": arte.get((d["image_id"], i), 0)} for i, b in enumerate(d["boxes"])]
        best = max((b["conf"] for b in boxes if b["cls"] == "pothole" and not b["artefact"]), default=0)
        items.append({"id": d["image_id"], "lat": p.get("lat"), "lon": p.get("lon"), "ts": p.get("ts"),
                      "source": p.get("source"), "boxes": boxes, "pothole_conf": best})
    # potholes first (they matter most for the safest route), most confident first
    items.sort(key=lambda x: (-x["pothole_conf"], -max(b["conf"] for b in x["boxes"])))
    return {"items": items, "map": MAP_STATE,
            "potholes_on_map": _pothole_count()}


def _pothole_count() -> int:
    f = PROJECT_ROOT / CFG["safety"]["hazards_dir"] / "summary.json"
    try:
        return int(json.loads(f.read_text())["hazards"].get("pothole", {}).get("count", 0))
    except (OSError, ValueError, KeyError):
        return 0


def review_decide(body: dict) -> dict:
    from src import hazard_agents as ag
    pid = str(body.get("id", ""))
    user = re.sub(r"[^\w .@+-]", "", str(body.get("user") or "anonymous"))[:40] or "anonymous"
    with REVIEW_LOCK:
        bb = _bb()
        det = bb.detections().get(pid)
        if not det or pid not in {d["image_id"] for d in ag.ReviewAgent(bb).pending()}:
            raise ValueError("This photo is not waiting for review (already done?).")
        n = len(det["boxes"])
        acc = sorted({int(i) for i in body.get("accept", [])})
        if any(i < 0 or i >= n for i in acc):
            raise ValueError(f"box numbers must be 0..{n - 1}")
        missed = str(body.get("missed") or "")
        out = ag.ReviewAgent(bb).decide(pid, acc, [i for i in range(n) if i not in acc], f"web:{user}", missed)
    MAP_STATE["reviewed_since_update"] += 1
    return out


def update_map():
    """Rebuild the hazard layer from every observation (MapperAgent, like `hazard_agents.py map`)
    on the loaded Bengaluru Urban graph, then refresh the safest-route costs."""
    from src import hazard_agents as ag
    from src import hazards as hz
    try:
        G = _need("city")
        MAP_STATE.update(status="running", error=None)
        t0 = time.perf_counter()
        with LOCKS["city"]:
            summary = ag.MapperAgent(_bb(), G=G).run()
            STATE["city_pts"] = hz.apply_layer(G, CFG)
            for name, pen in POTHOLE_LEVELS.items():
                if name != "normal":
                    hz.add_safety_variant(G, _safe_attr(name), pen, CFG["safety"]["surface_penalty"])
            OPT_VERSION[0] += 1
        MAP_STATE.update(status="idle", reviewed_since_update=0,
                         last={"at": summary["updated"], "hazards": summary["hazards"],
                               "seconds": round(time.perf_counter() - t0)})
        print(f"[web] hazard map updated: {summary['hazards']}", flush=True)
    except Exception as e:  # noqa: BLE001
        MAP_STATE.update(status="error", error=str(e))
        traceback.print_exc()


# --------------------------------------------------------------------------- feedback loops
# SAFEST: people upload photos of potholes / cracks / speed breakers -> the active detector
# boxes them -> the reporter confirms what is real (human review) -> Update map -> the safest
# route avoids them. Every confirmed photo is a training example; after
# safety.retrain_min_new new ones the detector can be retrained, and the TrainerAgent promotes
# the new version only if it is at least as good on a held-out Bengaluru set (self-review).
# GREENEST: people say which of two routes they would take and flag roads as greener / more
# polluted (optionally with their own AQI reading) -> fit the route weights from their choices
# (Bradley-Terry, src/feedback.py) -> a person reviews and applies (or edits) the new weights.
DETECT_LOCK = threading.Lock()
DETECTOR: dict = {"agent": None}
TRAIN = {"status": "idle", "started": None, "finished": None, "returncode": None, "force": False}
GREEN_APPLY = {"status": "idle", "error": None, "last": None}
TRAIN_LOG = PROJECT_ROOT / CFG["paths"]["results_dir"] / "web_train_log.txt"
IMG_TYPES = {".jpg", ".jpeg", ".png", ".webp"}


def _user(body_or_q) -> str:
    u = str((body_or_q or {}).get("user") or "anonymous")
    return re.sub(r"[^\w .@+-]", "", u)[:40] or "anonymous"


def _detector():
    from src import hazard_agents as ag
    if DETECTOR["agent"] is None:
        DETECTOR["agent"] = ag.DetectorAgent(_bb())
    return DETECTOR["agent"]


def report_photo(data: bytes, q: dict) -> dict:
    """File one uploaded photo and run the active detector on it."""
    import hashlib
    from src import hazard_agents as ag
    ext = Path(q.get("name", "photo.jpg")).suffix.lower()
    if ext not in IMG_TYPES:
        raise ValueError("Upload a JPG, PNG or WebP photo.")
    if len(data) < 1000:
        raise ValueError("That file is too small to be a photo.")
    bb = _bb()
    h = hashlib.sha1(data).hexdigest()[:12]
    tmp_dir = bb.up / "web_inbox"
    tmp_dir.mkdir(exist_ok=True)
    tmp = tmp_dir / f"{h}{ext}"
    tmp.write_bytes(data)
    lat = float(q["lat"]) if q.get("lat") else None
    lon = float(q["lon"]) if q.get("lon") else None
    if lat is None or lon is None:
        e_lat, e_lon, _ = ag.exif_location(tmp)
        if e_lat is None or e_lon is None:
            tmp.unlink(missing_ok=True)
            raise LookupError("no_location")
        lat, lon = e_lat, e_lon
    b = CFG["green"]["feature_bbox"]
    if not (b["south"] - 0.1 <= lat <= b["north"] + 0.1 and b["west"] - 0.1 <= lon <= b["east"] + 0.1):
        tmp.unlink(missing_ok=True)
        raise ValueError(f"The photo's location ({lat:.4f}, {lon:.4f}) is outside Bengaluru.")
    with DETECT_LOCK:
        rec = ag.IngestAgent(bb).add(tmp, lat, lon, q.get("ts") or None, _user(q), "cv_upload", move=True)
        if rec is None:   # already uploaded before: show what we have
            tmp.unlink(missing_ok=True)
            rec = bb.photos().get(h)
            if rec is None:
                raise ValueError("Could not file this photo.")
        det = bb.detections().get(rec["id"])
        if det is None:
            det = _detector().detect(rec)
    photo = _bb().photos()[rec["id"]]
    return {"id": rec["id"], "lat": photo["lat"], "lon": photo["lon"], "status": photo.get("status"),
            "reviewed": bool(photo.get("reviewed")),
            "boxes": [{"cls": x["cls"], "conf": x["conf"], "xywhn": x["xywhn"], "on_map": bool(x.get("obs_id"))}
                      for x in det["boxes"]]}


def report_confirm(body: dict) -> dict:
    """The reporter says which boxes are real (and what the detector missed)."""
    from src import hazard_agents as ag
    from src import hazards as hz
    pid = str(body.get("id", ""))
    missed = str(body.get("missed") or "")
    if missed and missed not in hz.CLASSES:
        raise ValueError(f"missed must be one of {hz.CLASSES}")
    with REVIEW_LOCK:
        bb = _bb()
        photo, det = bb.photos().get(pid), bb.detections().get(pid)
        if not photo or not det:
            raise ValueError("Unknown photo.")
        if photo.get("reviewed"):
            raise ValueError("This photo has already been reviewed.")
        if det["boxes"]:
            pass   # handled below by review_decide (same rules as the review page)
        else:
            if missed:   # nothing boxed, but the reporter saw a hazard: a person's report
                hz.append_observations(CFG, [hz.make_obs(photo["lat"], photo["lon"], missed, 1.0,
                                                         "user_report", ts=photo["ts"], image=pid,
                                                         verified=True)])
                bb.update_photo({"id": pid, "status": "reviewed", "reviewed": True,
                                 "reviewer": f"web:{_user(body)}", "trainable": False, "missed": missed})
                out = {"accepted": 0, "rejected": 0, "missed": missed, "trainable": False}
            else:        # nothing boxed and nothing there: a verified clear road (negative example)
                n = ag.ReviewAgent(bb).confirm_clear([pid], f"web:{_user(body)}")
                out = {"accepted": 0, "rejected": 0, "clear": bool(n), "trainable": bool(n)}
            MAP_STATE["reviewed_since_update"] += 1
            return out
    return review_decide({**body, "id": pid})


DEMO_HAZARD_FEEDBACK = PROJECT_ROOT / CFG["safety"]["hazards_dir"] / "demo" / "feedback.jsonl"


def _where(lat, lon) -> tuple[str | None, str | None]:
    """(nearest main area within 3 km, street name of the nearest road on the city graph)."""
    if lat is None or lon is None:
        return None, None
    areas = [p for p in PLACES if p["kind"] == "area"]
    area = None
    if areas:
        d, name = min((_hav_m(lat, lon, p["lat"], p["lon"]), p["name"]) for p in areas)
        area = name if d <= 3000 else None
    road = None
    G = STATE["city"] if STATE["city_status"] == "ready" else None
    if G is not None:
        node, dist = _snap(G, lat, lon)
        if dist <= 120:
            for nb in list(G.successors(node)) + list(G.predecessors(node)):
                d = G[node][nb] if G.has_edge(node, nb) else G[nb][node]
                road = _street(d)
                if road:
                    break
    return area, road


def _hazard_feed() -> tuple[list[dict], int]:
    """Feedback on the safest route, newest first: photos people uploaded (data/uploads), review
    sessions by people (data/hazards/reviews.jsonl, automatic filters left out) and the generated
    demo events (data/hazards/demo/, display only, flagged synthetic)."""
    from src import hazard_agents as ag
    bb = _bb()
    photos, dets = bb.photos(), bb.detections()
    items = []
    for pid, p in photos.items():
        if p.get("source") != "cv_upload":
            continue
        d = dets.get(pid) or {}
        area, road = _where(p.get("lat"), p.get("lon"))
        reviewed = bool(p.get("reviewed"))
        items.append({"ts": d.get("ts") or p.get("ts"), "kind": "photo", "user": p.get("user"), "synthetic": False,
                      "area": area, "road": road, "missed": p.get("missed") or "", "note": "",
                      "boxes": [{"cls": b["cls"], "conf": b["conf"], "verdict": None} for b in d.get("boxes", [])],
                      "outcome": "reviewed" if reviewed else "waiting for review"})
    obs_cls = {}
    obs_path = PROJECT_ROOT / CFG["safety"]["hazards_dir"] / "observations.jsonl"
    if obs_path.exists():
        for line in obs_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                obs_cls[o["id"]] = o.get("cls")
    sessions: dict = {}
    rv_path = PROJECT_ROOT / CFG["safety"]["hazards_dir"] / "reviews.jsonl"
    if rv_path.exists():
        for line in rv_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if str(r.get("user", "")).startswith("auto:"):
                continue                      # automatic filters are not people's feedback
            k = (r["user"], r["ts"][:16])
            sessions.setdefault(k, []).append({"cls": obs_cls.get(r["obs_id"]) or "pothole", "conf": None,
                                               "verdict": "real" if r.get("verified") else "wrong"})
    for (user, ts), boxes in sessions.items():
        items.append({"ts": ts + ":00+00:00", "kind": "review", "user": user, "synthetic": False, "boxes": boxes, "note": ""})
    demo = []
    if DEMO_HAZARD_FEEDBACK.exists():
        for line in DEMO_HAZARD_FEEDBACK.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                if e.get("lat") is not None:
                    area, road = _where(e["lat"], e["lon"])
                    e["area"], e["road"] = area or e.get("area"), road
                demo.append(e)
    items += demo
    items.sort(key=lambda x: x["ts"] or "", reverse=True)
    return items, len(demo)


def hazard_model_status() -> dict:
    from src import hazard_agents as ag
    bb = _bb()
    reg = bb.registry()
    ver = ag.TrainerAgent(bb).verified()
    last = reg["versions"][-1].get("trained_on_uploads", 0)
    log = TRAIN_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-25:] if TRAIN_LOG.exists() else []
    versions = [{k: v.get(k) for k in ("version", "path", "created", "trained_on_uploads", "promoted",
                                      "note", "decision", "demoted", "metrics_map50", "metrics")}
                for v in reg["versions"]]
    feed, n_demo = _hazard_feed()
    return {"feed": feed, "demo": n_demo,
            "champion": reg["champion"], "versions": versions, "verified_photos": len(ver),
            "new_since_last_training": len(ver) - last,
            "retrain_min_new": CFG["safety"]["retrain_min_new"], "train": TRAIN, "log": log,
            "pending_review": len(ag.ReviewAgent(bb).pending()), "map": MAP_STATE,
            "potholes_on_map": _pothole_count(),
            "rules": {"promote_max_base_drop": CFG["safety"]["promote_max_base_drop"],
                      "promote_min_holdout_boxes": CFG["safety"].get("promote_min_holdout_boxes", 10)}}


def start_training(force: bool) -> None:
    import subprocess
    TRAIN.update(status="running", started=time.strftime("%Y-%m-%d %H:%M:%S"), finished=None,
                 returncode=None, force=force)
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "hazard_agents.py"), "train"] + (["--force"] if force else [])

    def run():
        with open(TRAIN_LOG, "w", encoding="utf-8") as log:
            rc = subprocess.call(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        TRAIN.update(status="done" if rc == 0 else "failed", finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                     returncode=rc)
        DETECTOR["agent"] = None   # a promoted model is picked up by the next upload
        print(f"[web] detector training finished (exit {rc})", flush=True)

    threading.Thread(target=run, daemon=True).start()


def promote_model(body: dict) -> dict:
    from src import hazard_agents as ag
    v = ag.promote(_bb(), int(body["version"]), f"web:{_user(body)}")
    DETECTOR["agent"] = None
    return {"champion": v["path"], "version": v["version"]}


def green_choice(body: dict) -> dict:
    from src import feedback as fb
    rec = CHOICES.pop(str(body.get("feedback_id", "")), None)
    if rec is None:
        raise ValueError("This route pair has expired or was already answered. Ask for the route again.")
    chosen = body.get("chosen")
    if chosen not in ("shortest", "greenest"):
        raise ValueError("chosen must be 'shortest' or 'greenest'")
    comment = str(body.get("comment") or "").strip()[:300]
    fb.record_preference(CFG, rec["shortest"], rec["greenest"], "a" if chosen == "shortest" else "b",
                         user=f"web:{_user(body)}", context={**rec["context"], "a": "shortest", "b": "greenest",
                                                            **({"comment": comment} if comment else {})})
    prefs = fb.load_preferences(CFG)
    return {"recorded": chosen, "n_preferences": len(prefs)}


def green_flag(body: dict) -> dict:
    from pyproj import Transformer
    from src import feedback as fb
    from src.green import nearest_edge
    # a point on the map, or (from the Feedback & models page) a place name / "lat,lon"
    place = None
    if body.get("lat") in (None, "") and body.get("place"):
        place, lat, lon = resolve(str(body["place"]))
    else:
        lat, lon = float(body["lat"]), float(body["lon"])
    label = body.get("label")
    if label not in ("green", "polluted"):
        raise ValueError("Say whether the road looks greener or dirtier than the map.")
    aqi = body.get("aqi")
    aqi = float(aqi) if aqi not in (None, "") else None
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True).transform(lon, lat)
    best = None
    for which in ("central", "city"):
        if which in GREEN_IN:
            u, v, dist = nearest_edge(GREEN_IN[which]["edges"], x, y)
            if best is None or dist < best[3]:
                best = (which, u, v, dist)
    if best is None:
        raise LookupError("The green model is still loading. Try again in a moment.")
    which, u, v, dist = best
    if dist > 150:
        raise ValueError(f"The nearest scored road is {dist:.0f} m from {place}. Use your location or click the road on the map."
                         if place else f"The nearest scored road is {dist:.0f} m away. Click on a road.")
    G = STATE[which]
    model_aqi = G[u][v].get("aqi_pred") if G.has_edge(u, v) else None
    model_aqi = model_aqi if model_aqi is not None and math.isfinite(model_aqi) else None
    fb.record_edge_flag(CFG, u, v, label, user=f"web:{_user(body)}", note=str(body.get("note") or "")[:300],
                        lat=lat, lon=lon, aqi=aqi, model_aqi=model_aqi)
    GREEN_APPLY["pending_flags"] = GREEN_APPLY.get("pending_flags", 0) + 1
    name = G[u][v].get("name") if G.has_edge(u, v) else None
    return {"label": label, "road": name if isinstance(name, str) else None, "distance_m": round(dist),
            "model_aqi": _r(model_aqi, 0), "your_aqi": aqi}


_OVERVIEW: dict = {}   # file path -> (mtime, parsed), so the dashboard re-reads only changed files

FEATURE_NAMES = {"green_250": "green cover within 250 m", "green_local": "green cover within 100 m",
                 "industrial_250": "industry within 250 m", "roads_250": "major roads within 250 m",
                 "industrial_1000": "industry within 1 km", "roads_1000": "major roads within 1 km",
                 "green_1000": "green cover within 1 km", "city_ws": "city wind speed",
                 "city_rh": "city humidity", "month_sin": "season (sin)", "month_cos": "season (cos)"}


def _cached(path: Path, parse):
    if not path.exists():
        return None
    m = path.stat().st_mtime
    hit = _OVERVIEW.get(str(path))
    if hit and hit[0] == m:
        return hit[1]
    val = parse(path)
    _OVERVIEW[str(path)] = (m, val)
    return val


def _air_monthly(path: Path) -> dict:
    """City AQI per month (mean of the station monthly means) and the range across stations."""
    import pandas as pd
    df = pd.read_csv(path, usecols=["station", "date", "aqi"]).dropna(subset=["aqi"])
    df["month"] = df["date"].str[:7]
    st = df.groupby(["month", "station"]).aqi.mean().reset_index()
    g = st.groupby("month").aqi
    months = [{"month": m, "mean": round(float(v), 1), "min": round(float(g.min()[m]), 1),
               "max": round(float(g.max()[m]), 1), "stations": int(g.count()[m])}
              for m, v in g.mean().items()]
    names = {k: v["name"] for k, v in (CFG.get("aq_stations") or {}).items()}
    by_station = df.groupby("station").aqi.agg(["mean", "count"]).sort_values("mean", ascending=False)
    return {"months": months, "days": int(len(df)),
            "stations": [{"key": k, "name": names.get(k, k), "mean_aqi": round(float(r["mean"]), 1),
                          "days": int(r["count"])} for k, r in by_station.iterrows()]}


def _benchmark(path: Path) -> list:
    """Per trip of the A* vs Dijkstra benchmark (scripts/run_benchmark.py)."""
    import pandas as pd
    df = pd.read_csv(path)
    return [{"km": round(r.straight_line_m / 1000, 2), "astar": int(r.astar_nodes_expanded),
             "dijkstra": int(r.dijkstra_nodes_expanded), "astar_ms": round(1000 * r.astar_runtime_s, 1),
             "dijkstra_ms": round(1000 * r.dijkstra_runtime_s, 1), "nx_ms": round(1000 * r.nx_runtime_s, 1),
             "same": not bool(r.costs_differ)} for r in df.itertuples()]


def _obs_sources(path: Path) -> dict:
    from collections import Counter
    c = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            c[f"{r.get('source')}|{r.get('kind')}"] += 1
    return dict(c)


def overview() -> dict:
    """Everything the /models dashboard charts: air-quality data and model scores (Route 2),
    detector scores and hazard evidence (Route 3), NSGA-II results (Route 4)."""
    R = PROJECT_ROOT / CFG["paths"]["results_dir"]
    hz_dir = PROJECT_ROOT / CFG["safety"]["hazards_dir"]
    jl = lambda p: json.loads(p.read_text(encoding="utf-8"))  # noqa: E731
    ml = _cached(R / "ml_report.json", jl) or {}
    names = {k: v["name"] for k, v in (CFG.get("aq_stations") or {}).items()}
    air = _cached(PROJECT_ROOT / CFG["green"]["station_csv"], _air_monthly)
    ml_out = None
    if ml:
        ml_out = {
            "regressor": ml["best_regressor"], "classifier": ml["best_classifier"],
            "rmse": {"model": ml["regressor_scores"]["loso"]["rmse"], "baseline": ml["baseline_regressor"]["rmse"]},
            "r2": {"model": ml["regressor_scores"]["loso"]["r2"], "baseline": ml["baseline_regressor"]["r2"]},
            "macro_f1": {"model": ml["classifier_scores"]["loso"]["macro_f1"],
                         "baseline": ml["baseline_classifier"]["macro_f1"]},
            "importance": [{"feature": FEATURE_NAMES.get(k, k), "value": v}
                           for k, v in ml.get("permutation_importance_log_ratio_rmse", {}).items()],
            "station_accuracy": sorted(({"name": names.get(k, k), "accuracy": v} for k, v in
                                        ml.get("per_station_accuracy_loso", {}).items()),
                                       key=lambda x: -x["accuracy"]),
            "confusion": ml.get("confusion_loso"), "trained_on": ml.get("trained_on")}
    summ = _cached(hz_dir / "summary.json", jl) or {}
    obs = _cached(hz_dir / "observations.jsonl", _obs_sources) or {}
    osm = max(0, int(summ.get("observations", 0)) - sum(obs.values()))
    fair = _cached(R / "fair_eval.json", jl)
    opt = _cached(R / "optimal_routes.json", jl)
    G = STATE.get("city")
    return {
        "graphs": {"central": STATE["central_status"], "city": STATE["city_status"],
                   "city_green": STATE["city_green_status"],
                   "city_nodes": G.number_of_nodes() if G is not None else None,
                   "city_edges": G.number_of_edges() if G is not None else None,
                   "network_km": round(summ.get("network_km_directed", 0) / 2) or None},
        "air": air, "ml": ml_out,
        "hazards": {"updated": summ.get("updated"), "classes": summ.get("hazards"),
                    "roads_with_photos": summ.get("roads_with_photos"),
                    "unpaved_km": summ.get("unpaved_km"), "poor_surface_km": summ.get("poor_surface_km"),
                    "sources": {"OpenStreetMap speed breakers": osm,
                                "Mapillary photos, hazard": obs.get("cv_mapillary|hazard", 0),
                                "Mapillary photos, clear road": obs.get("cv_mapillary|clear", 0),
                                "User uploads": obs.get("cv_upload|hazard", 0) + obs.get("cv_upload|clear", 0),
                                "User reports": sum(v for k, v in obs.items() if k.startswith("user_flag"))}},
        "fair_eval": fair,
        "benchmark": {"summary": _cached(R / "benchmark_summary.json", jl),
                      "pairs": _cached(PROJECT_ROOT / CFG["benchmark"]["csv"], _benchmark) or []},
        "optimal": {"settings": {k: v for k, v in (CFG.get("optimal") or {}).items()},
                    "trips": (opt or {}).get("routes", []), "cached_in_web": len(OPT_CACHE)},
    }


DEMO_FEEDBACK = PROJECT_ROOT / CFG["green"]["feedback_dir"] / "demo"   # scripts/make_demo_feedback.py


def _feed() -> tuple[list[dict], dict]:
    """Every route choice and road report, newest first, for the dashboard timeline: the real
    ones (data/feedback/*.jsonl, which the models learn from) and the generated demo ones
    (data/feedback/demo/, display only, flagged synthetic)."""
    from src import feedback as fb
    demo_p = fb._read(DEMO_FEEDBACK / "route_preferences.jsonl")
    demo_f = fb._read(DEMO_FEEDBACK / "edge_flags.jsonl")
    areas = [p for p in PLACES if p["kind"] == "area"]
    clean = float(CFG["green"].get("clean_aqi", 0))
    G = STATE["central"] if STATE["central_status"] == "ready" else None

    def near(lat, lon):
        if lat is None or lon is None or not areas:
            return None
        d, p = min((_hav_m(lat, lon, p["lat"], p["lon"]), p["name"]) for p in areas)
        return p if d <= 3000 else None

    def mean_aqi(f):   # pollution_km = sum(length * max(AQI - clean, 0) / 100) / 1000
        return round(clean + 100 * f["pollution_km"] / f["dist_km"], 1) if f.get("dist_km") else None

    items = []
    for p in fb.load_preferences(CFG) + demo_p:
        a, b, ctx = p["a"], p["b"], p.get("context", {})
        items.append({"ts": p.get("ts"), "kind": "choice", "user": p.get("user"), "synthetic": bool(p.get("synthetic")),
                      "from": ctx.get("from"), "to": ctx.get("to"),
                      "chosen": "greenest" if p["chosen"] == "b" else "shortest",
                      "extra_pct": round(100 * (b["dist_km"] / a["dist_km"] - 1), 1) if a.get("dist_km") else None,
                      "aqi_shortest": mean_aqi(a), "aqi_greenest": mean_aqi(b), "comment": ctx.get("comment")})
    for f in fb.load_edge_flags(CFG) + demo_f:
        road = None
        if G is not None and G.has_edge(f["u"], f["v"]):
            road = _street(G[f["u"]][f["v"]])
        items.append({"ts": f.get("ts"), "kind": "report", "user": f.get("user"), "synthetic": bool(f.get("synthetic")),
                      "label": f["label"], "aqi": f.get("aqi"), "model_aqi": f.get("model_aqi"),
                      "note": (f.get("note") or "").strip(), "road": road, "place": near(f.get("lat"), f.get("lon"))})
    items.sort(key=lambda x: x["ts"] or "", reverse=True)
    return items, {"choices": len(demo_p), "reports": len(demo_f)}


def green_status() -> dict:
    from src import feedback as fb
    w, source = fb.current_weights(CFG)
    lw = PROJECT_ROOT / CFG["green"]["learned_weights"]
    learned = json.loads(lw.read_text()) if lw.exists() else None
    prefs = fb.load_preferences(CFG)
    flags = fb.load_edge_flags(CFG)
    feed, demo = _feed()
    return {"weights": w, "source": source, "defaults": CFG["green"]["weights"],
            "clean_aqi": CFG["green"].get("clean_aqi", 0), "learned": learned,
            "n_preferences": len(prefs),
            "chose_shortest": sum(p["chosen"] == "a" for p in prefs),
            "chose_greenest": sum(p["chosen"] == "b" for p in prefs),
            "n_flags": len(flags), "recent_flags": flags[-15:][::-1],
            "recent_choices": [{"ts": p.get("ts"), "user": p.get("user"), "chosen": "shortest" if p["chosen"] == "a" else "greenest",
                                "from": p.get("context", {}).get("from"), "to": p.get("context", {}).get("to")}
                               for p in prefs[-10:][::-1]],
            "apply": GREEN_APPLY, "feed": feed, "demo": demo}


def _accuracy(prefs, w) -> float | None:
    import numpy as np
    from src import feedback as fb
    if not prefs:
        return None
    D, y = fb._design(prefs)
    z = D[:, 0] + D[:, 1:] @ np.array([w[k] for k in fb.WEIGHT_KEYS], dtype=float)
    return float(np.mean((z > 0) == (y == 1)))


def green_fit(body: dict) -> dict:
    """Propose new weights from the recorded choices. Nothing is saved: a person reviews them."""
    from src import feedback as fb
    prefs = fb.load_preferences(CFG)
    if len(prefs) < 3:
        raise ValueError(f"Only {len(prefs)} route choices recorded; at least 3 are needed to fit. "
                         "Ask for a Greenest route and say which one you would take.")
    prior, _ = fb.current_weights(CFG)
    fit = fb.fit_weights(prefs, prior, l2=float(body.get("l2", 1.0)))
    return {"current": prior, "current_accuracy": _accuracy(prefs, prior),
            "proposed": {k: round(fit[k], 3) for k in fb.WEIGHT_KEYS},
            "proposed_accuracy": fit["train_accuracy"], "sharpness": round(fit["sharpness"], 3),
            "n_preferences": fit["n_preferences"], "converged": fit["converged"]}


def _reapply_green():
    try:
        GREEN_APPLY.update(status="running", error=None)
        t0 = time.perf_counter()
        done = []
        for which in ("central", "city"):
            if which in GREEN_IN and STATE.get(which) is not None:
                apply_green(which)
                done.append(which)
        GREEN_APPLY.update(status="idle", pending_flags=0,
                           last={"at": time.strftime("%Y-%m-%d %H:%M:%S"), "graphs": done,
                                 "seconds": round(time.perf_counter() - t0)})
        print(f"[web] green model re-applied on {done}", flush=True)
    except Exception as e:  # noqa: BLE001
        GREEN_APPLY.update(status="error", error=str(e))
        traceback.print_exc()


def green_apply(body: dict) -> dict:
    """Save reviewed (possibly hand-edited) weights and use them for the greenest route.
    With no weights in the body, only the road flags are re-applied."""
    from src import feedback as fb
    if GREEN_APPLY["status"] == "running":
        raise ValueError("The green model is already being updated.")
    if body.get("weights"):
        w = {k: float(body["weights"][k]) for k in fb.WEIGHT_KEYS}
        if any(not (0 <= x <= 20) for x in w.values()):
            raise ValueError("Each weight must be between 0 and 20.")
        prefs = fb.load_preferences(CFG)
        fb.save_weights(CFG, {**w, "n_preferences": len(prefs), "train_accuracy": _accuracy(prefs, w),
                              "reviewed_by": f"web:{_user(body)}", "edited_by_hand": bool(body.get("edited")),
                              "prior": fb.current_weights(CFG)[0]})
    GREEN_APPLY["status"] = "running"
    threading.Thread(target=_reapply_green, daemon=True).start()
    return {"started": True}


def green_reset(body: dict) -> dict:
    p = PROJECT_ROOT / CFG["green"]["learned_weights"]
    if p.exists():
        p.replace(p.with_suffix(f".{time.strftime('%Y%m%d-%H%M%S')}.bak"))
    return green_apply({})


MODES = {"shortest": route_shortest, "greenest": route_greenest, "safest": route_safest,
         "optimal": route_optimal}


# --------------------------------------------------------------------------- HTTP
class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(STATIC), **k)

    def log_message(self, fmt, *args):
        line = str(args[0]) if args else ""
        if "/api/" in line and "/api/status" not in line:
            sys.stderr.write("[web] " + (fmt % args) + "\n")

    def end_headers(self):
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")   # always revalidate the page, CSS and JS
        super().end_headers()

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/favicon.ico":
            self.send_response(204)
            return self.end_headers()
        if u.path.startswith("/assets/"):
            f = (ASSETS / u.path[len("/assets/"):]).resolve()
            if f.parent != ASSETS.resolve() or not f.is_file():
                return self.send_error(404)
            data = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", self.guess_type(str(f)))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return self.wfile.write(data)
        if u.path == "/review":
            self.path = "/review.html"
            return super().do_GET()
        if u.path in ("/models", "/feedback"):
            self.path = "/models.html"
            return super().do_GET()
        if u.path in ("/api/whatshere", "/api/layer/hazards", "/api/layer/aqi"):
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/api/whatshere":
                    return self._json(whats_here(float(q["lat"]), float(q["lon"])))
                if u.path == "/api/layer/hazards":
                    return self._json(layer_hazards())
                return self._json(layer_aqi(q))
            except (KeyError, ValueError) as e:
                return self._json({"error": f"bad request: {e}"}, 400)
            except BlockingIOError as e:
                return self._json({"error": str(e), "loading": True}, 503)
        if u.path == "/api/model/hazard":
            return self._json(hazard_model_status())
        if u.path == "/api/model/green":
            return self._json(green_status())
        if u.path == "/api/model/overview":
            return self._json(overview())
        if u.path == "/api/review/queue":
            return self._json(review_queue())
        if u.path.startswith("/api/review/photo/"):
            pid = u.path.rsplit("/", 1)[-1]
            p = _bb().photos().get(pid)
            f = (PROJECT_ROOT / p["file"]).resolve() if p and p.get("file") else None
            uploads = (PROJECT_ROOT / CFG["safety"]["uploads_dir"]).resolve()
            if not f or uploads not in f.parents or not f.is_file():
                return self.send_error(404)
            data = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return self.wfile.write(data)
        if u.path == "/api/places":
            return self._json({"places": PLACES})
        if u.path == "/api/status":
            return self._json({"central": STATE["central_status"], "city": STATE["city_status"],
                               "city_green": STATE["city_green_status"],
                               "errors": STATE["errors"]})
        if u.path == "/api/route":
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            mode = q.get("mode", "shortest")
            if mode not in MODES:
                return self._json({"error": f"unknown mode {mode!r}"}, 400)
            try:
                o, d = resolve(q.get("from", "")), resolve(q.get("to", ""))
                if (o[1], o[2]) == (d[1], d[2]):
                    return self._json({"error": "Source and destination are the same place."}, 400)
                t0 = time.perf_counter()
                if mode == "greenest":
                    strength = q.get("strength", "balanced")
                    if strength not in STRENGTHS:
                        return self._json({"error": f"unknown strength {strength!r}; choose from {STRENGTHS}"}, 400)
                    res = route_greenest(o, d, strength)
                elif mode == "safest":
                    avoid = q.get("avoid", "normal")
                    if avoid not in AVOID:
                        return self._json({"error": f"unknown avoid level {avoid!r}; choose from {AVOID}"}, 400)
                    res = route_safest(o, d, avoid)
                elif mode == "optimal":
                    prefer = q.get("prefer", "balanced")
                    if prefer not in PREFER:
                        return self._json({"error": f"unknown preference {prefer!r}; choose from {PREFER}"}, 400)
                    res = route_optimal(o, d, prefer)
                else:
                    res = MODES[mode](o, d)
                res.update(mode=mode, origin={"name": o[0], "lat": o[1], "lon": o[2]},
                           destination={"name": d[0], "lat": d[1], "lon": d[2]},
                           compute_s=round(time.perf_counter() - t0, 2))
                return self._json(res)
            except ValueError as e:
                return self._json({"error": str(e)}, 400)
            except BlockingIOError as e:
                return self._json({"error": str(e), "loading": True}, 503)
            except LookupError as e:
                return self._json({"error": str(e)}, 503)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                return self._json({"error": f"Routing failed: {e}"}, 500)
        return super().do_GET()


def _post(self):
    u = urlparse(self.path)
    if u.path == "/api/report/photo":   # raw image bytes; lat/lon/name/user in the query string
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        n = int(self.headers.get("Content-Length") or 0)
        if n > 25_000_000:
            return self._json({"error": "Photo is larger than 25 MB."}, 413)
        data = self.rfile.read(n)
        try:
            return self._json(report_photo(data, q))
        except LookupError:
            return self._json({"error": "This photo has no GPS location. Click the map where you took it.",
                               "need_location": True}, 400)
        except ValueError as e:
            return self._json({"error": str(e)}, 400)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self._json({"error": f"Upload failed: {e}"}, 500)
    try:
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}") if n <= 100_000 else {}
    except ValueError:
        return self._json({"error": "bad JSON"}, 400)
    try:
        if u.path == "/api/review/decide":
            return self._json(review_decide(body))
        if u.path == "/api/report/confirm":
            return self._json(report_confirm(body))
        if u.path == "/api/model/hazard/train":
            if TRAIN["status"] == "running":
                return self._json({"error": "Training is already running."}, 409)
            start_training(bool(body.get("force")))
            return self._json({"started": True})
        if u.path == "/api/model/hazard/promote":
            return self._json(promote_model(body))
        if u.path == "/api/green/choice":
            return self._json(green_choice(body))
        if u.path == "/api/green/flag":
            return self._json(green_flag(body))
        if u.path == "/api/model/green/fit":
            return self._json(green_fit(body))
        if u.path == "/api/model/green/apply":
            return self._json(green_apply(body))
        if u.path == "/api/model/green/reset":
            return self._json(green_reset(body))
        if u.path == "/api/review/update-map":
            if STATE["city_status"] != "ready":
                return self._json({"error": "The Bengaluru Urban graph is not loaded yet."}, 503)
            if MAP_STATE["status"] == "running":
                return self._json({"error": "The map is already being updated."}, 409)
            MAP_STATE["status"] = "running"
            threading.Thread(target=update_map, daemon=True).start()
            return self._json({"started": True})
    except (ValueError, KeyError) as e:
        return self._json({"error": str(e)}, 400)
    except LookupError as e:
        return self._json({"error": str(e)}, 503)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return self._json({"error": str(e)}, 500)
    return self._json({"error": "not found"}, 404)


Handler.do_POST = _post


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-city", action="store_true",
                    help="do not load the Bengaluru Urban graph (saves several GB of RAM; no safest route)")
    a = ap.parse_args()

    def loader():
        load_central()
        if a.no_city:
            STATE["city_status"] = "disabled"
            STATE["city_green_status"] = "disabled"
        else:
            load_city()

    threading.Thread(target=loader, daemon=True).start()
    # the default listen backlog (5) overflows when a page loads several files while background
    # route requests are running, and the browser then sees "connection refused"
    ThreadingHTTPServer.request_queue_size = 128
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"[web] {len(PLACES)} places; open http://localhost:{a.port}  (graphs load in the background)",
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
