"""Build, cache and load the Bengaluru drive road graph from OpenStreetMap via OSMnx.

Pipeline (build_graph):
    1. Download the drive network around the configured centre (OSMnx -> Overpass API).
       Overpass responses are cached on disk (data/raw/osmnx_cache) and the raw graph is
       saved to data/raw so repeat runs do not hit the API again.
    2. Keep the largest STRONGLY connected component (every node can reach every other).
    3. Add inferred speeds (speed_kph) and travel times (travel_time, seconds) with OSMnx,
       and record per edge whether the speed came from an OSM ``maxspeed`` tag or was imputed.
    4. Project to the local UTM CRS (metric x/y; original lon/lat kept on every node).
    5. Collapse parallel edges into a simple DiGraph, keeping the lowest-length edge.
    6. Save to data/processed as GraphML.

Speeds and travel times are INFERRED estimates, not measurements and not real-time traffic.
Data: (c) OpenStreetMap contributors, ODbL.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import date
from pathlib import Path

import networkx as nx
import osmnx as ox
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OSM_ATTRIBUTION = "© OpenStreetMap contributors (ODbL)"


# --------------------------------------------------------------------------- config
def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def merge_route_rows(path: Path, rows: list[dict], key: str = "routes") -> list[dict]:
    """Rows of an existing results/*_routes.json with this run's rows put in place (matched by
    "pair"), so running one trip doesn't wipe the others. `key` = where the list sits in the file
    (None: the file is the list itself)."""
    old = []
    if path.exists():
        try:
            d = json.loads(path.read_text())
            old = d if key is None else d.get(key, [])
        except (ValueError, AttributeError):
            old = []
    new = {r["pair"]: r for r in rows}
    out = [new.pop(r["pair"]) if r.get("pair") in new else r for r in old if isinstance(r, dict)]
    return out + list(new.values())


def _p(cfg: dict, key: str) -> Path:
    return PROJECT_ROOT / cfg["paths"][key]


def _configure_osmnx(cfg: dict) -> None:
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(_p(cfg, "osmnx_cache"))
    ox.settings.log_console = False
    ox.settings.requests_timeout = 300
    # OSMnx checks the Overpass /status endpoint and pauses when rate-limited.
    ox.settings.overpass_rate_limit = True


# --------------------------------------------------------------------------- speeds
_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")


def _tag_is_numeric_speed(value) -> bool:
    """True if an OSM maxspeed value (str or list of str) contains a parseable number."""
    values = value if isinstance(value, list) else [value]
    return any(isinstance(v, str) and _NUM_RE.search(v) for v in values)


def _mark_speed_source(G: nx.MultiDiGraph) -> None:
    for _, _, d in G.edges(data=True):
        d["speed_source"] = "osm_maxspeed_tag" if _tag_is_numeric_speed(d.get("maxspeed")) else "imputed_osmnx"


# --------------------------------------------------------------------------- simplify
def to_simple_digraph(G: nx.MultiDiGraph) -> nx.DiGraph:
    """Collapse parallel edges u->v into one, keeping the edge with the lowest length."""
    D = nx.DiGraph()
    D.graph.update(G.graph)
    D.add_nodes_from(G.nodes(data=True))
    for u, v, d in G.edges(data=True):
        if u == v:  # self-loops never lie on a shortest path
            continue
        if not D.has_edge(u, v) or d["length"] < D[u][v]["length"]:
            D.add_edge(u, v, **d)
    return D


def _digraph_to_multi(D: nx.DiGraph) -> nx.MultiDiGraph:
    M = nx.MultiDiGraph()
    M.graph.update(D.graph)
    M.add_nodes_from(D.nodes(data=True))
    M.add_edges_from((u, v, 0, d) for u, v, d in D.edges(data=True))
    return M


# --------------------------------------------------------------------------- build / io
def build_graph(cfg: dict | None = None, force_download: bool = False) -> nx.DiGraph:
    cfg = cfg or load_config()
    _configure_osmnx(cfg)
    sa = cfg["study_area"]
    raw_path = _p(cfg, "raw_graph")

    if raw_path.exists() and not force_download:
        print(f"[build] loading cached raw graph {raw_path.relative_to(PROJECT_ROOT)}")
        G = ox.load_graphml(raw_path)
        retrieved = json.loads(_p(cfg, "graph_meta").read_text())["retrieval_date"] \
            if _p(cfg, "graph_meta").exists() else "unknown"
    else:
        print(f"[build] downloading OSM '{cfg['network_type']}' network, centre "
              f"({sa['center_lat']}, {sa['center_lon']}), radius {sa['radius_m']} m ...")
        G = ox.graph_from_point((sa["center_lat"], sa["center_lon"]), dist=sa["radius_m"],
                                network_type=cfg["network_type"], simplify=True)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        ox.save_graphml(G, raw_path)
        retrieved = date.today().isoformat()
    print(f"[build] raw graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    G = ox.truncate.largest_component(G, strongly=True)
    print(f"[build] largest strongly connected component: {G.number_of_nodes()} nodes, "
          f"{G.number_of_edges()} edges")

    G = ox.routing.add_edge_speeds(G)         # speed_kph: maxspeed tag, else per-highway mean
    G = ox.routing.add_edge_travel_times(G)   # travel_time (s) = length / speed
    _mark_speed_source(G)

    for n, d in G.nodes(data=True):           # keep geographic coords through projection
        d["lat"], d["lon"] = float(d["y"]), float(d["x"])
    G = ox.project_graph(G)

    D = to_simple_digraph(G)
    D.graph["retrieval_date"] = retrieved
    D.graph["attribution"] = OSM_ATTRIBUTION

    out = _p(cfg, "processed_graph")
    out.parent.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(_digraph_to_multi(D), out)
    _p(cfg, "graph_meta").write_text(json.dumps({
        "retrieval_date": retrieved, "source": "OpenStreetMap via OSMnx/Overpass",
        "osmnx_version": ox.__version__, "study_area": sa, "network_type": cfg["network_type"],
        "attribution": OSM_ATTRIBUTION}, indent=2))
    print(f"[build] saved processed graph -> {out.relative_to(PROJECT_ROOT)}")
    return D


def load_graph(cfg: dict | None = None) -> nx.DiGraph:
    """Load the processed graph as a simple DiGraph (build it first if missing)."""
    cfg = cfg or load_config()
    path = _p(cfg, "processed_graph")
    if not path.exists():
        return build_graph(cfg)
    M = ox.load_graphml(path, node_dtypes={"lat": float, "lon": float})
    D = nx.DiGraph()
    D.graph.update(M.graph)
    D.add_nodes_from(M.nodes(data=True))
    D.add_edges_from((u, v, d) for u, v, _, d in M.edges(keys=True, data=True))
    return D


# --------------------------------------------------------------------------- report
def _hwy_label(h) -> str:
    return "|".join(sorted(h)) if isinstance(h, list) else str(h)


def graph_report(G: nx.DiGraph) -> dict:
    attrs = sorted({k for _, _, d in G.edges(data=True) for k in d})
    hwy = Counter(_hwy_label(d.get("highway")) for _, _, d in G.edges(data=True))
    src = Counter(d.get("speed_source") for _, _, d in G.edges(data=True))
    m = G.number_of_edges()
    rep = {
        "nodes": G.number_of_nodes(),
        "edges": m,
        "strongly_connected": nx.is_strongly_connected(G),
        "crs": str(G.graph.get("crs")),
        "retrieval_date": G.graph.get("retrieval_date"),
        "edge_attributes": attrs,
        "road_type_counts": dict(hwy.most_common()),
        "speed_source_counts": dict(src),
        "speed_source_share": {k: v / m for k, v in src.items()},
        "total_length_km": sum(d["length"] for _, _, d in G.edges(data=True)) / 1000,
    }
    return rep


def print_graph_report(G: nx.DiGraph) -> dict:
    r = graph_report(G)
    print("=" * 70)
    print("GRAPH REPORT")
    print("=" * 70)
    print(f"nodes                 : {r['nodes']}")
    print(f"edges (directed)      : {r['edges']}")
    print(f"strongly connected    : {r['strongly_connected']}")
    print(f"CRS                   : {r['crs']}")
    print(f"OSM retrieval date    : {r['retrieval_date']}")
    print(f"total edge length     : {r['total_length_km']:.1f} km")
    print(f"edge attributes       : {', '.join(r['edge_attributes'])}")
    print("road-type counts (highway tag, edges):")
    for k, v in r["road_type_counts"].items():
        print(f"    {k:<40s} {v:>7d}")
    print("speed source (edges):")
    for k, v in r["speed_source_counts"].items():
        print(f"    {k:<20s} {v:>7d}  ({100 * r['speed_source_share'][k]:.1f}%)")
    print("=" * 70)
    return r


# --------------------------------------------------------------------------- snapping
def snap_to_node(G: nx.DiGraph, lat: float, lon: float):
    """Return (node, snap_distance_m): nearest graph node to (lat, lon) and the great-circle
    distance from the query point to that node."""
    from pyproj import Transformer
    from src.routes import EARTH_RADIUS_M

    tr = Transformer.from_crs("EPSG:4326", G.graph["crs"], always_xy=True)
    x, y = tr.transform(lon, lat)
    node = ox.distance.nearest_nodes(G, X=x, Y=y)   # projected graph -> KD-tree, no sklearn
    nd = G.nodes[node]
    p1, p2 = math.radians(lat), math.radians(nd["lat"])
    dphi, dlmb = p2 - p1, math.radians(nd["lon"] - lon)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return node, 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))
