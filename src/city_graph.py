"""Road graph for the whole Bengaluru Urban district (Route 3, safest route).

Same processing as src.road_network.build_graph (largest strongly connected component, inferred
speeds and travel times, UTM projection, simple DiGraph), but downloaded for the district
polygon and keeping the OSM tags that matter for road safety:
    ways:  surface (paved / unpaved / gravel ...), smoothness (good ... horrible), lit
    nodes: traffic_calming (bump, hump, table, rumble_strip ...), highway (crossing, signals)
Data: (c) OpenStreetMap contributors, ODbL.
"""
from __future__ import annotations

import json
from datetime import date

import networkx as nx
import osmnx as ox

from src.road_network import (OSM_ATTRIBUTION, PROJECT_ROOT, _configure_osmnx, _digraph_to_multi,
                              _mark_speed_source, load_config, to_simple_digraph)

EXTRA_WAY_TAGS = ["surface", "smoothness", "lit"]
EXTRA_NODE_TAGS = ["traffic_calming", "crossing"]


def _p(cfg, key):
    return PROJECT_ROOT / cfg["safety"][key]


def build_city_graph(cfg: dict | None = None, force_download: bool = False) -> nx.DiGraph:
    cfg = cfg or load_config()
    _configure_osmnx(cfg)
    for t in EXTRA_WAY_TAGS:
        if t not in ox.settings.useful_tags_way:
            ox.settings.useful_tags_way = list(ox.settings.useful_tags_way) + [t]
    for t in EXTRA_NODE_TAGS:
        if t not in ox.settings.useful_tags_node:
            ox.settings.useful_tags_node = list(ox.settings.useful_tags_node) + [t]
    place = cfg["safety"]["place"]
    raw = _p(cfg, "raw_graph")
    if raw.exists() and not force_download:
        print(f"[city] loading cached raw graph {raw.relative_to(PROJECT_ROOT)}")
        G = ox.load_graphml(raw)
        meta = _p(cfg, "graph_meta")
        retrieved = json.loads(meta.read_text())["retrieval_date"] if meta.exists() else "unknown"
    else:
        print(f"[city] downloading OSM '{cfg['network_type']}' network for {place} "
              "(large: several minutes) ...")
        G = ox.graph_from_place(place, network_type=cfg["network_type"], simplify=True,
                                retain_all=False)
        raw.parent.mkdir(parents=True, exist_ok=True)
        ox.save_graphml(G, raw)
        retrieved = date.today().isoformat()
    print(f"[city] raw graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    G = ox.truncate.largest_component(G, strongly=True)
    print(f"[city] largest strongly connected component: {G.number_of_nodes():,} nodes")
    G = ox.routing.add_edge_speeds(G)
    G = ox.routing.add_edge_travel_times(G)
    _mark_speed_source(G)
    for _, d in G.nodes(data=True):
        d["lat"], d["lon"] = float(d["y"]), float(d["x"])
    G = ox.project_graph(G)
    D = to_simple_digraph(G)
    D.graph["retrieval_date"] = retrieved
    D.graph["attribution"] = OSM_ATTRIBUTION
    out = _p(cfg, "graph")
    out.parent.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(_digraph_to_multi(D), out)
    _p(cfg, "graph_meta").write_text(json.dumps({
        "retrieval_date": retrieved, "place": place, "network_type": cfg["network_type"],
        "nodes": D.number_of_nodes(), "edges": D.number_of_edges(),
        "osmnx_version": ox.__version__, "attribution": OSM_ATTRIBUTION}, indent=2))
    print(f"[city] saved {out.relative_to(PROJECT_ROOT)}: {D.number_of_nodes():,} nodes, "
          f"{D.number_of_edges():,} edges")
    return D


def load_city_graph(cfg: dict | None = None) -> nx.DiGraph:
    cfg = cfg or load_config()
    path = _p(cfg, "graph")
    if not path.exists():
        return build_city_graph(cfg)
    M = ox.load_graphml(path, node_dtypes={"lat": float, "lon": float})
    D = nx.DiGraph()
    D.graph.update(M.graph)
    D.add_nodes_from(M.nodes(data=True))
    D.add_edges_from((u, v, d) for u, v, _, d in M.edges(keys=True, data=True))
    return D


if __name__ == "__main__":
    build_city_graph()
