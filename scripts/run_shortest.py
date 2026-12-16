"""Compute the SHORTEST (distance) route and save an HTML map to results/.

Examples:
    python scripts/run_shortest.py --pair majestic_to_silk_board
    python scripts/run_shortest.py --all-pairs
    python scripts/run_shortest.py --origin 12.9767,77.5713 --destination 12.9172,77.6228
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.road_network import merge_route_rows, PROJECT_ROOT, load_config, load_graph, snap_to_node  # noqa: E402
from src.routes import shortest  # noqa: E402
from src.visualization import route_map  # noqa: E402


def _latlon(s: str) -> tuple[float, float]:
    lat, lon = (float(x) for x in s.split(","))
    return lat, lon


def run_one(G, cfg, key, o_name, o, d_name, d) -> dict:
    s, s_snap = snap_to_node(G, *o)
    t, t_snap = snap_to_node(G, *d)
    r = shortest(G, s, t)
    print(f"\n=== {o_name} -> {d_name} ===")
    print(f"  origin      ({o[0]:.4f}, {o[1]:.4f}) -> node {s}, snapped {s_snap:.1f} m")
    print(f"  destination ({d[0]:.4f}, {d[1]:.4f}) -> node {t}, snapped {t_snap:.1f} m")
    if not r.found:
        print("  NO ROUTE FOUND")
        return {"pair": key, "found": False}
    print(f"  distance    {r.distance_m / 1000:.3f} km")
    print(f"  time        {r.time_s / 60:.1f} min  (INFERRED from OSM/imputed speeds, no traffic)")
    print(f"  path nodes  {len(r.path)}, nodes expanded {r.nodes_expanded}, "
          f"runtime {r.runtime_s * 1000:.1f} ms")
    out = PROJECT_ROOT / cfg["paths"]["results_dir"] / f"shortest_{key}.html"
    route_map(G, r, out, o_name, d_name, query_points=(o, d),
              tiles=cfg.get("map", {}).get("tiles", "esri_street"))
    print(f"  map         {out.relative_to(PROJECT_ROOT)}")
    return {"pair": key, "origin": o_name, "destination": d_name, "found": True,
            "origin_node": s, "destination_node": t,
            "origin_snap_m": s_snap, "destination_snap_m": t_snap,
            "distance_km": r.distance_m / 1000, "time_min_inferred": r.time_s / 60,
            "path_nodes": len(r.path), "nodes_expanded": r.nodes_expanded,
            "runtime_ms": r.runtime_s * 1000, "map": str(out.relative_to(PROJECT_ROOT))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", help="named OD pair from config.yaml")
    ap.add_argument("--all-pairs", action="store_true", help="run every named pair in config.yaml")
    ap.add_argument("--origin", type=_latlon, help="lat,lon")
    ap.add_argument("--destination", type=_latlon, help="lat,lon")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)

    jobs = []
    if a.all_pairs or a.pair:
        keys = list(cfg["od_pairs"]) if a.all_pairs else [a.pair]
        for k in keys:
            if k not in cfg["od_pairs"]:
                ap.error(f"unknown pair {k!r}; choose from {list(cfg['od_pairs'])}")
            p = cfg["od_pairs"][k]
            jobs.append((k, p["origin"]["name"], (p["origin"]["lat"], p["origin"]["lon"]),
                         p["destination"]["name"], (p["destination"]["lat"], p["destination"]["lon"])))
    elif a.origin and a.destination:
        jobs.append(("custom", "Origin", a.origin, "Destination", a.destination))
    else:
        ap.error("give --pair NAME, --all-pairs, or both --origin and --destination")

    G = load_graph(cfg)
    rows = [run_one(G, cfg, *j) for j in jobs]
    out = PROJECT_ROOT / cfg["paths"]["results_dir"] / "shortest_routes.json"
    out.write_text(json.dumps(merge_route_rows(out, rows, key=None), indent=2, default=str))
    print(f"\nsummary saved -> {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
