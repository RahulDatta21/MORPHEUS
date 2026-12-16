"""Collect Mapillary street photos ALONG the named trips' routes (Route 3 coverage).

    python scripts/collect_along_routes.py                       # every pair in config od_pairs
    python scripts/collect_along_routes.py --pair majestic_to_hebbal --per-route 80
    python scripts/collect_along_routes.py --dry-run             # only count tiles, download nothing

For each trip the shortest, fastest and safest routes are computed on the Bengaluru Urban graph.
Only the ~1 km Mapillary tiles those routes cross are searched, and only photos within
--near-m metres of a route are kept, so the photos show the roads the trips actually use.
After download the usual pipeline runs: ingest (GPS) -> detect (active model). Mapillary
detections always wait for a person's review (`hazard_agents.py review`), then `map`.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import hazard_agents as ag  # noqa: E402
from src import hazards as hz  # noqa: E402
from src.city_graph import load_city_graph  # noqa: E402
from src.road_network import load_config, snap_to_node  # noqa: E402
from src.routes import astar, shortest  # noqa: E402
from src.visualization import route_latlon  # noqa: E402

STEP = 0.01   # Mapillary search tile (degrees), as in CollectorAgent


def route_points(G, pair: dict) -> list[tuple[float, float]]:
    s = snap_to_node(G, pair["origin"]["lat"], pair["origin"]["lon"])[0]
    t = snap_to_node(G, pair["destination"]["lat"], pair["destination"]["lon"])[0]
    pts = []
    for r in (shortest(G, s, t), astar(G, s, t, weight="travel_time"), hz.safest(G, s, t)):
        if r.found:
            pts += route_latlon(G, r)
    return pts


def densify(pts, every_m: float = 20.0):
    out = []
    for (a, b), (c, d) in zip(pts, pts[1:]):
        n = max(1, int(ag.metres(a, b, c, d) / every_m))
        out += [(a + (c - a) * k / n, b + (d - b) * k / n) for k in range(n)]
    return out + pts[-1:]


def corridor(pts):
    """(tiles the route crosses, near(lat, lon) test) for a list of (lat, lon) route points."""
    tl = sorted({(math.floor(lo / STEP) * STEP, math.floor(la / STEP) * STEP) for la, lo in pts})
    tile_list = [(x, y, x + STEP, y + STEP) for x, y in tl]
    lat0 = np.mean([p[0] for p in pts])
    k = 111_320.0
    xy = np.array([(lo * k * math.cos(math.radians(lat0)), la * k) for la, lo in pts])
    tree = cKDTree(xy)
    return tile_list, (lambda la, lo, r: tree.query((lo * k * math.cos(math.radians(lat0)), la * k))[0] <= r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", action="append", help="named pair (repeatable); default: all od_pairs")
    ap.add_argument("--per-route", type=int, default=80, help="max new photos per trip")
    ap.add_argument("--spacing", type=float, default=60.0, help="min metres between photos")
    ap.add_argument("--near-m", type=float, default=40.0, help="max distance from a route")
    ap.add_argument("--since", default="2024-01-01")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    if not a.dry_run and not ag.mapillary_token():
        sys.exit(f"no Mapillary token: save it in {ag.TOKEN_FILE} (see docs/mapillary_setup.md)")
    keys = a.pair or list(cfg["od_pairs"])
    G = load_city_graph(cfg)
    hz.apply_layer(G, cfg)                          # safe_cost for the safest route
    bb = ag.Blackboard(cfg)
    total = 0
    for k in keys:
        p = cfg["od_pairs"][k]
        pts = densify(route_points(G, p))
        tile_list, near = corridor(pts)
        print(f"=== {p['origin']['name']} -> {p['destination']['name']}: {len(tile_list)} tiles")
        if a.dry_run:
            continue
        n = ag.CollectorAgent(bb).run(None, a.per_route, a.spacing, a.since, tile_list=tile_list,
                                      near=lambda la, lo: near(la, lo, a.near_m))
        total += n
    if total:
        ag.IngestAgent(bb).run()
        ag.DetectorAgent(bb).run()
    print(f"\n{total} new photos. Next: hazard_agents.py review, then hazard_agents.py map")


if __name__ == "__main__":
    main()
