"""Compare the SHORTEST and SAFEST routes (Route 3), same interface as Routes 1 and 2.

Examples:
    python scripts/run_safest.py --all-pairs
    python scripts/run_safest.py --pair majestic_to_silk_board
    python scripts/run_safest.py --origin 12.9767,77.5713 --destination 12.9172,77.6228
    python scripts/run_safest.py --from "Whitefield" --to "Electronic City"      (place names)
    python scripts/run_safest.py --pair majestic_to_silk_board --avoid strong   (avoid potholes harder)

--avoid normal|strong|maximum (config safety.pothole_avoidance): how much detour one pothole is
worth (1, 3 or 10 km). Non-normal runs write results/safest_<pair>_avoid-<level>.html.

For every trip it finds candidate routes (shortest, fastest, safest and alternatives), counts the
potholes, cracks and speed breakers each meets (CV detector + human review + OpenStreetMap), plus
unpaved / badly surfaced road, and ranks them by safety cost = km + hazard penalties. Rank 1 is
the safest. Works anywhere in Bengaluru Urban (road graph: src/city_graph.py; hazard layer:
scripts/hazard_agents.py map).

Outputs (like run_shortest.py / run_greenest.py):
    results/safest_<pair>.html   map: shortest (grey), safest (orange), other candidates, hazard dots
    results/safest_routes.json   summary of every trip
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import hazards as hz  # noqa: E402
from src.city_graph import load_city_graph  # noqa: E402
from src.road_network import merge_route_rows, PROJECT_ROOT, load_config, snap_to_node  # noqa: E402
from src.visualization import compare_map  # noqa: E402

OTHER_COLOURS = ["#2563eb", "#9333ea", "#0891b2", "#be123c"]
KEYS = ("dist_km", "time_min", "pothole", "crack", "speed_breaker", "hazards", "hazards_per_km",
        "unpaved_km", "poor_surface_km", "photo_coverage", "hazard_cost_m", "safety_cost_km")


def _latlon(s: str) -> tuple[float, float]:
    lat, lon = (float(x) for x in s.split(","))
    return lat, lon


def _place(text: str) -> tuple[float, float]:
    if re.fullmatch(r"\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?\s*", text):
        return _latlon(text)
    import osmnx as ox
    return ox.geocode(f"{text}, Bengaluru Urban, Karnataka, India")


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40]


def _fmt(x: dict) -> str:
    return (f"{x['dist_km']:6.2f} km  {x['time_min']:5.1f} min  potholes {x['pothole']:4.1f}  "
            f"cracks {x['crack']:4.1f}  speed breakers {x['speed_breaker']:4.1f}  "
            f"unpaved {x['unpaved_km']:4.2f} km  photographed {100 * x['photo_coverage']:3.0f}%")


def _summary(x: dict) -> dict:
    return {"name": x["name"], "rank": x["rank"], **{k: round(float(x[k]), 4) for k in KEYS},
            "flags": len(x["flags"])}


def run_one(G, cfg, pts, key, o_name, o, d_name, d, n_alt: int, avoid: str = "normal") -> dict:
    s, ds = snap_to_node(G, *o)
    t, dt = snap_to_node(G, *d)
    cost = "safe_cost" if avoid == "normal" else f"safe_cost_{avoid}"
    ranked = hz.rank_routes(G, hz.candidate_routes(G, s, t, n_alt, cost=cost), pts, cost=cost)
    sh = next(x for x in ranked if "shortest" in x["name"])
    sf = ranked[0]
    print(f"\n=== {o_name} -> {d_name} ===   (snapped {ds:.0f} m / {dt:.0f} m)")
    print(f"  shortest  {_fmt(sh)}")
    print(f"  safest    {_fmt(sf)}   [{sf['name']}]")
    if sf is sh:
        print("  the shortest route is also the safest")
    else:
        print(f"  safest is {100 * (sf['dist_km'] / sh['dist_km'] - 1):+.1f}% distance, "
              f"{sf['pothole'] - sh['pothole']:+.1f} potholes, "
              f"{sf['speed_breaker'] - sh['speed_breaker']:+.1f} speed breakers, "
              f"{sf['crack'] - sh['crack']:+.1f} cracks, unpaved {sf['unpaved_km'] - sh['unpaved_km']:+.2f} km")
    print("  all candidates (rank by safety cost = km + hazard penalties):")
    for x in ranked:
        print(f"    #{x['rank']} {x['name']:30s} {x['dist_km']:6.2f} km  potholes {x['pothole']:4.1f}  "
              f"speed breakers {x['speed_breaker']:4.1f}  cracks {x['crack']:4.1f}  "
              f"safety cost {x['safety_cost_km']:6.2f} km")
    cov = max(x["photo_coverage"] for x in ranked)
    if cov < 0.5:
        print(f"  note: at most {100 * cov:.0f}% of these routes has been photographed; "
              "unphotographed roads count as hazard-free")

    routes = [(sh["route"], "#6b7280", f"Shortest: {sh['dist_km']:.2f} km, {sh['pothole']:.0f} potholes, "
                                       f"{sh['speed_breaker']:.0f} speed breakers")]
    if sf is not sh:
        routes.append((sf["route"], "#ea580c", f"Safest: {sf['dist_km']:.2f} km, {sf['pothole']:.0f} "
                                               f"potholes, {sf['speed_breaker']:.0f} speed breakers"))
    others = [x for x in ranked if x is not sh and x is not sf]
    for i, x in enumerate(others):
        routes.append((x["route"], OTHER_COLOURS[i % len(OTHER_COLOURS)],
                       f"#{x['rank']} {x['name']}: {x['dist_km']:.2f} km"))
    seen, markers = set(), []
    for x in (sh, sf):
        for f in x["flags"]:
            k = (round(f["lat"], 6), round(f["lon"], 6), f["cls"])
            if k not in seen:
                seen.add(k)
                markers.append((f["lat"], f["lon"], hz.COLOURS[f["cls"]],
                                f"{f['cls']} (p={f['weight']:.2f}, {f['n_obs']} obs, {f['sources']})"))
    notes = (f"shortest: {sh['dist_km']:.2f} km, {sh['hazards']:.1f} expected hazards<br>"
             f"safest: {sf['dist_km']:.2f} km, {sf['hazards']:.1f} expected hazards "
             f"(rank 1 of {len(ranked)} candidates)<br>"
             f"dots: <span style='color:{hz.COLOURS['pothole']}'>pothole</span>, "
             f"<span style='color:{hz.COLOURS['crack']}'>crack</span>, "
             f"<span style='color:{hz.COLOURS['speed_breaker']}'>speed breaker</span>; "
             f"photographed: {100 * cov:.0f}% of the best-covered route")
    suffix = "" if avoid == "normal" else f"_avoid-{avoid}"
    out = PROJECT_ROOT / cfg["paths"]["results_dir"] / f"safest_{key}{suffix}.html"
    compare_map(G, routes, out, o_name, d_name, notes, tiles=cfg.get("map", {}).get("tiles", "esri_street"),
                markers=markers,
                data_note="hazards: YOLO road-hazard detector + human review, OSM traffic_calming & surface")
    print(f"  map       {out.relative_to(PROJECT_ROOT)}")
    return {"pair": key + suffix, "avoid": avoid, "origin": [o_name, *o], "destination": [d_name, *d],
            "shortest": _summary(sh), "safest": _summary(sf),
            "candidates": [_summary(x) for x in ranked], "map": str(out.relative_to(PROJECT_ROOT))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", help="named OD pair from config.yaml")
    ap.add_argument("--all-pairs", action="store_true", help="run every named pair in config.yaml")
    ap.add_argument("--demo", action="store_true",
                    help="run the pothole showcase trips (config safety.demo_pairs): photographed "
                         "roads where a detected pothole changes the safest route")
    ap.add_argument("--origin", type=_latlon, help="lat,lon")
    ap.add_argument("--destination", type=_latlon, help="lat,lon")
    ap.add_argument("--from", dest="from_", help="place name or lat,lon (anywhere in Bengaluru Urban)")
    ap.add_argument("--to", help="place name or lat,lon")
    ap.add_argument("--alternatives", type=int, default=2)
    ap.add_argument("--avoid", default="normal",
                    help="pothole avoidance: normal, strong or maximum (config safety.pothole_avoidance)")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    levels = cfg["safety"].get("pothole_avoidance") or {"normal": cfg["safety"]["penalty_m"]}
    if a.avoid not in levels:
        ap.error(f"unknown --avoid {a.avoid!r}; choose from {list(levels)}")

    jobs = []
    pairs = {**cfg["od_pairs"], **(cfg["safety"].get("demo_pairs") or {})}
    if a.all_pairs or a.pair or a.demo:
        keys = (list(cfg["od_pairs"]) if a.all_pairs else []) + \
               (list(cfg["safety"].get("demo_pairs") or {}) if a.demo else []) + ([a.pair] if a.pair else [])
        for k in keys:
            if k not in pairs:
                ap.error(f"unknown pair {k!r}; choose from {list(pairs)}")
            p = pairs[k]
            jobs.append((k, p["origin"]["name"], (p["origin"]["lat"], p["origin"]["lon"]),
                         p["destination"]["name"], (p["destination"]["lat"], p["destination"]["lon"])))
    elif a.origin and a.destination:
        jobs.append(("custom", "Origin", a.origin, "Destination", a.destination))
    elif a.from_ and a.to:
        jobs.append((f"{_slug(a.from_)}_to_{_slug(a.to)}", a.from_, _place(a.from_), a.to, _place(a.to)))
    else:
        ap.error("give --pair NAME, --all-pairs, --demo, --origin and --destination, or --from and --to")

    t0 = time.perf_counter()
    G = load_city_graph(cfg)
    pts = hz.apply_layer(G, cfg)
    if a.avoid != "normal":
        hz.add_safety_variant(G, f"safe_cost_{a.avoid}", levels[a.avoid], cfg["safety"]["surface_penalty"])
        print(f"pothole avoidance: {a.avoid} {levels[a.avoid]}")
    summ = json.loads((PROJECT_ROOT / cfg["safety"]["hazards_dir"] / "summary.json").read_text())
    reg_p = PROJECT_ROOT / cfg["safety"]["registry"]
    model = json.loads(reg_p.read_text())["champion"] if reg_p.exists() else cfg["safety"]["model"]
    print(f"Bengaluru Urban road graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges "
          f"({time.perf_counter() - t0:.0f} s); hazard layer updated {summ['updated']}; "
          f"detector {model}")
    rows = [run_one(G, cfg, pts, *j, n_alt=a.alternatives, avoid=a.avoid) for j in jobs]
    out = PROJECT_ROOT / cfg["paths"]["results_dir"] / "safest_routes.json"
    out.write_text(json.dumps({"detector": model, "hazard_layer": summ, "penalty_m": levels[a.avoid], "avoid": a.avoid,
                               "surface_penalty": cfg["safety"]["surface_penalty"],
                               "routes": merge_route_rows(out, rows)},
                              indent=2, default=str))
    print(f"\nsummary saved -> {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
