"""Compare the SHORTEST and GREENEST routes, save a map, optionally record which one you prefer.

Examples:
    python scripts/run_greenest.py --all-pairs
    python scripts/run_greenest.py --pair majestic_to_silk_board --when 2026-03
    python scripts/run_greenest.py --pair hebbal_to_silk_board --ask      # human feedback
    python scripts/run_greenest.py --origin 12.9767,77.5713 --destination 12.9172,77.6228

--when: 'YYYY-MM-DD' (that day's city level), 'YYYY-MM' (monthly mean) or omitted (annual mean).
Weights: learned from feedback if data/processed/green_weights.json exists, else config.yaml.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import feedback as fb  # noqa: E402
from src.green import greenest, prepare_graph, route_features  # noqa: E402
from src.road_network import merge_route_rows, PROJECT_ROOT, load_config, load_graph, snap_to_node  # noqa: E402
from src.routes import shortest  # noqa: E402
from src.visualization import compare_map  # noqa: E402


def _latlon(s: str) -> tuple[float, float]:
    lat, lon = (float(x) for x in s.split(","))
    return lat, lon


def _fmt(f: dict) -> str:
    return (f"{f['dist_km']:6.2f} km  {f['time_min']:5.1f} min  mean AQI {f['mean_aqi']:5.1f}  "
            f"max AQI {f['max_aqi']:5.1f}  green-driveway {100 * f['green_share']:4.1f}%  "
            f"expected km over AQI 100 {f['over_km']:5.2f}")


def run_one(G, cfg, key, o_name, o, d_name, d, ask: bool, user: str, when) -> dict:
    s, _ = snap_to_node(G, *o)
    t, _ = snap_to_node(G, *d)
    rs, rg = shortest(G, s, t), greenest(G, s, t)
    fs, fg = route_features(G, rs), route_features(G, rg)
    print(f"\n=== {o_name} -> {d_name} ===")
    print(f"  shortest  {_fmt(fs)}")
    print(f"  greenest  {_fmt(fg)}")
    extra = 100 * (fg["dist_km"] / fs["dist_km"] - 1)
    print(f"  greenest is {extra:+.1f}% distance, mean AQI {fg['mean_aqi'] - fs['mean_aqi']:+.1f}, "
          f"green-driveway share {100 * (fg['green_share'] - fs['green_share']):+.1f} pts")
    notes = (f"shortest: {fs['dist_km']:.2f} km, mean AQI {fs['mean_aqi']:.0f}<br>"
             f"greenest: {fg['dist_km']:.2f} km, mean AQI {fg['mean_aqi']:.0f}, "
             f"green-driveway {100 * fg['green_share']:.0f}%<br>"
             f"air-quality period: {G.graph['green_when']}; AQI is a model estimate")
    out = PROJECT_ROOT / cfg["paths"]["results_dir"] / f"greenest_{key}.html"
    compare_map(G, [(rs, "#6b7280", "Shortest"), (rg, "#16a34a", "Greenest")], out,
                o_name, d_name, notes, tiles=cfg.get("map", {}).get("tiles", "esri_street"))
    print(f"  map       {out.relative_to(PROJECT_ROOT)}")

    if ask:
        same = rs.path == rg.path
        if same:
            print("  (both routes are identical: nothing to choose)")
        else:
            a = input("  Which route would you take? [s]hortest / [g]reenest / [Enter] skip: ")
            a = a.strip().lower()[:1]
            if a in ("s", "g"):
                fb.record_preference(cfg, fs, fg, "a" if a == "s" else "b", user=user,
                                     context={"pair": key, "when": G.graph["green_when"],
                                              "a": "shortest", "b": "greenest",
                                              "weights_used": G.graph["green_weights"]})
                print("  recorded. Run scripts/green_feedback.py fit to update the weights.")
    return {"pair": key, "shortest": fs, "greenest": fg, "map": str(out.relative_to(PROJECT_ROOT))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair")
    ap.add_argument("--all-pairs", action="store_true")
    ap.add_argument("--origin", type=_latlon)
    ap.add_argument("--destination", type=_latlon)
    ap.add_argument("--when", default=None, help="YYYY-MM-DD or YYYY-MM (default: annual mean)")
    ap.add_argument("--ask", action="store_true", help="ask which route you prefer and record it")
    ap.add_argument("--user", default="anonymous")
    ap.add_argument("--model", choices=["auto", "ml", "lur"], default="auto",
                    help="air-quality model: ml (scripts/train_ml_model.py), lur (land-use "
                         "regression), auto = ml if trained")
    a = ap.parse_args()
    cfg = load_config()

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
    weights, source = fb.current_weights(cfg)
    info = prepare_graph(G, cfg, when=a.when, model=a.model, weights=weights,
                         edge_flags=fb.edge_flag_scores(cfg))
    aq_name = info["aq_model"]
    print(f"air-quality model: {aq_name}")
    print(f"weights {weights} ({source}); air quality: {info['when']}; "
          f"edge classes {info['class_share']}")
    rows = [run_one(G, cfg, *j, ask=a.ask, user=a.user, when=a.when) for j in jobs]
    out = PROJECT_ROOT / cfg["paths"]["results_dir"] / "greenest_routes.json"
    out.write_text(json.dumps({"aq_model": aq_name, "weights": weights, "weights_source": source,
                               "when": info["when"],
                               "routes": merge_route_rows(out, rows)}, indent=2, default=str))
    print(f"\nsummary saved -> {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
