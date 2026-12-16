"""OPTIMAL routes (Route 4): Pareto-optimal trade-offs between Routes 1-3, found with NSGA-II.
Same interface as Routes 1-3.

Examples:
    python scripts/run_optimal.py --all-pairs
    python scripts/run_optimal.py --pair majestic_to_silk_board
    python scripts/run_optimal.py --demo                                   (pothole showcase trips)
    python scripts/run_optimal.py --origin 12.9767,77.5713 --destination 12.9172,77.6228
    python scripts/run_optimal.py --from "Whitefield" --to "Electronic City"
    python scripts/run_optimal.py --pair hebbal_to_silk_board --prefer safety       (or air, time)
    python scripts/run_optimal.py --pair hebbal_to_silk_board --prefer air=2,risk=2
    python scripts/run_optimal.py --pair majestic_to_hebbal --generations 50 --population 60

For every trip it
  1. takes the routes Routes 1-3 return (shortest, fastest, greenest at every pollution strength,
     safest at every pothole level) as the starting population,
  2. evolves it with NSGA-II on four objectives: distance, travel time, air-pollution exposure
     (Route 2's penalty) and road-hazard risk (Route 3's penalty),
  3. reports the Pareto front (every route no other route beats on all four), the best route
     for each objective, and a recommended compromise (closest to the ideal point; --prefer
     changes how much each objective counts).
Settings: config.yaml `optimal:`. Method: src/pareto.py and docs/route4_optimal_route.md.

Outputs (like the other run_*.py scripts):
    results/optimal_<pair>.html        map: recommended route + best route per objective
    figures/optimal_<pair>_pareto.png  the front (distance vs air, distance vs risk) + convergence
    results/optimal_routes.json        summary of every trip, the whole front included
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import hazards as hz  # noqa: E402
from src import pareto as P  # noqa: E402
from src.road_network import merge_route_rows, PROJECT_ROOT, load_config, snap_to_node  # noqa: E402
from src.visualization import compare_map  # noqa: E402

# recommended first, then the best route per objective
COLOURS = {"Recommended": "#7c3aed", "Shortest": "#6b7280", "Fastest": "#2563eb",
           "Cleanest air": "#16a34a", "Safest": "#ea580c"}
PREF_KEYS = {"dist": "dist_km", "distance": "dist_km", "time": "time_min", "air": "air_km",
             "risk": "risk_km", "safety": "risk_km"}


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


def _prefer(s: str) -> dict:
    out = {}
    for part in s.split(","):
        k, v = part.split("=")
        k = k.strip().lower()
        if k not in PREF_KEYS:
            raise argparse.ArgumentTypeError(f"unknown objective {k!r}; use dist, time, air, risk")
        out[PREF_KEYS[k]] = float(v)
    return out


def colour_of(label: str) -> str:
    return COLOURS.get(label.split(" ")[0] if label.startswith("Recommended") else label.split(" + ")[0],
                       "#0891b2")


def _fmt(d: dict) -> str:
    s = (f"{d['dist_km']:6.2f} km  {d['time_min']:5.1f} min  air {d['air_km']:6.2f}  "
         f"risk {d['risk_km']:5.2f}")
    if "mean_aqi" in d:
        s += f"  | mean AQI {d['mean_aqi']:5.1f}  green {100 * d['green_share']:3.0f}%"
    if "pothole" in d:
        s += f"  potholes {d['pothole']:3.1f}  breakers {d['speed_breaker']:3.1f}"
    return s


def plot_front(res: P.ParetoResult, out: Path, title: str) -> Path:
    """Static figure: two projections of the 4-D front (distance vs each penalty) and the
    hypervolume per generation. Grey = front, blue = Routes 1-3, violet = recommended."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    F = np.array([x.f for x in res.front])
    S = np.array([s.f for _, s in res.seeds])
    R = F[res.recommended]
    ink, ink2, grid = "#191919", "#666666", "#e5e5e5"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink,
                         "xtick.color": ink2, "ytick.color": ink2})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
    for ax, k, lab in ((axes[0], 2, "air-pollution exposure (Route 2 penalty, km-eq.)"),
                       (axes[1], 3, "road-hazard risk (Route 3 penalty, km-eq.)")):
        ax.scatter(F[:, 0], F[:, k], s=22, color="#9ca3af", edgecolor="white", linewidth=0.8,
                   label=f"Pareto front ({len(F)} routes)", zorder=2)
        ax.scatter(S[:, 0], S[:, k], s=46, color="#257de0", edgecolor="white", linewidth=1.5,
                   label="Routes 1-3 answers", zorder=3)
        ax.scatter([R[0]], [R[k]], s=90, color="#6a4ce2", marker="D", edgecolor="white",
                   linewidth=1.5, label="recommended", zorder=4)
        ax.set_xlabel("distance (km)")
        ax.set_ylabel(lab)
        ax.grid(color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="outside lower center", ncol=3)
    gens = [h["generation"] for h in res.history]
    hv = [h["hypervolume"] for h in res.history]
    ax = axes[2]
    ax.plot([0] + gens, [res.hv_seeds] + hv, color="#6a4ce2", linewidth=2)
    ax.axhline(res.hv_seeds, color=ink2, linewidth=1, linestyle="--")
    ax.text(gens[-1] if gens else 0, res.hv_seeds, "Routes 1-3 alone", ha="right", va="bottom",
            color=ink2)
    if gens:
        ax.text(gens[-1], hv[-1], f"NSGA-II {hv[-1]:.2f}", ha="right", va="bottom", color=ink)
    ax.set_xlabel("generation (0 = Routes 1-3 only)")
    ax.set_ylabel("hypervolume (share of trade-off space covered)")
    ax.set_ylim(0, 1)
    ax.grid(color=grid, linewidth=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.suptitle(title, color=ink, fontsize=11)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def run_one(G, cfg, pts, info, opts, key, o_name, o, d_name, d, plot: bool = True) -> dict:
    s, ds = snap_to_node(G, *o)
    t, dt = snap_to_node(G, *d)
    print(f"\n=== {o_name} -> {d_name} ===   (snapped {ds:.0f} m / {dt:.0f} m)")
    res = P.optimal_routes(G, s, t, opts, info["green_attrs"], info["safe_attrs"],
                           log=lambda m: print(m) if not m.startswith("  gen") or
                           m.startswith(("  gen   1", "  gen  10", "  gen  20", "  gen  30",
                                         "  gen  40", "  gen  50")) else None)
    print(f"  NSGA-II: {len(res.front)} Pareto-optimal routes from {res.evaluations} evaluated "
          f"in {res.runtime_s:.1f} s; hypervolume {res.hv_seeds:.3f} (Routes 1-3) -> "
          f"{res.hv_front:.3f}")
    reps = []
    for label, i in res.representatives:
        desc = P.describe(G, res.front[i])
        reps.append((label, i, desc))
        print(f"  {label:34s} {_fmt(desc)}")
    print("  Routes 1-3 on the front:")
    status = P.seed_status(res)
    for x in status:
        print(f"    {x['route']:30s} {x['status']}" +
              (f" (front #{x['front_index']})" if x["front_index"] is not None else ""))

    routes = []
    for label, i, desc in reversed(reps):          # recommended drawn last = on top
        r = P.to_route(G, res.front[i], label)
        routes.append((r, colour_of(label), f"{label}: {desc['dist_km']:.2f} km, "
                                            f"{desc['time_min']:.0f} min"))
    routes.reverse()
    markers, seen = [], set()
    keys = {(u, v) if str(u) <= str(v) else (v, u)
            for _, i, _ in reps for u, v in zip(res.front[i].path[:-1], res.front[i].path[1:])}
    for f in pts[pts.key.isin(keys) & (pts.weight >= 0.05)].to_dict("records") if len(pts) else []:
        k = (round(f["lat"], 6), round(f["lon"], 6), f["cls"])
        if k not in seen:
            seen.add(k)
            markers.append((f["lat"], f["lon"], hz.COLOURS[f["cls"]], f"{f['cls']} (p={f['weight']:.2f})"))
    rec = reps[0][2]
    notes = (f"NSGA-II Pareto front: {len(res.front)} routes (distance, time, air, hazard risk); "
             f"shown: recommended + best per objective<br>recommended: {rec['dist_km']:.2f} km, "
             f"{rec['time_min']:.0f} min" +
             (f", mean AQI {rec['mean_aqi']:.0f}" if "mean_aqi" in rec else "") +
             (f", {rec['pothole']:.1f} potholes" if "pothole" in rec else "") +
             f"<br>hypervolume {res.hv_seeds:.2f} (Routes 1-3 alone) &rarr; {res.hv_front:.2f}")
    out = PROJECT_ROOT / cfg["paths"]["results_dir"] / f"optimal_{key}.html"
    compare_map(G, routes, out, o_name, d_name, notes,
                tiles=cfg.get("map", {}).get("tiles", "esri_street"), markers=markers,
                data_note="air quality: KSPCB CAAQMS (estimated per road); hazards: detector + review + OSM")
    print(f"  map       {out.relative_to(PROJECT_ROOT)}")
    fig = None
    if plot:
        fig = plot_front(res, PROJECT_ROOT / cfg["paths"]["figures_dir"] / f"optimal_{key}_pareto.png",
                         f"Route 4 (NSGA-II): {o_name} -> {d_name}")
        print(f"  figure    {fig.relative_to(PROJECT_ROOT)}")
    return {"pair": key, "origin": [o_name, *o], "destination": [d_name, *d],
            "front_size": len(res.front), "evaluations": res.evaluations,
            "runtime_s": round(res.runtime_s, 2), "corridor_junctions": res.corridor_nodes,
            "hypervolume": {"routes_1_3": res.hv_seeds, "nsga2": res.hv_front},
            "representatives": [{"label": lab, "front_index": i,
                                 **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}}
                                for lab, i, d in reps],
            "routes_1_3": status,
            "front": [{**P.objectives_dict(x.f), "found_by": x.origin} for x in res.front],
            "history": res.history,
            "map": str(out.relative_to(PROJECT_ROOT)),
            "figure": str(fig.relative_to(PROJECT_ROOT)) if fig else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", help="named OD pair from config.yaml")
    ap.add_argument("--all-pairs", action="store_true", help="run every named pair in config.yaml")
    ap.add_argument("--demo", action="store_true", help="run the pothole showcase trips (safety.demo_pairs)")
    ap.add_argument("--origin", type=_latlon, help="lat,lon")
    ap.add_argument("--destination", type=_latlon, help="lat,lon")
    ap.add_argument("--from", dest="from_", help="place name or lat,lon (anywhere in Bengaluru Urban)")
    ap.add_argument("--to", help="place name or lat,lon")
    ap.add_argument("--population", type=int, help="NSGA-II population size (config optimal.population)")
    ap.add_argument("--generations", type=int, help="NSGA-II generations (config optimal.generations)")
    ap.add_argument("--seed", type=int, help="random seed (config optimal.random_seed)")
    ap.add_argument("--prefer", default=None,
                    help="how much each objective counts for the recommended route: a preset "
                         "(balanced, air, safety, time; config optimal.preference_presets) or "
                         "weights such as air=2,risk=2 (dist, time, air, risk; default 1 each)")
    ap.add_argument("--no-plot", action="store_true", help="skip the Pareto-front figure")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    opts = dict(cfg.get("optimal") or {})
    for k, v in (("population", a.population), ("generations", a.generations), ("random_seed", a.seed)):
        if v is not None:
            opts[k] = v
    if a.prefer:
        presets = P.settings(cfg).get("preference_presets") or {}
        try:
            pref = presets[a.prefer] if a.prefer in presets else _prefer(a.prefer)
        except (ValueError, argparse.ArgumentTypeError) as e:
            ap.error(f"--prefer: {e}")
        opts["preference"] = {**P.settings(cfg)["preference"], **pref}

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
    G, pts, info = P.prepare_city_graph(cfg)
    st = P.settings({"optimal": opts})
    print(f"ready in {time.perf_counter() - t0:.0f} s. NSGA-II: population {st['population']}, "
          f"{st['generations']} generations, crossover {st['crossover_prob']}, mutation "
          f"{st['mutation_prob']}, max detour {st['max_detour']}x, preference {st['preference']}")
    rows = [run_one(G, cfg, pts, info, opts, *j, plot=not a.no_plot) for j in jobs]
    out = PROJECT_ROOT / cfg["paths"]["results_dir"] / "optimal_routes.json"
    out.write_text(json.dumps({"objectives": {k: P.OBJ_LABEL[k] for k in P.OBJECTIVES},
                               "settings": {k: v for k, v in st.items()},
                               "aq_model": info.get("aq_model"),
                               "routes": merge_route_rows(out, rows)}, indent=2, default=str))
    print(f"\nsummary saved -> {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
