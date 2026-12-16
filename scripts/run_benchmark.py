"""Benchmark own A* vs own Dijkstra (networkx.dijkstra_path as oracle) on seeded random OD pairs.

Usage:  python scripts/run_benchmark.py
Writes results/benchmark.csv, results/benchmark_summary.json and the figure in config.yaml.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.benchmark import generate_od_pairs, run_benchmark, summarize  # noqa: E402
from src.road_network import OSM_ATTRIBUTION, PROJECT_ROOT, load_config, load_graph  # noqa: E402

COLORS = {"astar": "#2a78d6", "dijkstra": "#eb6834"}   # categorical slots 1-2 (validated pair)
LABELS = {"astar": "A* (haversine)", "dijkstra": "Dijkstra"}


def make_figure(df, out: Path, n_nodes: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    km = df.straight_line_m / 1000
    panels = [("runtime_s", "Runtime per query (ms, log scale)", 1000),
              ("nodes_expanded", "Nodes expanded per query (log scale)", 1)]
    for ax, (col, title, scale) in zip(axes, panels):
        for alg in ("dijkstra", "astar"):
            ax.scatter(km, df[f"{alg}_{col}"] * scale, s=16, color=COLORS[alg], alpha=0.75,
                       edgecolors="white", linewidths=0.5, label=LABELS[alg])
        ax.set_yscale("log")
        ax.set_xlabel("Straight-line OD distance (km)")
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(True, which="major", color="#e5e5e0", linewidth=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#999")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle(f"Shortest path on Bengaluru drive graph ({n_nodes:,} nodes), "
                 f"{len(df)} seeded OD pairs: A* vs Dijkstra\n"
                 f"Map data {OSM_ATTRIBUTION}", x=0.01, ha="left", fontsize=11)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)
    b = cfg["benchmark"]
    G = load_graph(cfg)
    pairs = generate_od_pairs(G, b["n_pairs"], b["min_straight_line_m"], cfg["random_seed"])
    print(f"benchmark: {len(pairs)} OD pairs, seed {cfg['random_seed']}, "
          f"min straight-line {b['min_straight_line_m']} m, weight=length")
    df = run_benchmark(G, pairs)
    csv = PROJECT_ROOT / b["csv"]
    df.to_csv(csv, index=False)
    s = summarize(df)
    (PROJECT_ROOT / cfg["paths"]["results_dir"] / "benchmark_summary.json").write_text(json.dumps(s, indent=2))
    fig = PROJECT_ROOT / b["figure"]
    make_figure(df, fig, G.number_of_nodes())

    print("\n" + "=" * 64)
    print(f"{'':24s}{'median':>14s}{'p95':>14s}")
    for alg, name in (("astar", "A*"), ("dijkstra", "Dijkstra (own)"), ("nx", "networkx dijkstra")):
        print(f"{name + ' runtime (ms)':24s}{s[f'{alg}_runtime_ms_median']:14.2f}{s[f'{alg}_runtime_ms_p95']:14.2f}")
    for alg, name in (("astar", "A*"), ("dijkstra", "Dijkstra (own)")):
        print(f"{name + ' expanded':24s}{s[f'{alg}_expanded_median']:14.0f}{s[f'{alg}_expanded_p95']:14.0f}")
    print("-" * 64)
    print(f"speed-up Dijkstra/A*, median of per-pair ratios : {s['speedup_median_of_per_pair_ratios']:.2f}x")
    print(f"speed-up Dijkstra/A*, ratio of median runtimes   : {s['speedup_ratio_of_medians']:.2f}x")
    print(f"nodes-expanded reduction, median per-pair ratio  : {s['expansion_reduction_median_ratio']:.2f}x")
    print(f"pairs where costs differ (A*/Dijkstra/networkx)  : {s['pairs_costs_differ']}")
    print(f"max |A* - Dijkstra| = {s['max_cost_diff_astar_dijkstra_m']:.3e} m, "
          f"max |Dijkstra - networkx| = {s['max_cost_diff_dijkstra_nx_m']:.3e} m")
    print("=" * 64)
    print(f"csv    -> {csv.relative_to(PROJECT_ROOT)}")
    print(f"figure -> {fig.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
