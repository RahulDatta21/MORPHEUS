"""Static figure of named OD-pair shortest routes drawn on the road graph.

Usage:
    python scripts/plot_routes.py                       # first 3 pairs -> figures/named_routes.png
    python scripts/plot_routes.py --set additional      # pairs 4+      -> figures/additional_routes.png
    python scripts/plot_routes.py --pairs a_to_b c_to_d --out figures/my_routes.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.road_network import OSM_ATTRIBUTION, PROJECT_ROOT, load_config, load_graph, snap_to_node  # noqa: E402
from src.routes import shortest  # noqa: E402

# Categorical palette slots 1-6, assigned in fixed order (never cycled).
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def edge_xy(G, u, v):
    geom = G[u][v].get("geometry")
    if geom is not None:
        return list(geom.coords)
    return [(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])]


def plot(G, cfg, keys, out: Path, title_prefix: str) -> None:
    if len(keys) > len(COLORS):
        raise SystemExit(f"at most {len(COLORS)} routes per figure; got {len(keys)}")
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.add_collection(LineCollection([edge_xy(G, u, v) for u, v in G.edges],
                                     colors="#c9c9c4", linewidths=0.25, zorder=1))
    n = len(keys)
    labelled = set()
    for i, (key, col) in enumerate(zip(keys, COLORS)):
        p = cfg["od_pairs"][key]
        s, _ = snap_to_node(G, p["origin"]["lat"], p["origin"]["lon"])
        t, _ = snap_to_node(G, p["destination"]["lat"], p["destination"]["lon"])
        r = shortest(G, s, t)
        pts = [xy for j, (u, v) in enumerate(r.edges) for xy in edge_xy(G, u, v)[(1 if j else 0):]]
        xs, ys = zip(*pts)
        # Routes can share roads (the original three share Hosur Road): with few routes, earlier
        # ones are drawn wider and underneath so all stay visible; with many, one width reads better.
        lw = 2.5 + 1.5 * (n - 1 - i) if n <= 3 else 3.5
        label = f"{p['origin']['name']} → {p['destination']['name']}: {r.distance_m / 1000:.2f} km"
        ax.plot(xs, ys, color=col, linewidth=lw, solid_capstyle="round", zorder=3 + i, label=label)
        for node, name in ((s, p["origin"]["name"]), (t, p["destination"]["name"])):
            x, y = G.nodes[node]["x"], G.nodes[node]["y"]
            ax.scatter([x], [y], s=70, color="white", edgecolors="#222", linewidths=1.5, zorder=20)
            if name not in labelled:
                labelled.add(name)
                ax.annotate(name, (x, y), xytext=(7, 7), textcoords="offset points", fontsize=11,
                            fontweight="bold", color="#222", zorder=21)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.01), ncol=2 if n > 3 else 1,
              frameon=False, fontsize=10)
    ax.set_title(f"{title_prefix} on the Bengaluru drive graph: {G.number_of_nodes():,} nodes, "
                 f"{G.number_of_edges():,} edges", fontsize=11, loc="left")
    fig.text(0.99, 0.01, f"Road data {OSM_ATTRIBUTION}", ha="right", fontsize=8, color="#666")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {out.relative_to(PROJECT_ROOT)}  ({len(keys)} routes)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=["original", "additional"], default="original",
                    help="original = first 3 pairs in config.yaml, additional = the rest")
    ap.add_argument("--pairs", nargs="+", help="explicit pair keys from config.yaml (max 6)")
    ap.add_argument("--out", help="output PNG path (relative to the project)")
    a = ap.parse_args()
    cfg = load_config()
    all_keys = list(cfg["od_pairs"])
    if a.pairs:
        unknown = [k for k in a.pairs if k not in cfg["od_pairs"]]
        if unknown:
            ap.error(f"unknown pairs {unknown}; choose from {all_keys}")
        keys, default_name, title = a.pairs, "selected_routes.png", "Shortest routes (A*)"
    elif a.set == "additional":
        keys, default_name, title = all_keys[3:], "additional_routes.png", "Additional shortest routes (A*)"
    else:
        keys, default_name, title = all_keys[:3], "named_routes.png", "Shortest routes (A*)"
    out = PROJECT_ROOT / (a.out or Path(cfg["paths"]["figures_dir"]) / default_name)
    plot(load_graph(cfg), cfg, keys, out, title)


if __name__ == "__main__":
    main()
