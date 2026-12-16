"""Download (or load from cache), process and save the road graph, then print a report.

Usage:  python scripts/build_graph.py [--force-download]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.road_network import build_graph, load_config, print_graph_report, PROJECT_ROOT  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force-download", action="store_true", help="ignore the cached raw graph")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    G = build_graph(cfg, force_download=args.force_download)
    rep = print_graph_report(G)
    out = PROJECT_ROOT / cfg["paths"]["results_dir"] / "graph_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"report saved -> {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
