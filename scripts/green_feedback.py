"""Human feedback for the green route.

    python scripts/green_feedback.py show                       # what has been collected
    python scripts/green_feedback.py fit                        # learn weights from route choices
    python scripts/green_feedback.py flag --at 12.9716,77.5946 --label green [--note "..."]
    python scripts/green_feedback.py reset-weights              # back to config.yaml defaults

Route choices are recorded by scripts/run_greenest.py --ask.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pyproj import Transformer  # noqa: E402

from src import feedback as fb  # noqa: E402
from src.green import load_edge_table, nearest_edge  # noqa: E402
from src.road_network import PROJECT_ROOT, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show")
    f = sub.add_parser("fit")
    f.add_argument("--l2", type=float, default=1.0, help="pull towards current weights")
    f.add_argument("--min-records", type=int, default=5)
    fl = sub.add_parser("flag")
    fl.add_argument("--at", required=True, help="lat,lon on the road")
    fl.add_argument("--label", required=True, choices=list(fb.FLAG_LABELS))
    fl.add_argument("--note", default="")
    fl.add_argument("--user", default="anonymous")
    sub.add_parser("reset-weights")
    a = ap.parse_args()
    cfg = load_config()

    if a.cmd == "show":
        prefs = fb.load_preferences(cfg)
        flags = fb.edge_flag_scores(cfg, both_directions=False)
        w, src = fb.current_weights(cfg)
        print(f"route preferences: {len(prefs)}  "
              f"(shortest chosen {sum(p['chosen'] == 'a' for p in prefs)}, "
              f"greenest chosen {sum(p['chosen'] == 'b' for p in prefs)})")
        print(f"flagged roads: {len(flags)}")
        print(f"current weights: {w}  [{src}]")
    elif a.cmd == "fit":
        prefs = fb.load_preferences(cfg)
        if len(prefs) < a.min_records:
            sys.exit(f"only {len(prefs)} preference records; need at least {a.min_records}. "
                     "Collect more with scripts/run_greenest.py --ask")
        prior, _ = fb.current_weights(cfg)
        fit = fb.fit_weights(prefs, prior, l2=a.l2)
        p = fb.save_weights(cfg, fit)
        print(f"fitted on {fit['n_preferences']} choices: alpha={fit['alpha']:.3f} "
              f"beta={fit['beta']:.3f} gamma={fit['gamma']:.3f} sharpness={fit['sharpness']:.2f} "
              f"(train accuracy {100 * fit['train_accuracy']:.0f}%)")
        print(f"saved -> {p.relative_to(PROJECT_ROOT)}; greenest() now uses these weights")
    elif a.cmd == "flag":
        lat, lon = (float(x) for x in a.at.split(","))
        x, y = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True).transform(lon, lat)
        u, v, d = nearest_edge(load_edge_table(cfg), x, y)
        if d > 150:
            sys.exit(f"nearest road is {d:.0f} m away; give a point on the road")
        fb.record_edge_flag(cfg, u, v, a.label, user=a.user, note=a.note, lat=lat, lon=lon)
        print(f"recorded '{a.label}' for road segment {u}->{v} ({d:.0f} m from the point)")
    elif a.cmd == "reset-weights":
        p = PROJECT_ROOT / cfg["green"]["learned_weights"]
        if p.exists():
            p.rename(p.with_suffix(".json.bak"))
            print(f"moved learned weights to {p.with_suffix('.json.bak').name}; using config defaults")
        else:
            print("no learned weights; already using config defaults")


if __name__ == "__main__":
    main()
