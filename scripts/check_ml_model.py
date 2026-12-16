"""Quick check that the saved Route 2 ML air-quality model loads and gives sensible answers.

    python scripts/check_ml_model.py                         # default places, March 2026
    python scripts/check_ml_model.py --when 2026-07
    python scripts/check_ml_model.py --at 12.9716,77.5946 --at 12.9177,77.6238 --when 2026-03-15

Prints (1) the model's honest validation scores against the baseline, (2) its predicted AQI,
AQI class and P(Moderate or worse) on the road nearest each place, and (3) a pass/fail list
of sanity checks.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import air_quality as aq  # noqa: E402
from src import ml_model as ml  # noqa: E402
from src.green import load_edge_table, nearest_edge  # noqa: E402
from src.road_network import PROJECT_ROOT, load_config  # noqa: E402

DEFAULT_PLACES = {
    "Cubbon Park": (12.9763, 77.5929),
    "Lalbagh": (12.9507, 77.5848),
    "Majestic bus stand": (12.9767, 77.5713),
    "Silk Board junction": (12.9177, 77.6238),
    "Vet. College, Hebbal": (13.0292, 77.5859),
}


def band(aqi: float) -> str:
    return "Good" if aqi <= 50 else "Satisfactory" if aqi <= 100 else "Moderate"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--when", default="2026-03", help="YYYY-MM-DD, YYYY-MM, or 'year'")
    ap.add_argument("--at", action="append", help="lat,lon (repeatable)")
    a = ap.parse_args()
    cfg = load_config()
    when = None if a.when == "year" else a.when

    # 1. the model file and its validation scores
    path = PROJECT_ROOT / "data/processed/ml_aq_model.joblib"
    if not path.exists():
        sys.exit("no trained model: run  python scripts/train_ml_model.py  first")
    bundle = ml.load_bundle(path)
    rep = json.loads((PROJECT_ROOT / "results/ml_report.json").read_text())
    r, b = rep["regressor_scores"]["loso"], rep["baseline_regressor"]
    c, cb = rep["classifier_scores"]["loso"], rep["baseline_classifier"]
    print(f"model file : {path.relative_to(PROJECT_ROOT)}")
    print(f"regressor  : {bundle['regressor_name']}   classifier: {bundle['classifier_name']}")
    print(f"trained on : {rep['trained_on']['rows']} station-days, "
          f"{rep['trained_on']['from']} .. {rep['trained_on']['to']}, "
          f"{len(rep['trained_on']['stations'])} stations")
    print("\nleave-one-station-out scores (a station is hidden and predicted from the others)")
    print(f"  AQI regression   RMSE {r['rmse']:5.1f}  MAE {r['mae']:5.1f}  R2 {r['r2']:.2f}"
          f"   | city-level baseline RMSE {b['rmse']:5.1f}  R2 {b['r2']:.2f}")
    print(f"  AQI class        macro-F1 {c['macro_f1']:.3f}  balanced acc {c['balanced_accuracy']:.3f}"
          f"   | baseline macro-F1 {cb['macro_f1']:.3f}  balanced acc {cb['balanced_accuracy']:.3f}")

    # 2. predictions on the road nearest each place
    places = ({f"{p}": tuple(map(float, p.split(","))) for p in a.at} if a.at else DEFAULT_PLACES)
    edges = load_edge_table(cfg)
    tr = Transformer.from_crs("EPSG:4326", aq.CRS, always_xy=True)
    rows = []
    for name, (lat, lon) in places.items():
        x, y = tr.transform(lon, lat)
        u, v, d = nearest_edge(edges, x, y)
        e = edges[(edges.u == u) & (edges.v == v)].iloc[0]
        rows.append({"place": name, "road_dist_m": round(d), **{k: e[k] for k in ml.SPATIAL}})
    feats = pd.DataFrame(rows)
    dayf = ml.period_day_features(aq.load_daily(cfg), when)
    aqi, p_mod = ml.predict_places(bundle, feats, dayf)
    city = float(dayf["city_aqi"].mean())
    feats["pred_aqi"], feats["p_moderate"] = aqi, p_mod
    print(f"\npredictions for {a.when} (city-level AQI that period: {city:.0f}, "
          f"averaged over {len(dayf)} day(s))")
    print(f"  {'place':22s} {'road':>6s} {'green 250m':>10s} {'major rd':>8s} {'AQI':>5s}  "
          f"{'class':12s} {'P(Moderate+)':>12s}  route class")
    for _, f in feats.iterrows():
        rclass = ("non-green" if f.pred_aqi > cfg["green"]["aqi_threshold"] else
                  "green" if f.green_local >= cfg["green"]["green_cover_threshold"] else "standard")
        print(f"  {f.place[:22]:22s} {f.road_dist_m:5.0f}m {100 * f.green_250:9.0f}% "
              f"{f.roads_250:8.1f} {f.pred_aqi:5.0f}  {band(f.pred_aqi):12s} {f.p_moderate:12.2f}  {rclass}")
        if f.road_dist_m > 500:
            print(f"    (nearest mapped road is {f.road_dist_m:.0f} m away: outside the routing graph)")

    # 3. sanity checks
    print("\nsanity checks")
    ok = True

    def check(label, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}")

    check("regressor beats the city-level baseline (LOSO RMSE)", r["rmse"] < b["rmse"])
    check("classifier beats the baseline (LOSO macro-F1)", c["macro_f1"] > cb["macro_f1"])
    check("predictions are finite and within 0-500", np.all(np.isfinite(aqi)) and np.all((aqi >= 0) & (aqi <= 500)))
    check("probabilities are within 0-1", np.all((p_mod >= 0) & (p_mod <= 1)))
    # physics: adding green cover must not raise AQI; adding major roads must not lower it
    base = feats[ml.SPATIAL].iloc[[int(feats.green_250.argmin())]].copy()  # greyest place
    greener = base.assign(green_250=base.green_250 + 0.3, green_1000=base.green_1000 + 0.3,
                          green_local=base.green_local + 0.3)
    busier = base.assign(roads_250=base.roads_250 + 10, roads_1000=base.roads_1000 + 10)
    a0, _ = ml.predict_places(bundle, base, dayf)
    ag, _ = ml.predict_places(bundle, greener, dayf)
    ar, _ = ml.predict_places(bundle, busier, dayf)
    check(f"more green cover -> AQI not higher ({a0[0]:.1f} -> {ag[0]:.1f})", ag[0] <= a0[0] + 1e-9)
    check(f"more major roads -> AQI not lower ({a0[0]:.1f} -> {ar[0]:.1f})", ar[0] >= a0[0] - 1e-9)
    print("\nmodel OK" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
