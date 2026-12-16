"""Train and compare ML air-quality models for all of Bengaluru.

    .venv/Scripts/python scripts/train_ml_model.py

Classifiers (AQI category Good / Satisfactory / Moderate): majority baseline, logistic
regression, k-NN, SVM (RBF), decision tree, random forest, gradient boosting.
Regressors (daily AQI): ridge, k-NN, SVR (RBF), random forest, gradient boosting.
Both are compared with the "city level" baseline (a station predicted from the other stations'
mean AQI that day). Scored by leave-one-station-out CV and a time split (Jul-Sep held out).

Outputs:
    data/processed/ml_aq_model.joblib               best classifier + best regressor
    results/ml_cv_classification.csv, ml_cv_regression.csv, ml_report.json
    figures/ml_citywide_aqi.png, figures/ml_citywide_class.png, figures/ml_confusion.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import air_quality as aq  # noqa: E402
from src import ml_model as ml  # noqa: E402
from src.road_network import PROJECT_ROOT, load_config  # noqa: E402

MODEL_PATH = "data/processed/ml_aq_model.joblib"


def city_boundary():
    """Bengaluru city polygon from OSM/Nominatim (projected), or None if unavailable."""
    try:
        import osmnx as ox
        b = ox.geocode_to_gdf("Bengaluru, Karnataka, India").to_crs(aq.CRS)
        return b.geometry.iloc[0]
    except Exception as e:  # network or geocoder problems: maps fall back to the bbox
        print(f"[maps] city boundary unavailable ({type(e).__name__}); using the bbox")
        return None


def citywide_maps(cfg, bundle, daily, grid, feats, stations, res_m=250):
    """Predict on a coarse grid over the whole city for the annual mean, March and July."""
    step = max(1, int(round(res_m / grid.res)))
    X, Y = grid.centres()
    X, Y = X[::step, ::step], Y[::step, ::step]
    places = pd.DataFrame({c: feats[c][::step, ::step].ravel() for c in ml.SPATIAL})
    boundary = city_boundary()
    inside = np.ones(X.size, bool)
    if boundary is not None:
        import shapely
        inside = shapely.contains_xy(boundary, X.ravel(), Y.ravel())
    periods = [("annual mean", None), ("March 2026", "2026-03"), ("July 2026", "2026-07")]
    preds = {}
    for label, when in periods:
        a, p = ml.predict_places(bundle, places, ml.period_day_features(daily, when))
        a[~inside] = np.nan
        p[~inside] = np.nan
        preds[label] = (a.reshape(X.shape), p.reshape(X.shape))
        print(f"[maps] {label}: city-wide mean AQI {np.nanmean(a):.1f}, "
              f"share of city predicted Moderate (P>0.5) {np.mean(p[inside] > 0.5) * 100:.1f}%")
    ext = [X.min(), X.max(), Y.min(), Y.max()]

    def _deco(ax, title):
        ax.scatter(stations.x, stations.y, c="black", s=14, marker="^", label="KSPCB station")
        if boundary is not None:
            for g in getattr(boundary, "geoms", [boundary]):
                ax.plot(*g.exterior.xy, color="black", lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), constrained_layout=True)
    for ax, (label, (a, _)) in zip(axes, preds.items()):
        im = ax.imshow(a, origin="lower", extent=ext, cmap="RdYlGn_r", vmin=40, vmax=140)
        _deco(ax, f"Predicted AQI, {label}")
    fig.colorbar(im, ax=axes, shrink=0.8, label="AQI (CPCB)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(f"Bengaluru air quality, {bundle['regressor_name']} regressor "
                 "(estimate from 11 KSPCB stations + OSM land use)", fontsize=11)
    out1 = PROJECT_ROOT / cfg["paths"]["figures_dir"] / "ml_citywide_aqi.png"
    fig.savefig(out1, dpi=130)
    plt.close(fig)

    cmap = ListedColormap(["#16a34a", "#facc15", "#dc2626"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), constrained_layout=True)
    for ax, (label, (_, p)) in zip(axes, preds.items()):
        cls = np.where(np.isnan(p), np.nan, np.where(p > 0.5, 2, 1))
        a = preds[label][0]
        cls = np.where((cls == 1) & (a <= 50), 0, cls)
        ax.imshow(cls, origin="lower", extent=ext, cmap=cmap, norm=BoundaryNorm([-.5, .5, 1.5, 2.5], 3))
        _deco(ax, f"Green / non-green, {label}")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cmap.colors]
    fig.legend(handles, ["Good (AQI <= 50)", "Satisfactory", "Moderate+ = non-green (P > 0.5)"],
               loc="lower center", ncol=3)
    fig.suptitle(f"{bundle['classifier_name']} classifier: probability of 'Moderate or worse'", fontsize=11)
    out2 = PROJECT_ROOT / cfg["paths"]["figures_dir"] / "ml_citywide_class.png"
    fig.savefig(out2, dpi=130)
    plt.close(fig)
    return out1, out2


def main() -> None:
    cfg = load_config()
    daily = aq.load_daily(cfg)
    stations = aq.load_stations(cfg)
    layers = aq.fetch_landuse(cfg)
    grid, feats = aq.build_feature_rasters(cfg, layers)
    sf = aq.sample(grid, feats, stations.x, stations.y, ml.SPATIAL)
    sf.index = stations.index

    T = ml.training_table(daily, sf)
    print(f"[data] {len(T)} station-days, {len(ml.FEATURES)} features; classes "
          f"{dict(zip(ml.CLASSES, np.bincount(T.aqi_class, minlength=3)))}")

    print("[cv] leave-one-station-out + time split ...")
    ev = ml.evaluate(T)
    res = PROJECT_ROOT / cfg["paths"]["results_dir"]
    ev["classification"].to_csv(res / "ml_cv_classification.csv", index=False)
    ev["regression"].to_csv(res / "ml_cv_regression.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nCLASSIFICATION (AQI category)")
    print(ev["classification"].round(3).to_string(index=False))
    print("\nREGRESSION (daily AQI)")
    print(ev["regression"].round(3).to_string(index=False))

    clf_name, reg_name = ml.pick_best(ev)
    print(f"\ndeployed (best physically-constrained) classifier: {clf_name}   regressor: {reg_name}")
    print(f"best overall by LOSO: classifier {ml.pick_best(ev, monotone_only=False)[0]}, "
          f"regressor {ml.pick_best(ev, monotone_only=False)[1]}")
    oof = ev["oof"][f"clf_{clf_name}"]
    cm = ml.confusion(T, oof)
    print("\nLOSO confusion matrix (rows = true):")
    print(cm.to_string())
    per_station = (pd.DataFrame({"station": T.station, "ok": oof == T.aqi_class})
                   .groupby("station").ok.mean().round(3))
    print("\nLOSO accuracy per held-out station:")
    print(per_station.to_string())

    # Permutation importance, honest version: train Oct-Jun, permute on Jul-Sep.
    tr, te = T.date < "2026-07-01", T.date >= "2026-07-01"
    lr = np.log(T.aqi / T.city_aqi)
    m = clone(ml.regressors()[reg_name]).fit(T.loc[tr, ml.REG_FEATURES], lr[tr])
    pi = permutation_importance(m, T.loc[te, ml.REG_FEATURES], lr[te], n_repeats=10,
                                random_state=ml.SEED, scoring="neg_root_mean_squared_error")
    imp = pd.Series(pi.importances_mean, index=ml.REG_FEATURES).sort_values(ascending=False)
    print("\npermutation importance for the place effect (log-ratio RMSE increase on Jul-Sep):")
    print(imp.round(2).to_string())

    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(cm.to_numpy(), cmap="Blues")
    for (i, j), v in np.ndenumerate(cm.to_numpy()):
        ax.text(j, i, v, ha="center", va="center")
    ax.set_xticks(range(3), ml.CLASSES); ax.set_yticks(range(3), ml.CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{clf_name}, leave-one-station-out", fontsize=10)
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / cfg["paths"]["figures_dir"] / "ml_confusion.png", dpi=130)
    plt.close(fig)

    bundle = ml.fit_final(T, clf_name, reg_name)
    bundle["trained_on"] = {"rows": len(T), "from": str(T.date.min().date()),
                            "to": str(T.date.max().date()), "stations": sorted(T.station.unique())}
    ml.save_bundle(bundle, PROJECT_ROOT / MODEL_PATH)
    print(f"\n[model] saved -> {MODEL_PATH}")

    m1, m2 = citywide_maps(cfg, bundle, daily, grid, feats, stations)
    print(f"[maps] {m1.relative_to(PROJECT_ROOT)}, {m2.relative_to(PROJECT_ROOT)}")

    best_c = ev["classification"].query("model == @clf_name").set_index("cv").round(4).to_dict("index")
    best_r = ev["regression"].query("model == @reg_name").set_index("cv").round(4).to_dict("index")
    base_c = ev["classification"].query("model == 'city_level_baseline'").iloc[0].to_dict()
    base_r = ev["regression"].query("model == 'city_level_baseline'").iloc[0].to_dict()
    (res / "ml_report.json").write_text(json.dumps({
        "best_classifier": clf_name, "best_regressor": reg_name,
        "classifier_scores": best_c, "regressor_scores": best_r,
        "baseline_classifier": base_c, "baseline_regressor": base_r,
        "confusion_loso": cm.to_dict(), "per_station_accuracy_loso": per_station.to_dict(),
        "permutation_importance_log_ratio_rmse": imp.round(4).to_dict(),
        "trained_on": bundle["trained_on"]}, indent=2, default=str))
    print("[report] results/ml_report.json")


if __name__ == "__main__":
    main()
