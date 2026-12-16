"""Machine-learning air-quality model for all of Bengaluru (classification + regression).

Each training row is one station-day (11 KSPCB stations x 365 days). Features:

* place (where):  OSM land use around the point, from src.air_quality rasters:
                  green / industrial share and major-road density within 250 m and 1 km,
                  green cover within 100 m.
* day (when):     calendar (month and day-of-year as sin/cos, weekend), city-mean weather
                  (temperature, humidity, wind speed and direction) and the city pollution
                  level that day (mean PM10 and AQI over the OTHER stations - a nowcast input).

Targets:
* classification: CPCB AQI category - Good (<=50), Satisfactory (51-100), Moderate (101-200).
                  "Moderate or worse" = non-green road.
* regression:     daily AQI, modelled as city level x exp(place effect). Regressors predict
                  the log-ratio log(AQI / city AQI) from land use + season + humidity/wind, and
                  the AQI is rebuilt from the city level. Predicting AQI directly let flexible
                  models memorise the 11 stations (their land-use values act as a fingerprint):
                  great on a time split, worse than the baseline at unseen stations.

Validation is leave-one-station-out (LOSO): a station is hidden completely, including from the
city-level feature, and the model must predict it from the other 10. That is the situation for
every road in the city, so LOSO scores are the honest ones. A time split (train Oct-Jun, test
Jul-Sep) is reported as a second check.
"""
from __future__ import annotations

import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier

CLASSES = ["Good", "Satisfactory", "Moderate"]
CLASS_EDGES = [0, 50, 100, 500]
SPATIAL = ["green_250", "industrial_250", "roads_250", "green_1000", "industrial_1000",
           "roads_1000", "green_local"]
DAY = ["month_sin", "month_cos", "doy_sin", "doy_cos", "weekend",
       "city_temp", "city_rh", "city_ws", "city_wd_sin", "city_wd_cos",
       "city_pm10", "city_aqi"]
FEATURES = SPATIAL + DAY
REG_FEATURES = SPATIAL + ["month_sin", "month_cos", "city_rh", "city_ws"]
SEED = 42

# Physical direction of each feature's effect on pollution, used as monotonic constraints:
# more green -> cleaner (-1), more major roads / higher city pollution -> dirtier (+1),
# 0 = unconstrained (industrial land, calendar, weather: the data does not fix a sign).
# Without them a tree fitted to 11 places can learn that highways are cleaner.
DIRECTION = {"green_250": -1, "green_1000": -1, "green_local": -1, "roads_250": 1,
             "roads_1000": 1, "city_pm10": 1, "city_aqi": 1}


def monotone(cols: list[str]) -> list[int]:
    return [DIRECTION.get(c, 0) for c in cols]


class OrdinalClassifier(BaseEstimator, ClassifierMixin):
    """Ordinal 3-class classifier (Frank & Hall): two binary models P(AQI > 50) and
    P(AQI > 100). Binary models can carry monotonic constraints, multiclass ones cannot."""

    def __init__(self, base=None):
        self.base = base

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.array([0, 1, 2])
        self.gt50_ = clone(self.base).fit(X, (y >= 1).astype(int))
        self.gt100_ = clone(self.base).fit(X, (y >= 2).astype(int))
        return self

    def predict_proba(self, X):
        p50 = self.gt50_.predict_proba(X)[:, 1]
        p100 = np.minimum(self.gt100_.predict_proba(X)[:, 1], p50)   # keep P(>100) <= P(>50)
        return np.c_[1 - p50, p50 - p100, p100]

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


def aqi_class(aqi) -> np.ndarray:
    """0 = Good, 1 = Satisfactory, 2 = Moderate (or worse)."""
    return np.clip(np.digitize(np.asarray(aqi, float), [50, 100], right=True), 0, 2)


# --------------------------------------------------------------------------- features
def day_features(daily: pd.DataFrame, exclude: str | None = None) -> pd.DataFrame:
    """One row per date: calendar + city-mean weather + city pollution level.
    exclude: leave this station out of the city means (for honest LOSO features)."""
    d = daily if exclude is None else daily[daily.station != exclude]
    wd = np.deg2rad(d.wd_deg)
    g = d.assign(wd_s=np.sin(wd), wd_c=np.cos(wd)).groupby("date")
    f = pd.DataFrame({
        "city_temp": g.temp_c.mean(), "city_rh": g.rh_pct.mean(), "city_ws": g.ws_ms.mean(),
        "city_wd_sin": g.wd_s.mean(), "city_wd_cos": g.wd_c.mean(),
        "city_pm10": g.pm10.mean(), "city_aqi": g.aqi.mean()})
    dates = pd.to_datetime(f.index)
    f["month_sin"] = np.sin(2 * np.pi * (dates.month - 1) / 12)
    f["month_cos"] = np.cos(2 * np.pi * (dates.month - 1) / 12)
    f["doy_sin"] = np.sin(2 * np.pi * dates.day_of_year / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * dates.day_of_year / 365.25)
    f["weekend"] = (dates.day_of_week >= 5).astype(float)
    return f.ffill().bfill()


def training_table(daily: pd.DataFrame, station_feats: pd.DataFrame) -> pd.DataFrame:
    """Station-day rows with SPATIAL + DAY features and targets. The city-level day features
    for each station are computed WITHOUT that station (no leakage of its own value)."""
    rows = []
    for s, ds in daily.groupby("station"):
        dayf = day_features(daily, exclude=s)
        t = ds[["station", "date", "aqi"]].merge(dayf, left_on="date", right_index=True)
        for c in SPATIAL:
            t[c] = float(station_feats.loc[s, c])
        rows.append(t)
    T = pd.concat(rows, ignore_index=True).dropna(subset=["aqi"])
    T["aqi_class"] = aqi_class(T.aqi)
    return T


# --------------------------------------------------------------------------- models
def classifiers() -> dict:
    sc = StandardScaler
    return {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(sc(), LogisticRegression(max_iter=2000, C=1.0)),
        "knn": make_pipeline(sc(), KNeighborsClassifier(n_neighbors=25, weights="distance")),
        "svm_rbf": make_pipeline(sc(), SVC(C=3.0, gamma="scale", probability=True, random_state=SEED)),
        "decision_tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1,
                                                random_state=SEED),
        "gradient_boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                            max_leaf_nodes=15, random_state=SEED),
        # physically constrained (monotonic) ordinal versions
        "monotone_tree": OrdinalClassifier(DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=20, monotonic_cst=monotone(FEATURES), random_state=SEED)),
        "monotone_random_forest": OrdinalClassifier(RandomForestClassifier(
            n_estimators=300, min_samples_leaf=50, max_depth=6, max_features=0.5,
            monotonic_cst=monotone(FEATURES), n_jobs=-1, random_state=SEED)),
        "monotone_gradient_boosting": OrdinalClassifier(HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=50,
            monotonic_cst=monotone(FEATURES), random_state=SEED)),
    }


def regressors() -> dict:
    """Regressors of the log-ratio to the city level. Capacity is kept low on purpose: the
    place effect is learned from only 11 locations."""
    sc = StandardScaler
    return {
        "ridge": make_pipeline(sc(), Ridge(alpha=10.0)),
        "knn": make_pipeline(sc(), KNeighborsRegressor(n_neighbors=200)),
        "svr_rbf": make_pipeline(sc(), SVR(C=1.0, epsilon=0.05, gamma="scale")),
        "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=200, max_depth=4,
                                               max_features=0.5, n_jobs=-1, random_state=SEED),
        "gradient_boosting": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.03,
                                                           max_depth=3, min_samples_leaf=200,
                                                           random_state=SEED),
        "monotone_random_forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=200, max_depth=4, max_features=0.5,
            monotonic_cst=monotone(REG_FEATURES), n_jobs=-1, random_state=SEED),
        "monotone_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.03, max_depth=3, min_samples_leaf=200,
            monotonic_cst=monotone(REG_FEATURES), random_state=SEED),
    }


def _log_ratio(T: pd.DataFrame) -> np.ndarray:
    return np.log(T.aqi.to_numpy() / T.city_aqi.to_numpy())


def _aqi_from_ratio(T: pd.DataFrame, lr: np.ndarray) -> np.ndarray:
    return T.city_aqi.to_numpy() * np.exp(lr)


def _clf_scores(y, p) -> dict:
    return {"accuracy": accuracy_score(y, p), "balanced_accuracy": balanced_accuracy_score(y, p),
            "macro_f1": f1_score(y, p, average="macro"),
            "recall_moderate": float(np.mean(p[y == 2] == 2)) if np.any(y == 2) else np.nan}


def _reg_scores(y, p) -> dict:
    return {"rmse": math.sqrt(mean_squared_error(y, p)), "mae": mean_absolute_error(y, p),
            "r2": r2_score(y, p),
            "class_accuracy_from_aqi": accuracy_score(aqi_class(y), aqi_class(p))}


def loso_predictions(T: pd.DataFrame, model, task: str) -> np.ndarray:
    """Out-of-station predictions for every row (each station predicted by a model that never
    saw it). task 'reg' returns AQI (rebuilt from the predicted log-ratio), 'clf' the class."""
    pred = np.empty(len(T)) if task == "reg" else np.empty(len(T), dtype=int)
    cols = REG_FEATURES if task == "reg" else FEATURES
    target = _log_ratio(T) if task == "reg" else T.aqi_class.to_numpy()
    for s in T.station.unique():
        tr, te = (T.station != s).to_numpy(), (T.station == s).to_numpy()
        m = clone(model).fit(T.loc[tr, cols], target[tr])
        p = m.predict(T.loc[te, cols])
        pred[te] = _aqi_from_ratio(T[te], p) if task == "reg" else p
    return pred


def evaluate(T: pd.DataFrame, split_date: str = "2026-07-01") -> dict:
    """LOSO + time-split scores for every classifier and regressor, plus the
    'city level only' baseline (predict a station from the other stations' mean AQI)."""
    out = {"classification": [], "regression": [], "oof": {}}
    yc, yr = T.aqi_class.to_numpy(), T.aqi.to_numpy()
    base = T.city_aqi.to_numpy()
    out["classification"].append({"model": "city_level_baseline", "cv": "loso",
                                  **_clf_scores(yc, aqi_class(base))})
    out["regression"].append({"model": "city_level_baseline", "cv": "loso", **_reg_scores(yr, base)})
    tr, te = T.date < split_date, T.date >= split_date
    for name, m in classifiers().items():
        p = loso_predictions(T, m, "clf")
        out["oof"][f"clf_{name}"] = p
        out["classification"].append({"model": name, "cv": "loso", **_clf_scores(yc, p)})
        mm = clone(m).fit(T.loc[tr, FEATURES], yc[tr.to_numpy()])
        out["classification"].append({"model": name, "cv": "time_split",
                                      **_clf_scores(yc[te.to_numpy()], mm.predict(T.loc[te, FEATURES]))})
        print(f"  [clf] {name:20s} LOSO macro-F1 {out['classification'][-2]['macro_f1']:.3f}")
    for name, m in regressors().items():
        p = loso_predictions(T, m, "reg")
        out["oof"][f"reg_{name}"] = p
        out["regression"].append({"model": name, "cv": "loso", **_reg_scores(yr, p)})
        mm = clone(m).fit(T.loc[tr, REG_FEATURES], _log_ratio(T)[tr.to_numpy()])
        pr = _aqi_from_ratio(T[te], mm.predict(T.loc[te, REG_FEATURES]))
        out["regression"].append({"model": name, "cv": "time_split",
                                  **_reg_scores(yr[te.to_numpy()], pr)})
        print(f"  [reg] {name:20s} LOSO RMSE {out['regression'][-2]['rmse']:.2f}")
    out["classification"] = pd.DataFrame(out["classification"])
    out["regression"] = pd.DataFrame(out["regression"])
    return out


def pick_best(ev: dict, monotone_only: bool = True) -> tuple[str, str]:
    """Best LOSO classifier (macro-F1) and regressor (RMSE). By default only physically
    constrained (monotone_*) models are eligible for deployment; the others are reported for
    comparison."""
    c = ev["classification"]
    c = c[(c.cv == "loso") & ~c.model.isin(["majority_baseline", "city_level_baseline"])]
    r = ev["regression"]
    r = r[(r.cv == "loso") & (r.model != "city_level_baseline")]
    if monotone_only:
        c, r = c[c.model.str.startswith("monotone")], r[r.model.str.startswith("monotone")]
    return (c.sort_values("macro_f1", ascending=False).iloc[0].model,
            r.sort_values("rmse").iloc[0].model)


def confusion(T: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    cm = confusion_matrix(T.aqi_class, pred, labels=[0, 1, 2])
    return pd.DataFrame(cm, index=[f"true {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES])


# --------------------------------------------------------------------------- bundle
def fit_final(T: pd.DataFrame, clf_name: str, reg_name: str) -> dict:
    clf = clone(classifiers()[clf_name]).fit(T[FEATURES], T.aqi_class)
    reg = clone(regressors()[reg_name]).fit(T[REG_FEATURES], _log_ratio(T))
    return {"classifier": clf, "regressor": reg, "classifier_name": clf_name,
            "regressor_name": reg_name, "features": FEATURES, "reg_features": REG_FEATURES,
            "reg_target": "log(AQI / city AQI)", "spatial": SPATIAL, "day": DAY,
            "classes": CLASSES}


def save_bundle(bundle: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_bundle(path: Path) -> dict:
    return joblib.load(path)


def period_day_features(daily: pd.DataFrame, when: str | None) -> pd.DataFrame:
    """Day-feature rows representing a period:
    'YYYY-MM-DD' -> that day; 'YYYY-MM' -> every day of that month;
    None -> 12 rows, one per month (monthly means of the day features)."""
    f = day_features(daily)
    f.index = pd.to_datetime(f.index)
    if when and len(when) == 10:
        ts = pd.Timestamp(when)
        if ts in f.index:
            return f.loc[[ts]]
        when = when[:7]
    if when:
        m = f[f.index.to_period("M") == pd.Period(when, "M")]
        if len(m):
            return m
    return f.groupby(f.index.to_period("M")).mean()


def predict_places(bundle: dict, places: pd.DataFrame, dayf: pd.DataFrame,
                   batch: int = 400_000) -> tuple[np.ndarray, np.ndarray]:
    """Mean predicted AQI and mean P(Moderate or worse) for each place over the given days.
    places: DataFrame with the SPATIAL columns; dayf: rows of DAY features."""
    n = len(places)
    aqi_sum = np.zeros(n)
    p_sum = np.zeros(n)
    S = places[bundle["spatial"]].to_numpy()
    for _, drow in dayf[bundle["day"]].iterrows():
        D = np.broadcast_to(drow.to_numpy(), (n, len(bundle["day"])))
        X = pd.DataFrame(np.hstack([S, D]), columns=bundle["features"])
        city = float(drow["city_aqi"])
        for i in range(0, n, batch):
            sl = slice(i, i + batch)
            lr = bundle["regressor"].predict(X.iloc[sl][bundle["reg_features"]])
            aqi_sum[sl] += city * np.exp(lr)
            p_sum[sl] += bundle["classifier"].predict_proba(X.iloc[sl][bundle["features"]])[:, 2]
    k = len(dayf)
    return aqi_sum / k, p_sum / k
