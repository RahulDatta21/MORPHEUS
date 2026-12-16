"""Tests for the ML air-quality model (src/ml_model.py)."""
import json

import numpy as np
import pandas as pd
import pytest

from src import air_quality as aq
from src import ml_model as ml
from src.road_network import PROJECT_ROOT


def test_aqi_class_boundaries():
    assert list(ml.aqi_class([0, 50, 51, 100, 101, 199, 350])) == [0, 0, 1, 1, 2, 2, 2]


@pytest.fixture(scope="module")
def daily(cfg):
    p = PROJECT_ROOT / cfg["green"]["station_csv"]
    if not p.exists():
        pytest.skip("station CSV missing: run scripts/extract_kspcb_aqi.py")
    return aq.load_daily(cfg)


@pytest.fixture(scope="module")
def table(daily):
    rng = np.random.default_rng(1)
    st = sorted(daily.station.unique())
    sf = pd.DataFrame(rng.uniform(0, 1, (len(st), len(ml.SPATIAL))), index=st, columns=ml.SPATIAL)
    return ml.training_table(daily, sf), sf


def test_city_level_feature_excludes_own_station(daily, table):
    T, _ = table
    row = T.iloc[100]
    others = daily[(daily.date == row.date) & (daily.station != row.station)].aqi.mean()
    assert row.city_aqi == pytest.approx(others)


def test_training_table_has_all_features_and_no_missing(table):
    T, _ = table
    assert set(ml.FEATURES) <= set(T.columns)
    assert not T[ml.FEATURES].isna().any().any()
    assert set(T.aqi_class.unique()) <= {0, 1, 2}


def test_period_features(daily):
    assert len(ml.period_day_features(daily, "2026-03-15")) == 1
    assert len(ml.period_day_features(daily, "2026-03")) == 31
    assert len(ml.period_day_features(daily, None)) == 12


def test_predict_places_shapes_and_ranges(daily, table):
    T, sf = table
    b = ml.fit_final(T, "gradient_boosting", "gradient_boosting")
    places = sf.iloc[:4].reset_index(drop=True)
    a, p = ml.predict_places(b, places, ml.period_day_features(daily, "2026-07"))
    assert a.shape == p.shape == (4,)
    assert np.all((p >= 0) & (p <= 1))
    assert np.all((a > 0) & (a < 500))


def test_trained_model_beats_majority_baseline(cfg):
    rep = PROJECT_ROOT / cfg["paths"]["results_dir"] / "ml_report.json"
    csv = PROJECT_ROOT / cfg["paths"]["results_dir"] / "ml_cv_classification.csv"
    if not rep.exists() or not csv.exists():
        pytest.skip("run scripts/train_ml_model.py first")
    r = json.loads(rep.read_text())
    c = pd.read_csv(csv)
    maj = c[(c.model == "majority_baseline") & (c.cv == "loso")].iloc[0]
    assert r["classifier_scores"]["loso"]["macro_f1"] > maj.macro_f1


def test_deployed_model_respects_physical_directions(cfg):
    """More major roads never lowers predicted AQI or P(Moderate); more green never raises them."""
    path = PROJECT_ROOT / "data/processed/ml_aq_model.joblib"
    if not path.exists():
        pytest.skip("run scripts/train_ml_model.py first")
    b = ml.load_bundle(path)
    daily = aq.load_daily(cfg)
    dayf = ml.period_day_features(daily, "2026-03")
    rng = np.random.default_rng(3)
    base = pd.DataFrame(rng.uniform(0, 0.3, (50, len(ml.SPATIAL))), columns=ml.SPATIAL)
    base[["roads_250", "roads_1000"]] = rng.uniform(0, 10, (50, 2))
    a0, p0 = ml.predict_places(b, base, dayf)
    more_roads = base.assign(roads_250=base.roads_250 + 10, roads_1000=base.roads_1000 + 5)
    a1, p1 = ml.predict_places(b, more_roads, dayf)
    assert np.all(a1 >= a0 - 1e-9) and np.all(p1 >= p0 - 1e-9)
    more_green = base.assign(green_250=base.green_250 + 0.5, green_local=base.green_local + 0.5)
    a2, p2 = ml.predict_places(b, more_green, dayf)
    assert np.all(a2 <= a0 + 1e-9) and np.all(p2 <= p0 + 1e-9)
