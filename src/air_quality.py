"""Air-quality model for the green route: land-use regression on KSPCB station data.

Idea
----
KSPCB publishes daily pollutant averages at 11 fixed stations. To estimate pollution on any
road we split a station's daily value into

    c(station, day) = city_level(day) * exp(r(station))

* ``city_level(day)``: mean over the stations reporting that day (captures weather, season,
  festivals: things that move the whole city together).
* ``r(station)``: the station's typical log-ratio to the city level (captures place: traffic,
  industry, parks). This is what we learn from land use, so it can be predicted anywhere.

``r`` is modelled from OpenStreetMap land-use features around each point (green cover, major-road
density, industrial land within 250 m and 1 km) with ridge regression, optionally plus
inverse-distance-weighted (IDW) residuals ("regression kriging" light). With only 11 stations
the candidate methods are compared by leave-one-station-out cross-validation (LOSO) and the best
one is used. Results are ESTIMATES; there are no road-level measurements.

All coordinates here are metres in the graph CRS (UTM 43N, EPSG:32643).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.signal import fftconvolve

from src.road_network import PROJECT_ROOT, _configure_osmnx

CRS = "EPSG:32643"

# OSM tags. "Green" includes water bodies (Bengaluru's lakes) because they also mean no traffic.
GREEN_TAGS = {
    "leisure": ["park", "garden", "golf_course", "nature_reserve", "recreation_ground"],
    "landuse": ["forest", "grass", "meadow", "recreation_ground", "cemetery", "village_green",
                "orchard", "farmland"],
    "natural": ["wood", "scrub", "grassland", "wetland", "water", "heath"],
}
INDUSTRIAL_TAGS = {"landuse": ["industrial"]}
MAJOR_ROAD_TAGS = {"highway": ["motorway", "trunk", "primary", "secondary", "motorway_link",
                               "trunk_link", "primary_link", "secondary_link"]}

# CPCB National AQI breakpoints: concentration at sub-index 0, 50, 100, 200, 300, 400, 500.
AQI_BREAKPOINTS = {
    "pm10": [0, 50, 100, 250, 350, 430, 600],
    "pm25": [0, 30, 60, 90, 120, 250, 380],
    "no2": [0, 40, 80, 180, 280, 400, 600],
    "so2": [0, 40, 80, 380, 800, 1600, 2000],
    "co": [0, 1.0, 2.0, 10, 17, 34, 50],
    "o3": [0, 50, 100, 168, 208, 748, 1000],
    "nh3": [0, 200, 400, 800, 1200, 1800, 2400],
}
AQI_LEVELS = [0, 50, 100, 200, 300, 400, 500]


def sub_index(pollutant: str, conc):
    """CPCB AQI sub-index (piecewise linear) for a concentration (scalar or array)."""
    return np.interp(conc, AQI_BREAKPOINTS[pollutant], AQI_LEVELS)


def aqi_from(concs: dict) -> np.ndarray:
    """AQI = max sub-index over the given pollutants. concs: {pollutant: array}."""
    subs = [sub_index(p, np.asarray(c, dtype=float)) for p, c in concs.items()]
    return np.nanmax(np.vstack(subs), axis=0)


# --------------------------------------------------------------------------- inputs
def _path(cfg, key) -> Path:
    return PROJECT_ROOT / cfg["green"][key]


def load_stations(cfg: dict) -> pd.DataFrame:
    tr = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    rows = []
    for sid, s in cfg["aq_stations"].items():
        x, y = tr.transform(s["lon"], s["lat"])
        rows.append({"station": sid, "name": s["name"], "lat": s["lat"], "lon": s["lon"],
                     "x": x, "y": y, "coord_match": s.get("match", "")})
    return pd.DataFrame(rows).set_index("station")


def load_daily(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(_path(cfg, "station_csv"), parse_dates=["date"])


def _with_backoff(fn, tries: int = 6, first_wait_s: float = 30.0):
    """Retry Overpass calls with exponential backoff (the public server asks for this when
    it is at capacity)."""
    import time
    wait = first_wait_s
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # osmnx raises its own HTTP/status errors
            if i == tries - 1:
                raise
            print(f"[landuse] Overpass error ({type(e).__name__}); retry {i + 1}/{tries - 1} "
                  f"in {wait:.0f} s")
            time.sleep(wait)
            wait *= 2


def fetch_landuse(cfg: dict, refresh: bool = False) -> dict[str, gpd.GeoDataFrame]:
    """Download (once) and cache OSM green areas, industrial areas and major roads."""
    _configure_osmnx(cfg)
    b = cfg["green"]["feature_bbox"]
    bbox = (b["west"], b["south"], b["east"], b["north"])
    out_dir = PROJECT_ROOT / "data" / "raw" / "landuse"
    out_dir.mkdir(parents=True, exist_ok=True)
    layers = {}
    for name, tags, geom_types in [("green", GREEN_TAGS, ("Polygon", "MultiPolygon")),
                                   ("industrial", INDUSTRIAL_TAGS, ("Polygon", "MultiPolygon")),
                                   ("major_roads", MAJOR_ROAD_TAGS, ("LineString", "MultiLineString"))]:
        f = out_dir / f"{name}.gpkg"
        if f.exists() and not refresh:
            layers[name] = gpd.read_file(f)
            continue
        print(f"[landuse] downloading OSM '{name}' features for bbox {bbox} ...")
        gdf = _with_backoff(lambda: ox.features.features_from_bbox(bbox, tags))
        gdf = gdf[gdf.geometry.geom_type.isin(geom_types)][["geometry"]].reset_index(drop=True)
        gdf = gdf.to_crs(CRS)
        gdf.to_file(f, driver="GPKG")
        layers[name] = gdf
    for k, v in layers.items():
        print(f"[landuse] {k}: {len(v)} features")
    return layers


# --------------------------------------------------------------------------- rasters
@dataclass
class Grid:
    x0: float
    y0: float
    res: float
    nx: int
    ny: int

    def centres(self):
        xs = self.x0 + (np.arange(self.nx) + 0.5) * self.res
        ys = self.y0 + (np.arange(self.ny) + 0.5) * self.res
        return np.meshgrid(xs, ys)  # arrays shaped (ny, nx)

    def index(self, x, y):
        ix = np.clip(((np.asarray(x) - self.x0) / self.res).astype(int), 0, self.nx - 1)
        iy = np.clip(((np.asarray(y) - self.y0) / self.res).astype(int), 0, self.ny - 1)
        return iy, ix


def make_grid(cfg: dict) -> Grid:
    b = cfg["green"]["feature_bbox"]
    tr = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    xs, ys = tr.transform([b["west"], b["east"], b["west"], b["east"]],
                          [b["south"], b["south"], b["north"], b["north"]])
    res = float(cfg["green"]["grid_m"])
    x0, y0 = min(xs), min(ys)
    return Grid(x0, y0, res, int(math.ceil((max(xs) - x0) / res)), int(math.ceil((max(ys) - y0) / res)))


def polygon_mask(grid: Grid, gdf: gpd.GeoDataFrame) -> np.ndarray:
    """1.0 where a grid-cell centre lies inside any polygon."""
    X, Y = grid.centres()
    pts = shapely.points(X.ravel(), Y.ravel())
    tree = shapely.STRtree(gdf.geometry.values)
    hit_pts, _ = tree.query(pts, predicate="within")
    m = np.zeros(pts.shape[0], dtype=np.float32)
    m[np.unique(hit_pts)] = 1.0
    return m.reshape(X.shape)


def line_length_raster(grid: Grid, gdf: gpd.GeoDataFrame, step: float = 10.0) -> np.ndarray:
    """Metres of line falling in each grid cell (lines sampled every `step` metres)."""
    r = np.zeros((grid.ny, grid.nx), dtype=np.float64)
    for geom in gdf.geometry.values:
        L = geom.length
        if L <= 0:
            continue
        n = max(1, int(math.ceil(L / step)))
        d = (np.arange(n) + 0.5) * (L / n)
        p = shapely.line_interpolate_point(geom, d)
        iy, ix = grid.index(shapely.get_x(p), shapely.get_y(p))
        np.add.at(r, (iy, ix), L / n)
    return r


def disc(radius_m: float, res: float) -> np.ndarray:
    k = max(1, int(round(radius_m / res)))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    return ((xx ** 2 + yy ** 2) <= k * k).astype(np.float64)


def neighbourhood_mean(raster: np.ndarray, radius_m: float, res: float) -> np.ndarray:
    """Mean of `raster` within a disc of radius_m around each cell (edges renormalised)."""
    k = disc(radius_m, res)
    num = fftconvolve(raster, k, mode="same")
    den = fftconvolve(np.ones_like(raster), k, mode="same")
    return np.clip(num / den, 0, None)


def build_feature_rasters(cfg: dict, layers: dict) -> tuple[Grid, dict[str, np.ndarray]]:
    """Feature rasters: green_<r>, industrial_<r> (area fraction 0..1) and roads_<r> (km/km²)."""
    grid = make_grid(cfg)
    print(f"[features] grid {grid.nx} x {grid.ny} cells at {grid.res:.0f} m")
    green = polygon_mask(grid, layers["green"])
    ind = polygon_mask(grid, layers["industrial"])
    roads = line_length_raster(grid, layers["major_roads"])  # metres per cell
    roads_density = roads / 1000.0 / (grid.res / 1000.0) ** 2  # km per km² per cell
    feats = {}
    for r in cfg["green"]["buffers_m"]:
        feats[f"green_{r}"] = neighbourhood_mean(green, r, grid.res)
        feats[f"industrial_{r}"] = neighbourhood_mean(ind, r, grid.res)
        feats[f"roads_{r}"] = neighbourhood_mean(roads_density, r, grid.res)
    lr = cfg["green"]["local_green_buffer_m"]
    feats["green_local"] = neighbourhood_mean(green, lr, grid.res)
    return grid, feats


def sample(grid: Grid, feats: dict, x, y, names=None) -> pd.DataFrame:
    iy, ix = grid.index(x, y)
    names = names or list(feats)
    return pd.DataFrame({n: feats[n][iy, ix] for n in names})


# --------------------------------------------------------------------------- model
def city_level(daily: pd.DataFrame, pollutant: str, exclude: str | None = None) -> pd.Series:
    """Geometric-mean-free city level: arithmetic mean over reporting stations per date."""
    d = daily if exclude is None else daily[daily.station != exclude]
    return d.dropna(subset=[pollutant]).groupby("date")[pollutant].mean()


def station_log_ratio(daily: pd.DataFrame, pollutant: str, exclude: str | None = None) -> pd.Series:
    """Mean over days of log(station / city level) for each station that measures `pollutant`."""
    lvl = city_level(daily, pollutant, exclude)
    d = daily.dropna(subset=[pollutant]).copy()
    d = d[d[pollutant] > 0]
    d["lvl"] = d.date.map(lvl)
    d = d.dropna(subset=["lvl"])
    d["lr"] = np.log(d[pollutant] / d["lvl"])
    return d.groupby("station").lr.mean()


def _ridge_fit(X: np.ndarray, y: np.ndarray, lam: float):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    b0 = y.mean()
    coef = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - b0))
    return {"mu": mu, "sd": sd, "b0": b0, "coef": coef}


def _ridge_predict(m, X):
    return m["b0"] + ((X - m["mu"]) / m["sd"]) @ m["coef"]


def _idw(xs, ys, vals, qx, qy, power):
    qx, qy = np.atleast_1d(qx).astype(float), np.atleast_1d(qy).astype(float)
    d = np.hypot(qx[:, None] - xs[None, :], qy[:, None] - ys[None, :])
    d = np.maximum(d, 1.0)
    w = 1.0 / d ** power
    return (w @ vals) / w.sum(1)


METHODS = ("city_mean", "idw", "ridge", "ridge_idw")


def _predict_ratio(method, fit, X_q, qx, qy, power):
    if method == "city_mean":
        return np.zeros(len(X_q))
    if method == "idw":
        return _idw(fit["sx"], fit["sy"], fit["y"], qx, qy, power)
    base = _ridge_predict(fit["ridge"], X_q)
    if method == "ridge":
        return base
    return base + _idw(fit["sx"], fit["sy"], fit["resid"], qx, qy, power)


def _fit_ratio(stations: pd.DataFrame, X: pd.DataFrame, y: pd.Series, lam: float):
    sx = stations.loc[y.index, "x"].to_numpy()
    sy = stations.loc[y.index, "y"].to_numpy()
    Xs = X.loc[y.index].to_numpy()
    ridge = _ridge_fit(Xs, y.to_numpy(), lam)
    resid = y.to_numpy() - _ridge_predict(ridge, Xs)
    return {"sx": sx, "sy": sy, "y": y.to_numpy(), "ridge": ridge, "resid": resid}


def loso_validate(daily, stations, X, pollutant, lam, power) -> pd.DataFrame:
    """Leave-one-station-out: hide a station entirely (it is also removed from the city level),
    predict its daily concentrations, and score RMSE / MAE / R² per method."""
    out = []
    present = daily.dropna(subset=[pollutant]).station.unique()
    for s in present:
        train_daily = daily[daily.station != s]
        y = station_log_ratio(train_daily, pollutant)
        fit = _fit_ratio(stations, X, y, lam)
        lvl = city_level(train_daily, pollutant)
        test = daily[(daily.station == s)].dropna(subset=[pollutant])
        test = test[test.date.isin(lvl.index)]
        for m in METHODS:
            r = _predict_ratio(m, fit, X.loc[[s]].to_numpy(), stations.loc[[s], "x"].to_numpy(),
                               stations.loc[[s], "y"].to_numpy(), power)[0]
            pred = test.date.map(lvl).to_numpy() * math.exp(r)
            out.append({"station": s, "method": m, "obs": test[pollutant].to_numpy(), "pred": pred})
    rows = []
    for m in METHODS:
        o = np.concatenate([r["obs"] for r in out if r["method"] == m])
        p = np.concatenate([r["pred"] for r in out if r["method"] == m])
        rows.append({"pollutant": pollutant, "method": m, "n": len(o),
                     "rmse": float(np.sqrt(np.mean((o - p) ** 2))),
                     "mae": float(np.mean(np.abs(o - p))),
                     "r2": float(1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2))})
    return pd.DataFrame(rows)


def fit_model(cfg: dict, daily: pd.DataFrame, stations: pd.DataFrame, X: pd.DataFrame) -> dict:
    """Fit every pollutant, pick the best method by LOSO RMSE, return a JSON-able model."""
    g = cfg["green"]
    lam, power = float(g["ridge_lambda"]), float(g["idw_power"])
    min_gain = float(g.get("min_rmse_gain", 0.02))
    model = {"features": list(X.columns), "idw_power": power, "min_rmse_gain": min_gain,
             "pollutants": {}, "validation": []}
    for p in g["pollutants"]:
        val = loso_validate(daily, stations, X, p, lam, power)
        # Use a spatial method only if it beats the plain city level by a real margin.
        base = float(val.loc[val.method == "city_mean", "rmse"].iloc[0])
        cand = val[val.rmse <= (1 - min_gain) * base].sort_values("rmse")
        best = cand.iloc[0]["method"] if len(cand) else "city_mean"
        y = station_log_ratio(daily, p)
        fit = _fit_ratio(stations, X, y, lam)
        lvl = city_level(daily, p)
        model["pollutants"][p] = {
            "method": best,
            "stations": list(y.index),
            "station_xy": np.c_[fit["sx"], fit["sy"]].tolist(),
            "station_log_ratio": fit["y"].tolist(),
            "ridge": {k: np.asarray(v).tolist() if not np.isscalar(v) else float(v)
                      for k, v in fit["ridge"].items()},
            "resid": fit["resid"].tolist(),
            # predictions are clipped to the range observed at stations (no extrapolation)
            "clip": [float(fit["y"].min() - 0.1), float(fit["y"].max() + 0.1)],
            "city_level": {d.strftime("%Y-%m-%d"): float(v) for d, v in lvl.items()},
        }
        model["validation"] += val.to_dict("records")
    return model


def save_model(model: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, indent=1))


def load_model(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def predict_log_ratio(model: dict, pollutant: str, X: np.ndarray, qx, qy) -> np.ndarray:
    m = model["pollutants"][pollutant]
    xy = np.asarray(m["station_xy"])
    fit = {"sx": xy[:, 0], "sy": xy[:, 1], "y": np.asarray(m["station_log_ratio"]),
           "ridge": {k: np.asarray(v) for k, v in m["ridge"].items()},
           "resid": np.asarray(m["resid"])}
    r = _predict_ratio(m["method"], fit, X, qx, qy, model["idw_power"])
    lo, hi = m.get("clip", (-np.inf, np.inf))
    return np.clip(r, lo, hi)


def level_for(model: dict, pollutant: str, when: str | None = None) -> float:
    """City level for a date 'YYYY-MM-DD', a month 'YYYY-MM', or None (annual mean).

    A date without data falls back to its month, then to the annual mean."""
    lv = pd.Series(model["pollutants"][pollutant]["city_level"])
    lv.index = pd.to_datetime(lv.index)
    if when:
        if len(when) == 10 and pd.Timestamp(when) in lv.index:
            return float(lv[pd.Timestamp(when)])
        month = lv[lv.index.to_period("M") == pd.Period(when[:7], "M")]
        if len(month):
            return float(month.mean())
    return float(lv.mean())
