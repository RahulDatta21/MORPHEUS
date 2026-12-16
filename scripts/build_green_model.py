"""Build the green-route air-quality model and per-edge green attributes.

Steps:
    1. OSM land use (green areas, industrial areas, major roads), downloaded once and cached
    2. feature rasters (green / industrial share, major-road density within 250 m and 1 km;
       green cover within 100 m of each road)
    3. per-pollutant model of each station's log-ratio to the city level, method chosen by
       leave-one-station-out cross-validation
    4. predictions on every edge of the road graph -> data/processed/green_edges.csv.gz

Run after scripts/extract_kspcb_aqi.py and scripts/build_graph.py:
    .venv/Scripts/python scripts/build_green_model.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import air_quality as aq  # noqa: E402
from src.road_network import PROJECT_ROOT, load_config, load_graph  # noqa: E402


def edge_midpoints(G) -> pd.DataFrame:
    rows = []
    for u, v, d in G.edges(data=True):
        geom = d.get("geometry")
        if geom is not None:
            p = geom.interpolate(0.5, normalized=True)
            x, y = p.x, p.y
        else:
            x = (G.nodes[u]["x"] + G.nodes[v]["x"]) / 2
            y = (G.nodes[u]["y"] + G.nodes[v]["y"]) / 2
        rows.append((u, v, float(x), float(y)))
    return pd.DataFrame(rows, columns=["u", "v", "x", "y"])


def main() -> None:
    cfg = load_config()
    g = cfg["green"]
    stations = aq.load_stations(cfg)
    daily = aq.load_daily(cfg)
    print(f"[data] {len(daily)} station-days, {daily.station.nunique()} stations, "
          f"{daily.date.min().date()} .. {daily.date.max().date()}")

    layers = aq.fetch_landuse(cfg)
    grid, feats = aq.build_feature_rasters(cfg, layers)
    model_feats = [k for k in feats if k != "green_local"]

    X = aq.sample(grid, feats, stations.x, stations.y, model_feats)
    X.index = stations.index
    print("\nstation land-use features (green/industrial = area share, roads = km per km²):")
    print(X.round(3).to_string())

    model = aq.fit_model(cfg, daily, stations, X)
    model["station_features"] = X.round(5).to_dict("index")
    model["feature_rasters"] = {"grid_m": grid.res, "buffers_m": g["buffers_m"],
                                "local_green_buffer_m": g["local_green_buffer_m"]}

    val = pd.DataFrame(model["validation"])
    print("\nleave-one-station-out validation (daily concentrations, µg/m³):")
    print(val.round(3).to_string(index=False))
    for p, m in model["pollutants"].items():
        print(f"  {p}: using '{m['method']}' "
              f"(stations: {len(m['stations'])})")

    G = load_graph(cfg)
    E = edge_midpoints(G)
    F = aq.sample(grid, feats, E.x, E.y)
    E = pd.concat([E, F], axis=1)
    for p in model["pollutants"]:
        E[f"lr_{p}"] = aq.predict_log_ratio(model, p, E[model_feats].to_numpy(), E.x, E.y)
    out = PROJECT_ROOT / g["edges_out"]
    out.parent.mkdir(parents=True, exist_ok=True)
    E.round(5).to_csv(out, index=False)
    print(f"\n[edges] {len(E)} edges -> {out.relative_to(PROJECT_ROOT)}")
    print(E[["green_local"] + [f"lr_{p}" for p in model["pollutants"]]].describe()
          .T[["mean", "min", "50%", "max"]].round(3).to_string())

    aq.save_model(model, PROJECT_ROOT / g["model_out"])
    rep = PROJECT_ROOT / cfg["paths"]["results_dir"] / "green_model_validation.csv"
    val.to_csv(rep, index=False)
    print(f"[model] -> {g['model_out']}; validation -> {rep.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
