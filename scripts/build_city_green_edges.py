"""Green-route edge table for the whole Bengaluru Urban road graph (extends Route 2's coverage).

scripts/build_green_model.py scores only the central graph (config study_area, ~16 x 16 km).
The OSM land-use rasters it uses cover the full config green.feature_bbox (all of Bengaluru),
and both air-quality models (land-use regression and the ML random forests) use land-use
features only, no coordinates. So every road of the Bengaluru Urban graph inside that box
can be scored with the SAME fitted models, without refitting anything.

Edges outside feature_bbox are left out; attach_green_attributes gives them a neutral cost.

    .venv/Scripts/python scripts/build_city_green_edges.py
    -> data/processed/green_edges_city.csv.gz   (config green.edges_city_out)

Caveat: the 11 KSPCB stations are all inside the city, so predictions for outlying towns
(Anekal, Hoskote side, ...) are extrapolations from land use alone.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_green_model import edge_midpoints  # noqa: E402
from src import air_quality as aq  # noqa: E402
from src.city_graph import load_city_graph  # noqa: E402
from src.road_network import PROJECT_ROOT, load_config  # noqa: E402


def main() -> None:
    cfg = load_config()
    g = cfg["green"]
    t0 = time.perf_counter()
    G = load_city_graph(cfg)
    print(f"[city] {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges "
          f"({time.perf_counter() - t0:.0f} s); crs {G.graph['crs']}")

    E = edge_midpoints(G)
    if str(G.graph["crs"]).upper() != aq.CRS.upper():  # rasters are in aq.CRS
        tr = Transformer.from_crs(G.graph["crs"], aq.CRS, always_xy=True)
        E["x"], E["y"] = tr.transform(E.x.to_numpy(), E.y.to_numpy())
    grid = aq.make_grid(cfg)
    inside = ((E.x >= grid.x0) & (E.x < grid.x0 + grid.nx * grid.res) &
              (E.y >= grid.y0) & (E.y < grid.y0 + grid.ny * grid.res))
    E = E[inside].reset_index(drop=True)
    print(f"[city] {inside.sum():,} of {len(inside):,} edges inside the land-use box")

    grid, feats = aq.build_feature_rasters(cfg, aq.fetch_landuse(cfg))
    E = pd.concat([E, aq.sample(grid, feats, E.x, E.y)], axis=1)
    model = aq.load_model(PROJECT_ROOT / g["model_out"])
    model_feats = [k for k in feats if k != "green_local"]
    for p in model["pollutants"]:
        E[f"lr_{p}"] = aq.predict_log_ratio(model, p, E[model_feats].to_numpy(), E.x, E.y)

    out = PROJECT_ROOT / g["edges_city_out"]
    E.round(5).to_csv(out, index=False)
    print(f"[edges] {len(E):,} edges -> {out.relative_to(PROJECT_ROOT)}")
    print(E[["green_local"] + [f"lr_{p}" for p in model["pollutants"]]].describe()
          .T[["mean", "min", "50%", "max"]].round(3).to_string())
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
