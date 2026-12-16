# Technical reference: Optimality-Based Route Planning on Road Maps (Bengaluru)

**Demonstrating the project:** see [DEMO.md](DEMO.md) (commands and talking points for all four routes).

**Milestone 1: shortest-path route.** This is a small Google-Maps-style planner on the OpenStreetMap
drive network of central Bengaluru. The shortest route is computed with **A\*** (our own
`heapq` implementation, haversine heuristic). **Dijkstra** (also our own) and
`networkx.dijkstra_path` serve as verification oracles.

Milestone 1 is deterministic graph search, checked against independent shortest-path oracles.
**Milestone 2 (green route)** adds a statistical air-quality model and a human-feedback loop; see
[Green route](#green-route-milestone-2) below.

Map data © OpenStreetMap contributors (ODbL).

---

## Setup

Python 3.13 (64-bit) on Windows was used. Run from the project folder:

```bash
py -3.13 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

(On Linux/macOS use `python3.13 -m venv .venv` and `.venv/bin/python`.)

## Run

```bash
.venv/Scripts/python scripts/build_graph.py                 # download (once), process, cache, print report
.venv/Scripts/python scripts/run_shortest.py --all-pairs     # all 9 named OD pairs -> results/*.html
.venv/Scripts/python scripts/plot_routes.py                  # first 3 pairs -> figures/named_routes.png
.venv/Scripts/python scripts/plot_routes.py --set additional # other 6 -> figures/additional_routes.png
.venv/Scripts/python scripts/run_shortest.py --pair majestic_to_hebbal
.venv/Scripts/python scripts/run_shortest.py --origin 12.9767,77.5713 --destination 12.9172,77.6228
.venv/Scripts/python scripts/run_benchmark.py               # results/benchmark.csv + figure
.venv/Scripts/python -m pytest tests -v -s                   # all tests (~1.5 min, needs the built graph)
```

`build_graph.py --force-download` ignores the cached raw graph and asks Overpass again.

### Web app (Google-Maps-style)

```bash
.venv/Scripts/python web/server.py            # open http://localhost:8000
.venv/Scripts/python web/server.py --no-city  # lighter: shortest + greenest only
```

Choose a source and destination from about 1,850 named places. These are the areas in
`config.yaml` and `data/uploads/area_centres.json`, plus OSM bus stops, parks, lakes and
industrial estates from `data/processed/place_names.json`
(`scripts/build_place_names.py`, read from the OSMnx cache, no new download). You can also
click the map to drop a pin. Suggestions
re-filter on every character you type. A typo that matches nothing keeps the full list
visible. Switch between Shortest, Greenest, Safest and Optimal. The central graph is ready in about 30 s;
the Bengaluru Urban graph for Safest takes about a minute more, and the city-wide Greenest
about another minute after that. **Greenest outside the central box** uses the same air-quality
models on the Bengaluru Urban graph: `scripts/build_city_green_edges.py` scores the 572,410
roads (89 %) inside `green.feature_bbox` and writes `data/processed/green_edges_city.csv.gz`.
All 11 stations are in the city, so values for outlying towns are extrapolated from land use. Code: `web/server.py`
(standard-library HTTP server) and `web/static/`.

**Map features** (`web/static/maps.js`, `/api/whatshere`, `/api/layer/*`):
- **Turn-by-turn directions** per route (*Directions (n steps)*). Consecutive edges on the same
  OSM street form one step. The turn comes from the bearing change: slight / turn / U-turn.
  Clicking a step zooms to it.
- **Travel time on every mode button** (Shortest / Greenest / Safest), fetched in the background.
- **Alternatives in grey**: click a grey line or a card to select that route.
- **Layers** (bottom left): Default, Satellite (Esri World Imagery) or OSM base map. *Air quality
  on roads* colours each road in view by its estimated AQI (CPCB bands, zoom 13+). *Potholes & road
  hazards* shows every mapped hazard.
- **What's here?** in the map-click popup: road name and type, nearest named place, AQI
  estimate and green cover, and mapped hazards within 400 m.
- **Share**: copies a link (`/?from=…&to=…&mode=…`) that opens the same route.
- **Recent places** at the top of the suggestions, **my location** (◎), a scale bar, and `/` to search.

### Feedback loops in the web app

The planner learns from its users, for both the greenest and the safest route.

**Safest route (hazard detector).**
1. **Report a road problem** (orange button, or click the map → *Report a hazard here*). Upload a
   photo. The location comes from the photo's GPS; if the photo has none, you click the map.
2. The active detector boxes potholes, cracks and speed breakers. You tick the boxes that are real
   and can name a hazard it missed.
3. **Update map** rebuilds the hazard layer in the running server, and the safest route avoids
   the new hazards.
4. Each confirmed photo is a training example. After `safety.retrain_min_new` (50) new ones,
   **Retrain detector** on `/models` fine-tunes a new version on the GPU. The new version is
   checked against the active one on a held-out Bengaluru set and the base test set
   (`TrainerAgent`). It becomes active only if it passes; otherwise it stays a candidate that
   a person can make active by hand.

Mapillary photos from `collect_grid.py` always wait for a person at `/review`.

**Greenest route (pollution weights).**
1. Under a greenest result, answer **Which route would you take?** Each answer is a pairwise
   choice in `data/feedback/route_preferences.jsonl`.
2. Click a road → *greener / more polluted than shown*. You can add your own AQI reading and a
   note. Reports adjust that road's cost (`edge_flags.jsonl`, shown beside the model's estimate).
3. On `/models`, **Fit from choices** proposes α, β, γ (Bradley–Terry fit, `src/feedback.py`)
   next to the weights in use, with how often each agrees with the recorded choices. A person
   reviews the proposal, can edit it, and presses **Apply**. The greenest route uses the new
   weights at once. **Back to defaults** undoes it.

### Demo feedback (synthetic, display only)
`scripts/make_demo_feedback.py` generates about 100 route choices and road reports for
25 Nov to 16 Dec 2026, so the dashboard at `/models` can be shown with realistic activity. They
are built from real routes and AQI estimates on the central graph, with uneven days, commute-hour
peaks, repeat users, hotspots and outliers. They are written to `data/feedback/demo/` with
`"synthetic": true`. The models never read them: the greenest route, *Fit weights*, the bandit and
`green_feedback.py` use only `data/feedback/*.jsonl`. The dashboard marks each one "demo".
`--remove` deletes them.

`scripts/make_demo_hazard_feedback.py` does the same for the safest route: about 100 photo
reports, review sessions and repaired-pothole reports, written to
`data/hazards/demo/feedback.jsonl`. The hazard layer, the safest route and detector retraining
never read that file; the dashboard shows it with one note above the timeline.

## Project layout

```
config.yaml              all parameters (study area, seed, benchmark, OD pairs, file paths)
requirements.txt         pinned versions
data/raw/                raw OSMnx graph (GraphML) + Overpass HTTP cache
data/processed/          processed simple DiGraph (GraphML) + graph_meta.json (retrieval date)
src/road_network.py      download, largest SCC, speeds/times, projection, DiGraph, save/load, report, snapping
src/routes.py            RouteResult, path_totals, haversine, dijkstra, astar, shortest
src/visualization.py     folium map with route, markers, OSM attribution
src/benchmark.py         seeded OD pairs; A* vs Dijkstra vs networkx
scripts/                 build_graph.py, run_shortest.py, run_benchmark.py
tests/                   pytest (toy graph + real graph)
results/                 maps (*.html), benchmark.csv, JSON reports
figures/                 benchmark figure
```

## Config (`config.yaml`)

| key | meaning |
|---|---|
| `study_area.center_lat/lon` | centre of the download (12.9716, 77.5946) |
| `study_area.radius_m` | 8000. OSMnx `graph_from_point(dist=...)` downloads a **square bounding box** with this half-side (about 16 × 16 km), not a circle. Reduce it if downloads are slow. |
| `network_type` | `drive`: OSMnx drivable public roads |
| `random_seed` | seed for benchmark OD pairs (42) |
| `paths.*` | where graphs, cache, results and figures are written |
| `benchmark.n_pairs` / `min_straight_line_m` | 200 pairs, at least 2,000 m straight-line apart |
| `map.tiles` | default basemap: `esri_street` (default), `osm` or `osm_fr`. All three are in the map's layer switcher (top-right icon). |
| `od_pairs` | 9 named pairs with **approximate** coordinates: the original 3 (Majestic, Hebbal, Silk Board) plus 6 independent routes (Indiranagar→Koramangala, Malleshwaram→Jayanagar, Yeshwanthpur→Indiranagar, Banashankari→Shivajinagar, Rajajinagar→Domlur, Frazer Town→BTM Layout). Each point is snapped to the nearest graph node and the snapping distance is printed. Add your own; points must lie inside the study area (lat ≈ 12.90–13.04, lon ≈ 77.52–77.67). |

## Data source

* **OpenStreetMap**, downloaded with **OSMnx 2.1.1** through the **Overpass API**. Nothing is
  scraped from websites. OSMnx checks Overpass `/status` and pauses when rate-limited.
  Responses are cached in `data/raw/osmnx_cache` and the raw graph in `data/raw/`, so the API is
  queried only once.
* **Retrieval date: 2026-11-12** (also stored in `data/processed/graph_meta.json` and on the graph).
* **Licence:** © OpenStreetMap contributors, Open Database License (ODbL) 1.0. Attribution is
  shown on every map and figure.

### Processing

1. Download the drive network and simplify it (OSMnx default): 68,448 nodes, 179,586 edges.
2. Keep the **largest strongly connected component**: 68,130 nodes, 179,028 edges. Every node can
   reach every other node, so every route query on this graph has an answer.
3. `ox.routing.add_edge_speeds` and `add_edge_travel_times`. Each edge gets a `speed_source` tag.
4. Project to UTM zone 43N (EPSG:32643). Original `lat`/`lon` are kept on every node.
5. Collapse parallel edges into a simple `DiGraph`, keeping the **lowest-length** edge, and drop
   self-loops: **178,727 directed edges**.

## Measured vs inferred: edge attributes

"Measured" here means taken directly from the OSM data or computed geometrically from it. Nothing
in this project is measured in the field or in real time.

| attribute | status | source |
|---|---|---|
| `length` (m) | **derived geometrically** | OSMnx great-circle length of the OSM way geometry (mapper-drawn, not surveyed by us) |
| `geometry` | from OSM | way geometry (projected) |
| `highway`, `name`, `ref`, `oneway`, `reversed`, `lanes`, `bridge`, `tunnel`, `junction`, `access`, `width`, `est_width`, `area`, `osmid` | **OSM tags** as mapped (may be missing or out of date) | OpenStreetMap |
| `maxspeed` | OSM tag, present on **2.6%** of edges | OpenStreetMap |
| `speed_kph` | **INFERRED** | `maxspeed` tag if present (2.6%). Otherwise (97.4%) OSMnx imputes the **mean tagged speed of that highway type within this graph**, or the mean of all tagged edges if a type has no tagged edges. Example values: residential 27.9, tertiary/secondary 38.2, primary 41.5, trunk 55.5, motorway 80 km/h. |
| `travel_time` (s) | **INFERRED** | `length / speed_kph`. Free-flow estimate, **no traffic**, no signals, no turn costs |
| `speed_source` | bookkeeping | `osm_maxspeed_tag` or `imputed_osmnx` |

## Algorithms

* `dijkstra(G, s, t, weight)`: binary heap, lazy deletion, stops when `t` is settled.
* `astar(G, s, t, weight="length")`: heuristic h(n) = haversine(n, t) with Earth radius
  6,371,009 m, the same radius OSMnx uses for edge lengths. h(n) therefore never exceeds an
  edge's length, so the heuristic is admissible and consistent and A\* returns optimal routes.
  For `weight="travel_time"`, the heuristic is haversine / (max speed in graph), which is also
  admissible.
* `shortest(G, s, t)`: A\* on `length`. **Stable interface:** later milestones (greenest, safest,
  optimal) will return the same `RouteResult`.
* `RouteResult` fields: `path`, `edges`, `distance_m`, `time_s` (inferred), `algorithm`, `weight`,
  `nodes_expanded` (nodes settled), `runtime_s` (search only), `search_cost` (g(t) inside the
  search). For an unreachable destination: `path=[]` and `distance_m=inf`. For identical origin
  and destination: `path=[s]` and 0 m. A node not in the graph raises `networkx.NodeNotFound`.

## Green route (milestone 2)

`greenest(G, s, t)` in `src/green.py` returns the same `RouteResult` as `shortest()`. It runs A\* on

```
green_cost = length * (1 + alpha * max(0, AQI - 50)/100 + beta * (1 - green_cover) + gamma * P(AQI > 100))
```

Every factor is at least 1, so the haversine heuristic stays admissible. Only the AQI above
50 (the top of the CPCB "Good" band, `green.clean_aqi`) costs extra. Defaults: alpha 4,
beta 0.5, gamma 2. The earlier cost charged the full AQI with alpha 1 and gamma 1. Almost every
road has an AQI of 60–95, so that added nearly the same cost everywhere, and the greenest route
lowered mean AQI by only 1.5 on the named trips. Now it lowers mean AQI by 4.9 on average.

**Data.** KSPCB daily station reports, Oct 2025 – Sep 2026: 11 CAAQMS stations, 4,015 station-days
(see `docs/route2_green_path_data.md`). Station coordinates are in `config.yaml` (`aq_stations`);
KAVIKA and NIMHANS are matched to CPCB sites by name and location, and RVCE is placed at the campus.
OSM green areas, industrial areas and major roads are cached in `data/raw/landuse/`.

**Air-quality model** (`src/air_quality.py`). Each station-day is split into
city level(day) × exp(place effect). The place effect is learned from land use within 250 m and
1 km (green share, industrial share, major-road density) by ridge regression plus IDW of the
residuals. The method for each pollutant is chosen by leave-one-station-out cross-validation and
must beat the plain city level by at least 2 % RMSE. Predictions are clipped to the range seen at
stations.

| pollutant | chosen | LOSO RMSE (µg/m³) | city-level RMSE | R² |
|---|---|---|---|---|
| PM10 (dominant on 89 % of days) | ridge + IDW | 24.5 | 29.0 | 0.43 (vs 0.21) |
| PM2.5 (9 stations) | city level | 13.5 | 13.5 | 0.27 |
| NO2 | city level | 11.6 | 11.6 | no skill from land use |

For PM10, green cover within 250 m is the strongest effect (lower PM10), followed by major-road
density (higher). The month or date matters more than place. In March, 69 % of road segments are
over AQI 100; in July none are.

**Green driveway.** A road segment is a *green driveway* if at least 20 % of the area within
100 m is green (parks, wood, grass, water) and its AQI is ≤ 100. It is *non-green* if its AQI is
over 100.

**Human feedback loop** (`src/feedback.py`):
* `run_greenest.py --ask` shows the shortest and greenest routes and records which one the user
  would take.
* `green_feedback.py fit` learns alpha, beta and gamma from those choices with a Bradley–Terry
  (logit) model. This is the reward-model step of RLHF. An L2 pull towards the current weights
  keeps the fit stable with little data. The learned weights are then used automatically.
* `green_feedback.py flag --at LAT,LON --label green|polluted` lets users correct individual roads.
  Votes are damped as (greens − polluteds) / (votes + 2).

```bash
.venv/Scripts/python scripts/extract_kspcb_aqi.py "../model 2 dataset"   # PDFs -> CSV
.venv/Scripts/python scripts/build_green_model.py                       # OSM features, fit, validate, score edges
.venv/Scripts/python scripts/run_greenest.py --all-pairs [--when 2026-03]
.venv/Scripts/python scripts/run_greenest.py --pair majestic_to_hebbal --ask
.venv/Scripts/python scripts/green_feedback.py fit
```

Results with default weights (annual mean, ML air-quality model): the greenest route is
0–19 % longer than the shortest (+5.0 % on average). It lowers the mean AQI on 8 of the 9 named
trips, by 4.9 on average. Indiranagar → Koramangala has no cleaner option. For example,
Malleshwaram → Jayanagar is +18.8 % distance, mean AQI −15 and green-driveway share +32 points.
Hebbal → Silk Board is +6.7 %, mean AQI −6.4 and +20 points.

**Pollution-avoidance strength (web app).** In Greenest mode the web app offers Low, Balanced
and Strong (`green.strength_presets`; Balanced is the default cost above). On the 9 named trips:

| strength | alpha, gamma, clean AQI | extra distance avg (max) | mean AQI change avg (best) | trips improved |
|---|---|---|---|---|
| Low | 1.5, 1, 50 | +1.6 % (6.7 %) | −2.4 (−6.4) | 5 / 9 |
| Balanced | 4, 2, 50 | +5.0 % (18.8 %) | −4.6 (−15.0) | 8 / 9 |
| Strong | 8, 3, 60 | +8.0 % (34.9 %) | −5.7 (−19.9) | 8 / 9 | Output is in
`results/greenest_routes.json` and the maps are `results/greenest_*.html`.

**Limitations.**
* AQI per road is an estimate interpolated from 11 stations with daily averages. There is no
  time of day and no traffic.
* Street trees mapped as points or lines in OSM are not counted as green cover yet.
* The default weights are a starting point until real user feedback has been collected.

### ML model for all of Bengaluru

`scripts/train_ml_model.py` trains and compares classifiers and regressors:
- classifiers predict the CPCB AQI class (logistic regression, k-NN, SVM, decision tree, random
  forest, gradient boosting, and monotone ordinal versions);
- regressors predict daily AQI (ridge, k-NN, SVR, random forest, gradient boosting, and monotone
  versions).

They are scored by leave-one-station-out cross-validation. The deployed models are the monotone
random forests. The regressor has RMSE 23.7 and R² 0.35, against 25.8 / 0.22 for the city-level
baseline. The classifier has macro-F1 0.47 against 0.35. `run_greenest.py` uses them automatically
(`--model lur` switches back to the land-use regression). City-wide maps are
`figures/ml_citywide_*.png`. The full results, the limitations and the RLHF discussion are in
`docs/ml_model.md`.

### Exploration: the feedback loop as a contextual bandit

`scripts/green_bandit.py ask` chooses which two routes to show with double Thompson sampling. It
keeps a Bayesian posterior over (alpha, beta, gamma), draws two weight vectors, plans the best
route for each, and updates after every answer. This makes the human-feedback loop a contextual
bandit, the simplest form of reinforcement learning.

`scripts/green_bandit.py simulate` tests it with a synthetic user on the real graph. Over 3 seeds
and 150 trips, Thompson ends with weight error 1.20 against 1.66 for always asking "shortest vs
greenest", and regret 0.005 against 0.027 km-equivalent per trip. The fixed strategy learns
faster in the first 25 trips. Details are in `docs/ml_model.md`.

## Safest route for all of Bengaluru (Route 3)

Covers the whole **Bengaluru Urban district** (2,194 km²: the city plus Anekal, Attibele, Jigani,
Yelahanka, Electronic City, Whitefield …) with its own road graph of 260,190 junctions and
640,854 road segments. Routes 1 and 2 keep the central graph.

```bash
.venv/Scripts/python -m src.city_graph                                # build the district graph (once)
.venv/Scripts/python scripts/hazard_agents.py map                     # hazard layer for every road
.venv/Scripts/python scripts/run_safest.py --all-pairs                # same interface as routes 1 and 2
.venv/Scripts/python scripts/run_safest.py --demo                      # pothole showcase trips (photographed roads)
.venv/Scripts/python scripts/collect_along_routes.py                   # Mapillary photos along the named trips
.venv/Scripts/python scripts/collect_grid.py                          # Mapillary photos over a 3 km grid of the urban core
.venv/Scripts/python scripts/run_safest.py --pair majestic_to_silk_board
.venv/Scripts/python scripts/run_safest.py --demo --avoid maximum       # avoid potholes harder (normal|strong|maximum)
.venv/Scripts/python scripts/run_safest.py --origin 12.9767,77.5713 --destination 12.9172,77.6228
.venv/Scripts/python scripts/run_safest.py --from "Whitefield" --to "Electronic City"   # place names
.venv/Scripts/python scripts/hazard_agents.py upload photo.jpg --lat 12.97 --lon 77.59
.venv/Scripts/python scripts/hazard_agents.py review                  # human feedback on the boxes
.venv/Scripts/python scripts/hazard_agents.py run                     # ingest, detect, map, retrain if due
.venv/Scripts/python scripts/demo_route3_pipeline.py --try-retrain    # end-to-end demo in a sandbox
```

Like `run_shortest.py` and `run_greenest.py`, it writes `results/safest_<pair>.html` and
`results/safest_routes.json`. `run_safest.py` ranks several candidate routes by the potholes, cracks and speed breakers they
meet, plus unpaved or badly surfaced road. Rank 1 is the safest. Hazards come from:
- a YOLO11n detector (v5, 960 px) run on user photos and Mapillary street photos, trained on RDD2022 India, a
  speed-breaker set, Bengaluru photos (real, synthetic and hazard-free) and verified EDK India pothole photos;
  test mAP50 0.613; on 8 held-out Bengaluru areas it finds 4 of 10 real potholes at the map threshold (v4: 2);
- OpenStreetMap speed breakers (1,130 on the district's roads);
- OpenStreetMap surface tags (2,303 km of unpaved road).

**Pothole avoidance.** `--avoid` (and the "Avoid potholes" control in the web app's Safest mode)
sets how many metres of detour one expected pothole is worth (`safety.pothole_avoidance`; cracks
scale with it, speed breakers stay at 40 m). Normal is the default `penalty_m`. Non-normal runs
write `results/safest_<pair>_avoid-<level>.html`. On 23 trips about 3 km long whose shortest route
crosses one of the 14 mapped potholes (12.4 expected potholes in total):

| level | metres per pothole | potholes avoided | trips pothole-free | extra distance avg / median / max |
|---|---|---|---|---|
| Normal | 1,000 | 77.5 % | 70 % | +4.1 % / +2.5 % / +14 % |
| Strong | 3,000 | 90.4 % | 87 % | +7.1 % / +4.2 % / +27 % |
| Maximum | 10,000 | 100 % | 100 % | +12.6 % / +8.0 % / +49 % |

Only mapped potholes can be avoided; unphotographed roads still count as hazard-free.

**More areas.** `collect_grid.py` searches every 3 km cell of the urban core (lat 12.86–13.08,
lon 77.48–77.74) that has fewer than 15 photos. On 2026-12-14 it found 244 new photos in 76 cells
(Mapillary has no recent photos in many cells). The detector flagged 12 of them for review, 5
with a possible pothole. After human review: 1 new pothole (Mahadevapura, 12.9673, 77.6834),
3 new cracks and 2 new speed breakers. That makes 15 potholes on the map, and photographed road
segments went from 352 to 512. Review them at **http://localhost:8000/review** (web app; same as
`hazard_agents.py review`). Click the boxes that are real, then **Update map** puts confirmed hazards
on the safest route without restarting the server.

A multi-agent loop (ingest → detect → human review → map → retrain) updates the map from every
upload. It retrains the detector on verified Bengaluru photos and promotes the new model only if
it does at least as well on a fixed Bengaluru hold-out set.

No real Bengaluru road photos have been collected yet, so potholes are known only where photos
are uploaded. Details: `docs/route3_safest_route.md`, `docs/route3_image_datasets.md`.

## Optimal route: Pareto trade-offs with NSGA-II (Route 4)

Routes 1-3 each minimise one cost. Route 4 treats the trip as a **multi-objective** problem and
returns every route that cannot be improved on one goal without getting worse on another (the
**Pareto front**). It then recommends one compromise. Full method: `docs/route4_optimal_route.md`.

```bash
.venv/Scripts/python scripts/run_optimal.py --all-pairs                 # same interface as routes 1-3
.venv/Scripts/python scripts/run_optimal.py --demo                      # pothole showcase trips
.venv/Scripts/python scripts/run_optimal.py --pair majestic_to_hebbal --prefer safety   # or air, time, air=2,risk=2
.venv/Scripts/python scripts/run_optimal.py --from "Whitefield" --to "Electronic City" --generations 50
```

* **Objectives** (minimised, on the Bengaluru Urban graph, the only one carrying every cost):
  distance, travel time, air-pollution exposure = Route 2's penalty `(green_cost - length)`, and
  road-hazard risk = Route 3's penalty `(safe_cost - length)`. Constraint: at most 1.5 x the
  shortest distance.
* **NSGA-II** (`src/pareto.py`): the starting population is the routes Routes 1-3 actually return
  (shortest, fastest, greenest low/balanced/strong, safest normal/strong/maximum), plus routes for
  random objective weights. Variation uses one-point crossover at a junction both parents pass
  through, and a mutation that re-routes a random stretch through a nearby random junction or by
  A* with random weights. A loop-repair step follows. Selection is a binary tournament on (rank,
  crowding distance). Survival is elitist: fast non-dominated sort, then crowding distance. An
  external archive keeps every non-dominated route found.
* **Recommended route**: each objective is scaled to 0-1 over the front, and the route closest
  to the ideal point is picked. `--prefer` (and the web app's *Prefer* control: Balanced, Clean
  air, Safety, Time) weights one objective 3x. It re-picks from the same front, so switching is
  instant.
* **Quality**: the hypervolume (share of the objective space the front dominates) is reported
  for the Route 1-3 answers alone and for the NSGA-II front.

| trip | Pareto routes | hypervolume: Routes 1-3 → NSGA-II | recommended vs shortest: distance | mean AQI | potholes | speed breakers | run time |
|---|---|---|---|---|---|---|---|
| Uttarahalli (north-east) → Uttarahalli (south-west) | 12 | 0.52 → 0.59 | 2.38 → 2.48 km (+4.3 %) | 77 → 66 | 0.8 → 0.4 | 1.8 → 2.7 | 2 s |
| Mahadevapura (north) → Mahadevapura (south) | 23 | 0.51 → 0.53 | 3.01 → 3.01 km (+0.2 %) | 72 → 78 | 0.9 → 0.0 | 1.8 → 1.8 | 4 s |
| Banashankari 3rd Stage (south) → Banashankari 3rd Stage (north) | 15 | 0.78 → 0.83 | 3.18 → 3.25 km (+2.3 %) | 77 → 72 | 0.8 → 0.0 | 0.9 → 0.0 | 3 s |
| Majestic → Silk Board | 48 | 0.98 → 0.99 | 9.61 → 9.85 km (+2.5 %) | 87 → 86 | 0.0 → 0.0 | 0.9 → 0.0 | 11 s |
| Hebbal → Silk Board | 102 | 0.53 → 0.82 | 15.42 → 15.70 km (+1.8 %) | 82 → 81 | 0.0 → 0.0 | 2.7 → 1.8 | 23 s |
| Majestic → Hebbal | 15 | 0.96 → 0.97 | 8.70 → 8.72 km (+0.2 %) | 80 → 80 | 0.0 → 0.0 | 0.0 → 0.0 | 9 s |
| Indiranagar → Koramangala | 51 | 0.17 → 0.41 | 6.02 → 6.42 km (+6.6 %) | 79 → 78 | 0.0 → 0.0 | 2.7 → 2.7 | 8 s |
| Malleshwaram → Jayanagar | 173 | 0.58 → 0.74 | 10.52 → 10.67 km (+1.4 %) | 92 → 88 | 0.0 → 0.0 | 0.9 → 0.9 | 16 s |
| Yeshwanthpur → Indiranagar | 163 | 0.43 → 0.87 | 14.94 → 15.60 km (+4.4 %) | 76 → 73 | 0.0 → 0.0 | 6.3 → 2.7 | 20 s |
| Banashankari → Shivajinagar | 118 | 0.82 → 0.90 | 10.85 → 11.07 km (+2.1 %) | 85 → 84 | 0.0 → 0.0 | 1.9 → 1.0 | 19 s |
| Rajajinagar → Domlur | 142 | 0.73 → 0.88 | 11.81 → 12.09 km (+2.4 %) | 80 → 81 | 0.0 → 0.0 | 6.4 → 1.9 | 18 s |
| Frazer Town → BTM Layout | 74 | 0.62 → 0.87 | 10.42 → 10.64 km (+2.1 %) | 85 → 82 | 0.0 → 0.0 | 1.8 → 0.9 | 13 s |

On the 12 trips (9 named, 3 pothole showcases; population 40, 30 generations, seed 42,
`results/optimal_routes.json`, log `results/optimal_run_log.txt`):
- NSGA-II finds **12-173 Pareto-optimal routes per trip** (mean 78). The hypervolume rises on every
  trip, from 0.64 (the 8 Route 1-3 answers alone) to 0.78 on average.
- **95 of the 96 Route 1-3 answers are on the final front.** The exception is greenest-*strong*
  on Banashankari -> Shivajinagar. That route minimises a different pollution cost (alpha 8,
  clean AQI 60), not the balanced penalty Route 4 uses as its air objective, so a front route
  beats it on all four objectives.
- The recommended route costs **+2.5 % distance on average** (+0.2 to +6.6 %). On the pothole
  showcases it avoids 2 of the 3 mapped potholes outright (Mahadevapura 0.9 -> 0, Banashankari
  3rd Stage 0.8 -> 0) and halves the third (Uttarahalli 0.8 -> 0.4, where it also lowers mean AQI
  77 -> 66). *Prefer: Safety* picks a pothole-free route there (2.57 km, mean AQI 67). On the named trips it
  mostly trades a little distance for fewer speed breakers and cleaner air (for example
  Yeshwanthpur -> Indiranagar: +4.4 %, mean AQI 76 -> 73, speed breakers 6.3 -> 2.7).
- One honest trade-off: on Mahadevapura the pothole-free route has worse air (mean AQI 72 -> 78),
  and *Prefer: Clean air* picks the route with the pothole.
  A Pareto front makes such conflicts visible instead of hiding them in one weighted cost.
- Run time: 2-23 s per trip on one laptop core (after the ~90 s graph load).

Outputs: `results/optimal_<pair>.html` (recommended route plus the best route per objective),
`figures/optimal_<pair>_pareto.png` (front projections and hypervolume per generation) and
`results/optimal_routes.json` (the whole front). Settings: `config.yaml` `optimal:`.
Web app: **Optimal** mode (3-25 s the first time for a trip, then cached).

## Tests and benchmark

```bash
.venv/Scripts/python -m pytest tests -v -s
.venv/Scripts/python scripts/run_benchmark.py
```

The tests cover:

* a toy graph whose one-way edge forces a detour
* own Dijkstra vs `networkx` on 50 real pairs
* A\* vs Dijkstra on 200 real pairs (tolerance 1e-6 m)
* heuristic admissibility on 200 pairs, plus consistency over every edge
* route edges are consecutive and directed
* totals recomputed independently from the edges
* unreachable and identical origin/destination
* seed reproducibility
* feedback bandit: prior/posterior, posterior shrinks with data, fast re-weighting equals full cost, Thompson proposes different routes when unsure, learning loop moves towards the true weights, sharpness stays sane after one answer
* ML model: AQI classes, leave-one-out city features, period features, prediction ranges, monotonic physical directions, beats the majority baseline
* safest route (14): snapping, merging frames of one pothole, time decay, repaired potholes, reviewer verdicts, unpaved roads, safest vs shortest trade-off, ranking, EXIF GPS, ingest + review + training labels, stable 20 % hold-out, retrain threshold
* optimal route (8): non-dominated sort, crowding distance, constrained domination, loop repair, crossover/mutation always give valid paths, corridor A* equals Dijkstra, brute-force check on a 4 x 4 grid (all 11 true Pareto-optimal routes of 184 found, none reported is dominated), seeds on the front, hypervolume never drops, detour constraint
* green route: CPCB AQI breakpoints, greenest vs networkx on `green_cost`, cost decomposition, feedback learner recovers known weights, road-flag damping, extracted data reproduces reported AQI, greenest on the real graph

## Known limitations

* **OSM completeness in India.** Roads, one-way tags and turn restrictions may be missing or out
  of date. Only 2.6% of edges carry a `maxspeed` tag, so speeds are almost entirely imputed
  averages.
* **No traffic.** Travel times are free-flow estimates from inferred speeds. They are not
  measured or real-time and are likely optimistic for Bengaluru peak hours.
* **No turn restrictions or turn costs.** OSMnx graphs do not model them, so a route may contain
  a turn that is illegal in reality.
* **Drive network only.** No walking, cycling, public transport or two-wheeler-specific access.
* **Study-area boundary.** The square around the centre clips roads at the edges. Hebbal
  (lat 13.036) lies about 0.8 km inside the northern edge (about 13.044), so routes near it may
  miss roads just outside the box.
* **OD coordinates are approximate.** They are snapped to the nearest graph node, not to the
  nearest point on a road. The Majestic point snaps 162 m away. Check the snapped markers on
  the maps.
* Parallel edges are reduced to the shortest one. This is correct for distance, but later
  time-based routing may prefer a different parallel edge.
* **Basemap tiles.** OpenStreetMap's volunteer tile servers return "Access blocked" (403) tiles
  to some clients, including **VS Code's HTML preview**. The maps therefore default to Esri's
  keyless World Street Map basemap, with OSM and OSM France in the layer switcher. Opening the
  HTML in Chrome or Edge (double-click it in Explorer, or run `start results\<file>.html`) is the
  most reliable way to view it. The route itself is always from our OSM graph; only the
  background picture differs. Esri basemaps are fine for coursework, but production use needs
  an ArcGIS account under Esri's terms.
* Runtimes are single-process Python on one laptop and will vary between machines.
