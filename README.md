# MORPHEUS

**Multi-Objective Route Planning with Hazard-training for Efficient Urban Sustainability**

*Don't just take the shortest road. MORPHEUS plans Bengaluru routes that avoid potholes and polluted air, and uses NSGA-II to find the best trade-offs.*

A Google-Maps-style route planner for Bengaluru. Most map apps only ask how to get there fastest. This one also asks:

- **Which route has the cleanest air?**
- **Which route avoids potholes and bad roads?**
- **What is the best compromise across all of these?**

It plans four kinds of route on real OpenStreetMap roads, shows them on an interactive map, and learns from its users' feedback.

![Example routes](figures/named_routes.png)

---

## The four routes

| # | Route | What it optimises | How it works |
|---|---|---|---|
| 1 | **Shortest** | Distance | **A\*** search with a straight-line (haversine) heuristic, written from scratch and checked against Dijkstra |
| 2 | **Greenest** | Clean air and green cover | A machine-learning air-quality model trained on 11 KSPCB monitoring stations, plus green cover from OpenStreetMap |
| 3 | **Safest** | Fewer potholes, cracks and speed breakers | A **YOLO11** computer-vision model finds road hazards in street photos (Mapillary and user uploads); the route steers around them |
| 4 | **Optimal** | All of the above at once | **NSGA-II**, a genetic algorithm, finds every best trade-off route (the *Pareto front*) and recommends one |

### 1. Shortest route
Finds the shortest drivable path between two places. The A\* heuristic never overestimates the remaining distance, so the route it returns is guaranteed to be the shortest. On 200 random trips it gives exactly the same distances as Dijkstra while exploring far fewer junctions ([benchmark](figures/benchmark_astar_vs_dijkstra.png)).

### 2. Greenest route
Each road gets an estimated **AQI** (air quality index) from:
- a year of daily readings (Oct 2025 – Sep 2026) from 11 air-quality stations in Bengaluru;
- what surrounds the road: parks and trees nearby, industrial areas, major roads.

The route then avoids polluted roads and prefers green ones, at the cost of a slightly longer trip. On the test trips it is about **5 % longer** on average and lowers the mean AQI on 8 of 9 trips. You can choose how strongly to avoid pollution (Low / Balanced / Strong).

**It learns from you:** when you say which route you would actually take, the planner adjusts its weights to match.

### 3. Safest route
Covers the whole **Bengaluru Urban district** (about 2,200 km², 640,000 road segments). Road hazards come from three sources:
- **potholes and cracks** detected in street photos by a YOLO11 model trained on Indian road-damage datasets and Bengaluru photos;
- **speed breakers** from OpenStreetMap and from photos;
- **unpaved roads** from OpenStreetMap surface tags.

You can choose how hard to avoid potholes (Normal / Strong / Maximum). At *Maximum* the planner avoided every mapped pothole on 23 test trips, for about 13 % extra distance.

**It learns from you:** upload a photo of a road problem, confirm what the model found, and the map updates straight away. After 50 confirmed photos the detector retrains itself, and the new version is only used if it performs better.

### 4. Optimal route
Distance, travel time, air quality and road safety often conflict, so no single route is best at all of them. Route 4 uses **NSGA-II** to find all the *Pareto-optimal* routes, the ones that can't be improved on one goal without getting worse on another. It then recommends a balanced one. You can shift the recommendation towards **Clean air**, **Safety** or **Time**.

On the test trips it found 12–173 trade-off routes per trip, and the recommended route was on average only **2.5 % longer** than the shortest one.

---

## Quick start

### What you need
- **Windows, macOS or Linux**
- **Python 3.13 (64-bit)**
- About **2 GB of free disk space** for the road maps and models
- An internet connection the first time (to download OpenStreetMap roads)

### 1. Get the code
```bash
git clone https://github.com/RahulDatta21/MORPHEUS.git
cd MORPHEUS
```

### 2. Install
**Windows (PowerShell):**
```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
**macOS / Linux:**
```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

> In the commands below, Windows users type `.venv\Scripts\python`; macOS/Linux users type `.venv/bin/python`.

### 3. Build the data (first time only)
Large data files are not stored in the repository, so build them once. This downloads the road maps and trains the air-quality model. It takes a while (allow 30–60 minutes).

```powershell
.venv\Scripts\python scripts\build_graph.py               # central Bengaluru road map (Routes 1-2)
.venv\Scripts\python scripts\extract_kspcb_aqi.py "PATH\TO\AQI PDFS"   # read the monthly KSPCB AQI PDFs (see note below)
.venv\Scripts\python scripts\build_green_model.py         # air-quality model + score every road
.venv\Scripts\python scripts\train_ml_model.py            # ML air-quality model
.venv\Scripts\python -m src.city_graph                    # whole-district road map (Routes 3-4)
.venv\Scripts\python scripts\build_city_green_edges.py    # air quality for district roads
.venv\Scripts\python scripts\build_place_names.py         # searchable place names
.venv\Scripts\python scripts\hazard_agents.py map         # road-hazard layer for the safest route
```

> **AQI PDFs:** the monthly KSPCB/CPCB CAAQMS AQI reports (Oct 2025 – Sep 2026) are not included in this repository. Download them from the KSPCB website, put them in one folder, and pass that folder to `extract_kspcb_aqi.py`.

### 4. Open the web app
```powershell
.venv\Scripts\python web\server.py
```
Then open **http://localhost:8000** in your browser.

The central map loads in about 30 seconds. The district-wide map (for Safest and Optimal) takes a minute or two more. For a lighter start with only Shortest and Greenest:
```powershell
.venv\Scripts\python web\server.py --no-city
```

---

## Using the web app

1. **Pick a start and a destination.** Type a place name (about 1,850 Bengaluru places, bus stops, parks and lakes) or click the map to drop a pin.
2. **Pick a mode:** Shortest, Greenest, Safest or Optimal. Each button shows its travel time.
3. **Look at the result:** the route, its distance and time, turn-by-turn directions, and grey alternative routes you can click.
4. **Extra map layers** (bottom left): satellite view, **air quality on roads**, and **potholes & road hazards**.
5. **Click anywhere on the map → "What's here?"** shows the road, its AQI estimate, green cover and nearby hazards.
6. **Share** copies a link that opens the same route.

### Pages
| Page | What it's for |
|---|---|
| `http://localhost:8000/` | The route planner |
| `http://localhost:8000/review` | Check the hazards the detector found in photos (human review) |
| `http://localhost:8000/models` | Dashboard: model versions, user feedback, retraining the detector, learning greenest-route weights |

### Giving feedback
- **Report a road problem** (orange button): upload a photo, tick the boxes the detector got right, then press **Update map**.
- **Under a greenest route:** answer *Which route would you take?*
- **Click a road:** mark it as greener or more polluted than shown.

---

## Command-line use

Every route has a script with the same options. Each one writes an interactive map to `results\` that you can open in any browser.

```powershell
# One of the 9 named trips in config.yaml
.venv\Scripts\python scripts\run_shortest.py --pair majestic_to_hebbal
.venv\Scripts\python scripts\run_greenest.py --pair majestic_to_hebbal
.venv\Scripts\python scripts\run_safest.py   --pair majestic_to_hebbal
.venv\Scripts\python scripts\run_optimal.py  --pair majestic_to_hebbal

# All named trips at once
.venv\Scripts\python scripts\run_shortest.py --all-pairs

# Any two points (latitude,longitude)
.venv\Scripts\python scripts\run_shortest.py --origin 12.9767,77.5713 --destination 12.9172,77.6228

# Place names (Routes 3 and 4)
.venv\Scripts\python scripts\run_safest.py --from "Whitefield" --to "Electronic City"

# Open the result
start results\shortest_majestic_to_hebbal.html
```

Useful options:
| Option | Script | Meaning |
|---|---|---|
| `--when 2026-03` | `run_greenest.py` | Use the air quality of a given month |
| `--ask` | `run_greenest.py` | Ask which route you prefer (feedback) |
| `--avoid normal\|strong\|maximum` | `run_safest.py` | How hard to avoid potholes |
| `--demo` | `run_safest.py`, `run_optimal.py` | Showcase trips over roads with confirmed potholes |
| `--prefer air\|safety\|time` | `run_optimal.py` | Which compromise to recommend |

Named trips: Majestic → Hebbal, Majestic → Silk Board, Hebbal → Silk Board, Indiranagar → Koramangala, Malleshwaram → Jayanagar, Yeshwanthpur → Indiranagar, Banashankari → Shivajinagar, Rajajinagar → Domlur, Frazer Town → BTM Layout.

---

## Run the tests
```powershell
.venv\Scripts\python -m pytest tests -q
```
About 90 tests, taking about 2 minutes (the data must be built first). They check, among other things, that A\* always matches Dijkstra, that the heuristic is admissible, that the air-quality model beats a simple baseline, and that NSGA-II finds every true Pareto-optimal route on a small grid where all routes can be checked by brute force.

```powershell
.venv\Scripts\python scripts\run_benchmark.py      # A* vs Dijkstra speed comparison
```

---

## Project structure

```
├── web/                  the web app (server.py + HTML/JS/CSS in static/)
├── src/                  core code
│   ├── routes.py           A* and Dijkstra (Route 1)
│   ├── green.py            greenest route (Route 2)
│   ├── air_quality.py      air-quality model
│   ├── ml_model.py         ML models for AQI
│   ├── feedback.py         learning route weights from user choices
│   ├── bandit.py           Thompson-sampling feedback loop
│   ├── hazards.py          safest route and hazard layer (Route 3)
│   ├── hazard_agents.py    photo → detect → review → map → retrain pipeline
│   ├── pareto.py           NSGA-II optimal route (Route 4)
│   ├── road_network.py     downloading and preparing the central road map
│   ├── city_graph.py       the whole-district road map
│   └── visualization.py    interactive Folium maps
├── scripts/              command-line tools (run_*.py, build_*.py, train_*.py, …)
├── tests/                automated tests (pytest)
├── models/cv/            trained YOLO11 road-hazard detectors (v1–v5)
├── docs/                 detailed documentation
├── figures/              charts and route images
├── results/              generated maps and reports
├── config.yaml           all settings: study area, trips, model weights, file paths
└── requirements.txt      Python packages
```

---

## Data sources

| Data | Source | Licence |
|---|---|---|
| Road network, parks, land use, speed breakers | [OpenStreetMap](https://www.openstreetmap.org) via OSMnx | © OpenStreetMap contributors, ODbL |
| Air quality | KSPCB / CPCB CAAQMS daily station reports, Oct 2025 – Sep 2026 | Public government data |
| Street photos | [Mapillary](https://www.mapillary.com) | CC BY-SA 4.0 |
| Road-damage training images | RDD2022 (India), speed-breaker datasets, Bengaluru photos | See [docs/route3_image_datasets.md](docs/route3_image_datasets.md) |

**Optional: collecting your own street photos.** You need a free Mapillary token; see [docs/mapillary_setup.md](docs/mapillary_setup.md). Keep it in `.secrets/mapillary_token.txt`, which is never committed.

---

## Limitations

- **No live traffic.** Travel times are estimated from road types and speed limits.
- **OpenStreetMap is incomplete in places.** Some roads, one-way rules or turn restrictions may be missing.
- **Air quality is an estimate** interpolated from only 11 stations using daily averages, with no time of day.
- **Potholes are only known where photos exist.** Roads nobody has photographed count as hazard-free, and the detector still misses about half of real potholes.
- **NSGA-II is a heuristic.** On the real map it can't prove it found every trade-off route.

---

## Further documentation

| Document | Contents |
|---|---|
| [docs/DEMO.md](docs/DEMO.md) | 15-minute demo script for all four routes |
| [docs/TECHNICAL.md](docs/TECHNICAL.md) | Full technical reference: algorithms, data processing, results tables, config keys |
| [docs/ml_model.md](docs/ml_model.md) | Air-quality ML models and the feedback bandit |
| [docs/route2_green_path_data.md](docs/route2_green_path_data.md) | Air-quality data |
| [docs/route3_safest_route.md](docs/route3_safest_route.md) | Safest route and the hazard detector |
| [docs/route3_image_datasets.md](docs/route3_image_datasets.md) | Image datasets used for training |
| [docs/route4_optimal_route.md](docs/route4_optimal_route.md) | NSGA-II method and results |
| [docs/mapillary_setup.md](docs/mapillary_setup.md) | Getting a Mapillary token |

---

*Map data © OpenStreetMap contributors (ODbL). Street imagery © Mapillary contributors (CC BY-SA 4.0).*
