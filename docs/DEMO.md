# Demo guide: four routes for Bengaluru

All commands run from the project folder in PowerShell. Every route uses the same interface:
`--pair NAME`, `--all-pairs` or `--origin lat,lon --destination lat,lon`. Each writes an interactive
map to `results\` (open it with `start <file>`) and a summary JSON.

Suggested order (about 15 minutes). Use one trip throughout, **Majestic -> Hebbal**, so the four
answers can be compared.

## 0. Before the meeting (once)

```powershell
cd "C:\Users\Rahul Datta\OneDrive\Desktop\EL SEM 5\OPTIMALITY BASED ROUTE PLANNING ROAD MAPS"
.venv\Scripts\python -m pytest -q          # 91 tests, ~2 min: show they all pass
```

## 1. Route 1: shortest path (A* with an admissible haversine heuristic)

```powershell
.venv\Scripts\python scripts\run_shortest.py --pair majestic_to_hebbal
start results\shortest_majestic_to_hebbal.html
.venv\Scripts\python scripts\run_benchmark.py          # A* vs Dijkstra: same distance, fewer nodes expanded
```
Talking points: OSM road graph of Bengaluru; A* finds the same distance as Dijkstra while expanding
far fewer nodes (results\benchmark.csv, figures\benchmark_astar_vs_dijkstra.png); travel time is
inferred from OSM speeds (no live traffic).

## 2. Route 2: greenest path (ML air-quality model + human feedback)

```powershell
.venv\Scripts\python scripts\check_ml_model.py         # the ML model: scores and sanity checks, "model OK"
.venv\Scripts\python scripts\run_greenest.py --pair majestic_to_hebbal --when 2026-03
start results\greenest_majestic_to_hebbal.html
```
Talking points: AQI from 11 KSPCB stations (monthly PDFs) + OSM green cover / major roads; monotone
random forest, tested by hiding each station (leave-one-station-out); it beats the city-level baseline.
Greenest Majestic -> Hebbal: +0.4 % distance for mean AQI -3.7 and green-driveway share 2.9 % -> 10.2 %.
Optional, interactive: add `--ask` to choose between the routes; `green_feedback.py fit` learns
the user's weights from 5+ choices (contextual bandit).

## 3. Route 3: safest path (computer vision + multi-agent human-feedback loop)

```powershell
.venv\Scripts\python scripts\hazard_agents.py status   # photos, reviews, active detector (v5), hazard counts
.venv\Scripts\python scripts\run_safest.py --pair majestic_to_hebbal
start results\safest_majestic_to_hebbal.html
.venv\Scripts\python scripts\run_safest.py --demo     # pothole showcase: real detected potholes change the route
start results\safest_uttarahalli_potholes.html
.venv\Scripts\python scripts\demo_route3_pipeline.py   # upload -> detect -> review -> map: the safest route changes
start results\demo_route3\demo_safest_route.html
```
Why `--demo`: the 9 standard trips cross roads nobody has photographed yet, so there the safest
route can only avoid speed breakers. The showcase trips cross photographed roads where the
detector found potholes that were then confirmed:

| trip | shortest | safest |
|---|---|---|
| Uttarahalli | 2.38 km, 0.8 potholes, 0.6 cracks | **2.58 km, 0** (+8.5 %) |
| Mahadevapura | 3.01 km, 0.9 potholes | **3.01 km, 0** (+0.2 %) |
| Banashankari 3rd Stage | 3.18 km, 0.8 potholes | **3.20 km, 0** (+0.7 %) |

(Potholes are "expected" counts: confidence x age decay, so a year-old pothole counts ~0.4-0.9.)

Talking points:
- Whole Bengaluru Urban district (260k nodes). Hazards: YOLO11n detector v5 trained on RDD2022 India,
  a speed-breaker set and Bengaluru Mapillary photos (real, synthetic, hazard-free), plus OSM speed
  breakers and surface tags.
- Fair test on 8 Bengaluru areas never used for training (results\fair_eval.json): at the map
  threshold v5 finds 4/10 real potholes vs 2/10 for v4 (docs\route3_safest_route.md).
- Multi-agent loop: Collector (Mapillary), Ingest (EXIF GPS), Detector, Review (human), Mapper,
  Trainer (retrains at +50 verified photos; a new model is only promoted if it wins on held-out data).
- Ranking by safety cost = km + hazard penalties (pothole 1 km, crack 100 m, speed breaker 40 m).
- Upload your own photo: `hazard_agents.py upload photo.jpg --lat .. --lon ..`, then `run`.

## 4. Route 4: optimal path (NSGA-II, Pareto-optimal trade-offs)

```powershell
.venv\Scripts\python scripts\run_optimal.py --pair majestic_to_hebbal
start results\optimal_majestic_to_hebbal.html
start figures\optimal_majestic_to_hebbal_pareto.png
.venv\Scripts\python scripts\run_optimal.py --demo     # pothole trips: the recommended route avoids the pothole
start results\optimal_banashankari_3rd_stage_potholes.html
```
In the web app: choose **Optimal**, then switch *Prefer* (Balanced / Clean air / Safety / Time).

Talking points:
- Routes 1-3 each optimise one thing; real drivers want all of them, and the goals conflict.
  Route 4 optimises distance, time, air and hazard risk at once and returns the Pareto front.
- NSGA-II: population seeded with Routes 1-3's answers; crossover at a shared junction; mutation
  re-routes a stretch; fast non-dominated sort + crowding distance; elitism + archive.
- Every Route 1-3 answer lands on the front (each minimises a weighted sum, so it is
  Pareto-optimal). NSGA-II adds the compromises between them that no single-cost A* returns.
- Hypervolume: the front covers more of the trade-off space than Routes 1-3 alone (figure, right panel).
- Verified by brute force on a small grid: all 11 truly Pareto-optimal routes found (tests/test_pareto.py).

## Honest limits (say them before you're asked)

- Route 1/2 travel times have no live traffic.
- Route 2: AQI model R2 0.35 on unseen stations; only 11 stations.
- Route 4: NSGA-II is a heuristic; on the real graph it cannot prove the front is complete, and it
  inherits Route 2/3 data limits.
- Route 3: about half of real potholes are missed; photo coverage is thin (~350 road segments), so
  most roads count as hazard-free. In the showcase the safest route goes round the pothole on roads
  nobody has photographed: hazard-free as far as the data knows. Many hazard judgements were made by the assistant by eye.

## If something fails during the demo

- **No internet?** The maps still work: the map library is built into each HTML file and the
  streets around the route are drawn from our own road graph ("roads (offline)" layer). Only the
  background picture (Esri/OSM tiles) and the play/stop marker icons need internet.
- Each Route 3 run loads the big city graph: allow ~50 s.
- `hazard layer not found` -> `.venv\Scripts\python scripts\hazard_agents.py map`
- Map doesn't open -> open the `.html` from `results\` in any browser.
