# Route 4: optimal routes with NSGA-II (Pareto-optimal trade-offs)

Code: `src/pareto.py` (algorithm), `scripts/run_optimal.py` (CLI), `web/server.py` →
`route_optimal` (web app, **Optimal** mode), `tests/test_pareto.py` (tests), settings in
`config.yaml` → `optimal:`.

## 1. The problem

Routes 1–3 each answer a different question with a single cost and A\*:

| route | minimises (per edge, metres-equivalent) |
|---|---|
| 1 shortest | `length` |
| 2 greenest | `green_cost = length × (1 + α·pollution + β·(1 − green) + γ·P(AQI>100))` |
| 3 safest | `safe_cost = length × (1 + surface penalty) + Σ penalty × expected hazards` |

A real driver wants all of it at once, and the goals conflict. The cleanest road is often longer,
and the shortest road may cross a pothole. No single route is best at everything, so Route 4
returns the whole **Pareto front**: every route that cannot be improved on one goal without
getting worse on another.

Route *a* **dominates** route *b* if *a* is no worse on every objective and strictly better on
at least one. The Pareto front is the set of routes that no other route dominates.

## 2. Objectives (all minimised, additive along the route)

| objective | per edge | meaning |
|---|---|---|
| `dist_km` | `length / 1000` | Route 1's cost |
| `time_min` | `travel_time / 60` | inferred free-flow time (no live traffic) |
| `air_km` | `(green_cost − length) / 1000` | Route 2's penalty alone: AQI above 50, grey road, chance of AQI > 100 |
| `risk_km` | `(safe_cost − length) / 1000` | Route 3's penalty alone: expected potholes / cracks / speed breakers × detour each is worth, plus unpaved / poor surface |

`air_km` and `risk_km` are the penalties Routes 2 and 3 already use, with the distance part
taken out. Each objective is therefore separate, and Route 4 stays consistent with the other
routes. Both are 0 on a perfectly clean, hazard-free road.

**Constraint:** distance ≤ `max_detour` (1.5) × the shortest route. It is handled with Deb's
*constrained domination*: a feasible route beats an infeasible one; between two infeasible routes,
the one with the smaller excess wins.

**Graph:** the Bengaluru Urban graph (260,190 junctions). It is the only one carrying all four
costs: the hazard layer of Route 3 and the city-wide air-quality scores of Route 2
(`green_edges_city.csv.gz`).

## 3. NSGA-II adapted to routes

NSGA-II (Deb, Pratap, Agarwal & Meyarivan, *IEEE Trans. Evol. Comput.* 2002) is a genetic
algorithm for several objectives. Road routes need their own encoding and operators:

| NSGA-II part | here |
|---|---|
| **chromosome** | a loop-free node path origin → destination (variable length) |
| **initial population** | the routes Routes 1–3 return for the trip: shortest, fastest, greenest (low / balanced / strong), safest (normal / strong / maximum). The rest is filled with A\* routes for random objective weights and routes through random waypoints. |
| **crossover** (p = 0.9) | *one-point crossover at a shared junction*: if parents A and B both pass junction *c*, child 1 = A up to *c* + B after *c*, child 2 = the reverse. |
| **mutation** (p = 0.4) | re-route a random stretch *p[i] → p[j]*: either (a) through a random junction near the middle of the stretch (explores new roads) or (b) by A\* with random objective weights (pulls towards another part of the front). |
| **repair** | if a child visits a junction twice, the loop between the visits is cut, so every child is a valid simple path. |
| **evaluation** | sum of the 4 edge objectives along the path (cached per path). |
| **selection** | binary tournament: lower front rank wins; on a tie, the larger crowding distance wins. |
| **survival (elitism)** | parents + children → duplicates removed → **fast non-dominated sort** → fill the next generation front by front; the last front that does not fit is cut by **crowding distance**. |
| **archive** | every feasible non-dominated route ever evaluated is kept. Once more than N routes are non-dominated, crowding has to drop some from the population; the archive keeps them, so the reported front can only improve. |

**Fast non-dominated sort.** For every route, count how many routes dominate it and list the
routes it dominates. Front 0 is the routes with count 0. Removing them lowers the counts, and
the routes that reach 0 are front 1, and so on. Cost O(M N²).

**Crowding distance.** Within a front, sort by each objective. Add up, over the objectives, the
normalised gap between each route's two neighbours. The two end routes get ∞. Routes in sparse
regions are preferred, so the front stays spread out.

**Corridor.** The search runs on the roads inside an ellipse with the origin and destination as
foci (`hav(s,n) + hav(n,t) ≤ 1.5·hav(s,t) + 1.5 km`), plus every junction of the seed routes.
It is copied into plain Python dicts once, so each A\* inside the mutation is small and fast
(2,800–63,000 junctions instead of 260,000).

**A\* inside the operators** uses the scalar cost `w · (dist, time, air, risk)` with the
heuristic `straight-line km × (w_dist + w_time / v_max)`. A road is at least as long as the
straight line, takes at least length / v_max, and air and risk are ≥ 0. The heuristic therefore
never overestimates, and each A\* call is optimal for its weights.

**Why Routes 1–3 are on the front.** Each one minimises a non-negative weighted sum of the four
objectives. Shortest is (1,0,0,0), greenest (1,0,1,0) and safest (1,0,0,1). A minimiser of such
a sum is Pareto-optimal (at most tied). Seeding with them guarantees the front contains them.
NSGA-II then fills in the compromises between them that no single-cost planner can return.
The *strong / low* greenest variants and the *strong / maximum* safest variants use differently
shaped penalties, not a weighted sum of these four objectives, so they can occasionally be
dominated (1 of 96 seed routes on the 12 test trips).

## 4. Choosing one route: the recommended compromise

Each objective is scaled to 0 (the best value on the front) … 1 (the worst value on the front).
The recommended route is the one closest (weighted Euclidean) to the ideal point (0, 0, 0, 0):
the route that gives up the least, overall, against the best possible on each goal (compromise
programming). The web app's **Prefer** control (and `run_optimal.py --prefer`) changes the weights:
`balanced` counts all four equally; `air`, `safety` and `time` count one objective 3×. It is the
same front, only another pick, so switching is instant.

The app also shows the best route on the front for each objective: Shortest, Fastest, Cleanest
air, Safest. When one route is best at several, the labels are merged ("Shortest + Fastest").

## 5. Measuring the front: hypervolume

The hypervolume is the share of a reference box in objective space that the front dominates.
Larger means a better and wider front. The box runs from the best to 10 % beyond the worst value
of each objective in the initial population, and it is fixed for the whole run, so generations
can be compared. With 4 objectives it is estimated by Monte Carlo (20,000 points, fixed seed).
"Routes 1–3 alone" is the hypervolume of the 8 seed routes; the NSGA-II value is the final front's.

## 6. Results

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

## 7. Tests (`tests/test_pareto.py`)

- Fast non-dominated sort, crowding distance and constrained domination on hand-made points.
- Loop repair; crossover and mutation always return valid simple paths (200 random trials).
- The corridor A\* equals networkx Dijkstra for five weight vectors (it is optimal).
- On a 4 × 4 grid whose objectives conflict, all 184 simple paths are enumerated by brute force:
  11 are truly Pareto-optimal. NSGA-II finds all of them, and none of the routes it reports is
  dominated by any route.
- The seeds (Routes 1–3) end on the front; the hypervolume never decreases; the detour
  constraint holds.

## 8. Limitations

- NSGA-II is a heuristic: on a real graph it does not prove that the front is complete (the
  brute-force check is only possible on small graphs). More generations or a larger population
  find more of it (`--generations`, `--population`).
- The objectives inherit the limits of Routes 2 and 3: AQI is a model estimate, times have no
  traffic, and unphotographed roads count as hazard-free.
- Several km-equivalent penalties are on different scales; the recommended route depends on the
  scaling to 0..1 over the front (that is why the preference control exists).
