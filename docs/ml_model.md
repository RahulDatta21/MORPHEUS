# Route 2: ML air-quality model for all of Bengaluru

Trained 2026-12-09. Code: `src/ml_model.py`, `scripts/train_ml_model.py`.
Outputs:

| what | where |
|---|---|
| model | `data/processed/ml_aq_model.joblib` |
| scores | `results/ml_cv_*.csv`, `results/ml_report.json` |
| maps | `figures/ml_citywide_aqi.png`, `figures/ml_citywide_class.png`, `figures/ml_confusion.png` |

```bash
.venv/Scripts/python scripts/build_green_model.py      # land-use features for every road
.venv/Scripts/python scripts/train_ml_model.py         # train, compare, save, map
.venv/Scripts/python scripts/check_ml_model.py         # load the saved model, predict, sanity checks
.venv/Scripts/python scripts/run_greenest.py --all-pairs --when 2026-03   # uses the ML model
```

## Data and features

The training data is 3,949 station-days: 11 KSPCB stations, Oct 2025 – Sep 2026, with the 66 days
without an AQI dropped.

| group | features |
|---|---|
| Place (OSM land use, 50 m raster) | green share within 250 m, 1 km and 100 m; industrial share within 250 m and 1 km; major-road density within 250 m and 1 km |
| Day | month and day-of-year (sin/cos), weekend, city-mean temperature, humidity, wind speed and direction; city PM10 and AQI that day, computed from the *other* stations |

The land-use rasters cover all of Bengaluru (lat 12.76–13.16, lon 77.44–77.80; 15,549 green areas,
1,424 industrial areas, 9,089 major-road segments). The maps are clipped to the OSM city boundary.

## Targets

- **Classification:** CPCB AQI category: Good ≤ 50 (677 days), Satisfactory 51–100 (2,204),
  Moderate 101–200 (1,068). There were no Poor or worse days. "Moderate or worse" means a non-green road.
- **Regression:** daily AQI, modelled as city level × exp(place effect). The regressor predicts
  log(AQI / city AQI).

## Validation

Every score is **leave-one-station-out (LOSO)**. A station is hidden completely, including from
the city-level features, and the model predicts it from the other 10 stations. That's the
situation for every road, so LOSO is the honest test. A time split (train Oct–Jun, test Jul–Sep)
is reported as a second check.

**The trap I hit and fixed.** Models that predicted AQI directly scored very well on the time
split (random forest RMSE 14.3). But under LOSO every one of them was *worse* than the plain city
level. With only 11 places, the land-use values act as a station fingerprint, so flexible models
memorised the stations instead of learning anything about places. Two changes fixed it:
- predict the deviation from the city level (log-ratio) with low-capacity models;
- add monotonic constraints (more green → cleaner; more major roads and higher city pollution →
  dirtier).

Without the constraints, a depth-6 decision tree learned that major highways were *cleaner*. That
was visible on the city map, and it's unacceptable for routing.

### Classification (LOSO)

| model | accuracy | balanced acc. | macro-F1 | Moderate recall |
|---|---|---|---|---|
| majority class | 0.558 | 0.333 | 0.239 | 0.00 |
| city level only (baseline) | 0.560 | 0.381 | 0.353 | 0.25 |
| logistic regression | 0.403 | 0.329 | 0.333 | 0.32 |
| k-NN | 0.473 | 0.367 | 0.368 | 0.22 |
| SVM (RBF) | 0.392 | 0.301 | 0.301 | 0.22 |
| decision tree | 0.501 | **0.505** | **0.488** | **0.54** |
| random forest | 0.470 | 0.377 | 0.381 | 0.32 |
| gradient boosting | 0.530 | 0.417 | 0.425 | 0.32 |
| monotone tree (ordinal) | 0.459 | 0.404 | 0.404 | 0.29 |
| **monotone random forest (ordinal), deployed** | 0.518 | 0.464 | 0.468 | 0.30 |
| monotone gradient boosting (ordinal) | 0.472 | 0.369 | 0.373 | 0.27 |

### Regression (LOSO, AQI points)

| model | RMSE | MAE | R² |
|---|---|---|---|
| city level only (baseline) | 25.8 | 20.6 | 0.22 |
| ridge | 49.7 | 36.3 | −1.87 |
| k-NN | 28.9 | 23.1 | 0.03 |
| SVR (RBF) | 34.5 | 28.7 | −0.38 |
| random forest | 24.0 | 19.1 | 0.33 |
| gradient boosting | 26.5 | 21.0 | 0.19 |
| **monotone random forest, deployed** | **23.7** | **18.7** | **0.35** |
| monotone gradient boosting | 25.8 | 20.7 | 0.22 |

**Deployed models.** For deployment I picked the best *physically constrained* model in each task:
the monotone random forest for both. The regressor is the best model overall. The classifier is
second by macro-F1 to the unconstrained decision tree (0.468 vs 0.488), but that tree's rules are
not physically consistent.

**What drives the place effect** (permutation importance, Jul–Sep): green cover within 250 m is
first, then green cover within 100 m, industrial share and major-road density.

**City-wide picture.** Predicted mean AQI is 72 for the year, 93 in March and 58 in July. In March,
13 % of the city is predicted Moderate or worse, concentrated in the core and along Bellary,
Tumkur and Hosur roads.

## Honest limitations

- The place effect is learned from **11 locations**. LOSO accuracy per held-out station ranges
  from 0.26 (Saneguruvanahalli) to 0.73 (Jigani). The models beat the baselines, but the gain is
  modest. More stations are the single biggest improvement available.
- Plain accuracy for the classifier (0.52) is below the city-level baseline (0.56). It wins on
  macro-F1 and balanced accuracy, meaning it is better on the Good and Moderate classes that matter
  for routing, but it is not more accurate overall.
- The data is daily, with no time of day and no traffic counts.

## Can this be used as reinforcement learning with human feedback?

**Short answer: yes, as the reward-model part of an RLHF-style loop, which is how it is wired in
now. The classifier and regressor themselves are supervised models, not RL agents.**

How the pieces map onto RLHF:

| RLHF component | in this project |
|---|---|
| Environment / state | road network plus the ML model's per-road AQI and P(Moderate) for the chosen day or month |
| Human feedback | `run_greenest.py --ask`: the user picks between the shortest and greenest route |
| Reward model learned from preferences | `src/feedback.py`: Bradley–Terry model, P(A ≻ B) = σ(s · (cost_B − cost_A)). This is the same pairwise-preference objective RLHF uses to train its reward model. It learns how much users trade distance for AQI, greenery and over-threshold exposure |
| Policy that maximises the learned reward | `greenest()`: A* finds the exact best route for the learned cost. RLHF on language models needs PPO because it can't search all outputs; for routing, exact search is possible and better |

**Exploration (added 2026-12-09): the loop is now a contextual bandit**, the simplest form of
reinforcement learning. The system chooses which routes to show and updates after every answer
(`src/bandit.py`, `scripts/green_bandit.py`).

| bandit component | implementation |
|---|---|
| context | trip (origin, destination) and period, which set the ML model's AQI on every road |
| action | the pair of routes shown |
| reward signal | which route the user picks |
| belief | Bayesian posterior over (α, β, γ): a Laplace approximation of the Bradley–Terry likelihood, with prior N(defaults, I/(2·l2)) and log-sharpness ~ N(0, 1) |
| policy | double Thompson sampling: draw two weight vectors, plan the best route for each, show both. When the posterior is unsure the draws disagree and the routes differ (explore); when it is sure they coincide, and the user just gets the recommended route (exploit) |

```bash
.venv/Scripts/python scripts/green_bandit.py ask --random-trips --rounds 10 --when 2026-03
.venv/Scripts/python scripts/green_bandit.py simulate --rounds 150 --l2 0.25 --when 2026-03 --seed 7 --tag seed7
.venv/Scripts/python scripts/summarize_bandit.py
```

`ask` is the real loop. It saves a map of the two candidate routes to
`results/bandit_question.html`, records the answer in `data/feedback/route_preferences.jsonl`
and refits the weights straight away. `simulate` tests the loop with a **synthetic user** whose
true weights are known; nothing from it is written to the real feedback file.

### Does exploration help? (synthetic-user simulation)

**Setup.**
- The road graph is the real Bengaluru graph, with ML-predicted AQI for March 2026.
- The synthetic user has true weights α = 3, β = 0.2, γ = 2 and sharpness 3; the prior is
  (1, 0.5, 1) with l2 = 0.25.
- Each run has 150 random training trips of 3–9 km, plus 10 held-out trips used to measure regret.
- The baseline strategy always asks "shortest vs greenest under the current weights".
- Three seeds: 42, 7 and 123.

| after 150 trips (mean of 3 seeds) | Thompson | fixed shortest vs greenest |
|---|---|---|
| distance from the true weights (start: 2.26) | **1.20** (range 1.15–1.23) | 1.66 (range 0.95–2.04) |
| learned α / β / γ (true 3 / 0.2 / 2) | 2.46 / 0.18 / 1.36 | 1.46 / 0.05 / 1.61 |
| regret: extra cost vs the best route, km-equiv. per trip | **0.005** | 0.027 |
| questions actually asked | 126 | 116 |
| strategy with the lower final weight error | 2 of 3 seeds | 1 of 3 seeds |

The figure is `figures/bandit_simulation_seeds.png` and the per-seed data is in
`results/bandit_simulation_seed*.csv`.

**Reading.** The fixed strategy learns faster at first: after 25 trips its error is 1.35 against
Thompson's 1.61. After that it stalls or drifts. Its two routes differ in pollution, greenery and
over-threshold exposure *all at once*, so an answer can't tell those preferences apart. Thompson's
varied pairs separate them. It keeps improving, ends closer to the truth in 2 of 3 seeds, and
varies much less between seeds.

Neither strategy is close to the true weights after 150 answers. Regret is small for both, because
the alternative routes in this network differ only modestly in predicted AQI. A version of this run
before I added the sharpness prior made Thompson look about 6× better; that was an artefact of
overconfident fits and has been corrected.

**The ML model can also improve from human input**, as human-in-the-loop or active learning, but
only with *measurements*. Readings from low-cost PM sensors, or new KSPCB/CPCB stations, can be
added as training rows and the model retrained. Users' "this road is green / polluted" flags are
perceptions, not AQI values, so they are deliberately **not** fed in as training labels. They
adjust individual roads' cost instead (`green_feedback.py flag`).
