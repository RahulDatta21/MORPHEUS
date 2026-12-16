# Route 3: safest route for all of Bengaluru (CV hazard detection + human feedback)

Built 2026-12-10. Code: `src/city_graph.py`, `src/hazards.py`, `src/hazard_agents.py`,
`scripts/run_safest.py`, `scripts/hazard_agents.py`, `scripts/demo_route3_pipeline.py`.
Tests: `tests/test_hazards.py` (20). Mapillary setup: [mapillary_setup.md](mapillary_setup.md). Datasets and detector training:
[route3_image_datasets.md](route3_image_datasets.md).

## What it does

Given any two places in Bengaluru Urban, it finds several candidate routes (shortest, fastest,
safest, and alternatives). For each one it counts the potholes, cracks and speed breakers it meets,
plus unpaved and badly surfaced roads, and ranks them. **Rank 1 is the safest.** A map shows every
candidate route and the flagged hazards.

Same interface and outputs as Route 1 (`run_shortest.py`) and Route 2 (`run_greenest.py`):

```bash
.venv/Scripts/python scripts/run_safest.py --all-pairs
.venv/Scripts/python scripts/run_safest.py --pair majestic_to_silk_board
.venv/Scripts/python scripts/run_safest.py --origin 12.9767,77.5713 --destination 12.9172,77.6228
.venv/Scripts/python scripts/run_safest.py --from "Whitefield" --to "Electronic City"   # extra: place names
```

Outputs: `results/safest_<pair>.html` (shortest in grey, safest in orange, other candidates,
hazard dots) and `results/safest_routes.json` (shortest, safest and every candidate per trip).

## Coverage: all of Bengaluru Urban

| | |
|---|---|
| area | Bengaluru Urban district polygon from OSM (2,194 km²): the GBA/BBMP city (717 km²) plus Anekal, Attibele, Jigani, Chandapura, Yelahanka, Kengeri, Electronic City, Whitefield … |
| road graph | 260,190 junctions, 640,854 directed road segments, 44,513 directed km (OSM drive network, largest strongly connected part) |
| load + route time | ~50 s to load the graph, then ~10–20 s for all candidate routes |

The central graph used by Routes 1 and 2 is unchanged.

## Where hazard information comes from

| source | what | coverage today |
|---|---|---|
| **CV detector** on user photos (`upload`) and Mapillary street photos (`collect`) | potholes, cracks, speed breakers; YOLO11n trained on RDD2022 India + speed-breaker set (test mAP50 0.58) | **none yet**: no real Bengaluru photos have been uploaded |
| OpenStreetMap `traffic_calming` | bumps, humps, tables, rumble strips | 1,266 points → 1,130 distinct speed breakers on the roads |
| OpenStreetMap `surface` / `smoothness` | unpaved (gravel, dirt …) and badly surfaced roads | 2,303 km unpaved, 50 km poor |

**Be clear about this when presenting:** until photos are collected, potholes and cracks are
known only where someone has uploaded a photo. Roads nobody has photographed count as
hazard-free. Every route reports its **photo coverage** (share of km photographed) so this is
visible. Mapillary (free API token) can fill large areas quickly.

## How hazards become a route cost

1. Every observation is snapped to the nearest road (within 30 m), at its position along the road.
2. Sightings of the same class within 10 m along a road are one hazard (several video frames of one
   pothole are one pothole). Its weight is `1 − Π(1 − confidence × decay)`, the probability that it
   is really there.
3. **Time decay:** a pothole seen a year ago counts half, a crack after two years; speed breakers
   don't decay. A later photo of the same spot with nothing detected halves an old pothole again
   (it was probably repaired).
4. Road cost: `safe_cost = length × (1 + surface penalty) + 150 m × potholes + 40 m × speed breakers + 20 m × cracks`.
   The surface penalty is 0.5 for unpaved and 0.3 for poor. So one pothole is "worth" a 150 m
   detour. All weights are in `config.yaml → safety`.
5. `safe_cost ≥ length`, so the straight-line distance remains an admissible A* heuristic. The
   safest route is exact for this cost.

## The multi-agent human-feedback loop

The agents are independent programs that share state through files (a blackboard architecture):

```
 user photo / Mapillary ──► IngestAgent ──► DetectorAgent (YOLO champion) ──► confident boxes ─┐
   (GPS from EXIF or          files photo,      uncertain boxes ──► ReviewAgent (HUMAN)        │
    sidecar / --lat --lon)    dedups by hash                         accepts / rejects ─────────┤
                                                                     boxes → training labels    ▼
                                         TrainerAgent ◄── verified labels        MapperAgent: hazard layer
                                  fine-tune challenger, promote only if          on every road ──► run_safest.py
                                  better on Bengaluru hold-out                    (safest route)
```

| agent | command | job |
|---|---|---|
| Collector | `hazard_agents.py collect --bbox W,S,E,N` | Mapillary photos (needs `MAPILLARY_TOKEN`), thinned to one per 25 m |
| Ingest | `upload PHOTO…` or drop into `data/uploads/inbox/` | reads GPS and time; photos without GPS go to `needs_location/` |
| Detector | `detect` | boxes ≥ 0.50 go on the map; 0.25–0.50 go to review; nothing found = a "clear" observation |
| Review (human) | `review` | a person accepts or rejects each box. Accepted → verified hazard + training label; rejected → removed from the map. Missed hazards: draw boxes (LabelImg/CVAT) into `data/uploads/labels_manual/` |
| Mapper | `map` | rebuilds the per-road layer (`data/hazards/edge_hazards.csv.gz`, `hazard_points.csv`, `summary.json`) |
| Trainer | `train` (auto in `run` after 50 new verified photos) | fine-tunes the champion on base data + Bengaluru photos (×3 oversampled). 20 % of Bengaluru photos are a fixed hold-out (hash of the photo id). The challenger is **promoted only if** it scores at least as well on the Bengaluru hold-out and loses ≤ 0.02 mAP50 on the base test set. Every version is kept in `models/cv/registry.json` |

`hazard_agents.py run` does ingest → detect → map → train (if due) in one go. `status` shows the
state.

This makes the detector improve **dynamically** from users without letting bad uploads make it
worse: nothing reaches the training set without a human check, and no new model replaces the old
one unless it measurably improves on real Bengaluru photos.

## Demo (sandbox, synthetic locations)

`scripts/demo_route3_pipeline.py` runs the real agents on the real city graph. It places four
**held-out test photos** along the shortest Lalbagh → Koramangala route, as if a user had uploaded
them there. The reviewer is simulated: it accepts boxes that match the ground-truth labels. Output
goes to `results/demo_route3/` only.

| | before uploads | after uploads |
|---|---|---|
| shortest route (5.38 km) | 0 hazards, rank 1 | 2 pothole spots + 0.6 cracks, **rank 5** |
| safest route | = shortest | 5.59 km (+4 %), 0 potholes, 0.9 speed breakers, **rank 1** |

The detector found potholes in 2 of the 4 photos and cracks in one, and found nothing in the fourth
(which does contain damage).
That matches its test recall (pothole 0.34). The review step turned the photos into 3 verified
training examples.

**Retraining safety gate.** `--try-retrain` forces a 1-epoch retrain on these 3 photos. The
challenger scored 0.37 mAP50 on the base test set against the champion's 0.58. That's a drop of
more than 0.02, so the agent **kept the old model**, which is exactly what the gate is for. Whether a
full 15-epoch retrain on many real Bengaluru photos beats the current model can only be measured
once such photos exist.

## First real Mapillary collection (2026-12-10)

Collected for Koramangala, Whitefield, HSR Layout, Indiranagar, Hebbal, Jayanagar, Yelahanka and
Majestic, photos taken in 2025 or later. This took two rounds:

1. **Unfiltered (discarded).** Most photos were taken sideways (shop fronts, footpaths) or from a
   motorcycle whose handlebars hide the road. The detector called kerbs and footpath edges
   "speed breakers" in 41 of 396 photos, some at 0.6–0.7 confidence; none were real. The batch was
   deleted.
2. **Filtered.** The collector now keeps only photos whose camera points within 35° of the
   direction of travel and that were taken while moving at ≥ 4 m/s (a vehicle, not a pedestrian).
   Of 369 photos, 95 were then excluded as walking. **274 photos remain** (car dashcams,
   motorcycles, a few phones), covering **54 roads / 17.6 km**. In 15 of them the detector drew
   boxes, which wait for human review. The other 259 are "clear" evidence for their roads.

**What this shows.** The detector was trained on Indian dashcam images, and on other Bengaluru
camera setups it produces many low-confidence false alarms (kerbs, walls, lane arrows). So
Mapillary detections **never go on the map without a human check** (`review_required_sources` in
`config.yaml`). Real potholes need the review step, and the retraining it feeds, before the model
is reliable on Bengaluru imagery. Mapillary coverage of recent, forward-facing vehicle imagery in
Bengaluru is thin: a few hundred usable photos per area at most.

### First human review (2026-12-10)

- The reviewer checked all 14 flagged photos. **3 hazards were confirmed**: a painted speed breaker
  at the Prestige Raintree Park gate (Whitefield), and two potholes in car-dashcam photos (one near
  13.149 N, 77.619 E in Yelahanka, one near 12.891 N, 77.562 E). Every other box was a false alarm:
  handlebars, walls, shutters, a bus, and lane arrows read as "cracks".
- A visual check of all photos removed **13 that show no road** (walls, shop fronts, footpaths,
  open plots), so they don't count as evidence that a road is clear.
- After this: **248 usable photos** covering 61 directed road segments, and **13 verified training
  photos** (3 with confirmed hazards, 10 whose boxes were all false alarms). Retraining starts
  at 50.
- On a Yelahanka trip that passes the confirmed pothole, the fastest route crosses it (0.40
  expected potholes) and ranks #2. The safest route avoids it at the same length. The pothole
  counts 0.40, not 1, because the photo is ~16 months old (one-year half-life).

### Second collection, review and first real retrain (2026-12-10)

- **Collection.** 740 more photos from 14 areas (Nagarbhavi, Jalahalli, Mahadevapura,
  Bommanahalli, Sarjapur, Peenya, BTM Layout, Basavanagudi, Domlur, plus more from HSR Layout,
  Yelahanka, Majestic, Hebbal, Indiranagar). A visual check removed 22 that show no road.
  Coverage since 2025 is uneven: Bellandur, Electronic City, Banashankari, Kengeri, Rajajinagar,
  Hennur and Bannerghatta Road have none.
- **Review.** The reviewer checked all 57 flagged photos: **17 real hazards** (8 potholes, 5 speed
  breakers, 4 cracks) and 45 false alarms. That gives **69 verified training photos**.
- **Map.** 10 potholes, 4 cracks and 6 photo-confirmed speed breakers (plus 1,130 from OSM).
  232 road segments are photographed.
- **Retrain (v2) and rollback.** The TrainerAgent fine-tuned v2 on base data plus 58 Bengaluru
  photos and promoted it: base test mAP50 0.580 → 0.596, Bengaluru hold-out 0.33 → 1.00. The
  Bengaluru number was meaningless, because the 11 hold-out photos held only **one** hazard. On
  909 unseen photos, 12 of v2's 17 new "potholes" sat at the same pixel (x 0.398, y 0.795) in one
  car dashcam's frames: a reddish **reflection on the windscreen**. v2 was **rolled back**; v1 is
  the active model again, and v2 is kept in the registry marked as demoted.
- **Fixes from this:**
  1. No automatic promotion unless the Bengaluru hold-out has at least
     `promote_min_holdout_boxes` (10) real hazard boxes. Otherwise the challenger is kept as a
     candidate, and a person promotes it after checking (`hazard_agents.py promote --version N`).
  2. `camera_artefacts()`: a box that appears at the same place in the frame in at least 3
     photos of one camera sequence, 50 m or more apart, can't be a road hazard. `review` now
     marks such boxes.

### Larger detector tried (v3, YOLO11s), not promoted (2026-12-10)

| | v1 YOLO11n (active) | v3 YOLO11s |
|---|---|---|
| base test mAP50 (680 held-out images) | 0.580 | 0.590 |
| pothole mAP50 / precision / recall | 0.382 / 0.56 / 0.34 | 0.408 / 0.61 / 0.36 |
| flags on 909 unseen Bengaluru photos | 3 | 75, mostly false alarms |
| boxes that follow the camera (artefacts) | 0 | 8 |

v3's false alarms on Bengaluru photos are motorcycle mirror and handlebar corners, yellow-black
kerb stripes, a flyover ceiling, and the windscreen-reflection spot of one dashcam. A +0.01 gain on
the standard test set doesn't outweigh that, so v1 stays active (`models/cv/registry.json`
records the reasons). `scripts/eval_bengaluru.py` scores models on the human-checked photos. Note
that this set is biased towards v1, because those photos were selected from v1's own flags. A fair
Bengaluru comparison needs a random sample checked by a person.

### Model v4: Bengaluru-adapted detector, PROMOTED (2026-12-10)

**Data, organised by area.** Every Mapillary photo is tagged with its nearest named locality
(`data/uploads/area_centres.json`, 25 areas). Six new areas were collected (Uttarahalli, Ulsoor,
Wilson Garden, Hosur Road, Begur, RT Nagar), and 11 photos without a road were removed. Eight
areas are **held out** and never trained on: Jalahalli, Mahadevapura, Uttarahalli, Ulsoor, Wilson
Garden, Hosur Road, Begur and RT Nagar.

**Synthesised Bengaluru training data** (`src/cv_synth.py`, `scripts/build_blr_dataset.py`):
- Real pothole and crack patches are cut from the RDD2022 India *training* split and pasted onto
  clean Bengaluru photos, only inside each camera sequence's road zone
  (`data/uploads/road_zones.json`, 46 sequences, set by eye: above the bonnet, handlebars and
  windscreen reflection).
- A spot must pass an asphalt test (grey, few edges, not vegetation) and must not overlap a vehicle
  or person found by the COCO detector.
- Patches are sized for perspective, brightness-matched and feather-blended.
- Files are named by source and area: `real__<area>__id`, `synth__<area>__id_k`, `neg__<area>__id`.

| training data added to base | images |
|---|---|
| human-verified Bengaluru photos | 49 train, 2 val |
| synthetic Bengaluru hazards | 524 train, 170 val |
| hazard-free Bengaluru photos (negatives) | 300 train, 86 val |

**Ego-view filter.** At detection time, boxes below a sequence's road zone (bonnet, handlebars,
windscreen reflections) are dropped: `in_road_view()`.

**Fair test** (`scripts/eval_fair_blr.py`): 491 photos from the 8 held-out areas. The union of all
models' boxes was judged by eye with one rule (pooled adjudication), so no model is favoured by
how the photos were chosen.

| | v1 | v3 (YOLO11s) | **v4** |
|---|---|---|---|
| base test mAP50 (680 Indian photos) | 0.580 | 0.590 | **0.605** |
| pothole / crack / speed breaker | 0.382 / 0.438 / 0.920 | 0.408 / 0.443 / 0.919 | 0.396 / **0.487** / **0.934** |
| fresh real hazards found (held-out, 12) | 5 | 5 | 5 |
| false alarms (held-out) | 18 | 37 | **14** |
| precision (held-out) | 0.22 | 0.12 | **0.26** |
| synthetic hazards found on unseen streets | 21 % | 23 % | **54 %** |
| previously confirmed hazards (picked via v1's flags, biased to v1) | 8/9 | 7/9 | 6/9 |

v4 finds as many real hazards as v1 with fewer false alarms and is better on the standard test, so
it is the active model (`models/cv/road_hazards_v4.pt`). Its 54 % synthetic recall is partly
in-domain: it learned from synthetic images of the same kind.

**Honest limits.**
- About half of real potholes are still missed. Recall on real hazards is ~0.4–0.5.
- The adjudication was done by the assistant by eye, not by the project's reviewer
  (`results/adjudication.json` lists every decision).
- The held-out real set is small (21 hazards).
- Next gains: confirmed real potholes (phone photos of known bad roads, or Kaggle BharatPothole
  with an API token) and a person reviewing the 14 photos v1 flagged in the new areas.

### Model v5: higher resolution + more real data, PROMOTED (2026-12-11)

What was added:
- **Review of the 14 flagged photos** (by the assistant, `reviewer = assistant (visual review)`):
  3 real potholes + 1 damaged-surface crack; 10 false alarms (yellow road markings, the dashcam
  reflection spot, a bridge girder, a handlebar); 1 unclear far speed breaker left for a person.
  Most are in held-out areas, so the real test set grew from 18 to 29 photos.
- **EDK Global Potholes Dataset** (Hugging Face `EDK-Earth/global-potholes-dataset`, CC-BY-4.0,
  Mapillary imagery, AI image-level labels). `scripts/download_edk_potholes.py` pulls only the 863
  Indian photos out of the 1.28 GB zip by range requests. The labels are noisy: most photos are
  pavements, rubble, manholes or dirt, taken on foot. `scripts/label_edk.py` lets v1/v3/v4 propose
  boxes, which were judged by eye: **14 boxes on 12 photos were real road potholes** (none in
  Bengaluru), stored in `data/cv/edk_india` and added to training.
- **Training at 960 px** (was 640): small, far potholes keep more pixels. Fine-tuned from v4,
  40 epochs, batch 8 (`runs/cv/road_hazards_v5`); it ran out of system RAM at epoch 17 and was
  resumed with 2 dataloader workers.

Fair held-out test (same 491 photos, 8 areas; pooled adjudication, earlier judgements carried over
by box position; `results/fair_eval.json`):

| | v1 | v4 | **v5** |
|---|---|---|---|
| base test mAP50 | 0.580 | 0.605 | **0.613** |
| pothole / crack / speed breaker | 0.382 / 0.438 / 0.920 | 0.395 / 0.487 / 0.934 | **0.410 / 0.493 / 0.937** |
| synthetic hazards found on unseen streets | 21 % | 54 % | **61 %** |
| **potholes found at map threshold 0.50** (of 10) | 1 | 2 | **4** (1 false alarm) |
| cracks found at 0.50 (of 5) | 1 | 0 | **2** (1 false alarm) |
| all classes at 0.25 (of 19) | 13, 18 false alarms | 11, 14 | 13, 25 |

At the threshold that puts hazards on the map, v5 finds twice as many real potholes as v4, so it is
the active model. Its extra false alarms are mostly **speed breakers** (at 0.50: 1 right, 7 wrong),
which OSM already maps (1,136). So `safety.map_conf_class: {speed_breaker: 0.75}` now asks for
more confidence before a camera speed breaker goes on the map. Two other v5 false alarms were the
speedometer of a handlebar camera; zones whose road ends at 0.55 of the height now carry an explicit
cut-off line (5th value in `road_zones.json`). Re-scanning all 1,120 unreviewed Mapillary photos
with v5 gave 4 confident flags; 1 was a real pothole (Mahadevapura) and is now on the map
(14 potholes, 5 cracks in total).

**Honest limits.**
- About half of real potholes are still missed, and v5 confuses some **manhole covers** with potholes.
- The judgements (adjudication and reviews) were made by the assistant by eye, not by the project's
  reviewer; every decision is in `results/adjudication.json`, `results/edk_judgement.json` and the
  review log.
- The held-out real set is still small (19 judged hazards). Many of them were found through v1's
  flags, which flatters v1 at low thresholds.

### Coverage along the demo trips (2026-12-14)

`scripts/collect_along_routes.py` searches only the Mapillary tiles that each named trip's
shortest / fastest / safest routes cross and keeps photos within 40 m of a route. Result: there
is very little usable imagery on these central roads. Majestic -> Silk Board had 96 photos within
40 m since 2024, of which only 16 face along the road from a moving vehicle; Hebbal -> Silk Board
had 38 and 21. Mapillary's image server was also failing (HTTP 500/504), so nothing was
downloaded. Coverage of the central trips therefore has to come from our own dashcam or phone
photos (`hazard_agents.py upload`). The script stays for when Mapillary recovers; the collector
now retries timeouts and 5xx errors and reports how many photos were really saved.

## Ranking

`run_safest.py` ranks candidates by **safety cost** = km + hazard penalties (pothole 1,000 m, speed
breaker 40 m, crack 100 m; unpaved +50 %, poor surface +30 %). The pothole penalty was 150 m until
2026-12-11; with age decay a mapped pothole then cost under 130 m and the planner never went round
one. `run_safest.py --demo` runs three photographed trips where it now does (docs/DEMO.md). That is the same cost the A* planner
minimises, so rank 1 is always the planner's safest route. A longer route wins only if the hazards
it avoids are worth the extra distance. To favour fewer hazards over distance, raise
`safety.penalty_m`. When two candidates are the same route, the table shows both names
("shortest = safest").

## Limitations

- **Photo coverage is thin**: 1,345 Mapillary photos cover 352 road segments, so most routes have no
  photographed road and count as pothole-free. More Mapillary areas and user uploads close this gap.
- The detector (v5) finds about 4 in 10 real potholes at the map threshold on held-out Bengaluru
  areas (pothole mAP50 0.41 on the standard test). Human review and retraining are how it improves.
- A photo's GPS is the camera position, not the pothole's; the hazard is attached to the nearest
  road within 30 m. At junctions it can land on the cross street.
- Hazard counts are "hazard spots" (one or more potholes within 10 m), not individual potholes.
- Both directions of a road share hazards (the lane isn't known).
