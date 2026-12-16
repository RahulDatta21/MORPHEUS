# Route 2 (green path): KSPCB air-quality data

## Source

Karnataka State Pollution Control Board (KSPCB), monthly reports titled "Air Quality Index of CAAQM
Stations monitored in Bengaluru city", Oct 2025 – Sep 2026 (12 PDFs, in `../model 2 dataset/`).
Each PDF has 14 pages: AQI explanation (p1), city-wide daily AQI table (p2), one page per station
(p3–p13), and a chart or inference page (p14).

## Extraction

```bash
.venv/Scripts/python scripts/extract_kspcb_aqi.py "../model 2 dataset"
```

Output: `data/processed/bengaluru_caaqms_daily.csv`. It has one row per (station, date): **4,015 rows =
11 stations × 365 days**.

| column | unit | notes |
|---|---|---|
| `pm10`, `pm25`, `so2`, `no2`, `o3`, `nh3`, `benzene` | µg/m³ | 24-h averages |
| `co` | mg/m³ | |
| `aqi` | index | as reported by KSPCB (CPCB National AQI) |
| `temp_c`, `rh_pct`, `ws_ms`, `wd_deg`, `bp`, `sr_wm2` | °C, %, m/s, deg, mmHg or mb, W/m² | weather; `bp` units differ by station, and `sr_wm2` is only reported at some stations |
| `source_pdf` | | provenance |

**Validation.** I recomputed AQI from the extracted pollutants using the CPCB breakpoints. It
reproduces the reported AQI within 5 points on **99.9 %** of station-days (4,029 of 4,032 that have
an AQI). This confirms the columns are aligned. Several PDF pages print data cells one position
left of their header; the extractor handles that.

**Gaps.**
- Majestic and Saneguruvanahalli do not measure PM2.5, O3, NH3 or benzene, which is why those
  columns are about 20 % empty.
- About 1.6 % of days are missing entirely (marked "-" in the PDFs).

## What the data says

| | |
|---|---|
| Dominant pollutant (highest sub-index) | PM10 on 89 % of station-days, PM2.5 6 %, O3 3 % |
| Station-days with AQI > 100 (Moderate or worse) | 26.6 % |
| Days over the NAAQS 24-h limit | PM10 1,086 / 3,944; PM2.5 184 / 3,216; NO2 7; CO 4; O3 16; SO2 0; NH3 0 |
| Cleanest station (mean AQI) | Nisarga Bhavan, Saneguruvanahalli (54) |
| Dirtiest station (mean AQI) | HSR Layout / Silk Board (107), then Majestic (100) and RVCE Kengeri (94) |
| Seasonality (city mean AQI) | worst in Mar (101) and Dec (95); cleanest in Jun–Jul (60–63) |

## How this fits the green-path model

The data comes from **11 fixed points, one value per day**. It does not measure pollution on each
road. Turning it into a per-road "green" cost needs three pieces:

1. **Spatial field.** Interpolate each pollutant from the 11 stations onto every graph edge for a
   given day, using inverse-distance weighting or Gaussian-process / kriging. The station coordinates
   still need to be added; they aren't in the PDFs. With only 11 stations this is coarse, so it
   should be presented as an estimate.
2. **Road features ("green vs non-green driveway").** Add OSM features per edge: road class (trunk
   and primary carry more traffic), distance to parks, tree rows and water (`leisure=park`,
   `natural=tree_row`, `landuse=forest|grass`), and nearby industrial land use. A model trained on
   station-days learns how these features and the weather shift the pollutant level near a road.
3. **Thresholds and label.** Use the CPCB NAAQS 24-h limits (PM10 100, PM2.5 60, NO2 80, SO2 80 µg/m³;
   CO 2 mg/m³; O3 100 µg/m³) or AQI bands (Good ≤ 50, Satisfactory ≤ 100) to mark each edge green,
   moderate or non-green. The routing cost becomes
   `length × (1 + α · exposure)`, plus a penalty on edges over the threshold.

**Human feedback loop.** Users compare two routes, for example "greenest" against "shortest", and
choose or rate them. Each choice is a pairwise preference. Fit α and the feature weights with a
Bradley–Terry or logistic preference model; this is the reward-model step of RLHF. Users can also
flag a road as green or polluted, which corrects the edge labels directly. Retrain periodically,
and always keep a held-out set of feedback to show the model improves.

## Status (2026-12-09)

Steps 1–5 from the original plan are implemented (see the README, "Green route"). Remaining
improvements:

1. Add OSM street trees (`natural=tree`, `natural=tree_row`) to green cover.
2. Get hourly data and more stations (CPCB: BTM Layout, Bapuji Nagar, Hombegowda Nagar, Peenya,
   Kadabesanahalli) to improve the spatial model.
3. Collect real route choices with `run_greenest.py --ask`, then run `green_feedback.py fit`.
