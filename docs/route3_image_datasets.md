# Route 3 (safest / road-condition route): image datasets for Bengaluru

## Verified 2026-12-10: what can actually be downloaded and trained on

I checked every candidate's download link, licence and labels. Training hardware: RTX 3050
Laptop GPU (4 GB), which is enough for YOLOv8n/s at 640 px.

### Training set v1 (free, no login)

| Dataset | Download | Size | Labels | Licence | India / Bengaluru |
|---|---|---|---|---|---|
| **RDD2022 India** | `RDD2022/India.zip` inside the figshare archive ([file 38030910](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547)). The 13.3 GB archive contains one zip per country, so `India.zip` can be pulled alone with HTTP range requests. The India-only S3 link in the GitHub README returns **403** | 527 MB | Pascal VOC boxes: D00/D10/D20 cracks, D40 pothole. ~7,700 labelled train images; the test split is unlabelled | CC BY-SA 4.0 | Indian roads, vehicle-mounted smartphone |
| **Speed Breaker and Rumbler Detection** ([Hugging Face](https://huggingface.co/datasets/Aditya2302/speed-breaker-rumbler-dataset)) | `dataset1.zip` | 248 MB | 967 images, YOLO boxes, 1 class (speed breaker incl. rumble strips), day and night | CC BY 4.0 | Mixed. The ~380 daytime images (Mendeley, Varma) and the Roboflow rumble-strip images mostly show **UK/European-looking streets**, not Indian ones (checked by eye). The ~340 night images were captured by the authors, who are at PES University; they look like Bengaluru residential streets (**probably Bengaluru**, inferred, not stated) |

### Worth adding (needs your Kaggle API token)

Kaggle blocks anonymous downloads (HTTP 404 without a token). To add these, create a token at
kaggle.com → Settings → API → *Create New Token* and save `kaggle.json` to
`C:\Users\<you>\.kaggle\` yourself.

| Dataset | Size | Labels | Licence |
|---|---|---|---|
| [Indian Roads Dataset](https://www.kaggle.com/datasets/mitangshu11/indian-roads-dataset) | 1.83 GB | 4,000+ images, YOLO, **speed-breaker, pothole, unpaved road** | "Unknown" on Kaggle: OK for coursework, ask the author before redistributing |
| [BharatPothole](https://www.kaggle.com/datasets/surbhisaswatimohanty/bharatpothole) | 846 MB | 7,000+ Indian dashcam frames, pothole | CC BY-SA 4.0 |

### Checked and not used

| Dataset | Why not |
|---|---|
| Normal-Pothole dataset (Zenodo 13334878) | Whole-image labels only (pothole / normal), no boxes |
| Urban Community Issues (Zenodo 18871460) | Only 300 pothole and 152 open-manhole images, origin not stated, mostly unrelated classes |
| `akiii1234/RoadDamageDetection` (HF) | 9 GB reshuffle of all RDD2022 countries; the official India subset is better |
| thirdeyelabs Indian road dataset / benchmark (HF) | Gated (login and access request) |
| DriveIndia / TiAND, IDD | Signed EULA / registration. Worth requesting for a Bengaluru test set (IDD has Bangalore frames), but they can't be downloaded now |

### Class list for model v1

| class | from |
|---|---|
| `pothole` | RDD D40 (+ Indian Roads, BharatPothole if added) |
| `crack` | RDD D00, D10, D20 merged |
| `speed_breaker` | speed-breaker set (+ Indian Roads if added) |
| `unpaved_road` | Indian Roads only, so only if the Kaggle set is added |

### Bengaluru gap

None of these is a Bengaluru-only, labelled set. The plan stays the same: pretrain on the Indian
sets, then fine-tune on Bengaluru photos that users upload through the feedback loop, and keep a
fixed held-out set of Bengaluru photos to show that the updates actually help.

---

## Original search notes (2026-12-08)

Searched 2026-12-08. **No public, annotated pothole/speed-breaker image dataset exists that is
made only from Bengaluru roads.** The plan is to pretrain on Indian datasets (some of which include
Bengaluru footage), then fine-tune on Bengaluru images collected through the app's human feedback
loop.

## Tier 1: Indian road-damage datasets, already labelled (start here)

| Dataset | Size | Classes | Format | Access / licence | Bengaluru? |
|---|---|---|---|---|---|
| **RDD2022, India subset** ([GitHub](https://github.com/sekilab/RoadDamageDetector), [figshare](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547), [paper](https://rmets.onlinelibrary.wiley.com/doi/10.1002/gdj3.260)) | ~7,706 images, `RDD2022_India.zip` ≈ 502 MB | D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole | Pascal VOC XML | Free, CC BY-SA 4.0 | Indian cities (vehicle-mounted smartphone) |
| [RDD2022 India Pothole D40 (Kaggle)](https://www.kaggle.com/datasets/vidishbijalwan/rdd2022-india-pothole-d40) | 1,530 images, 720×720 | pothole only | VOC XML | Kaggle | subset of the above |
| [BharatPothole (Kaggle)](https://www.kaggle.com/datasets/surbhisaswatimohanty/bharatpothole) ([paper](https://arxiv.org/pdf/2508.10945)) | 7,000+ frames, 640×640 | pothole | Roboflow (YOLO export) | Public | Indian dashcam, cities not stated |
| [Indian Roads Dataset (Kaggle)](https://www.kaggle.com/datasets/mitangshu11/indian-roads-dataset) | 4,000+ images | speed-breaker, pothole, unpaved road | YOLO | Kaggle | Indian roads |
| [Marked speed-breaker dataset, India (Mendeley)](https://data.mendeley.com/datasets/bvpt9xdjz8/1) | 969 images | speed breaker | cropped, labelled | Mendeley | Indian roads |
| **DriveIndia / TiAND** ([portal](https://tihan.iith.ac.in/TiAND.html), [paper](https://arxiv.org/html/2507.19912v1)) | 66,986 images, 24 classes | includes pothole (358 inst.), marked speed bump (91), unmarked speed bump (41), rumble strips | YOLO | **EULA request**, academic non-commercial only | Indian traffic scenes |

## Tier 2: Bengaluru street imagery (no pothole labels; use for fine-tuning or pseudo-labels)

| Source | What it is | Use |
|---|---|---|
| **IDD, Indian Driving Dataset** ([site](http://idd.insaan.iiit.ac.in), [paper](https://www.researchgate.net/publication/331606974_IDD_A_Dataset_for_Exploring_Problems_of_Autonomous_Navigation_in_Unconstrained_Environments)) | 10,004 front-camera images from **Bangalore** and Hyderabad, 34 classes (segmentation/detection) | Best real Bengaluru road images. No pothole class in the label list I could confirm, so label a few hundred frames yourself |
| [IDD-X](https://arxiv.org/html/2404.08561) | Has **speed breaker** and **damaged road (pothole)** classes | Hyderabad only, but same label style as IDD |
| **Mapillary** ([API docs](https://www.mapillary.com/developer/api-documentation), [download script](https://gist.github.com/cbeddow/93cd66a9122bcecc32ac1913369511d8)) | Crowdsourced street-level photos with GPS + compass angle | Pull Bengaluru images per OSM edge (bbox ≤ 0.01 deg²), run the trained detector, attach scores to graph edges. Free API key; attribution required. Check coverage on the [demo map](https://mapillary.github.io/api-demo/) first |
| [Urban Vision Hackathon dataset](https://arxiv.org/pdf/2511.02563) / [BMD-45](https://arxiv.org/pdf/2604.24419) | Images from Bengaluru's Safe City CCTV network | Vehicle labels only; useful only for domain look/feel |

## Tier 3: Bengaluru location data (no images; use for priors and validation)

| Source | What it is |
|---|---|
| [BBMP Fix My Street data (OpenCity)](https://data.opencity.in/dataset/bbmp-fix-my-street-data) | Citizen pothole complaints with coordinates (May–Jun 2022), KML/CSV, public domain |
| [Pothole filling updates (OpenCity)](https://data.opencity.in/dataset/bengaluru-central-city-corporation-pothole-filling-updates) | 2025 PDFs from Bengaluru Central City Corporation |
| I Change My City complaint log 2019–22 (Janaagraha, CC BY-SA) | ~2,252 pothole complaints, used in [this hotspot project](https://github.com/faizdevx/Bengaluru-Pothole-Complaint-Hotspot-Analysis-using-DBSCAN) |

Map these to OSM edges to give every edge a prior "hazard" score, and use them to check whether the
CV model's high-risk edges match where people actually complain.

The BBMP Fix Pothole and Fix My Street apps collect photos but don't publish them. A [2026 Scientific
Reports paper](https://www.nature.com/articles/s41598-026-61423-8) claims it used Fix My Street
images; its data-availability section, or an RTI request to BBMP/GBA, may get you real Bengaluru
photos.

## Suggested unified label set

`pothole`, `speed_breaker_marked`, `speed_breaker_unmarked`, `crack`, `unpaved_or_broken_surface`,
`waterlogging` (optional; you would have to collect it yourself).

Map RDD2022 D00/D10/D20 → `crack`, D40 → `pothole`; Indian Roads "unpaved" →
`unpaved_or_broken_surface`; the DriveIndia classes map one-to-one.

## Human feedback loop (how the datasets fit in)

1. Pretrain a YOLO detector on Tier 1 (merged, converted to YOLO format).
2. Users upload a geotagged photo and confirm or correct the predicted boxes. Store the image, boxes,
   GPS, timestamp, and user id.
3. Snap the GPS to the nearest graph edge (`src/road_network.py` already has snapping) and update
   that edge's hazard score.
4. Periodically fine-tune on the accumulated Bengaluru feedback images (active learning: send
   low-confidence predictions to users first) and keep a fixed held-out Bengaluru test set to show
   the model actually improves.

## Licence notes

- RDD2022 is CC BY-SA 4.0, so derived datasets must keep the same licence.
- DriveIndia is non-commercial and academic only, under a signed EULA.
- Mapillary images need visible attribution.
- Check each Kaggle dataset's licence tab before redistributing.

## Download and preparation log (2026-12-10)

```bash
.venv/Scripts/python scripts/download_cv_datasets.py    # India.zip via range requests + HF zip, CRC/zip checked
.venv/Scripts/python scripts/prepare_cv_dataset.py      # -> data/cv/road_hazards (YOLO, 3 classes)
.venv/Scripts/python scripts/train_cv_model.py          # YOLO11n, 50 epochs -> models/cv/road_hazards_best.pt
```

- RDD2022 India: 7,706 labelled images. Only 3,223 contain a pothole or crack; the rest are
  labelled with codes we don't use (D44 faded white line 1,062, D01/D11 construction joints,
  D43 faded crosswalk, D50 manhole cover). 358 of the hazard-free images are kept as background.
- **Split by drive, not by image.** Both sources are frames from drives (`VID<timestamp>` videos,
  consecutive frame numbers). A first run split by image and put frames of the same video in train
  and test, which inflates the test score. The split now keeps every video, or every block of 25
  consecutive frame numbers, inside one split. The first run is kept for comparison as
  `results/cv_metrics_v1_frame_split.json`.

## Model v1 results (YOLO11n, 50 epochs, 640 px, RTX 3050, ~37 min)

Held-out TEST split (split by drive; never used for training or checkpoint selection):

| class | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| pothole | 0.56 | 0.34 | 0.38 | 0.15 |
| crack | 0.54 | 0.40 | 0.44 | 0.19 |
| speed_breaker | 0.72 | 0.90 | 0.92 | 0.47 |
| **all** | 0.61 | 0.55 | **0.58** | 0.27 |

The earlier frame-split run scored 0.61 mAP50 on its (leaky) test split. The test sets differ, so
the two runs aren't exactly comparable, but the pothole and crack scores dropped (0.43 → 0.38,
0.54 → 0.44) once near-duplicate frames were kept out of test.

Reading: speed breakers are found reliably. Potholes and cracks are found only about a third of
the time. That's typical for small models on RDD2022 India, where the damage is small and
low-contrast in 720 px phone frames. The speed-breaker test set is small (145 boxes from 7 night
videos plus daytime images), so that score has wide uncertainty. Weights:
`models/cv/road_hazards_best.pt`; curves and example predictions: `runs/cv/eval_test/`.
