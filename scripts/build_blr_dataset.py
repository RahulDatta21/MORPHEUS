"""Build the Bengaluru training / test data for the Route 3 detector, split BY AREA.

    python scripts/build_blr_dataset.py

Every Mapillary photo has an `area` (nearest named locality). TEST areas are never used for
training, so their scores are a fair test of how the model does on unseen parts of the city.

TRAIN areas  ->  data/cv/road_hazards_blr/{images,labels}/{train,val}/
    real__<area>__<id>     human-verified photos (confirmed hazards + boxes judged false alarms)
    synth__<area>__<id>_k  clean photos with pasted RDD-India potholes/cracks (src/cv_synth.py)
    neg__<area>__<id>      clean road photos with no hazard (background images)
    The val split = 15 % of camera sequences, so near-identical frames never cross train/val.

TEST areas   ->  data/cv/blr_test/{real,synth,clean}/
    real   human-verified photos (true positives and verified false-alarm photos)
    synth  one synthetic hazard pasted on each clean test photo (recall on unseen streets)
    clean  every other usable test photo, no labels (false-alarm rate on unseen streets)

data/cv/road_hazards_blr/train.yaml trains on base (RDD India + speed breakers) + Bengaluru.
"""
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import cv_synth as cs  # noqa: E402
from src import hazard_agents as ag  # noqa: E402
from src import hazards as hz  # noqa: E402
from src.road_network import PROJECT_ROOT, load_config  # noqa: E402

TEST_AREAS = {"Jalahalli", "Mahadevapura", "Uttarahalli", "Ulsoor", "Wilson Garden", "Hosur Road",
              "Begur", "RT Nagar"}
SYNTH_PER_BG = 4          # synthetic variants per clean training photo
SYNTH_PER_TEST_BG = 2     # per clean test photo
MAX_NEG = 400             # clean training photos kept as hazard-free backgrounds
SEED = 42

BASE = PROJECT_ROOT / "data" / "cv" / "road_hazards"
OUT = PROJECT_ROOT / "data" / "cv" / "road_hazards_blr"
TEST = PROJECT_ROOT / "data" / "cv" / "blr_test"
EXTRA = [PROJECT_ROOT / "data" / "cv" / "edk_india"]   # scripts/label_edk.py (verified boxes only)


def _fresh(d: Path):
    for sub in ("images", "labels"):
        for q in (d / sub).rglob("*") if (d / sub).exists() else []:
            if q.is_file():
                q.unlink()


def _write(img_dst: Path, lab_dst: Path, rows, img=None, src=None):
    img_dst.parent.mkdir(parents=True, exist_ok=True)
    lab_dst.parent.mkdir(parents=True, exist_ok=True)
    if img is not None:
        cv2.imwrite(str(img_dst), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    else:
        shutil.copy2(src, img_dst)
    lab_dst.write_text("".join(f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in rows))


def main():
    from ultralytics import YOLO
    rng = np.random.default_rng(SEED)
    bb = ag.Blackboard(load_config())
    photos = bb.photos()
    zones = cs.load_zones(bb.up / "road_zones.json")
    verified = {pid: (img, lab) for pid, img, lab in ag.TrainerAgent(bb).verified()}
    art = ag.camera_artefacts(photos, bb.detections())
    for d in (OUT, TEST):
        _fresh(d)
    patches = cs.load_patches(BASE, max_per_class=1500)
    coco = YOLO("yolo11n.pt")
    print(f"patches: {Counter('pothole' if p.cls == 0 else 'crack' for p in patches)}")

    seqs = sorted({p.get("sequence") for p in photos.values() if p.get("area") not in TEST_AREAS})
    rng.shuffle(seqs)
    val_seqs = set(seqs[: max(1, int(0.15 * len(seqs)))])
    stats = Counter()
    usable = [p for p in photos.values() if p["status"] != "excluded"]
    negs_written = 0
    for p in sorted(usable, key=lambda q: q["id"]):
        area = p.get("area", "unknown")
        tag = area.replace(" ", "_")
        src = PROJECT_ROOT / p["file"]
        is_test = area in TEST_AREAS
        if p["id"] in verified:
            img, lab = verified[p["id"]]
            rows = [tuple(map(float, r.split())) for r in lab.read_text().splitlines() if r.strip()]
            if is_test:
                _write(TEST / "real" / "images" / f"real__{tag}__{p['id']}.jpg",
                       TEST / "real" / "labels" / f"real__{tag}__{p['id']}.txt", rows, src=src)
                stats["test_real"] += 1
            else:
                split = "val" if p.get("sequence") in val_seqs else "train"
                _write(OUT / "images" / split / f"real__{tag}__{p['id']}.jpg",
                       OUT / "labels" / split / f"real__{tag}__{p['id']}.txt", rows, src=src)
                stats[f"{split}_real"] += 1
            continue
        if p["status"] != "detected":
            continue                       # flagged but not yet reviewed: no ground truth
        zone = zones.get(p.get("sequence"))
        if is_test:
            _write(TEST / "clean" / "images" / f"clean__{tag}__{p['id']}.jpg",
                   TEST / "clean" / "labels" / f"clean__{tag}__{p['id']}.txt", [], src=src)
            stats["test_clean"] += 1
            for k in range(SYNTH_PER_TEST_BG if zone else 0):
                r = cs.synthesize(src, patches, zone, rng, 1, coco_model=coco)
                if r:
                    _write(TEST / "synth" / "images" / f"synth__{tag}__{p['id']}_{k}.jpg",
                           TEST / "synth" / "labels" / f"synth__{tag}__{p['id']}_{k}.txt", r[1], img=r[0])
                    stats["test_synth"] += 1
            continue
        split = "val" if p.get("sequence") in val_seqs else "train"
        if zone:
            for k in range(SYNTH_PER_BG):
                r = cs.synthesize(src, patches, zone, rng, int(rng.integers(1, 3)), coco_model=coco)
                if r:
                    _write(OUT / "images" / split / f"synth__{tag}__{p['id']}_{k}.jpg",
                           OUT / "labels" / split / f"synth__{tag}__{p['id']}_{k}.txt", r[1], img=r[0])
                    stats[f"{split}_synth"] += 1
        if negs_written < MAX_NEG and rng.random() < 0.6:
            _write(OUT / "images" / split / f"neg__{tag}__{p['id']}.jpg",
                   OUT / "labels" / split / f"neg__{tag}__{p['id']}.txt", [], src=src)
            negs_written += 1
            stats[f"{split}_neg"] += 1

    names = dict(enumerate(hz.CLASSES))
    base, out = BASE.resolve(), OUT.resolve()
    extra = [d.resolve() for d in EXTRA if (d / "images" / "train").exists()]   # e.g. EDK India potholes
    (OUT / "train.yaml").write_text(yaml.safe_dump({
        "path": str(out), "names": names,
        "train": [str(base / "images" / "train"), str(out / "images" / "train")]
                 + [str(d / "images" / "train") for d in extra],
        "val": [str(base / "images" / "val"), str(out / "images" / "val")]
               + [str(d / "images" / "val") for d in extra]}))
    for part in ("real", "synth", "clean"):
        (TEST / f"{part}.yaml").write_text(yaml.safe_dump({
            "path": str((TEST / part).resolve()), "names": names,
            "train": "images", "val": "images", "test": "images"}))
    meta = {"test_areas": sorted(TEST_AREAS), "val_sequences": len(val_seqs), "counts": dict(stats),
            "camera_artefact_boxes_known": len(art), "seed": SEED}
    (OUT / "build.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
