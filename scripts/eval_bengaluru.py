"""Score detectors on the human-verified BENGALURU photos (Route 3).

    python scripts/eval_bengaluru.py models/cv/road_hazards_best.pt models/cv/road_hazards_v3_s.pt

Test set = every photo a person has checked (data/uploads/labels/ and labels_manual/): photos with
confirmed hazards (positives) and photos whose boxes were all false alarms or that were confirmed
clear (negatives). A model that was trained on these photos (e.g. v2) must not be scored here.

Reports, per model:
    mAP50                     standard detection score on these photos
    recall@0.25               share of confirmed hazards found (any box of the same class, IoU >= 0.3)
    false-alarm photos@0.25   negatives on which the model still draws a box
    camera artefacts          boxes at the same frame position in >= 3 photos of one camera sequence
Writes results/cv_eval_bengaluru.json.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import hazard_agents as ag  # noqa: E402
from src import hazards as hz  # noqa: E402
from src.road_network import PROJECT_ROOT, load_config  # noqa: E402

CONF = 0.25


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    return iw * ih / (a[2] * a[3] + b[2] * b[3] - iw * ih + 1e-9)


def build_set(bb) -> tuple[Path, list]:
    root = bb.up.parent / "bengaluru_testset"
    for kind in ("images", "labels"):
        (root / kind / "all").mkdir(parents=True, exist_ok=True)
    items = ag.TrainerAgent(bb).verified()
    for pid, img, lab in items:
        if not (root / "images" / "all" / img.name).exists():
            shutil.copy2(img, root / "images" / "all" / img.name)
        shutil.copy2(lab, root / "labels" / "all" / f"{img.stem}.txt")
    import yaml
    (root / "data.yaml").write_text(yaml.safe_dump({
        "path": str(root.resolve()), "train": "images/all", "val": "images/all", "test": "images/all",
        "names": dict(enumerate(hz.CLASSES))}))
    return root, items


def score(weights: str, root: Path, items, photos) -> dict:
    from ultralytics import YOLO
    m = YOLO(weights)
    r = m.val(data=str(root / "data.yaml"), split="test", batch=16, plots=False, verbose=False,
              project=str(PROJECT_ROOT / "runs" / "cv"), name="eval_bengaluru", exist_ok=True)
    gt_n = found = neg = neg_fa = boxes_on_neg = 0
    dets = {}
    for pid, img, lab in items:
        gt = [list(map(float, x.split())) for x in lab.read_text().splitlines() if x.strip()]
        res = m.predict(str(img), conf=CONF, verbose=False)[0]
        pred = [(int(b.cls), b.xywhn[0].tolist()) for b in res.boxes]
        dets[pid] = {"boxes": [{"cls": hz.CLASSES[c], "xywhn": xy} for c, xy in pred]}
        if gt:
            gt_n += len(gt)
            found += sum(any(c == int(g[0]) and iou(xy, g[1:]) >= 0.3 for c, xy in pred) for g in gt)
        else:
            neg += 1
            neg_fa += bool(pred)
            boxes_on_neg += len(pred)
    art = ag.camera_artefacts(photos, dets)
    return {"model": weights, "photos": len(items), "positive_boxes": gt_n, "negative_photos": neg,
            "mAP50": round(float(r.box.map50), 4), f"recall@{CONF}": round(found / max(1, gt_n), 3),
            f"false_alarm_photos@{CONF}": f"{neg_fa}/{neg}", "boxes_on_negatives": boxes_on_neg,
            "camera_artefact_boxes": len(art)}


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        return
    bb = ag.Blackboard(load_config())
    models = sys.argv[1:] or [bb.registry()["champion"]]   # default: the active detector
    root, items = build_set(bb)
    photos = bb.photos()
    rows = [score(w, root, items, photos) for w in models]
    print(f"\nBengaluru test set: {len(items)} human-checked photos "
          f"({rows[0]['positive_boxes']} confirmed hazards, {rows[0]['negative_photos']} hazard-free)")
    for x in rows:
        print(f"  {x['model']:40s} mAP50 {x['mAP50']:.3f}  recall {x[f'recall@{CONF}']:.2f}  "
              f"false-alarm photos {x[f'false_alarm_photos@{CONF}']}  camera artefacts {x['camera_artefact_boxes']}")
    out = PROJECT_ROOT / "results" / "cv_eval_bengaluru.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"-> {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
