"""Train the Route 3 road-hazard detector (pothole, crack, speed_breaker) with YOLO.

    python scripts/train_cv_model.py                      # yolo11n, 50 epochs, 640 px
    python scripts/train_cv_model.py --model yolo11s.pt --epochs 80
    python scripts/train_cv_model.py --eval-only          # re-score the saved model on test

Starts from COCO-pretrained weights (transfer learning), trains on data/cv/road_hazards
(scripts/prepare_cv_dataset.py), then scores the best checkpoint on the held-out TEST split
(never seen in training or model selection).
Outputs: models/cv/road_hazards_best.pt, results/cv_metrics.json, runs/cv/<name>/ (curves).
"""
import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "cv" / "road_hazards" / "data.yaml"
BEST = ROOT / "models" / "cv" / "road_hazards_best.pt"
METRICS = ROOT / "results" / "cv_metrics.json"


def evaluate(weights: Path, split: str = "test", imgsz: int = 640, tag: str = "") -> dict:
    from ultralytics import YOLO
    m = YOLO(str(weights))
    r = m.val(data=str(DATA), split=split, imgsz=imgsz, batch=16, plots=True,
              project=str(ROOT / "runs" / "cv"), name=f"eval_{tag}{split}", exist_ok=True, verbose=False)
    names = m.names
    per_class = {}
    for i, c in enumerate(r.box.ap_class_index):
        p, rc, ap50, ap = r.box.class_result(i)
        per_class[names[int(c)]] = {"precision": round(float(p), 4), "recall": round(float(rc), 4),
                                    "mAP50": round(float(ap50), 4), "mAP50_95": round(float(ap), 4)}
    return {"split": split, "precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4),
            "mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4),
            "per_class": per_class}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo11n.pt", help="starting weights (COCO-pretrained)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="road_hazards_v1")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--out", default=str(BEST), help="where to save the best weights")
    ap.add_argument("--lr0", type=float, default=0.01, help="initial learning rate (lower to fine-tune)")
    ap.add_argument("--metrics", default=str(METRICS), help="where to save the scores (json)")
    a = ap.parse_args()
    if not Path(a.data).exists():
        sys.exit("no dataset: run scripts/prepare_cv_dataset.py first")

    import torch
    from ultralytics import YOLO
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"device: {torch.cuda.get_device_name(0) if device == 0 else 'CPU (slow)'}")

    out_w, metrics = Path(a.out).resolve(), Path(a.metrics).resolve()
    tag = "" if out_w == BEST.resolve() else f"{out_w.stem}_"
    if not a.eval_only:
        model = YOLO(a.model)
        model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, patience=a.patience,
                    workers=a.workers, device=device, seed=42, deterministic=False,
                    project=str(ROOT / "runs" / "cv"), name=a.name, exist_ok=True,
                    fliplr=0.5, mosaic=1.0, close_mosaic=10, plots=True, lr0=a.lr0)
        best = Path(model.trainer.best)
        out_w.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, out_w)
        print(f"best checkpoint -> {out_w.relative_to(ROOT)}")

    val = evaluate(out_w, "val", a.imgsz, tag)
    test = evaluate(out_w, "test", a.imgsz, tag)
    out = {"model": str(out_w.relative_to(ROOT)), "base": a.model, "epochs": a.epochs,
           "imgsz": a.imgsz, "dataset": str(Path(a.data).resolve().relative_to(ROOT)),
           "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "val": val, "test": test}
    stats = Path(a.data).resolve().parent / "stats.json"
    if stats.exists():
        out["dataset_stats"] = json.loads(stats.read_text())
    metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.write_text(json.dumps(out, indent=2))
    print(f"\nTEST (held out)  precision {test['precision']:.3f}  recall {test['recall']:.3f}  "
          f"mAP50 {test['mAP50']:.3f}  mAP50-95 {test['mAP50_95']:.3f}")
    for c, v in test["per_class"].items():
        print(f"  {c:14s} P {v['precision']:.3f}  R {v['recall']:.3f}  mAP50 {v['mAP50']:.3f}")
    print(f"-> {metrics.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
