"""Turn the EDK pothole photos (image-level labels) into box labels for Route 3.

    python scripts/label_edk.py propose v4=models/cv/road_hazards_v4.pt v1=... v3=...
    (look at results/edk_sheet_*.jpg, write results/edk_judgement.json {"<cand id>": true/false})
    python scripts/label_edk.py build

propose  every model's pothole / crack boxes at conf 0.10 are pooled (IoU >= 0.3) into candidates
         and drawn on numbered sheets for a person to judge.
build    accepted boxes become labels:
           Indian photos outside Bengaluru -> data/cv/edk_india/{images,labels}/{train,val}
               (only photos with >= 1 accepted box: a photo whose pothole no model boxed is
               under-labelled, so it is left out rather than used as a hazard-free example)
           Bengaluru photos -> data/cv/blr_test/edk (REAL pothole test, never trained on)
"""
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import hazards as hz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "edk_potholes"
CANDS = ROOT / "results" / "edk_candidates.json"
JUDGE = ROOT / "results" / "edk_judgement.json"
CONF = 0.10


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    return iw * ih / (a[2] * a[3] + b[2] * b[3] - iw * ih + 1e-9)


def photos():
    rows = list(csv.DictReader(open(RAW / "selected.csv", encoding="utf-8")))
    return [r for r in rows if (RAW / "images" / r["filename"]).exists()]


def propose(models: dict):
    from PIL import Image, ImageDraw, ImageFont
    from ultralytics import YOLO
    ph = photos()
    boxes = {r["id"]: [] for r in ph}
    for name, w in models.items():
        m = YOLO(w)
        for i in range(0, len(ph), 16):
            batch = ph[i:i + 16]
            for r, pr in zip(batch, m.predict([str(RAW / "images" / q["filename"]) for q in batch],
                                               conf=CONF, verbose=False)):
                for b in pr.boxes:
                    c = pr.names[int(b.cls)]
                    if c in ("pothole", "crack"):
                        boxes[r["id"]].append((name, c, float(b.conf), b.xywhn[0].tolist()))
    cands = []
    for r in ph:
        pool = []
        for name, c, conf, xy in sorted(boxes[r["id"]], key=lambda t: -t[2]):
            hit = next((p for p in pool if p["cls"] == c and iou(p["xywhn"], xy) >= 0.3), None)
            if hit:
                hit["models"].add(name)
                hit["conf"] = max(hit["conf"], conf)
            else:
                pool.append({"cls": c, "xywhn": xy, "conf": conf, "models": {name}})
        for k, p in enumerate(pool):
            cands.append({**p, "models": sorted(p["models"]), "id": f"{r['id'][:12]}:{k}", "photo": r["id"],
                          "bengaluru": r["bengaluru"] == "1"})
    CANDS.write_text(json.dumps(cands, indent=1))
    fname = {r["id"]: r["filename"] for r in ph}
    font = ImageFont.truetype("arial.ttf", 14)
    W, H, cols, per = 320, 240, 6, 36
    for s in range(0, len(cands), per):
        chunk = cands[s:s + per]
        rows = -(-len(chunk) // cols)
        sheet = Image.new("RGB", (W * cols, (H + 20) * rows), "white")
        dr = ImageDraw.Draw(sheet)
        for i, c in enumerate(chunk):
            im = Image.open(RAW / "images" / fname[c["photo"]]).convert("RGB")
            iw, ih = im.size
            x, y, w, h = c["xywhn"]
            cx, cy = x * iw, y * ih
            half = max(w * iw, h * ih) * 1.2 + 30
            box = (cx - half * 4 / 3, cy - half, cx + half * 4 / 3, cy + half)
            crop = im.crop(box).resize((W, H))
            d = ImageDraw.Draw(crop)
            sx, sy = W / (box[2] - box[0]), H / (box[3] - box[1])
            d.rectangle([(cx - w * iw / 2 - box[0]) * sx, (cy - h * ih / 2 - box[1]) * sy,
                         (cx + w * iw / 2 - box[0]) * sx, (cy + h * ih / 2 - box[1]) * sy], outline="red", width=2)
            px, py = (i % cols) * W, (i // cols) * (H + 20)
            sheet.paste(crop, (px, py + 20))
            dr.text((px + 3, py + 2), f"{s + i} {c['cls'][:4]} {c['conf']:.2f} {''.join(m[-1] for m in c['models'])}",
                    fill="black", font=font)
        sheet.save(ROOT / "results" / f"edk_sheet_{s // per + 1:02d}.jpg", quality=85)
    n_none = sum(1 for r in ph if not boxes[r["id"]])
    print(f"{len(ph)} photos, {len(cands)} candidates, {n_none} photos with no box; "
          f"{-(-len(cands) // per)} sheets")


def build():
    cands = json.loads(CANDS.read_text())
    judge = json.loads(JUDGE.read_text())
    fname = {r["id"]: r for r in photos()}
    out, test = ROOT / "data" / "cv" / "edk_india", ROOT / "data" / "cv" / "blr_test" / "edk"
    for d in (out, test):
        for q in d.rglob("*") if d.exists() else []:
            if q.is_file():
                q.unlink()
    per = {}
    for c in cands:
        if judge.get(c["id"]) is True:
            per.setdefault(c["photo"], []).append(c)
    stats = {"train": 0, "val": 0, "test_blr": 0, "boxes": 0}
    for pid, cs in per.items():
        r = fname[pid]
        rows = "".join(f"{hz.CLASSES.index(c['cls'])} " + " ".join(f"{v:.6f}" for v in c["xywhn"]) + "\n" for c in cs)
        if r["bengaluru"] == "1":
            d, split = test, None
            stats["test_blr"] += 1
        else:
            split = "val" if int(hashlib.md5(pid.encode()).hexdigest(), 16) % 100 < 12 else "train"
            d = out
            stats[split] += 1
        img_dir = d / "images" / split if split else d / "images"
        lab_dir = d / "labels" / split if split else d / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        stem = f"edk__{'Bengaluru' if r['bengaluru'] == '1' else 'India'}__{pid[:12]}"
        shutil.copy2(RAW / "images" / r["filename"], img_dir / f"{stem}.jpg")
        (lab_dir / f"{stem}.txt").write_text(rows)
        stats["boxes"] += len(cs)
    names = dict(enumerate(hz.CLASSES))
    (test.parent / "edk.yaml").write_text(yaml.safe_dump({
        "path": str(test.resolve()), "names": names, "train": "images", "val": "images", "test": "images"}))
    (out / "build.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("propose", "build"):
        print(__doc__)
        sys.exit(0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 2)
    if sys.argv[1] == "propose":
        propose(dict(a.split("=", 1) for a in sys.argv[2:]))
    else:
        build()
