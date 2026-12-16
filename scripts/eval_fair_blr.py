"""Fair comparison of road-hazard detectors on HELD-OUT Bengaluru areas (Route 3).

    python scripts/eval_fair_blr.py predict v1=models/cv/road_hazards_best.pt v3=... v4=...
    (look at results/adjudicate_*.jpg and write results/adjudication.json: {"<box id>": true/false})
    python scripts/eval_fair_blr.py score

predict  1. base test (RDD India + speed breakers, 680 images): mAP50, pothole mAP50
         2. synthetic test (data/cv/blr_test/synth): recall of pasted hazards on unseen streets
         3. every usable photo in the held-out areas: each model's boxes at conf 0.25 after the
            ego-view filter (src/hazard_agents.in_road_view). The UNION of all models' boxes is
            drawn on adjudication sheets with ids; human-verified labels are added automatically.
score    per model: real hazards found, false alarms, false-alarm photos -- every model judged on
         the same pooled set of boxes (pooled adjudication), so no model is favoured by how the
         photos were chosen.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import hazard_agents as ag  # noqa: E402
from src import hazards as hz  # noqa: E402
from src.road_network import PROJECT_ROOT, load_config  # noqa: E402

TEST_AREAS = {"Jalahalli", "Mahadevapura", "Uttarahalli", "Ulsoor", "Wilson Garden", "Hosur Road",
              "Begur", "RT Nagar"}
CONF = 0.25
PRED = PROJECT_ROOT / "results" / "fair_eval_predictions.json"
ADJ = PROJECT_ROOT / "results" / "adjudication.json"
OUT = PROJECT_ROOT / "results" / "fair_eval.json"


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    return iw * ih / (a[2] * a[3] + b[2] * b[3] - iw * ih + 1e-9)


def model_imgsz(m) -> int:
    """The image size the model was trained at (v5 is 960, earlier models 640)."""
    try:
        return int(m.ckpt["train_args"]["imgsz"])
    except Exception:  # noqa: BLE001
        return 640


def predict(models: dict):
    from ultralytics import YOLO
    from PIL import Image, ImageDraw, ImageFont
    bb = ag.Blackboard(load_config())
    photos = bb.photos()
    zones = json.loads((bb.up / "road_zones.json").read_text())
    verified = {pid: lab for pid, _, lab in ag.TrainerAgent(bb).verified()}
    test = sorted([p for p in photos.values() if p.get("area") in TEST_AREAS and p["status"] != "excluded"],
                  key=lambda p: p["id"])
    res = {"models": models, "photos": [p["id"] for p in test], "scores": {}, "boxes": {}}
    base_yaml = PROJECT_ROOT / "data" / "cv" / "road_hazards" / "data.yaml"
    synth_yaml = PROJECT_ROOT / "data" / "cv" / "blr_test" / "synth.yaml"
    for name, w in models.items():
        m = YOLO(w)
        sz = model_imgsz(m)
        sc = {"imgsz": sz}
        r = m.val(data=str(base_yaml), split="test", batch=8, plots=False, verbose=False, imgsz=sz,
                  project=str(PROJECT_ROOT / "runs" / "cv"), name="fair_base", exist_ok=True)
        sc["base_mAP50"] = round(float(r.box.map50), 4)
        names = list(r.names.values()) if hasattr(r, "names") else list(hz.CLASSES)
        for i, c in enumerate(r.box.ap_class_index):
            sc[f"base_{names[int(c)]}_mAP50"] = round(float(r.box.class_result(i)[2]), 4)
        r = m.val(data=str(synth_yaml), split="test", batch=8, plots=False, verbose=False, conf=0.001, imgsz=sz,
                  project=str(PROJECT_ROOT / "runs" / "cv"), name="fair_synth", exist_ok=True)
        sc["synth_mAP50"] = round(float(r.box.map50), 4)
        # synthetic recall at the operating threshold
        found = total = 0
        for lab in (PROJECT_ROOT / "data" / "cv" / "blr_test" / "synth" / "labels").glob("*.txt"):
            gt = [list(map(float, x.split())) for x in lab.read_text().splitlines() if x.strip()]
            img = lab.parent.parent / "images" / (lab.stem + ".jpg")
            pr = m.predict(str(img), conf=CONF, imgsz=sz, verbose=False)[0]
            pb = [(int(b.cls), b.xywhn[0].tolist()) for b in pr.boxes]
            total += len(gt)
            found += sum(any(c == int(g[0]) and iou(xy, g[1:]) >= 0.3 for c, xy in pb) for g in gt)
        sc["synth_recall@0.25"] = round(found / max(1, total), 3)
        sc["synth_boxes"] = total
        res["scores"][name] = sc
        for i in range(0, len(test), 16):
            batch = test[i:i + 16]
            for p, pr in zip(batch, m.predict([str(PROJECT_ROOT / q["file"]) for q in batch], conf=CONF, imgsz=sz, verbose=False)):
                for b in pr.boxes:
                    xy = b.xywhn[0].tolist()
                    if not ag.in_road_view(xy, zones.get(p.get("sequence"))):
                        continue
                    res["boxes"].setdefault(p["id"], []).append(
                        {"model": name, "cls": pr.names[int(b.cls)], "conf": round(float(b.conf), 3), "xywhn": xy})
        print(name, sc)
    # pooled candidates: merge boxes of the same class from different models (IoU >= 0.3)
    cands = []
    for pid in res["photos"]:
        pool = []
        for b in res["boxes"].get(pid, []):
            for c in pool:
                if c["cls"] == b["cls"] and iou(c["xywhn"], b["xywhn"]) >= 0.3:
                    c["models"].add(b["model"])
                    break
            else:
                pool.append({"cls": b["cls"], "xywhn": b["xywhn"], "models": {b["model"]}})
        lab = verified.get(pid)
        if lab:  # human-verified hazards are candidates too (already judged real)
            for r_ in lab.read_text().splitlines():
                if r_.strip():
                    v = list(map(float, r_.split()))
                    hit = next((c for c in pool if c["cls"] == hz.CLASSES[int(v[0])] and iou(c["xywhn"], v[1:]) >= 0.3), None)
                    if hit:
                        hit["human"] = True
                    else:
                        pool.append({"cls": hz.CLASSES[int(v[0])], "xywhn": v[1:], "models": set(), "human": True})
        for k, c in enumerate(pool):
            c["id"] = f"{pid}:{k}"
            c["photo"] = pid
            c["models"] = sorted(c["models"])
            cands.append(c)
    res["candidates"] = cands
    # carry over earlier judgements (ids are positional, so match by photo, class and box)
    old_adj = json.loads(ADJ.read_text()) if ADJ.exists() else {}
    old = json.loads(PRED.read_text())["candidates"] if PRED.exists() else []
    carried = {}
    for c in cands:
        for o in old:
            if o["photo"] == c["photo"] and o["cls"] == c["cls"] and o["id"] in old_adj                     and iou(o["xywhn"], c["xywhn"]) >= 0.5:
                carried[c["id"]] = old_adj[o["id"]]
                break
    ADJ.write_text(json.dumps(carried, indent=1))
    PRED.write_text(json.dumps(res, indent=1))
    # adjudication sheets: one crop + context per candidate
    font = ImageFont.truetype("arial.ttf", 15)
    todo = [c for c in cands if not c.get("human") and c["id"] not in carried]
    W, H, cols = 400, 300, 5
    for s in range(0, len(todo), 30):
        chunk = todo[s:s + 30]
        rows = -(-len(chunk) // cols)
        sheet = Image.new("RGB", (W * cols, (H + 22) * rows), "white")
        dr = ImageDraw.Draw(sheet)
        for i, c in enumerate(chunk):
            im = Image.open(PROJECT_ROOT / photos[c["photo"]]["file"]).convert("RGB")
            iw, ih = im.size
            x, y, w, h = c["xywhn"]
            cx, cy = x * iw, y * ih
            half = max(w * iw, h * ih) * 1.8 + 40
            crop = im.crop((cx - half * 1.33, cy - half, cx + half * 1.33, cy + half)).resize((W, H))
            d = ImageDraw.Draw(crop)
            sx, sy = W / (half * 2.66), H / (half * 2)
            d.rectangle([(x * iw - w * iw / 2 - (cx - half * 1.33)) * sx, (y * ih - h * ih / 2 - (cy - half)) * sy,
                         (x * iw + w * iw / 2 - (cx - half * 1.33)) * sx, (y * ih + h * ih / 2 - (cy - half)) * sy],
                        outline="red", width=2)
            px, py = (i % cols) * W, (i // cols) * (H + 22)
            sheet.paste(crop, (px, py + 22))
            dr.text((px + 4, py + 3), f"{s + i + 1} {c['cls']} [{','.join(c['models'])}]", fill="black", font=font)
        sheet.save(PROJECT_ROOT / "results" / f"adjudicate_{s // 30 + 1}.jpg", quality=85)
    json.dump([c["id"] for c in todo], open(PROJECT_ROOT / "results" / "adjudicate_order.json", "w"))
    print(f"{len(test)} test photos; {len(cands)} pooled candidates; {len(carried)} judged before; "
          f"{len(todo)} to judge (results/adjudicate_*.jpg, order in adjudicate_order.json)")


def score():
    res = json.loads(PRED.read_text())
    adj = json.loads(ADJ.read_text())
    real = {c["id"] for c in res["candidates"] if c.get("human") or adj.get(c["id"]) is True}
    n_photos = len(res["photos"])
    out = {"test_photos": n_photos, "real_hazards_pooled": len(real), "models": {}}
    for name in res["models"]:
        mine = [c for c in res["candidates"] if name in c["models"]]
        tp = sum(c["id"] in real for c in mine)
        fp = len(mine) - tp
        fa_photos = len({c["photo"] for c in mine if c["id"] not in real})
        out["models"][name] = {**res["scores"][name], "real_found": tp, "real_total": len(real),
                               "recall_real": round(tp / max(1, len(real)), 3), "false_alarms": fp,
                               "precision_real": round(tp / max(1, len(mine)), 3),
                               "false_alarm_photos": f"{fa_photos}/{n_photos}"}
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("predict", "score"):
        print(__doc__)
        sys.exit(0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 2)
    if sys.argv[1] == "predict":
        predict(dict(a.split("=", 1) for a in sys.argv[2:]))
    else:
        score()
