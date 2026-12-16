"""Merge the downloaded road-hazard datasets into one YOLO dataset.

    python scripts/prepare_cv_dataset.py

Input  data/raw/cv/rdd2022_india/India.zip      (Pascal VOC boxes)
       data/raw/cv/speed_breaker_hf/dataset1.zip (YOLO boxes)
Output data/cv/road_hazards/{images,labels}/{train,val,test}/ and data.yaml

Classes: 0 pothole, 1 crack, 2 speed_breaker.
RDD2022: D40 -> pothole; D00, D10, D20 -> crack; other codes dropped. Only RDD's train split has
labels, so its test split is not used. Images are split 75/10/15 per source (seeded) by GROUP
(same video, or a block of 25 consecutive frame numbers), so near-identical frames never sit in
both train and test, and every
split has both sources. Up to 10 % background images (no hazards) are kept.
"""
from __future__ import annotations

import json
import random
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "cv"
OUT = ROOT / "data" / "cv" / "road_hazards"
CLASSES = ["pothole", "crack", "speed_breaker"]
RDD_MAP = {"D40": 0, "D00": 1, "D10": 1, "D20": 1}
SPLIT = (0.75, 0.10, 0.15)
SEED = 42
BLOCK = 25  # consecutive frame numbers treated as one drive
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def safe_extract(zip_path: Path, dest: Path) -> Path:
    """Extract, refusing absolute paths and '..' (zip-slip). Skips if already extracted."""
    done = dest / ".extracted"
    if done.exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            p = PurePosixPath(m.filename.replace("\\", "/"))
            if p.is_absolute() or ".." in p.parts:
                raise ValueError(f"unsafe path in {zip_path.name}: {m.filename}")
        z.extractall(dest)
    done.write_text("ok")
    return dest


def rdd_items(root: Path) -> list[tuple[Path, list[tuple]]]:
    """(image, [(cls, xc, yc, w, h), ...]) from RDD2022 India train VOC XMLs."""
    xml_dir = next(root.rglob("annotations/xmls"))
    img_dir = xml_dir.parent.parent / "images"
    items, dropped = [], Counter()
    for x in sorted(xml_dir.glob("*.xml")):
        img = img_dir / (x.stem + ".jpg")
        if not img.exists():
            continue
        r = ET.parse(x).getroot()
        W = float(r.findtext("size/width") or 0)
        H = float(r.findtext("size/height") or 0)
        if W <= 0 or H <= 0:
            continue
        boxes = []
        for o in r.iter("object"):
            name = (o.findtext("name") or "").strip()
            if name not in RDD_MAP:
                dropped[name] += 1
                continue
            b = o.find("bndbox")
            x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            x1, x2 = max(0, min(x1, x2)), min(W, max(x1, x2))
            y1, y2 = max(0, min(y1, y2)), min(H, max(y1, y2))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            boxes.append((RDD_MAP[name], (x1 + x2) / 2 / W, (y1 + y2) / 2 / H,
                          (x2 - x1) / W, (y2 - y1) / H))
        items.append((img, boxes))
    if dropped:
        print(f"  RDD codes dropped: {dict(dropped)}")
    return items


def speed_items(root: Path) -> list[tuple[Path, list[tuple]]]:
    """(image, boxes) from the YOLO-format speed-breaker set; every class -> speed_breaker."""
    yml = next(root.rglob("data.yaml"), None)
    if yml:
        print(f"  speed set classes: {yaml.safe_load(yml.read_text(encoding='utf-8')).get('names')}")
    items = []
    for img in sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT):
        parts = list(img.parts)
        if "images" not in parts:
            continue
        i = len(parts) - 1 - parts[::-1].index("images")
        lab = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
        boxes = []
        if lab.exists():
            for line in lab.read_text().split("\n"):
                v = line.split()
                if len(v) >= 5:
                    xc, yc, w, h = map(float, v[1:5])
                    if w > 0 and h > 0:
                        boxes.append((2, xc, yc, w, h))
        items.append((img, boxes))
    return items


def group_key(stem: str) -> str:
    """Images that are frames of the same drive must share a split, or the test score measures
    recognising a scene already seen in training. Group by video id (VID<timestamp>) when there
    is one, else by blocks of BLOCK consecutive frame numbers (Image00150..00174, India_000100..)."""
    m = re.search(r"VID\d+", stem)
    if m:
        return m.group(0)
    nums = re.findall(r"\d+", stem.split(".rf.")[0])
    if not nums:
        return stem
    prefix = re.sub(r"\d+", "#", stem.split(".rf.")[0])
    return f"{prefix}:{int(nums[-1]) // BLOCK}"


def _rmtree(path: Path, tries: int = 10) -> None:
    """Empty `path` (files first, then folders). Folders that Windows / OneDrive keep locked
    are left in place empty, which is harmless because the output is rebuilt into them."""
    if not path.exists():
        return
    for f in sorted((q for q in path.rglob("*") if q.is_file()), reverse=True):
        for i in range(tries):
            try:
                f.unlink()
                break
            except PermissionError:
                time.sleep(1 + i)
        else:
            sys.exit(f"could not delete {f}; close any program using it and run again")
    for d in sorted((q for q in path.rglob("*") if q.is_dir()), key=lambda q: -len(q.parts)):
        try:
            d.rmdir()
        except OSError:
            pass


def split(items, rng):
    """75/10/15 split of whole groups (see group_key), sized by image count."""
    groups: dict[str, list] = {}
    for it in items:
        groups.setdefault(group_key(it[0].stem), []).append(it)
    keys = sorted(groups)
    rng.shuffle(keys)
    n, out, acc = len(items), {"train": [], "val": [], "test": []}, 0
    for k in keys:
        sp = ("train" if acc < SPLIT[0] * n else
              "val" if acc < (SPLIT[0] + SPLIT[1]) * n else "test")
        out[sp].extend(groups[k])
        acc += len(groups[k])
    return out


def main() -> None:
    rdd_zip = RAW / "rdd2022_india" / "India.zip"
    sp_zip = RAW / "speed_breaker_hf" / "dataset1.zip"
    for z in (rdd_zip, sp_zip):
        if not z.exists():
            sys.exit(f"missing {z.relative_to(ROOT)}: run scripts/download_cv_datasets.py")
    print("extracting ...")
    rdd_root = safe_extract(rdd_zip, RAW / "rdd2022_india" / "extracted")
    sp_root = safe_extract(sp_zip, RAW / "speed_breaker_hf" / "extracted")

    rng = random.Random(SEED)
    sources = {"rdd2022_india": rdd_items(rdd_root), "speed_breaker_hf": speed_items(sp_root)}
    _rmtree(OUT)
    stats = {}
    for src, items in sources.items():
        pos = [it for it in items if it[1]]
        neg = [it for it in items if not it[1]]
        keep_neg = rng.sample(neg, min(len(neg), len(pos) // 9))  # <= 10 % background
        print(f"  {src}: {len(items)} images, {len(pos)} with hazards, "
              f"{len(neg)} background ({len(keep_neg)} kept)")
        for sp, its in split(pos + keep_neg, rng).items():
            (OUT / "images" / sp).mkdir(parents=True, exist_ok=True)
            (OUT / "labels" / sp).mkdir(parents=True, exist_ok=True)
            c = stats.setdefault(sp, {"images": 0, **{k: 0 for k in CLASSES}})
            for img, boxes in its:
                name = f"{src}__{img.stem}{img.suffix.lower()}"
                shutil.copy2(img, OUT / "images" / sp / name)
                (OUT / "labels" / sp / name).with_suffix(".txt").write_text(
                    "".join(f"{k} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for k, x, y, w, h in boxes))
                c["images"] += 1
                for k, *_ in boxes:
                    c[CLASSES[k]] += 1
    (OUT / "data.yaml").write_text(yaml.safe_dump({
        "path": str(OUT), "train": "images/train", "val": "images/val", "test": "images/test",
        "names": dict(enumerate(CLASSES))}, sort_keys=False))
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print("\nsplit   images  " + "  ".join(f"{c:>13s}" for c in CLASSES) + "   (boxes)")
    for sp, c in stats.items():
        print(f"{sp:6s} {c['images']:7d}  " + "  ".join(f"{c[k]:13d}" for k in CLASSES))
    print(f"\n-> {(OUT / 'data.yaml').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
