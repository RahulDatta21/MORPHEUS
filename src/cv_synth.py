"""Synthetic Bengaluru road-hazard images (copy-paste augmentation) for Route 3.

The detector was trained on RDD2022 India dashcam photos; Bengaluru Mapillary photos come from other
cameras (motorcycles, phones, other dashcams), so it raises false alarms there and has very few
Bengaluru hazards to learn from. To close that gap we paste REAL pothole / crack patches (cut from
RDD2022 India *training* images, never from the test split) onto CLEAN Bengaluru road photos:

  * only inside the drivable road zone of that camera sequence (data/uploads/road_zones.json, set by
    eye once per sequence: above the bonnet / handlebars / windscreen reflection, below the horizon);
  * scaled for perspective (bigger nearer the camera);
  * brightness-matched to the surrounding asphalt and blended with Poisson (seamless) cloning;
  * labelled automatically with the pasted box.

Synthetic images are clearly named "synth__..." and are used for training and as a recall check on
held-out AREAS; they never replace real, human-verified Bengaluru photos.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CLASS_IDS = {"pothole": 0, "crack": 1}


@dataclass
class Patch:
    img: np.ndarray          # BGR crop with margin
    box: tuple               # (x1, y1, x2, y2) of the hazard inside the crop, pixels
    cls: int                 # 0 pothole, 1 crack
    src: str


def load_patches(base: Path, max_per_class: int = 1500, min_px: int = 24, margin: float = 0.15,
                 seed: int = 0) -> list[Patch]:
    """Hazard patches from the RDD2022 India part of the TRAIN split of data/cv/road_hazards."""
    rng = np.random.default_rng(seed)
    labs = sorted((base / "labels" / "train").glob("rdd2022_india__*.txt"))
    rng.shuffle(labs)
    out, count = [], {0: 0, 1: 0}
    for lab in labs:
        rows = [r.split() for r in lab.read_text().splitlines() if r.strip()]
        rows = [r for r in rows if int(r[0]) in (0, 1) and count[int(r[0])] < max_per_class]
        if not rows:
            continue
        img = cv2.imread(str(base / "images" / "train" / (lab.stem + ".jpg")))
        if img is None:
            continue
        H, W = img.shape[:2]
        for r in rows:
            c = int(r[0])
            xc, yc, w, h = (float(v) for v in r[1:5])
            bw, bh = w * W, h * H
            if bw < min_px or bh < min_px or bw > 0.6 * W or bh > 0.5 * H:
                continue
            mx, my = bw * margin, bh * margin
            x1, y1 = int(max(0, xc * W - bw / 2 - mx)), int(max(0, yc * H - bh / 2 - my))
            x2, y2 = int(min(W, xc * W + bw / 2 + mx)), int(min(H, yc * H + bh / 2 + my))
            crop = img[y1:y2, x1:x2].copy()
            bx1, by1 = xc * W - bw / 2 - x1, yc * H - bh / 2 - y1
            out.append(Patch(crop, (bx1, by1, bx1 + bw, by1 + bh), c, lab.stem))
            count[c] += 1
        if all(v >= max_per_class for v in count.values()):
            break
    return out


def load_zones(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def looks_like_road(img: np.ndarray, box: tuple) -> bool:
    """Asphalt test for the target spot: grey (low saturation), not too dark / bright, few edges
    (fences, railings, kerb stripes and vegetation have many)."""
    x1, y1, x2, y2 = (int(v) for v in box)
    reg = img[max(0, y1):y2, max(0, x1):x2]
    if reg.size == 0:
        return False
    hsv = cv2.cvtColor(reg, cv2.COLOR_BGR2HSV)
    sat, val = hsv[..., 1].mean(), hsv[..., 2].mean()
    edges = cv2.Canny(cv2.cvtColor(reg, cv2.COLOR_BGR2GRAY), 60, 160).mean() / 255
    green = (hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60)
    return sat < 55 and 45 < val < 215 and edges < 0.10 and green.mean() < 0.15


def paste(bg: np.ndarray, patch: Patch, zone: tuple, rng: np.random.Generator,
          taken: list | None = None, blocked: list | None = None) -> tuple[np.ndarray, tuple] | None:
    """Paste one patch into the zone (x1, y1, x2, y2 as fractions). Returns (image, yolo_row) or
    None if it doesn't fit. `taken` = boxes already used in this image (pixels), to avoid overlap."""
    H, W = bg.shape[:2]
    zx1, zy1, zx2, zy2 = zone[0] * W, zone[1] * H, zone[2] * W, zone[3] * H
    for _ in range(12):
        cy = rng.uniform(zy1, zy2)
        t = (cy - zy1) / max(1.0, zy2 - zy1)                      # 0 far .. 1 near
        target_w = W * (0.035 + 0.09 * t) * (1.6 if patch.cls == 1 else 1.0) * rng.uniform(0.8, 1.25)
        s = target_w / patch.img.shape[1]
        ph, pw = int(patch.img.shape[0] * s), int(patch.img.shape[1] * s)
        if pw < 12 or ph < 8 or ph > (zy2 - zy1) * 1.1 or pw > (zx2 - zx1):
            continue
        cx = rng.uniform(zx1 + pw / 2, zx2 - pw / 2)
        x1, y1 = int(cx - pw / 2), int(cy - ph / 2)
        if x1 < 1 or y1 < 1 or x1 + pw >= W - 1 or y1 + ph >= H - 1:
            continue
        box = (x1, y1, x1 + pw, y1 + ph)
        if any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
               for b in (taken or []) + (blocked or [])):
            continue  # overlaps another pasted hazard or a vehicle / person
        if not looks_like_road(bg, box):
            continue  # verge, fence, median, vegetation: not asphalt
        p = cv2.resize(patch.img, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32)
        region = bg[y1:y1 + ph, x1:x1 + pw].astype(np.float32)
        # brightness / colour cast towards the target asphalt (keep the hazard's own contrast)
        lab_p = cv2.cvtColor(p.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_r = cv2.cvtColor(region.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        for ch in range(3):
            lab_p[..., ch] += (lab_r[..., ch].mean() - lab_p[..., ch].mean()) * (0.7 if ch == 0 else 0.25)
        p = cv2.cvtColor(np.clip(lab_p, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
        # match sharpness: dashcam frames are softer than RDD crops
        p = cv2.GaussianBlur(p, (3, 3), 0.6)
        mask = np.zeros((ph, pw), np.float32)
        cv2.ellipse(mask, (pw // 2, ph // 2), (max(2, int(pw * 0.46)), max(2, int(ph * 0.44))), 0, 0, 360, 1.0, -1)
        k = max(3, (min(pw, ph) // 4) | 1)
        mask = cv2.GaussianBlur(mask, (k, k), 0)[..., None]
        out = bg.copy()
        out[y1:y1 + ph, x1:x1 + pw] = np.clip(region * (1 - mask) + p * mask, 0, 255).astype(np.uint8)
        bx1, by1, bx2, by2 = (v * s for v in patch.box)
        hx1, hy1, hx2, hy2 = x1 + bx1, y1 + by1, x1 + bx2, y1 + by2
        row = (patch.cls, (hx1 + hx2) / 2 / W, (hy1 + hy2) / 2 / H, (hx2 - hx1) / W, (hy2 - hy1) / H)
        if taken is not None:
            taken.append(box)
        return out, row
    return None


COCO_OBSTACLES = {0, 1, 2, 3, 5, 7, 9, 11, 15, 16, 19}  # person, bicycle, car, motorbike, bus, truck, ...


def obstacles(img: np.ndarray, coco_model) -> list:
    """Pixel boxes of people / vehicles / animals in the photo (COCO detector), padded 10 %."""
    if coco_model is None:
        return []
    r = coco_model.predict(img, conf=0.25, verbose=False)[0]
    out = []
    for b in r.boxes:
        if int(b.cls) in COCO_OBSTACLES:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            px, py = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
            out.append((x1 - px, y1 - py, x2 + px, y2 + py))
    return out


def synthesize(bg_path: Path, patches: list[Patch], zone, rng, n_hazards: int = 1,
               p_pothole: float = 0.65, coco_model=None) -> tuple[np.ndarray, list] | None:
    img = cv2.imread(str(bg_path))
    if img is None:
        return None
    blocked = obstacles(img, coco_model)
    rows, taken = [], []
    pots = [p for p in patches if p.cls == 0]
    cracks = [p for p in patches if p.cls == 1]
    for _ in range(n_hazards):
        pool = pots if (rng.random() < p_pothole or not cracks) else cracks
        res = paste(img, pool[int(rng.integers(len(pool)))], zone, rng, taken, blocked)
        if res:
            img, row = res
            rows.append(row)
    return (img, rows) if rows else None
