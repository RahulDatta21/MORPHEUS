"""Route 3 multi-agent pipeline: photos in -> hazards on the map -> detector retrained.

The agents are independent programs that coordinate through shared files (a "blackboard"),
so each can run on its own schedule and a crash in one does not lose the others' work:

    CollectorAgent   pulls street-level photos from Mapillary for an area (needs a token)
    IngestAgent      takes user photos from data/uploads/inbox/, reads GPS + time from EXIF
                     (or a <photo>.json sidecar), files them under data/uploads/images/
    DetectorAgent    runs the champion YOLO model; confident boxes become hazard observations,
                     uncertain ones go to the review queue, photos with nothing become "clear"
    ReviewAgent      the HUMAN in the loop: a person accepts or rejects each box. Accepted boxes
                     become training labels (data/uploads/labels/) and verified observations;
                     rejected ones are removed from the map. Full hand-made label files can be
                     dropped in data/uploads/labels_manual/ (LabelImg/CVAT YOLO format)
    MapperAgent      snaps all observations (+ OSM speed breakers) to roads and writes the
                     per-road hazard layer used by the safest-route planner
    TrainerAgent     when enough verified photos have arrived, fine-tunes a challenger model on
                     base data + Bengaluru photos and PROMOTES it only if it is at least as good
                     on a fixed Bengaluru hold-out set and not worse on the base test set
                     (champion / challenger). Every version is kept in models/cv/registry.json

State files (data/uploads/manifest.jsonl, data/hazards/*.jsonl) are append-only JSON lines.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import hazards as hz
from src.road_network import PROJECT_ROOT

IMG_EXT = {".jpg", ".jpeg", ".png"}


def _rel(p: Path) -> str:
    """Path relative to the project when inside it (portable records), else absolute."""
    try:
        return str(Path(p).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(Path(p).resolve())


# --------------------------------------------------------------------------- shared state
class Blackboard:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        sc = cfg["safety"]
        self.up = PROJECT_ROOT / sc["uploads_dir"]
        for sub in ("inbox", "images", "annotated", "labels", "labels_manual", "needs_location"):
            (self.up / sub).mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.up / "manifest.jsonl"
        self.detections_path = self.up / "detections.jsonl"
        self.hazards_dir = PROJECT_ROOT / sc["hazards_dir"]
        self.hazards_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = PROJECT_ROOT / sc["model"]
        self.registry_path = PROJECT_ROOT / sc["registry"]

    # manifest: latest record per photo id wins
    def photos(self) -> dict[str, dict]:
        out = {}
        if self.manifest_path.exists():
            for line in self.manifest_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    out[r["id"]] = {**out.get(r["id"], {}), **r}
        return out

    def update_photo(self, rec: dict) -> None:
        with open(self.manifest_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def detections(self) -> dict[str, dict]:
        out = {}
        if self.detections_path.exists():
            for line in self.detections_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    out[r["image_id"]] = r
        return out

    def registry(self) -> dict:
        if self.registry_path.exists():
            return json.loads(self.registry_path.read_text())
        return {"champion": _rel(self.model_path), "versions": [
            {"version": 1, "path": _rel(self.model_path),
             "created": hz.now_iso(), "note": "base model: RDD2022 India + speed-breaker set",
             "trained_on_uploads": 0}]}

    def save_registry(self, reg: dict) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(reg, indent=2))


# --------------------------------------------------------------------------- EXIF
def _dms(v, ref) -> float:
    d, m, s = (float(x) for x in v)
    val = d + m / 60 + s / 3600
    return -val if ref in ("S", "W") else val


def exif_location(path: Path) -> tuple[float | None, float | None, str | None]:
    """(lat, lon, taken-at ISO) from a photo's EXIF, Nones when missing."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            gps = ex.get_ifd(0x8825)
            sub = ex.get_ifd(0x8769)
    except Exception:
        return None, None, None
    lat = lon = None
    if gps and 2 in gps and 4 in gps:
        try:
            lat, lon = _dms(gps[2], gps.get(1, "N")), _dms(gps[4], gps.get(3, "E"))
        except Exception:
            lat = lon = None
    ts = sub.get(36867) or ex.get(306)
    if ts:
        try:
            ts = datetime.strptime(str(ts), "%Y:%m:%d %H:%M:%S").replace(
                tzinfo=timezone.utc).isoformat(timespec="seconds")
        except ValueError:
            ts = None
    return lat, lon, ts


def map_threshold(sc: dict, cls: str) -> float:
    """Confidence a detection needs to go on the map without review: safety.map_conf, or a
    per-class override in safety.map_conf_class (camera speed breakers are mostly false alarms
    and OSM already maps them, so they need more confidence)."""
    return float((sc.get("map_conf_class") or {}).get(cls, sc["map_conf"]))


def in_road_view(xywhn, zone, below: float = 0.08) -> bool:
    """False for a box whose centre lies more than `below` (fraction of the height) under the
    camera sequence's road zone: that is the bonnet / handlebars / windscreen-reflection area,
    where every false alarm of the retrained models v2 and v3 sat. No zone known (a user's own
    photo) -> keep everything. An optional 5th zone value is an explicit cut-off line (used for
    handlebar cameras, whose instrument cluster starts right under the road)."""
    if not zone:
        return True
    return xywhn[1] <= (zone[4] if len(zone) > 4 else zone[3] + below)


# --------------------------------------------------------------------------- agents
class IngestAgent:
    name = "ingest"

    def __init__(self, bb: Blackboard):
        self.bb = bb

    def add(self, src: Path, lat=None, lon=None, ts=None, user="anonymous",
            source="cv_upload", move=False) -> dict | None:
        """File one photo. GPS from arguments, else sidecar json, else EXIF."""
        side = src.with_suffix(src.suffix + ".json")
        meta = json.loads(side.read_text()) if side.exists() else {}
        e_lat, e_lon, e_ts = exif_location(src)
        lat = lat if lat is not None else meta.get("lat", e_lat)
        lon = lon if lon is not None else meta.get("lon", e_lon)
        ts = ts or meta.get("ts") or e_ts or hz.now_iso()
        source = meta.get("source", source)
        if lat is None or lon is None:
            dest = self.bb.up / "needs_location" / src.name
            (shutil.move if move else shutil.copy2)(src, dest)
            print(f"  [ingest] {src.name}: no GPS in EXIF and no --lat/--lon -> needs_location/")
            return None
        h = hashlib.sha1(src.read_bytes()).hexdigest()[:12]
        if h in self.bb.photos():
            print(f"  [ingest] {src.name}: already ingested as {h}")
            if move:
                src.unlink()
            return None
        dest = self.bb.up / "images" / f"{h}{src.suffix.lower()}"
        (shutil.move if move else shutil.copy2)(src, dest)
        if move and side.exists():
            side.unlink()
        rec = {"id": h, "file": _rel(dest), "lat": float(lat),
               "lon": float(lon), "ts": ts, "user": meta.get("user", user), "source": source,
               "status": "new", "original_name": src.name, **{k: v for k, v in meta.items()
                                                              if k in ("mapillary_id", "heading", "sequence")}}
        self.bb.update_photo(rec)
        print(f"  [ingest] {src.name} -> {h} at ({float(lat):.5f}, {float(lon):.5f}), {ts}")
        return rec

    def run(self) -> int:
        n = 0
        for p in sorted((self.bb.up / "inbox").iterdir()):
            if p.suffix.lower() in IMG_EXT:
                n += self.add(p, move=True) is not None
        return n


class DetectorAgent:
    name = "detect"

    def __init__(self, bb: Blackboard):
        self.bb = bb
        self._model = None
        zp = bb.up / "road_zones.json"
        self.zones = json.loads(zp.read_text()) if zp.exists() else {}

    @property
    def model(self):
        if self._model is None:
            from ultralytics import YOLO
            champ = PROJECT_ROOT / self.bb.registry()["champion"]
            self._model = YOLO(str(champ))
        return self._model

    def detect(self, photo: dict) -> dict:
        sc = self.bb.cfg["safety"]
        img = PROJECT_ROOT / photo["file"]
        r = self.model.predict(str(img), conf=sc["review_min"], verbose=False)[0]
        names = r.names
        boxes = []
        for b in r.boxes:
            boxes.append({"cls": names[int(b.cls)], "conf": round(float(b.conf), 4),
                          "xyxy": [round(float(x), 1) for x in b.xyxy[0].tolist()],
                          "xywhn": [round(float(x), 6) for x in b.xywhn[0].tolist()]})
        zone = self.zones.get(photo.get("sequence"))
        dropped = [b for b in boxes if not in_road_view(b["xywhn"], zone)]
        boxes = [b for b in boxes if in_road_view(b["xywhn"], zone)]
        r.save(filename=str(self.bb.up / "annotated" / f"{photo['id']}.jpg"))
        obs, queued = [], 0
        source = photo.get("source", "cv_upload")
        for i, b in enumerate(boxes):
            if b["cls"] not in hz.CLASSES:
                continue
            if b["conf"] >= map_threshold(sc, b["cls"]) and source not in sc.get("review_required_sources", []):
                o = hz.make_obs(photo["lat"], photo["lon"], b["cls"], b["conf"], source,
                                ts=photo["ts"], image=photo["id"], box=i)
                b["obs_id"] = o["id"]
                obs.append(o)
            else:
                b["queued"] = True
                queued += 1
        if not obs and not queued:
            obs.append(hz.make_obs(photo["lat"], photo["lon"], None, 1.0, source, kind="clear",
                                   ts=photo["ts"], image=photo["id"]))
        hz.append_observations(self.bb.cfg, obs)
        rec = {"image_id": photo["id"], "ts": hz.now_iso(), "model": self.bb.registry()["champion"],
               "boxes": boxes, "queued": queued, "dropped_ego_view": len(dropped)}
        with open(self.bb.detections_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        self.bb.update_photo({"id": photo["id"], "status": "detected" if not queued else "review"})
        return rec

    def run(self) -> int:
        todo = [p for p in self.bb.photos().values() if p["status"] == "new"]
        for p in todo:
            rec = self.detect(p)
            found = ", ".join(f"{b['cls']} {b['conf']:.2f}" for b in rec["boxes"]) or "nothing"
            print(f"  [detect] {p['id']}: {found}" + (f" ({rec['queued']} to review)" if rec["queued"] else ""))
        return len(todo)


class ReviewAgent:
    """Human-in-the-loop verification. decide(photo_id, accept=[...], reject=[...]) is the API;
    interactive() asks on the console."""
    name = "review"

    def __init__(self, bb: Blackboard):
        self.bb = bb

    def pending(self) -> list[dict]:
        ph = self.bb.photos()
        return [d for k, d in self.bb.detections().items()
                if ph.get(k, {}).get("status") in ("review", "detected") and d["boxes"]
                and not ph[k].get("reviewed")]

    def decide(self, photo_id: str, accept: list[int], reject: list[int], user="anonymous",
               missed: str = "") -> dict:
        det = self.bb.detections()[photo_id]
        photo = self.bb.photos()[photo_id]
        n_b = len(det["boxes"])
        if any(i < 0 or i >= n_b for i in list(accept) + list(reject)):
            raise ValueError(f"box numbers must be 0..{n_b - 1}")
        if missed and missed not in hz.CLASSES:
            raise ValueError(f"missed must be one of {hz.CLASSES} or ''")
        labels, new_obs = [], []
        cls_index = {c: i for i, c in enumerate(hz.CLASSES)}
        for i, b in enumerate(det["boxes"]):
            if b["cls"] not in cls_index:
                continue
            if i in accept:
                labels.append(f"{cls_index[b['cls']]} " + " ".join(f"{x:.6f}" for x in b["xywhn"]))
                if b.get("obs_id"):
                    hz.record_review(self.bb.cfg, b["obs_id"], True, user)
                else:  # was only queued: now it is a verified hazard
                    new_obs.append(hz.make_obs(photo["lat"], photo["lon"], b["cls"], 1.0,
                                               photo.get("source", "cv_upload"), ts=photo["ts"],
                                               image=photo_id, box=i, verified=True))
            elif i in reject and b.get("obs_id"):
                hz.record_review(self.bb.cfg, b["obs_id"], False, user)
        if not accept and not missed:  # every box was wrong: the road looked clear
            new_obs.append(hz.make_obs(photo["lat"], photo["lon"], None, 1.0,
                                       photo.get("source", "cv_upload"), kind="clear",
                                       ts=photo["ts"], image=photo_id, verified=True))
        hz.append_observations(self.bb.cfg, new_obs)
        # a photo whose boxes are all judged becomes a training example; a missed hazard
        # without a box can't be used for training until someone draws it (labels_manual/)
        trainable = not missed
        if trainable:
            (self.bb.up / "labels" / f"{photo_id}.txt").write_text("\n".join(labels) + ("\n" if labels else ""))
        self.bb.update_photo({"id": photo_id, "status": "reviewed", "reviewed": True,
                              "reviewer": user, "trainable": trainable, "missed": missed})
        return {"accepted": len(accept), "rejected": len(reject), "trainable": trainable}

    @staticmethod
    def parse_boxes(ans: str, n_boxes: int) -> list[int]:
        """'0 2' / '0,2' / '' -> box numbers. Raises ValueError for anything that is not a box."""
        toks = ans.replace(",", " ").split()
        if any(not t.isdigit() for t in toks):
            raise ValueError("type box numbers like 0 or 0 2, Enter for none, s to skip, q to quit")
        idx = sorted({int(t) for t in toks})
        bad = [i for i in idx if i >= n_boxes]
        if bad:
            raise ValueError(f"this photo only has box{'es' if n_boxes > 1 else ''} "
                             f"{', '.join(str(i) for i in range(n_boxes))}; {bad} don't exist")
        return idx

    @staticmethod
    def parse_missed(ans: str) -> str:
        """'' / 'n' / 'no' -> ''; a class name (or its first letters) -> that class."""
        a = ans.strip().lower().replace(" ", "_")
        if a in ("", "n", "no", "none", "-"):
            return ""
        hits = [c for c in hz.CLASSES if c.startswith(a)]
        if len(hits) != 1:
            raise ValueError(f"answer Enter/n for none, or one of: {', '.join(hz.CLASSES)}")
        return hits[0]

    def confirm_clear(self, photo_ids: list[str], user: str = "anonymous") -> int:
        """A person confirms photos in which the detector found NOTHING really show a clear road.
        Each becomes a verified negative training example (empty label file), which teaches the
        model what is not a hazard (kerbs, lane arrows, shadows)."""
        ph = self.bb.photos()
        n = 0
        for pid in photo_ids:
            p = ph.get(pid)
            if not p or p["status"] != "detected" or p.get("reviewed"):
                continue
            (self.bb.up / "labels" / f"{pid}.txt").write_text("")
            self.bb.update_photo({"id": pid, "status": "reviewed", "reviewed": True,
                                  "reviewer": user, "trainable": True, "confirmed_clear": True})
            n += 1
        return n

    def review_image(self, det: dict) -> Path:
        """The photo with every box drawn and NUMBERED like the prompt: [0] pothole 0.41."""
        from PIL import Image, ImageDraw
        photo = self.bb.photos()[det["image_id"]]
        im = Image.open(PROJECT_ROOT / photo["file"]).convert("RGB")
        dr = ImageDraw.Draw(im)
        colours = {"pothole": (220, 38, 38), "crack": (245, 158, 11), "speed_breaker": (124, 58, 237)}
        w = max(2, im.width // 300)
        for i, bx in enumerate(det["boxes"]):
            x1, y1, x2, y2 = bx["xyxy"]
            c = colours.get(bx["cls"], (0, 0, 0))
            dr.rectangle([x1, y1, x2, y2], outline=c, width=w)
            label = f"[{i}] {bx['cls']} {bx['conf']:.2f}"
            ty = max(0, y1 - 14 * w // 2 - 4)
            dr.rectangle([x1, ty, x1 + 7 * len(label) * w // 2 + 6, ty + 14 * w // 2 + 4], fill=c)
            dr.text((x1 + 3, ty + 2), label, fill=(255, 255, 255))
        out = self.bb.up / "review" / f"{det['image_id']}.jpg"
        out.parent.mkdir(exist_ok=True)
        im.save(out, quality=90)
        return out

    def interactive(self, user="anonymous", open_images: bool = True) -> int:
        n = 0
        todo = self.pending()
        artefacts = camera_artefacts(self.bb.photos(), self.bb.detections())
        print(f"{len(todo)} photo(s) to review. For each: look at the numbered boxes in the image, "
              "then type which boxes are REAL hazards.")
        for k, det in enumerate(todo, 1):
            pid = det["image_id"]
            img = self.review_image(det)
            print()
            print(f"({k}/{len(todo)}) photo {pid}: {img}")
            if open_images and hasattr(os, "startfile"):
                try:
                    os.startfile(img)  # opens in the Windows photo viewer
                except OSError:
                    pass
            for i, b in enumerate(det["boxes"]):
                warn = (f"   <- same spot in {artefacts[(pid, i)]} photos from this camera: "
                        "probably a windscreen mark, not a hazard") if (pid, i) in artefacts else ""
                print(f"  [{i}] {b['cls']:14s} confidence {b['conf']:.2f}{warn}")
            while True:
                if len(det["boxes"]) == 1:
                    q = "  is box [0] real? type 0 = yes, Enter = no (false alarm), s = skip, q = quit: "
                else:
                    q = (f"  which boxes are real? e.g. 0 or 0 {len(det['boxes']) - 1}; "
                         "Enter = none are real, s = skip, q = quit: ")
                ans = input(q).strip().lower()
                if ans in ("q", "s"):
                    break
                try:
                    acc = self.parse_boxes(ans, len(det["boxes"]))
                    break
                except ValueError as e:
                    print(f"  ! {e}")
            if ans == "q":
                break
            if ans == "s":
                continue
            while True:
                try:
                    missed = self.parse_missed(input(
                        "  is there a pothole / crack / speed breaker WITHOUT a box? "
                        "Enter or n = no, else its name: "))
                    break
                except ValueError as e:
                    print(f"  ! {e}")
            rej = [i for i in range(len(det["boxes"])) if i not in acc]
            out = self.decide(pid, acc, rej, user, missed)
            msg = f"  saved: {out['accepted']} real, {out['rejected']} false alarm(s)"
            if missed:
                msg += (f"; missed {missed} noted. To use this photo for training, draw its boxes "
                        f"in data/uploads/labels_manual/{pid}.txt (YOLO format)")
            print(msg)
            n += 1
        return n


class MapperAgent:
    name = "map"

    def __init__(self, bb: Blackboard, G=None, index=None):
        self.bb, self.G, self.index = bb, G, index

    def run(self, refresh_osm: bool = False) -> dict:
        from src.city_graph import load_city_graph
        if self.G is None:
            self.G = load_city_graph(self.bb.cfg)
        if self.index is None:
            self.index = hz.EdgeIndex(self.G)
        try:
            hz.osm_speed_breakers(self.bb.cfg, refresh=refresh_osm)
        except Exception as e:  # Overpass down: keep going with what we have
            print(f"  [map] OSM speed breakers not refreshed: {e}")
        obs = hz.load_observations(self.bb.cfg)
        clusters = hz.attach_hazards(self.G, self.bb.cfg, obs, self.index)
        rows = [(u, v, *(d[f"hz_{c}"] for c in hz.CLASSES), d["hz_seen"], d["surface_flag"])
                for u, v, d in self.G.edges(data=True)
                if d["hz_seen"] or d["surface_flag"] or any(d[f"hz_{c}"] for c in hz.CLASSES)]
        layer = pd.DataFrame(rows, columns=["u", "v", *[f"hz_{c}" for c in hz.CLASSES], "hz_seen",
                                            "surface_flag"])
        layer.to_csv(self.bb.hazards_dir / "edge_hazards.csv.gz", index=False)
        clusters.assign(u=[k[0] for k in clusters.key], v=[k[1] for k in clusters.key]).drop(
            columns="key").to_csv(self.bb.hazards_dir / "hazard_points.csv", index=False)
        total_km = sum(d["length"] for _, _, d in self.G.edges(data=True)) / 1000
        summary = {"updated": hz.now_iso(), "observations": len(obs),
                   "hazards": clusters.groupby("cls").weight.agg(["count", "sum"]).round(1)
                   .to_dict("index") if len(clusters) else {},
                   "roads_with_photos": int((layer.hz_seen > 0).sum()),
                   "unpaved_km": round(sum(d["length"] for _, _, d in self.G.edges(data=True)
                                           if d["surface_flag"] == "unpaved") / 1000, 1),
                   "poor_surface_km": round(sum(d["length"] for _, _, d in self.G.edges(data=True)
                                                if d["surface_flag"] == "poor") / 1000, 1),
                   "network_km_directed": round(total_km, 1)}
        (self.bb.hazards_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"  [map] {len(obs)} observations -> {len(clusters)} distinct hazards; "
              f"{summary['roads_with_photos']} road segments photographed")
        return summary


class TrainerAgent:
    name = "train"

    def __init__(self, bb: Blackboard):
        self.bb = bb
        self.base = PROJECT_ROOT / "data" / "cv" / "road_hazards"

    @staticmethod
    def is_holdout(photo_id: str) -> bool:
        """Fixed 20 % of Bengaluru photos are never trained on (stable: hash of the id)."""
        return int(hashlib.sha1(photo_id.encode()).hexdigest(), 16) % 5 == 0

    def verified(self) -> list[tuple[str, Path, Path]]:
        out = []
        for d in ("labels_manual", "labels"):  # hand-made labels win
            for lab in (self.bb.up / d).glob("*.txt"):
                pid = lab.stem
                if pid in {o[0] for o in out}:
                    continue
                img = next((self.bb.up / "images").glob(pid + ".*"), None)
                if img:
                    out.append((pid, img, lab))
        return out

    def _write_sets(self, ver, v: int):
        """Training set = base train folder + a NEW folder with only the Bengaluru photos (YOLO
        accepts a list of folders), so the ~3,400 base images are never copied. Each version gets
        fresh folders (no deleting files OneDrive may be syncing)."""
        root = self.bb.up.parent / "training_sets" / f"v{v}"
        self.plus, self.holdout = root / "blr_train", root / "blr_holdout"
        for d in (self.plus, self.holdout):
            for kind in ("images", "labels"):
                (d / kind / "all").mkdir(parents=True, exist_ok=True)
        n_tr = n_ho = 0
        for pid, img, lab in ver:
            if self.is_holdout(pid):
                shutil.copy2(img, self.holdout / "images" / "all" / f"blr__{img.name}")
                shutil.copy2(lab, self.holdout / "labels" / "all" / f"blr__{pid}.txt")
                n_ho += 1
            else:  # oversample Bengaluru photos x3 so a few dozen matter against ~3,400 base
                for r in range(3):
                    shutil.copy2(img, self.plus / "images" / "all" / f"blr{r}__{img.name}")
                    shutil.copy2(lab, self.plus / "labels" / "all" / f"blr{r}__{pid}.txt")
                n_tr += 1
        names = dict(enumerate(hz.CLASSES))
        import yaml
        base = self.base.resolve()
        (root / "train.yaml").write_text(yaml.safe_dump({
            "path": str(base), "names": names, "val": str(base / "images" / "val"),
            "train": [str(base / "images" / "train"), str(self.plus.resolve() / "images" / "all")]}))
        (root / "holdout.yaml").write_text(yaml.safe_dump({
            "path": str(self.holdout.resolve()), "train": "images/all", "val": "images/all",
            "test": "images/all", "names": names}))
        return n_tr, n_ho, root

    @staticmethod
    def _map50(weights: Path, data: Path, split: str) -> float:
        from ultralytics import YOLO
        r = YOLO(str(weights)).val(data=str(data), split=split, batch=16, plots=False,
                                   verbose=False, project=str(PROJECT_ROOT / "runs" / "cv"),
                                   name="agent_eval", exist_ok=True)
        return float(r.box.map50)

    def run(self, force: bool = False) -> dict:
        sc = self.bb.cfg["safety"]
        reg = self.bb.registry()
        ver = self.verified()
        last = reg["versions"][-1].get("trained_on_uploads", 0)
        new = len(ver) - last
        if new < sc["retrain_min_new"] and not force:
            msg = f"{new} new verified photos (< {sc['retrain_min_new']}): no retrain yet"
            print(f"  [train] {msg}")
            return {"retrained": False, "reason": msg}
        v = reg["versions"][-1]["version"] + 1
        n_tr, n_ho, sets = self._write_sets(ver, v)
        print(f"  [train] fine-tuning on base + {n_tr} Bengaluru photos (x3); {n_ho} held out")
        from ultralytics import YOLO
        champ = PROJECT_ROOT / reg["champion"]
        m = YOLO(str(champ))
        m.train(data=str(sets / "train.yaml"), epochs=sc["retrain_epochs"], imgsz=640, batch=16,
                lr0=0.002, warmup_epochs=0, workers=4, seed=42, plots=False,
                project=str(PROJECT_ROOT / "runs" / "cv"), name=f"agent_v{v}", exist_ok=True)
        chal = self.bb.registry_path.parent / f"road_hazards_v{v}.pt"  # beside the registry
        shutil.copy2(m.trainer.best, chal)
        base_yaml = self.base / "data.yaml"
        res = {"challenger_base": self._map50(chal, base_yaml, "test"),
               "champion_base": self._map50(champ, base_yaml, "test")}
        # A Bengaluru hold-out with almost no hazards can't show that a model is better: with one
        # hazard box, v2 scored a perfect 1.0 while it had learned a windscreen spot as a pothole.
        ho_boxes = sum(len([x for x in f.read_text().splitlines() if x.strip()])
                       for f in (sets / "blr_holdout" / "labels" / "all").glob("*.txt"))
        res["holdout_hazard_boxes"] = ho_boxes
        need = sc.get("promote_min_holdout_boxes", 10)
        if ho_boxes >= need:
            res["challenger_blr"] = self._map50(chal, sets / "holdout.yaml", "test")
            res["champion_blr"] = self._map50(champ, sets / "holdout.yaml", "test")
            better_blr = res["challenger_blr"] >= res["champion_blr"]
        else:
            better_blr = False
            res["note"] = (f"Bengaluru hold-out has {ho_boxes} hazard box(es) (< {need}): not enough "
                           "evidence to promote automatically; kept as a candidate. Check its "
                           "detections and promote by hand (hazard_agents.py promote --version N)")
        ok_base = res["challenger_base"] >= res["champion_base"] - sc["promote_max_base_drop"]
        promoted = bool(better_blr and ok_base)
        reg["versions"].append({"version": v, "path": _rel(chal),
                                "created": hz.now_iso(), "trained_on_uploads": len(ver),
                                "bengaluru_train": n_tr, "bengaluru_holdout": n_ho,
                                "metrics_map50": {k: round(x, 4) for k, x in res.items()
                                                  if isinstance(x, float)},
                                "holdout_hazard_boxes": res["holdout_hazard_boxes"],
                                "note": res.get("note", ""),
                                "promoted": promoted})
        if promoted:
            reg["champion"] = _rel(chal)
        self.bb.save_registry(reg)
        print(f"  [train] v{v}: {res} -> {'PROMOTED' if promoted else 'kept old champion'}")
        return {"retrained": True, "version": v, "promoted": promoted, **res}


TOKEN_FILE = PROJECT_ROOT / ".secrets" / "mapillary_token.txt"


def mapillary_token() -> str | None:
    """Client token from MAPILLARY_TOKEN, else from .secrets/mapillary_token.txt (never printed)."""
    tok = os.environ.get("MAPILLARY_TOKEN")
    if not tok and TOKEN_FILE.exists():
        tok = TOKEN_FILE.read_text(encoding="utf-8-sig").strip()
    return tok or None


def metres(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance in metres."""
    import math as _m
    p1, p2 = _m.radians(lat1), _m.radians(lat2)
    h = _m.sin((p2 - p1) / 2) ** 2 + _m.cos(p1) * _m.cos(p2) * _m.sin(_m.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6_371_009.0 * _m.asin(min(1.0, _m.sqrt(h)))


def tiles(bbox, step: float = 0.05):
    """Split (west, south, east, north) into tiles of at most step x step degrees
    (Mapillary rejects image searches over large boxes)."""
    w, s, e, n = bbox
    out = []
    x = w
    while x < e - 1e-12:
        y = s
        while y < n - 1e-12:
            out.append((x, y, min(x + step, e), min(y + step, n)))
            y += step
        x += step
    return out


def camera_artefacts(photos: dict, detections: dict, tol: float = 0.02, min_photos: int = 3,
                     min_apart_m: float = 50.0) -> dict:
    """{(image_id, box index): n} for boxes that sit at the SAME place in the frame (centre within
    `tol` of the image size) in at least `min_photos` photos of one camera sequence taken at least
    `min_apart_m` apart. A real pothole can't follow the camera; a windscreen smudge, reflection
    or dashboard mount does."""
    by_seq: dict = {}
    for pid, d in detections.items():
        p = photos.get(pid, {})
        for i, b in enumerate(d.get("boxes", [])):
            by_seq.setdefault((p.get("sequence"), b["cls"]), []).append((pid, i, b["xywhn"][:2], p))
    out = {}
    for (seq, _), items in by_seq.items():
        if seq is None:
            continue
        for pid, i, (x, y), p in items:
            same = {q for q, _, (x2, y2), p2 in items
                    if abs(x - x2) <= tol and abs(y - y2) <= tol
                    and (q == pid or metres(p["lat"], p["lon"], p2["lat"], p2["lon"]) >= min_apart_m)}
            if len(same) >= min_photos:
                out[(pid, i)] = len(same)
    return out


def promote(bb: "Blackboard", version: int, user: str = "anonymous") -> dict:
    """A person promotes a retrained model after checking its detections themselves."""
    reg = bb.registry()
    v = next((x for x in reg["versions"] if x["version"] == version), None)
    if v is None:
        raise ValueError(f"no version {version} in the registry")
    reg["champion"] = v["path"]
    v["promoted"] = True
    v["promoted_by"] = user
    v.pop("demoted", None)
    bb.save_registry(reg)
    return v


class CollectorAgent:
    """Fetch Mapillary street photos for an area into the inbox (with sidecar GPS).

    Needs a free Mapillary CLIENT token ("MLY|..."), from https://www.mapillary.com/dashboard/developers,
    in the MAPILLARY_TOKEN environment variable or in .secrets/mapillary_token.txt.
    Photos are CC BY-SA 4.0: credit "Mapillary contributors" wherever you show them."""
    name = "collect"
    API = "https://graph.mapillary.com/images"

    def __init__(self, bb: Blackboard):
        self.bb = bb

    def _search(self, token, bbox, limit, since=None):
        import urllib.error
        import urllib.parse
        import urllib.request
        q = urllib.parse.urlencode({"fields": "id,captured_at,geometry,thumb_1024_url,compass_angle,computed_compass_angle,is_pano,sequence",
                                    "bbox": ",".join(f"{v:.6f}" for v in bbox), "limit": limit,
                                    **({"start_captured_at": f"{since}T00:00:00Z"} if since else {})})
        req = urllib.request.Request(f"{self.API}?{q}", headers={"Authorization": f"OAuth {token}"})
        for attempt in range(3):   # Mapillary is sometimes slow (timeouts) or busy (HTTP 5xx)
            try:
                return json.loads(urllib.request.urlopen(req, timeout=60).read()).get("data", [])
            except urllib.error.HTTPError as e:
                if e.code in (401, 403):
                    sys.exit("Mapillary refused the token (HTTP %d). Check that you copied the CLIENT "
                             "TOKEN (starts with MLY|), not the client secret." % e.code)
                err = f"HTTP {e.code}"
                if e.code < 500:
                    break
            except (OSError, TimeoutError, ValueError) as e:
                err = type(e).__name__
            time.sleep(2 * (attempt + 1))
        print(f"  [collect] tile {tuple(round(v, 3) for v in bbox)}: {err}, skipped")
        return []

    def run(self, bbox: tuple[float, float, float, float] | None, limit: int = 50,
            min_spacing_m: float = 25.0, since: str | None = "2025-01-01",
            tile_list: list | None = None, near=None) -> int:
        """Up to `limit` photos spread over the box, at least `min_spacing_m` apart, newest first,
        taken on or after `since` (old photos show roads that may have been repaired).
        tile_list: search these ~1 km tiles instead of tiling `bbox` (e.g. the tiles a route
        crosses); near(lat, lon) -> bool keeps only photos close to something (e.g. a route)."""
        import urllib.request
        token = mapillary_token()
        if not token:
            sys.exit(f"no Mapillary token: put it in {TOKEN_FILE} (see docs/mapillary_setup.md)")
        have = {p.get("mapillary_id") for p in self.bb.photos().values()}
        ts_min = datetime.fromisoformat(since).replace(tzinfo=timezone.utc).timestamp() * 1000 if since else 0
        tl = tile_list if tile_list is not None else tiles(bbox, 0.01)  # ~1 km: <= 2,000 photos each
        cands = []
        for t in tl:
            cands += [it for it in self._search(token, t, 2000, since)
                      if not it.get("is_pano") and it.get("captured_at", 0) >= ts_min
                      and str(it["id"]) not in have
                      and (near is None or near(it["geometry"]["coordinates"][1],
                                                it["geometry"]["coordinates"][0]))]
        n_all = len(cands)
        cands = self.forward_facing(cands)
        print(f"  [collect] {len(cands)} of {n_all} candidate photos face along the road")
        selected = self.select(cands, limit, min_spacing_m)
        saved = 0
        for it in selected:
            lon, lat = it["geometry"]["coordinates"]
            dest = self.bb.up / "inbox" / f"mly_{it['id']}.jpg"
            req = urllib.request.Request(it["thumb_1024_url"],
                                         headers={"User-Agent": "route-planning-coursework/1.0"})
            data = None
            for attempt in range(2):
                try:
                    data = urllib.request.urlopen(req, timeout=60).read()
                    break
                except (OSError, TimeoutError) as e:  # one slow image must not stop the batch
                    err = e
                    time.sleep(2)
            if data is None:
                print(f"  [collect] skipped {it['id']}: {err}")
                continue
            dest.write_bytes(data)
            saved += 1
            ts = datetime.fromtimestamp(it["captured_at"] / 1000, timezone.utc).isoformat(timespec="seconds")
            Path(str(dest) + ".json").write_text(json.dumps({
                "lat": lat, "lon": lon, "ts": ts, "source": "cv_mapillary", "user": "mapillary",
                "mapillary_id": str(it["id"]), "sequence": it.get("sequence"),
                "heading": it.get("compass_angle")}))
            time.sleep(0.05)
        n_seq = len({it.get("sequence") for it in selected})
        print(f"  [collect] {saved} of {len(selected)} selected Mapillary photos from {n_seq} camera "
              f"sequence(s) -> inbox ({len(cands)} candidates in {len(tl)} tile(s))")
        return saved

    @staticmethod
    def forward_facing(cands: list[dict], max_diff: float = 35.0,
                       min_speed_ms: float = 4.0) -> list[dict]:
        """Keep photos whose camera points along the direction of travel (dashcam-like), where the
        road surface ahead is visible. Travel direction = bearing to the next (or from the
        previous) photo of the same sequence; camera direction = computed_compass_angle (or
        compass_angle). Side-facing shots of shop fronts are dropped, and so are photos taken
        slower than min_speed_ms (4 m/s ~ 15 km/h): people walking photograph the footpath, not
        the road surface."""
        import math as _m

        def bearing(a, b):
            (lo1, la1), (lo2, la2) = a["geometry"]["coordinates"], b["geometry"]["coordinates"]
            p1, p2, dl = _m.radians(la1), _m.radians(la2), _m.radians(lo2 - lo1)
            y = _m.sin(dl) * _m.cos(p2)
            x = _m.cos(p1) * _m.sin(p2) - _m.sin(p1) * _m.cos(p2) * _m.cos(dl)
            return (_m.degrees(_m.atan2(y, x)) + 360) % 360

        by_seq: dict = {}
        for it in cands:
            by_seq.setdefault(it.get("sequence"), []).append(it)
        out = []
        for seq, items in by_seq.items():
            if seq is None:
                continue
            items.sort(key=lambda it: it["captured_at"])
            for i, it in enumerate(items):
                cam = it.get("computed_compass_angle", it.get("compass_angle"))
                if cam is None:
                    continue
                nb = None
                for j in (i + 1, i - 1):  # neighbour 3-60 m away and < 60 s apart
                    if 0 <= j < len(items):
                        o = items[j]
                        (lo1, la1), (lo2, la2) = it["geometry"]["coordinates"], o["geometry"]["coordinates"]
                        if 3 <= metres(la1, lo1, la2, lo2) <= 60 and                                 abs(o["captured_at"] - it["captured_at"]) <= 60_000:
                            nb = (it, o) if j > i else (o, it)
                            break
                if nb is None:
                    continue
                diff = abs((cam - bearing(*nb) + 180) % 360 - 180)
                (lo1, la1), (lo2, la2) = nb[0]["geometry"]["coordinates"], nb[1]["geometry"]["coordinates"]
                dt = max(1e-3, abs(nb[1]["captured_at"] - nb[0]["captured_at"]) / 1000)
                speed = metres(la1, lo1, la2, lo2) / dt
                if diff <= max_diff and speed >= min_speed_ms:
                    out.append(it)
        return out

    @staticmethod
    def select(cands: list[dict], limit: int, min_spacing_m: float = 25.0,
               max_seq_share: float = 0.25) -> list[dict]:
        """Newest first, at least min_spacing_m apart, and no camera sequence more than
        max_seq_share of the photos (round-robin over sequences), so one rider's camera mount
        doesn't dominate. Falls back to fewer sequences when that is all there is."""
        by_seq: dict = {}
        for it in sorted(cands, key=lambda it: -it["captured_at"]):
            if it.get("thumb_1024_url"):
                by_seq.setdefault(it.get("sequence"), []).append(it)
        step = max(1, int(limit * max_seq_share))
        cap = step
        out, pts, used = [], [], {k: 0 for k in by_seq}
        active = {k: iter(v) for k, v in by_seq.items()}
        capped = {}
        while len(out) < limit:
            if not active:
                if not capped:
                    break                      # every candidate used
                cap += step                    # only capped sequences left: allow more of each
                active, capped = capped, {}
            for k in list(active):
                if used[k] >= cap:
                    capped[k] = active.pop(k)
                    continue
                for it in active[k]:
                    lon, lat = it["geometry"]["coordinates"]
                    if all(metres(lat, lon, *p) >= min_spacing_m for p in pts):
                        out.append(it)
                        pts.append((lat, lon))
                        used[k] += 1
                        break
                else:
                    del active[k]              # sequence exhausted
                if len(out) >= limit:
                    break
        return out


def place_bbox(name: str, radius_km: float = 1.5) -> tuple[float, float, float, float]:
    """(west, south, east, north) of a named area in Bengaluru Urban, via OSM Nominatim: the
    area's outline when OSM has one, else a box of +-radius_km around the place's point."""
    import math as _m
    import osmnx as ox
    q = f"{name}, Bengaluru Urban, Karnataka, India"
    try:
        w, s_, e, n = (float(v) for v in ox.geocode_to_gdf(q).total_bounds)
        lat, lon = (s_ + n) / 2, (w + e) / 2
    except (TypeError, ValueError):
        lat, lon = ox.geocode(q)
        w = s_ = e = n = None
    dlat = radius_km / 111.32
    dlon = dlat / _m.cos(_m.radians(lat))
    if w is None or (e - w) < 2 * dlon * 0.66 or (n - s_) < 2 * dlat * 0.66:
        return lon - dlon, lat - dlat, lon + dlon, lat + dlat  # point, or a too-small outline
    return w, s_, e, n


def run_pipeline(cfg: dict, train: bool = True, G=None, index=None) -> dict:
    """One pass of the agents in order. Each step only reads the blackboard, so any step can also
    run alone (scripts/hazard_agents.py <agent>)."""
    bb = Blackboard(cfg)
    out = {"ingested": IngestAgent(bb).run(), "detected": DetectorAgent(bb).run()}
    out["map"] = MapperAgent(bb, G, index).run()
    if train:
        out["train"] = TrainerAgent(bb).run()
    return out
