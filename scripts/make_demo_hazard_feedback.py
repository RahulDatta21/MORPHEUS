"""Generate SYNTHETIC demo feedback for the safest route (Route 3) on the /models dashboard.

    .venv/Scripts/python scripts/make_demo_hazard_feedback.py            # ~100 events, 2026-11-25 .. 2026-12-16
    .venv/Scripts/python scripts/make_demo_hazard_feedback.py --remove   # delete the demo file

Writes data/hazards/demo/feedback.jsonl, every record flagged "synthetic": true. Nothing else reads
that file: the hazard layer, the safest route and detector retraining use data/hazards/
observations.jsonl, reviews.jsonl and data/uploads/ only, so the demo never reaches a route or a model.

Three kinds of event, the same as the real feedback loops of the web app:
  photo     someone uploads a road photo; the detector draws boxes (class, confidence); the person
            says which boxes are real and may name a hazard the detector missed
  review    someone works through the review queue (/review) and accepts or rejects detections on
            Mapillary photos, often with a reason
  repaired  someone photographs a mapped pothole that has been fixed (a clear-road photo)
Patterns: a burst of pothole reports after the rain at the start of December, hotspots several
people report (Uttarahalli, Banashankari 3rd Stage, Mahadevapura), the detector's known confusions
(manhole covers, shadows, puddles, painted crossings), higher confidence being right more often, a few
heavy reviewers and many one-off reporters, blank notes, late-night uploads and a photo with seven boxes.
"""
import argparse
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.road_network import PROJECT_ROOT, load_config  # noqa: E402

DEMO = PROJECT_ROOT / "data" / "hazards" / "demo" / "feedback.jsonl"
IST = timezone(timedelta(hours=5, minutes=30))
START, END = datetime(2026, 11, 25, tzinfo=IST), datetime(2026, 12, 16, tzinfo=IST)

# events per day from 25 Nov; heavy rain 30 Nov - 1 Dec -> pothole reports peak 1-3 Dec
DAY_WEIGHT = [2, 1, 3, 5, 3, 4, 11, 13, 9, 6, 3, 2, 4, 2, 1, 5, 9, 6, 3, 2, 3, 3]

PEOPLE = [  # name, share, does photo reports, does reviews
    ("anonymous", 0.22, True, False), ("sid_blr", 0.12, True, True), ("deepa.n", 0.07, True, True),
    ("Naveen", 0.07, True, False), ("Kavya", 0.06, True, True), ("manju", 0.05, True, False),
    ("pradeep", 0.05, False, True), ("Lakshmi", 0.04, True, False), ("ananya.r", 0.04, True, False),
    ("Anil R", 0.04, True, True), ("suresh_k", 0.03, True, False), ("harsha", 0.03, True, False),
    ("ravi.t", 0.03, False, True), ("Meghana", 0.025, True, False), ("Joel", 0.02, True, False),
    ("tejas", 0.015, True, False), ("Farah", 0.01, True, False)]

AREAS = [  # where photos come from, with how often (hotspots first)
    ("Uttarahalli", 12.8820, 77.5490, 7), ("Banashankari 3rd Stage", 12.9450, 77.5340, 6),
    ("Mahadevapura", 12.9850, 77.6880, 5), ("Bellandur", 12.9260, 77.6760, 4), ("Marathahalli", 12.9560, 77.7010, 4),
    ("KR Puram", 13.0070, 77.6950, 3), ("Hennur", 13.0350, 77.6380, 3), ("Yelahanka", 13.1000, 77.5960, 2),
    ("Electronic City", 12.8450, 77.6600, 3), ("Bannerghatta Road", 12.8890, 77.5970, 3), ("Koramangala", 12.9350, 77.6240, 2),
    ("Jayanagar", 12.9250, 77.5840, 2), ("Rajajinagar", 12.9910, 77.5530, 1), ("Hebbal", 13.0358, 77.5970, 2),
    ("Kengeri", 12.9080, 77.4850, 1), ("Whitefield", 12.9690, 77.7500, 2), ("HSR Layout", 12.9137, 77.6423, 2)]

NOTES_POTHOLE = ["huge pothole after the rain, two-wheelers swerving into the next lane", "deep one, my scooter's rim got bent",
                 "water-filled, can't see how deep it is", "three potholes in a row near the bus stop", "", "",
                 "been here for weeks", "right at the turn, very dangerous at night", "auto drivers avoid this lane completely",
                 "pothole + loose gravel", "near the school gate"]
NOTES_BREAKER = ["speed breaker without paint, can't see it at night", "new hump, not on any map", "",
                 "two humps back to back", "very high, car scraped"]
NOTES_CRACK = ["long crack along the edge, road sinking", "", "surface breaking up after the rain"]
NOTES_CLEAR = ["nothing here, wrong box", "", "road is fine, it was a shadow"]
NOTES_REPAIRED = ["fixed! patched yesterday", "BBMP filled it last week", "resurfaced, smooth now",
                  "patched but already cracking again", "", "repaired after complaints"]
REJECT_REASONS = ["manhole cover, not a pothole", "shadow of a tree", "puddle on a flat road", "painted zebra crossing",
                  "kerb edge", "car bonnet in the frame", "speed breaker that is actually a divider", "blurry, can't tell",
                  "dark patch of new tar", "a parked vehicle's shadow"]
ACCEPT_NOTES = ["clear pothole near the divider", "obvious speed breaker", "pothole at the junction", "", "", "",
                "crack across the lane", "two potholes, both real"]


def when(day, rng):
    r = rng.random()
    h = (rng.uniform(7, 10.5) if r < 0.3 else rng.uniform(17, 21) if r < 0.65 else
         rng.uniform(11, 16.5) if r < 0.9 else rng.uniform(21.5, 25.8))
    if day >= END:
        h = rng.uniform(6.5, 12.5)
    return (day + timedelta(hours=h, seconds=int(rng.integers(60)))).astimezone(timezone.utc).isoformat(timespec="seconds")


def person(rng, role):
    ok = [p for p in PEOPLE if (p[2] if role == "photo" else p[3])]
    w = np.array([p[1] for p in ok])
    return ok[int(rng.choice(len(ok), p=w / w.sum()))][0]


def place(rng):
    w = np.array([a[3] for a in AREAS], float)
    name, lat, lon, _ = AREAS[int(rng.choice(len(AREAS), p=w / w.sum()))]
    d = rng.uniform(40, 650)                      # somewhere on a road around the area centre
    a = rng.uniform(0, 2 * math.pi)
    return name, lat + d * math.cos(a) / 111_000, lon + d * math.sin(a) / (111_000 * math.cos(math.radians(lat)))


def conf_box(cls, real, rng):
    """Detector confidence: real hazards tend to score higher than false alarms."""
    c = rng.beta(5, 3) if real else rng.beta(2.2, 3.5)
    if cls == "speed_breaker" and real:
        c = rng.beta(7, 2)
    return round(float(np.clip(0.25 + 0.7 * c, 0.25, 0.97)), 3)


def photo_event(day, rng, rain):
    name, lat, lon = place(rng)
    p_pot = 0.62 if rain else 0.42
    cls = str(rng.choice(["pothole", "speed_breaker", "crack"], p=[p_pot, 0.78 * (1 - p_pot), 0.22 * (1 - p_pot)]))
    boxes, missed = [], ""
    r = rng.random()
    if r < 0.1:                                   # detector saw nothing, the person says it's there
        missed = cls
    elif r < 0.17:                                # the road was clear, the detector imagined something
        boxes.append({"cls": "pothole", "conf": conf_box("pothole", False, rng), "verdict": "wrong"})
    else:
        n_real = 1 + int(rng.random() < 0.25) + int(rng.random() < 0.08)
        boxes += [{"cls": cls, "conf": conf_box(cls, True, rng), "verdict": "real"} for _ in range(n_real)]
        if rng.random() < 0.3:                    # an extra false box (manhole, shadow...)
            boxes.append({"cls": str(rng.choice(["pothole", "crack"])), "conf": conf_box("pothole", False, rng), "verdict": "wrong"})
        if rng.random() < 0.06:                   # a real hazard boxed but the person disagrees
            boxes[0]["verdict"] = "wrong"
    any_real = any(b["verdict"] == "real" for b in boxes) or bool(missed)
    note = str(rng.choice(NOTES_POTHOLE if cls == "pothole" else NOTES_BREAKER if cls == "speed_breaker" else NOTES_CRACK)) if any_real \
        else str(rng.choice(NOTES_CLEAR))
    return {"kind": "photo", "user": f"web:{person(rng, 'photo')}", "area": name, "lat": round(lat, 6), "lon": round(lon, 6),
            "boxes": boxes, "missed": missed, "note": note,
            "outcome": "on the map" if any_real else "clear road"}


def review_event(day, rng):
    n = int(rng.choice([2, 3, 4, 5, 6, 8, 10, 14], p=[.14, .2, .2, .14, .12, .1, .06, .04]))
    judged = []
    for _ in range(n):
        cls = str(rng.choice(["pothole", "speed_breaker", "crack"], p=[0.55, 0.3, 0.15]))
        real = rng.random() < (0.45 if cls == "pothole" else 0.3 if cls == "speed_breaker" else 0.5)
        b = {"cls": cls, "conf": conf_box(cls, real, rng), "verdict": "real" if real else "wrong"}
        if not real:
            b["reason"] = str(rng.choice(REJECT_REASONS, p=_reason_p()))
        judged.append(b)
    return {"kind": "review", "user": f"web:{person(rng, 'review')}", "boxes": judged,
            "note": str(rng.choice(ACCEPT_NOTES)) if rng.random() < 0.35 else ""}


def _reason_p():
    p = np.array([5, 3, 2.5, 2, 1.5, 1, 1, 1.2, 1, 0.8])   # manhole covers are the detector's known weakness
    return p / p.sum()


def repaired_event(day, rng):
    name, lat, lon = place(rng)
    return {"kind": "repaired", "user": f"web:{person(rng, 'photo')}", "area": name, "lat": round(lat, 6), "lon": round(lon, 6),
            "note": str(rng.choice(NOTES_REPAIRED)), "outcome": "older pothole fades"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--remove", action="store_true")
    a = ap.parse_args()
    if a.remove:
        DEMO.unlink(missing_ok=True)
        print(f"removed {DEMO.relative_to(PROJECT_ROOT)}")
        return
    load_config()
    rng = np.random.default_rng(a.seed)
    w = np.array(DAY_WEIGHT, float)
    counts = rng.multinomial(a.events, w / w.sum())
    out = []
    for i, c in enumerate(counts):
        day = START + timedelta(days=i)
        rain = 6 <= i <= 9                         # 1-4 Dec, after the rain
        for _ in range(c):
            r = rng.random()
            kind = "repaired" if (r < 0.09 and i > 9) else "review" if r < 0.37 else "photo"
            ev = (photo_event(day, rng, rain) if kind == "photo" else review_event(day, rng) if kind == "review"
                  else repaired_event(day, rng))
            ev["ts"] = when(day, rng)
            ev["synthetic"] = True
            out.append(ev)
    # outliers: one photo with seven boxes, one review marathon
    photos = [e for e in out if e["kind"] == "photo"]
    if photos:
        e = photos[len(photos) // 2]
        e["boxes"] = [{"cls": "pothole", "conf": conf_box("pothole", i < 4, rng), "verdict": "real" if i < 4 else "wrong"} for i in range(7)]
        e.update(note="whole stretch is broken, counted at least four", outcome="on the map", missed="")
    revs = [e for e in out if e["kind"] == "review"]
    if revs:
        revs[-3]["boxes"] = [{"cls": c, "conf": conf_box(c, v, rng), "verdict": "real" if v else "wrong",
                              **({} if v else {"reason": str(rng.choice(REJECT_REASONS, p=_reason_p()))})}
                             for c, v in zip(rng.choice(["pothole", "speed_breaker", "crack"], 31, p=[.5, .35, .15]), rng.random(31) < 0.4)]
        revs[-3]["note"] = "cleared the whole queue"
    out.sort(key=lambda e: e["ts"])
    DEMO.parent.mkdir(parents=True, exist_ok=True)
    DEMO.write_text("".join(json.dumps(e) + "\n" for e in out), encoding="utf-8")
    from collections import Counter
    kinds = Counter(e["kind"] for e in out)
    boxes = [b for e in out for b in e.get("boxes", [])]
    print(f"{len(out)} synthetic events -> {DEMO.relative_to(PROJECT_ROOT)}: {dict(kinds)}")
    print(f"{len(boxes)} detections judged, {sum(b['verdict'] == 'real' for b in boxes)} real")
    print("Display only: the hazard layer, safest route and retraining never read data/hazards/demo/.")


if __name__ == "__main__":
    main()
