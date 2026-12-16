"""Generate SYNTHETIC demo feedback for the /models dashboard (route choices and road reports).

    .venv/Scripts/python scripts/make_demo_feedback.py            # ~100 records, 2026-11-25 .. 2026-12-16
    .venv/Scripts/python scripts/make_demo_feedback.py --remove   # delete the demo files

Every record is flagged "synthetic": true and written to data/feedback/demo/, NOT to the files the
models learn from (data/feedback/route_preferences.jsonl, edge_flags.jsonl). The greenest route,
"Fit weights", the bandit and green_feedback.py therefore never see this data; only the dashboard
shows it, marked as demo.

The records are built from the real road graph and the real air-quality estimates, so they look
like what the app would record:
  * route choices: real shortest and greenest routes for real trips; whether the person takes the
    greener route depends on its detour and air gain, on that person's taste (some always hurry,
    some always pick clean air) and on noise, plus a few contrarian picks;
  * road reports: real roads, more often polluted reports on busy, high-AQI roads and greener
    reports beside parks; hotspots several people report (Silk Board, a market, a lake), a few
    contradicting reports, optional portable-monitor readings with some wild outliers;
  * timing: a launch spike, quiet days, a day with no feedback at all, commute-hour peaks and a few
    late-night entries; a few heavy users and many one-off ones.
"""
import argparse
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import feedback as fb  # noqa: E402
from src.green import greenest, prepare_graph, route_features  # noqa: E402
from src.road_network import PROJECT_ROOT, load_config, load_graph, snap_to_node  # noqa: E402
from src.routes import shortest  # noqa: E402

DEMO_DIR = PROJECT_ROOT / "data" / "feedback" / "demo"
IST = timezone(timedelta(hours=5, minutes=30))
START, END = datetime(2026, 11, 25, tzinfo=IST), datetime(2026, 12, 16, tzinfo=IST)

# people: (name, share of activity, taste for clean air 0..1, makes choices, makes reports)
PEOPLE = [("anonymous", 0.24, 0.55, True, True), ("ananya.r", 0.10, 0.85, True, True),
          ("karthik", 0.08, 0.25, True, False), ("Meghana", 0.06, 0.7, True, True),
          ("sid_blr", 0.06, 0.4, True, True), ("Faiz", 0.05, 0.15, True, False),
          ("deepa.n", 0.05, 0.9, False, True), ("vivek k", 0.04, 0.5, True, True),
          ("Tejas", 0.04, 0.35, True, False), ("Shruthi", 0.035, 0.75, True, True),
          ("arpitha", 0.03, 0.6, True, False), ("Naveen", 0.03, 0.3, False, True),
          ("priyanka_s", 0.025, 0.8, True, True), ("Joel", 0.02, 0.45, True, False),
          ("harsha", 0.02, 0.2, True, True), ("Lakshmi", 0.015, 0.65, False, True),
          ("mohit", 0.01, 0.5, True, False), ("zoya", 0.01, 0.95, True, True)]

# events per day (index 0 = 25 Nov). 28 Nov: link shared with the class; 3 Dec: server down
DAY_WEIGHT = [2, 3, 4, 13, 7, 3, 4, 5, 3, 0, 2, 4, 6, 3, 2, 8, 9, 4, 3, 5, 6, 4]

HOTSPOTS = [  # (lat, lon, label, share of votes for that label, how many reports)
    (12.9172, 77.6228, "polluted", 0.95, 6),   # Silk Board junction
    (12.9640, 77.5770, "polluted", 0.9, 4),    # KR Market
    (12.9763, 77.5929, "green", 0.95, 4),      # Cubbon Park
    (12.9507, 77.5848, "green", 0.9, 3),       # Lalbagh
    (13.0358, 77.5970, "polluted", 0.85, 3),   # Hebbal flyover
    (12.9784, 77.6408, "green", 0.5, 3),       # Indiranagar: people disagree
]

COMMENTS_GREEN = ["quieter road, took it", "worth the extra few minutes", "trees on both sides, nice",
                  "less traffic than the main road actually", "kids in the car so picked cleaner air",
                  "fine, only 2 min more", "nicer drive, avoided the flyover dust",
                  "took it but the lane was narrow and bumpy", "greener but signal at the end was slow"]
COMMENTS_SHORT = ["was late for office", "greenest adds too much for a small gain", "detour not worth it",
                  "rain, wanted the shortest", "greener route goes past a school at pickup time",
                  "the 'green' route has a long red light", "honestly the difference looked tiny",
                  "two wheeler, I just go straight", "already know this road"]
NOTES_POLLUTED = ["construction dust from metro work, can't breathe", "garbage burning every evening",
                  "trucks idling outside the market", "full traffic jam, exhaust everywhere",
                  "smell from the drain is terrible", "dust from the road widening work",
                  "buses lined up at the stop, black smoke", "bahala dust today", "smoke from a fire near the lake",
                  "map says ~80, feels way worse", "", "", "very polluted", "jam at signal for 20 mins"]
NOTES_GREEN = ["tree cover both sides, cool even at noon", "quiet lane, mostly two-wheelers", "lake breeze, felt clean",
               "park on the left, lots of shade", "morning walkers here, air is fresh", "", "",
               "children's park", "much better than the main road", "green but potholes!",
               "not sure, map says 80 but feels fine"]


def ts_utc(day: datetime, rng) -> str:
    r = rng.random()   # commute peaks, midday, a few late nights
    if r < 0.32:
        h = rng.uniform(7.5, 10.5)
    elif r < 0.68:
        h = rng.uniform(17.0, 20.75)
    elif r < 0.9:
        h = rng.uniform(11.0, 16.5)
    else:
        h = rng.uniform(21.5, 25.5)
    if day >= END:                                # today: only this morning so far
        h = rng.uniform(6.4, 12.6)
    t = day + timedelta(hours=h, seconds=int(rng.integers(0, 60)))
    return t.astimezone(timezone.utc).isoformat(timespec="seconds")


def pick_person(rng, want: str):
    ok = [p for p in PEOPLE if (p[3] if want == "choice" else p[4])]
    w = np.array([p[1] for p in ok])
    return ok[int(rng.choice(len(ok), p=w / w.sum()))]


def make_choices(G, cfg, places, days, rng, n):
    names = list(places)
    commutes = {}          # a person often repeats the same trip
    out = []
    while len(out) < n:
        person = pick_person(rng, "choice")
        name = person[0]
        if name in commutes and rng.random() < 0.55:
            a, b = commutes[name]
            if rng.random() < 0.4:
                a, b = b, a                       # the trip home
        else:
            a, b = rng.choice(names, 2, replace=False)
            commutes.setdefault(name, (a, b))
        s, _ = snap_to_node(G, *places[a])
        t, _ = snap_to_node(G, *places[b])
        rs, rg = shortest(G, s, t), greenest(G, s, t)
        if not rs.found or rs.path == rg.path:
            continue                              # the app only asks when the routes differ
        fs, fg = route_features(G, rs), route_features(G, rg)
        extra = fg["dist_km"] / fs["dist_km"] - 1
        gain = fs["mean_aqi"] - fg["mean_aqi"]
        taste = person[2]
        # habit favours the familiar shortest route; detour hurts more for people in a hurry
        u = 0.1 - 38 * extra * (1.25 - taste) + 0.22 * gain * (0.3 + taste) + rng.normal(0, 1.0)
        took_green = rng.random() < 1 / (1 + math.exp(-u))
        if rng.random() < 0.06:
            took_green = not took_green           # contrarian picks happen
        ctx = {"from": a, "to": b, "strength": str(rng.choice(["balanced", "balanced", "balanced", "low", "strong"])),
               "graph": "central", "when": "annual mean", "weights_used": G.graph["green_weights"],
               "a": "shortest", "b": "greenest"}
        if rng.random() < 0.38:
            ctx["comment"] = str(rng.choice(COMMENTS_GREEN if took_green else COMMENTS_SHORT))
        out.append({"ts": ts_utc(days[len(out) % len(days)], rng), "user": f"web:{name}",
                    "chosen": "b" if took_green else "a",
                    "a": {k: fs[k] for k in fb.PHI}, "b": {k: fg[k] for k in fb.PHI}, "context": ctx,
                    "synthetic": True})
    return out


def edge_near(G, lat, lon):
    n, _ = snap_to_node(G, lat, lon)
    nbrs = list(G.successors(n))
    return (n, nbrs[0]) if nbrs else None


def make_reports(G, days, rng, n):
    from pyproj import Transformer
    tr = Transformer.from_crs(G.graph["crs"], "EPSG:4326", always_xy=True)
    edges = [(u, v, d) for u, v, d in G.edges(data=True) if math.isfinite(d.get("aqi_pred", math.nan))]
    major = {"primary", "secondary", "trunk", "primary_link", "trunk_link", "tertiary"}

    def hw(d):
        h = d.get("highway")
        return h if isinstance(h, str) else (h[0] if h else "")
    aqi = np.array([d["aqi_pred"] for _, _, d in edges])
    green = np.array([d.get("green_local", 0) for _, _, d in edges])
    busy = np.array([hw(d) in major for _, _, d in edges], dtype=float)
    w_pol = np.exp((aqi - aqi.mean()) / 8) * (0.3 + busy)
    w_grn = np.exp(green * 5) * (0.5 + (1 - busy))

    def record(u, v, label, day):
        d = G[u][v]
        lon, lat = tr.transform((G.nodes[u]["x"] + G.nodes[v]["x"]) / 2, (G.nodes[u]["y"] + G.nodes[v]["y"]) / 2)
        person = pick_person(rng, "report")
        rec = {"ts": ts_utc(day, rng), "user": f"web:{person[0]}", "u": int(u), "v": int(v), "label": label,
               "note": str(rng.choice(NOTES_GREEN if label == "green" else NOTES_POLLUTED)),
               "lat": float(lat), "lon": float(lon), "model_aqi": round(float(d["aqi_pred"]), 1), "synthetic": True}
        if rng.random() < 0.5:                    # about half carry a portable-monitor reading
            m = d["aqi_pred"]
            ratio = rng.lognormal(math.log(1.35), 0.28) if label == "polluted" else rng.lognormal(math.log(0.72), 0.3)
            rec["aqi"] = float(round(min(999, max(4, m * ratio))))
        return rec

    out = []
    for lat, lon, label, share, k in HOTSPOTS:
        e = edge_near(G, lat, lon)
        if e is None:
            continue
        for _ in range(k):
            lab = label if rng.random() < share else ("green" if label == "polluted" else "polluted")
            out.append(record(*e, lab, days[int(rng.integers(len(days)))]))
    while len(out) < n:
        label = "polluted" if rng.random() < 0.56 else "green"
        w = w_pol if label == "polluted" else w_grn
        i = int(rng.choice(len(edges), p=w / w.sum()))
        out.append(record(edges[i][0], edges[i][1], label, days[int(rng.integers(len(days)))]))
    # outliers: a garbage-fire spike, a broken cheap sensor, a reading that contradicts its label
    with_reading = [r for r in out if "aqi" in r]
    if len(with_reading) >= 3:
        with_reading[0].update(label="polluted", aqi=412.0, note="garbage fire right next to the road, thick smoke")
        with_reading[1].update(aqi=6.0, note="my sensor might be off")
        g = next((r for r in with_reading[2:] if r["label"] == "green"), None)
        if g:
            g.update(aqi=round(g["model_aqi"] * 1.6), note="looks green but the reading was high, odd")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--choices", type=int, default=56)
    ap.add_argument("--reports", type=int, default=44)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--remove", action="store_true", help="delete the demo files and stop")
    a = ap.parse_args()
    if a.remove:
        for f in DEMO_DIR.glob("*.jsonl"):
            f.unlink()
            print(f"removed {f.relative_to(PROJECT_ROOT)}")
        return
    rng = np.random.default_rng(a.seed)
    cfg = load_config()
    G = load_graph(cfg)
    prepare_graph(G, cfg, weights=fb.current_weights(cfg)[0])
    areas = json.loads((PROJECT_ROOT / "data/uploads/area_centres.json").read_text())
    places = {}
    for p in cfg["od_pairs"].values():
        for end in ("origin", "destination"):
            places[p[end]["name"]] = (p[end]["lat"], p[end]["lon"])
    for name, (lat, lon) in areas.items():
        if 12.90 <= lat <= 13.04 and 77.52 <= lon <= 77.67:     # inside the central graph
            places[name] = (lat, lon)
    # one calendar day per event, drawn with the day weights (some days busy, one empty)
    total = a.choices + a.reports
    w = np.array(DAY_WEIGHT, float)
    counts = rng.multinomial(total, w / w.sum())
    day_list = [START + timedelta(days=i) for i, c in enumerate(counts) for _ in range(c)]
    rng.shuffle(day_list)
    choices = make_choices(G, cfg, places, day_list[:a.choices], rng, a.choices)
    reports = make_reports(G, day_list[a.choices:], rng, a.reports)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    for name, recs in (("route_preferences.jsonl", choices), ("edge_flags.jsonl", reports)):
        recs.sort(key=lambda r: r["ts"])
        (DEMO_DIR / name).write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        print(f"{len(recs)} synthetic records -> {(DEMO_DIR / name).relative_to(PROJECT_ROOT)}")
    took = sum(r["chosen"] == "b" for r in choices)
    ex = [100 * (r["b"]["dist_km"] / r["a"]["dist_km"] - 1) for r in choices]
    print(f"greener detour: median {np.median(ex):.1f}%, max {max(ex):.1f}%")
    for lo, hi in ((-99, 1), (1, 3), (3, 6), (6, 999)):
        g = [r for r, e in zip(choices, ex) if lo <= e < hi]
        print(f"  detour {lo}..{hi}%: {len(g)} trips, {sum(r['chosen'] == 'b' for r in g)} took the greenest")
    pol = sum(r["label"] == "polluted" for r in reports)
    print(f"choices: {took} greenest / {len(choices) - took} shortest; reports: {pol} polluted / "
          f"{len(reports) - pol} greener, {sum('aqi' in r for r in reports)} with a reading")
    print("These files are for display only: the models read data/feedback/*.jsonl, not demo/.")


if __name__ == "__main__":
    main()
