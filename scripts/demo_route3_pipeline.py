"""DEMO of the whole Route 3 loop on the real Bengaluru Urban graph, in a sandbox.

    python scripts/demo_route3_pipeline.py [--photos 4]

There are no geotagged, labelled Bengaluru road photos yet, so this demo PLACES held-out test
photos (from data/cv/road_hazards/images/test, never used in training) at points along the
shortest route from Lalbagh to Koramangala, as if a user had uploaded them there. Then the
real agents run:
    IngestAgent -> DetectorAgent (the trained YOLO model) -> ReviewAgent -> MapperAgent
The reviewer is SIMULATED: it accepts a box when it overlaps (IoU >= 0.3) a ground-truth box of
the same class in the photo's label file, which is what a careful human would do.
Finally the safest route is planned before and after the uploads.

Everything is written under results/demo_route3/; the real data/hazards and data/uploads are
not touched. The hazard locations are SYNTHETIC; only the pipeline is real.
"""
import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import hazard_agents as ag  # noqa: E402
from src import hazards as hz  # noqa: E402
from src.city_graph import load_city_graph  # noqa: E402
from src.road_network import PROJECT_ROOT, load_config, snap_to_node  # noqa: E402
from src.routes import shortest  # noqa: E402
from src.visualization import compare_map  # noqa: E402

ORIGIN = ("Lalbagh West Gate", 12.9507, 77.5848)
DEST = ("Koramangala (Forum)", 12.9345, 77.6113)
TEST = PROJECT_ROOT / "data" / "cv" / "road_hazards"


def iou(a, b):
    """a, b: (xc, yc, w, h) normalised."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def pick_photos(n):
    """Held-out test photos with several ground-truth potholes, most visible first."""
    out = []
    for lab in sorted((TEST / "labels" / "test").glob("rdd2022_india__*.txt")):
        rows = [r.split() for r in lab.read_text().splitlines() if r.strip()]
        pot = [r for r in rows if r[0] == "0"]
        if pot:
            area = sum(float(r[3]) * float(r[4]) for r in pot)
            out.append((len(pot), area, lab))
    out.sort(key=lambda x: (-x[0], -x[1]))
    return [lab for _, _, lab in out[:n]]


def table(G, ranked, title):
    print(f"\n{title}")
    for x in ranked:
        print(f"  #{x['rank']} {x['name']:14s} {x['dist_km']:5.2f} km  potholes {x['pothole']:4.1f}  "
              f"cracks {x['crack']:4.1f}  speed breakers {x['speed_breaker']:4.1f}  "
              f"unpaved {x['unpaved_km']:.2f} km")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", type=int, default=4)
    ap.add_argument("--try-retrain", action="store_true",
                    help="also force one 1-epoch retrain + champion/challenger check (sandbox)")
    a = ap.parse_args()
    real = load_config()
    cfg = copy.deepcopy(real)
    demo = PROJECT_ROOT / "results" / "demo_route3"
    if demo.exists():
        shutil.rmtree(demo, ignore_errors=True)
    cfg["safety"]["hazards_dir"] = str(demo / "hazards")
    cfg["safety"]["uploads_dir"] = str(demo / "uploads")
    cfg["safety"]["registry"] = str(demo / "models" / "registry.json")  # sandbox model registry
    (demo / "hazards").mkdir(parents=True, exist_ok=True)
    osm = PROJECT_ROOT / real["safety"]["hazards_dir"] / "osm_traffic_calming.json"
    if osm.exists():  # same OSM speed breakers as the real layer
        shutil.copy2(osm, demo / "hazards" / osm.name)

    print("loading the Bengaluru Urban graph ...")
    G = load_city_graph(cfg)
    index = hz.EdgeIndex(G)
    bb = ag.Blackboard(cfg)
    ag.MapperAgent(bb, G, index).run()
    s, _ = snap_to_node(G, ORIGIN[1], ORIGIN[2])
    t, _ = snap_to_node(G, DEST[1], DEST[2])
    before = hz.rank_routes(G, hz.candidate_routes(G, s, t), None)
    table(G, before, f"BEFORE uploads: {ORIGIN[0]} -> {DEST[0]}")

    # 1. a "user" uploads photos taken along the shortest route
    sp = shortest(G, s, t)
    labs = pick_photos(a.photos)
    for k, lab in enumerate(labs):
        u, v = sp.edges[int(len(sp.edges) * (0.25 + 0.5 * k / max(1, len(labs) - 1)))]
        lat = (G.nodes[u]["lat"] + G.nodes[v]["lat"]) / 2
        lon = (G.nodes[u]["lon"] + G.nodes[v]["lon"]) / 2
        img = TEST / "images" / "test" / (lab.stem + ".jpg")
        dst = bb.up / "inbox" / img.name
        shutil.copy2(img, dst)
        dst.with_suffix(".jpg.json").write_text(json.dumps({"lat": lat, "lon": lon, "user": "demo", "ts": hz.now_iso()}))
    print(f"\nuploading {len(labs)} photos along the shortest route (SYNTHETIC locations)")
    ag.IngestAgent(bb).run()
    ag.DetectorAgent(bb).run()

    # 2. simulated human review against the ground-truth labels
    ph = bb.photos()
    rv = ag.ReviewAgent(bb)
    for det in rv.pending():
        orig = ph[det["image_id"]]["original_name"]
        gt = [list(map(float, r.split())) for r in
              (TEST / "labels" / "test" / Path(orig).with_suffix(".txt").name).read_text().splitlines() if r.strip()]
        acc = [i for i, b in enumerate(det["boxes"])
               if any(int(g[0]) == hz.CLASSES.index(b["cls"]) and iou(b["xywhn"], g[1:]) >= 0.3 for g in gt)]
        rej = [i for i in range(len(det["boxes"])) if i not in acc]
        missed = "" if len(acc) >= len(gt) else "pothole"
        out = rv.decide(det["image_id"], acc, rej, user="simulated_reviewer", missed=missed)
        if missed:  # the reviewer then draws the missing boxes (as in LabelImg/CVAT)
            gt_file = TEST / "labels" / "test" / Path(orig).with_suffix(".txt").name
            (bb.up / "labels_manual" / f"{det['image_id']}.txt").write_text(gt_file.read_text())
            out["trainable"] = True
        print(f"  [review] {det['image_id']}: {len(acc)} box(es) confirmed, {len(rej)} rejected, "
              f"{len(gt)} in ground truth -> trainable={out['trainable']}")

    tr = ag.TrainerAgent(bb)
    print(f"  verified photos ready for retraining: {len(tr.verified())} "
          f"(retrain starts at {cfg['safety']['retrain_min_new']}); {tr.run()['reason']}")

    # 3. map + route again
    ag.MapperAgent(bb, G, index).run()
    clusters = hz.attach_hazards(G, cfg, hz.load_observations(cfg), index)
    after = hz.rank_routes(G, hz.candidate_routes(G, s, t), clusters)
    table(G, after, "AFTER uploads")
    best = after[0]
    print(f"\nsafest now: {best['name']} ({best['dist_km']:.2f} km, {best['pothole']:.1f} potholes); "
          f"shortest meets {next(x for x in after if 'shortest' in x['name'])['pothole']:.1f} potholes")

    markers = [(r.lat, r.lon, hz.COLOURS[r.cls], f"{r.cls} p={r.weight:.2f} ({r.sources})")
               for r in clusters.itertuples() if r.sources.startswith("cv_")]
    colours = ["#16a34a", "#2563eb", "#9333ea", "#ea580c", "#0891b2"]
    out = compare_map(G, [(x["route"], colours[i % 5], f"#{x['rank']} {x['name']}: {x['dist_km']:.1f} km, "
                           f"{x['pothole']:.0f} potholes") for i, x in enumerate(after)],
                      demo / "demo_safest_route.html", ORIGIN[0], DEST[0], markers=markers,
                      notes="DEMO: photo locations are synthetic (held-out test photos placed on the "
                            "shortest route); detections and review are the real pipeline.",
                      data_note="hazards: YOLO detector + simulated review")
    (demo / "demo_summary.json").write_text(json.dumps({
        "before": [{k: v for k, v in x.items() if k not in ("route", "flags")} for x in before],
        "after": [{k: v for k, v in x.items() if k not in ("route", "flags")} for x in after]},
        indent=2, default=str))
    print(f"map: {out.relative_to(PROJECT_ROOT)}")
    if a.try_retrain:
        cfg["safety"]["retrain_epochs"] = 1
        print()
        print("forced retrain (1 epoch) to exercise the champion/challenger step ...")
        print(ag.TrainerAgent(bb).run(force=True))


if __name__ == "__main__":
    main()
