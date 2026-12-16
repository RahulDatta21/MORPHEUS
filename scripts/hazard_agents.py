"""Route 3 agents: add road photos, detect hazards, review, map, retrain.

    python scripts/hazard_agents.py upload PHOTO [PHOTO ...] [--lat 12.97 --lon 77.59] [--user NAME]
    python scripts/hazard_agents.py collect --place "Koramangala" --limit 100        (Mapillary)
    python scripts/hazard_agents.py collect --bbox 77.58,12.96,77.60,12.98 --limit 50
    python scripts/hazard_agents.py detect          # run the detector on new photos
    python scripts/hazard_agents.py review          # YOU check the boxes (human feedback)
    python scripts/hazard_agents.py map             # rebuild the per-road hazard layer
    python scripts/hazard_agents.py train [--force] # retrain + champion/challenger promotion
    python scripts/hazard_agents.py run             # ingest inbox -> detect -> map -> train if due
    python scripts/hazard_agents.py status

Photos can also simply be dropped into data/uploads/inbox/ and picked up by `run`.
GPS comes from --lat/--lon, a <photo>.json sidecar {"lat":..,"lon":..}, or the photo's EXIF.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import hazard_agents as ag  # noqa: E402
from src import hazards as hz  # noqa: E402
from src.road_network import load_config  # noqa: E402


def status(bb: ag.Blackboard) -> None:
    ph = bb.photos()
    by = {}
    for p in ph.values():
        by[p["status"]] = by.get(p["status"], 0) + 1
    reg = bb.registry()
    print(f"photos: {len(ph)} {by}")
    print(f"waiting for review: {len(ag.ReviewAgent(bb).pending())}")
    print(f"verified training photos: {len(ag.TrainerAgent(bb).verified())}  "
          f"(retrain at +{bb.cfg['safety']['retrain_min_new']} since v{reg['versions'][-1]['version']})")
    print(f"champion model: {reg['champion']}  ({len(reg['versions'])} version(s))")
    s = bb.hazards_dir / "summary.json"
    if s.exists():
        print("hazard layer:", json.dumps(json.loads(s.read_text()), indent=1))
    else:
        print("hazard layer: not built yet (run `map`)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("upload")
    up.add_argument("photos", nargs="+")
    up.add_argument("--lat", type=float)
    up.add_argument("--lon", type=float)
    up.add_argument("--ts", help="when the photo was taken (ISO), default EXIF or now")
    up.add_argument("--user", default="anonymous")
    up.add_argument("--no-detect", action="store_true")
    co = sub.add_parser("collect")
    where = co.add_mutually_exclusive_group(required=True)
    where.add_argument("--place", help='area name, e.g. "Koramangala" or "Electronic City"')
    where.add_argument("--bbox", help="west,south,east,north in degrees")
    co.add_argument("--limit", type=int, default=50, help="max photos (spread over the area)")
    co.add_argument("--spacing", type=float, default=25.0, help="min metres between photos")
    co.add_argument("--since", default="2025-01-01", help="only photos taken on/after this date")
    co.add_argument("--no-detect", action="store_true")
    mc = sub.add_parser("mapillary-check", help="test the token; downloads nothing")
    mc.add_argument("--place", default="Koramangala")
    mc.add_argument("--since", default="2025-01-01")
    sub.add_parser("detect")
    rv = sub.add_parser("review")
    rv.add_argument("--user", default="anonymous")
    rv.add_argument("--no-open", action="store_true", help="don't open each photo automatically")
    mp = sub.add_parser("map")
    mp.add_argument("--refresh-osm", action="store_true")
    tr = sub.add_parser("train")
    tr.add_argument("--force", action="store_true")
    pr = sub.add_parser("promote", help="make a retrained version the active model (after checking it)")
    pr.add_argument("--version", type=int, required=True)
    pr.add_argument("--user", default="anonymous")
    rn = sub.add_parser("run")
    rn.add_argument("--no-train", action="store_true")
    sub.add_parser("status")
    a = ap.parse_args()

    bb = ag.Blackboard(load_config())
    if a.cmd == "upload":
        ing = ag.IngestAgent(bb)
        n = sum(ing.add(Path(p), a.lat, a.lon, a.ts, a.user) is not None for p in a.photos)
        print(f"{n} photo(s) added")
        if n and not a.no_detect:
            ag.DetectorAgent(bb).run()
            print("next: `review` to confirm the boxes, `map` to update the roads")
    elif a.cmd == "collect":
        if not ag.mapillary_token():
            sys.exit(f"no Mapillary token: save it in {ag.TOKEN_FILE} (see docs/mapillary_setup.md)")
        bbox = ag.place_bbox(a.place) if a.place else tuple(float(x) for x in a.bbox.split(","))
        print(f"area {a.place or ''} bbox {tuple(round(v, 4) for v in bbox)}")
        if ag.CollectorAgent(bb).run(bbox, a.limit, a.spacing, a.since):
            ag.IngestAgent(bb).run()
            if not a.no_detect:
                ag.DetectorAgent(bb).run()
                print("next: `review` to check the boxes, then `map` to update the roads")
    elif a.cmd == "mapillary-check":
        tok = ag.mapillary_token()
        if not tok:
            sys.exit(f"no token found: save it in {ag.TOKEN_FILE}")
        print(f"token found ({'MLY|' if tok.startswith('MLY|') else 'does NOT start with MLY|'}..., "
              f"{len(tok)} characters; not shown)")
        bbox = ag.place_bbox(a.place)
        col = ag.CollectorAgent(bb)
        n = sum(len(col._search(tok, t, 2000, a.since)) for t in ag.tiles(bbox, 0.01))
        print(f"OK: Mapillary answered. {a.place}: {n} photos available "
              f"taken since {a.since}. Nothing was downloaded.")
    elif a.cmd == "detect":
        print(f"{ag.DetectorAgent(bb).run()} photo(s) processed")
    elif a.cmd == "review":
        print(f"{ag.ReviewAgent(bb).interactive(a.user, open_images=not a.no_open)} photo(s) reviewed")
    elif a.cmd == "map":
        ag.MapperAgent(bb).run(refresh_osm=a.refresh_osm)
    elif a.cmd == "train":
        ag.TrainerAgent(bb).run(force=a.force)
    elif a.cmd == "promote":
        v = ag.promote(bb, a.version, a.user)
        print(f"active model is now v{v['version']}: {v['path']}")
    elif a.cmd == "run":
        ag.run_pipeline(bb.cfg, train=not a.no_train)
    else:
        status(bb)
    _ = hz  # keep the import for `python -i`


if __name__ == "__main__":
    main()
