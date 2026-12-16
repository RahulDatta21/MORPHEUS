"""Named places for the web app's suggestions, from OSM data the project already downloaded.

No new download: reads the Overpass responses OSMnx cached in data/raw/osmnx_cache while the
road graphs and the green-route land-use layers were built, and keeps named
    bus stops        highway=bus_stop (in Bengaluru usually named after the locality)
    parks / gardens  leisure=park|garden
    lakes            natural=water, landuse=reservoir, water=lake|reservoir|pond
    industrial areas landuse=industrial, only estates (names with industrial/estate/phase/KIADB...)
Ways and relations are reduced to the mean of their node coordinates.

    .venv/Scripts/python scripts/build_place_names.py
    -> data/processed/place_names.json

Data (c) OpenStreetMap contributors, ODbL.
"""
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.road_network import PROJECT_ROOT, load_config  # noqa: E402

GENERIC = re.compile(r"^(park|garden|lake|pond|kere|tank|bus stop|bus stand|stop|playground|"
                     r"children'?s park|industrial area|industry|factory|water|reservoir|"
                     r"open space|bbmp park|swimming pool|pool|temple tank)$", re.I)
ESTATE = re.compile(r"industrial|estate|\barea\b|phase|stage|sector|kiadb|kssidc|tech ?park|"
                    r"\bsez\b|layout", re.I)
MERGE_M = 1500     # same name and kind within this distance -> one place (e.g. both bus-stop sides)


def kind_of(t: dict) -> str | None:
    if t.get("highway") == "bus_stop":
        return "bus stop"
    if t.get("leisure") in ("park", "garden"):
        return "park"
    if (t.get("natural") == "water" or t.get("landuse") == "reservoir"
            or t.get("water") in ("lake", "reservoir", "pond")):
        return "lake"
    if t.get("landuse") == "industrial":
        return "industrial area"
    return None


def _dist(a, b) -> float:
    k = math.pi / 180
    x = (b[1] - a[1]) * k * math.cos((a[0] + b[0]) / 2 * k)
    return 6_371_000 * math.hypot(x, (b[0] - a[0]) * k)


def main() -> None:
    cfg = load_config()
    b = cfg["green"]["feature_bbox"]
    found: list[tuple[str, str, float, float]] = []
    files = sorted((PROJECT_ROOT / "data/raw/osmnx_cache").glob("*.json"))
    for f in files:
        try:
            els = json.loads(f.read_text(encoding="utf-8")).get("elements", [])
        except (ValueError, AttributeError):
            continue
        nodes = {e["id"]: (e["lat"], e["lon"]) for e in els if e["type"] == "node" and "lat" in e}
        ways = {e["id"]: e.get("nodes", []) for e in els if e["type"] == "way"}
        for e in els:
            t = e.get("tags") or {}
            name = t.get("name:en") or t.get("name")
            k = kind_of(t) if name else None
            if not k:
                continue
            if e["type"] == "node":
                pts = [nodes.get(e["id"])]
            elif e["type"] == "way":
                pts = [nodes.get(n) for n in ways.get(e["id"], [])]
            else:
                pts = [nodes.get(n) for m in e.get("members", []) if m["type"] == "way"
                       for n in ways.get(m["ref"], [])]
            pts = [p for p in pts if p]
            if not pts:
                continue
            lat = sum(p[0] for p in pts) / len(pts)
            lon = sum(p[1] for p in pts) / len(pts)
            if not (b["south"] <= lat <= b["north"] and b["west"] <= lon <= b["east"]):
                continue
            found.append((re.sub(r"\s+", " ", name).strip(), k, lat, lon))

    places: list[dict] = []
    by_key: dict = {}
    for name, k, lat, lon in found:
        if len(name) < 3 or GENERIC.match(name) or not re.search(r"[A-Za-z]{3}", name):
            continue
        if k == "industrial area" and not ESTATE.search(name):   # skip single factories / firms
            continue
        key = (name.lower(), k)
        if any(_dist((lat, lon), (p["lat"], p["lon"])) < MERGE_M for p in by_key.get(key, [])):
            continue
        p = {"name": name, "lat": round(lat, 6), "lon": round(lon, 6), "kind": k}
        by_key.setdefault(key, []).append(p)
        places.append(p)
    # a name that occurs at several far-apart spots gets a hint so the user can tell them apart
    for group in by_key.values():
        if len(group) > 1:
            for p in group:
                p["name"] = f"{p['name']} ({p['lat']:.3f}, {p['lon']:.3f})"
    places.sort(key=lambda p: p["name"].lower())
    out = PROJECT_ROOT / "data/processed/place_names.json"
    out.write_text(json.dumps({"source": "OpenStreetMap (c) contributors, ODbL; OSMnx cache "
                                         "data/raw/osmnx_cache", "places": places}, indent=0))
    counts: dict = {}
    for p in places:
        counts[p["kind"]] = counts.get(p["kind"], 0) + 1
    print(f"[places] {len(places)} named places from {len(files)} cached responses -> "
          f"{out.relative_to(PROJECT_ROOT)}: {counts}")


if __name__ == "__main__":
    main()
