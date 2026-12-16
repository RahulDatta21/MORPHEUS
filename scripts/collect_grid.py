"""Collect Mapillary street photos over a GRID of cells, so the hazard layer covers whole parts
of the city instead of a few area centres (Route 3 coverage).

    python scripts/collect_grid.py                     # urban core, 3 km cells, 25 photos per cell
    python scripts/collect_grid.py --dry-run           # list the cells only
    python scripts/collect_grid.py --bbox 77.55,12.90,77.65,12.98 --cell-km 2 --per-cell 30

Cells that already have --skip-if photos are left out. Uses the same CollectorAgent as
`hazard_agents.py collect` (forward-facing photos, spread out, taken since --since). Photos land
in data/uploads/inbox; then run   python scripts/hazard_agents.py run --no-train   to ingest and
detect. Mapillary detections wait for a person's review (web app /review, or
`hazard_agents.py review`) before they reach the map.
"""
import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import hazard_agents as ag  # noqa: E402
from src.road_network import load_config  # noqa: E402

CORE = (77.48, 12.86, 77.74, 13.08)   # west, south, east, north: Bengaluru urban core


def cells(bbox, cell_km: float):
    w, s, e, n = bbox
    dlat = cell_km / 111.32
    dlon = cell_km / (111.32 * math.cos(math.radians((s + n) / 2)))
    out, y = [], s
    while y < n - 1e-9:
        x = w
        while x < e - 1e-9:
            out.append((round(x, 5), round(y, 5), round(min(x + dlon, e), 5), round(min(y + dlat, n), 5)))
            x += dlon
        y += dlat
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bbox", help="west,south,east,north (default: urban core %s)" % (CORE,))
    ap.add_argument("--cell-km", type=float, default=3.0)
    ap.add_argument("--per-cell", type=int, default=25, help="max new photos per cell")
    ap.add_argument("--skip-if", type=int, default=15, help="skip cells that already have this many photos")
    ap.add_argument("--spacing", type=float, default=60.0, help="min metres between photos")
    ap.add_argument("--since", default="2024-01-01")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    bbox = tuple(float(v) for v in a.bbox.split(",")) if a.bbox else CORE

    bb = ag.Blackboard(load_config())
    have = [(p["lat"], p["lon"]) for p in bb.photos().values() if p.get("lat") is not None]
    inbox = list((bb.up / "inbox").glob("*.json"))      # downloaded but not ingested yet
    import json
    for f in inbox:
        d = json.loads(f.read_text())
        have.append((d["lat"], d["lon"]))
    todo = []
    for c in cells(bbox, a.cell_km):
        n = sum(c[1] <= la < c[3] and c[0] <= lo < c[2] for la, lo in have)
        if n < a.skip_if:
            todo.append((c, n))
    print(f"{len(cells(bbox, a.cell_km))} cells of {a.cell_km:g} km; {len(todo)} need photos "
          f"(fewer than {a.skip_if} already)")
    if a.dry_run:
        for c, n in todo:
            print(f"  {c}  has {n}")
        return
    col = ag.CollectorAgent(bb)
    total, t0 = 0, time.perf_counter()
    for i, (c, n) in enumerate(todo, 1):
        print(f"=== cell {i}/{len(todo)} {c} (has {n})", flush=True)
        total += col.run(c, limit=a.per_cell, min_spacing_m=a.spacing, since=a.since)
        print(f"    total so far {total} photos, {time.perf_counter() - t0:.0f} s", flush=True)
    print(f"done: {total} new photos in data/uploads/inbox. Next: python scripts/hazard_agents.py run --no-train")


if __name__ == "__main__":
    main()
