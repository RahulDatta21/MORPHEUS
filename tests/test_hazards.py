"""Tests for the Route 3 hazard layer, safest route and agents (no network, no GPU)."""
import json
from datetime import datetime, timedelta, timezone

import networkx as nx
import pytest
from pyproj import Transformer

from src import hazard_agents as ag
from src import hazards as hz
from src.routes import shortest

X0, Y0, STEP = 774_000.0, 1_430_000.0, 100.0
NOW = datetime(2026, 12, 10, tzinfo=timezone.utc)
TO_LL = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True)


def ll(x, y):
    lon, lat = TO_LL.transform(x, y)
    return lat, lon


def at_edge(i, j, i2, j2, frac=0.5, off=0.0):
    """lat, lon of a point `frac` of the way along the edge (i,j)-(i2,j2), `off` m to the side."""
    x = X0 + STEP * (i + (i2 - i) * frac)
    y = Y0 + STEP * (j + (j2 - j) * frac) + off
    return ll(x, y)


def ts(days_ago):
    return (NOW - timedelta(days=days_ago)).isoformat(timespec="seconds")


@pytest.fixture
def cfg(tmp_path):
    return {"safety": {
        "hazards_dir": str(tmp_path / "hazards"), "uploads_dir": str(tmp_path / "uploads"),
        "model": "models/cv/road_hazards_best.pt", "registry": str(tmp_path / "registry.json"),
        "map_conf": 0.5, "review_min": 0.25, "snap_max_m": 30,
        "penalty_m": {"pothole": 150, "speed_breaker": 40, "crack": 20},
        "surface_penalty": {"unpaved": 0.5, "poor": 0.3},
        "half_life_days": {"pothole": 90, "crack": 365, "speed_breaker": None},
        "clear_weight": 0.5, "retrain_min_new": 50, "retrain_epochs": 1,
        "promote_max_base_drop": 0.02}}


@pytest.fixture
def grid():
    """4 x 3 grid of 100 m roads in UTM 43N, both directions."""
    G = nx.DiGraph(crs="EPSG:32643")
    for i in range(4):
        for j in range(3):
            lat, lon = ll(X0 + STEP * i, Y0 + STEP * j)
            G.add_node((i, j), x=X0 + STEP * i, y=Y0 + STEP * j, lat=lat, lon=lon)
    for i in range(4):
        for j in range(3):
            for di, dj in ((1, 0), (0, 1)):
                if i + di < 4 and j + dj < 3:
                    for u, v in (((i, j), (i + di, j + dj)), ((i + di, j + dj), (i, j))):
                        G.add_edge(u, v, length=STEP, travel_time=STEP / 10, highway="residential")
    return G


def obs(lat_lon, cls="pothole", conf=1.0, days=0, kind="hazard", source="cv_upload", **kw):
    return hz.make_obs(*lat_lon, cls, conf, source, kind=kind, ts=ts(days), **kw)


def key(a, b):
    return (a, b) if str(a) <= str(b) else (b, a)


# --------------------------------------------------------------------------- snapping / layer
def test_snap_finds_road_and_position(grid):
    idx = hz.EdgeIndex(grid)
    x, y = X0 + 50, Y0 + 3            # middle of (0,0)-(1,0), 3 m off the road
    e, d, along = idx.snap(x, y)
    assert idx.keys[e[0]] == key((0, 0), (1, 0))
    assert d[0] == pytest.approx(3, abs=0.5) and along[0] == pytest.approx(50, abs=5)


def test_frames_of_one_pothole_count_once(grid, cfg):
    o = [obs(at_edge(0, 0, 1, 0, 0.50), conf=0.6), obs(at_edge(0, 0, 1, 0, 0.53), conf=0.6),
         obs(at_edge(0, 0, 1, 0, 0.56), conf=0.6)]
    cl, _ = hz.hazard_clusters(grid, cfg, o, now=NOW)
    assert len(cl) == 1
    assert cl.weight[0] == pytest.approx(1 - 0.4 ** 3)    # noisy-or of three sightings
    o.append(obs(at_edge(0, 0, 1, 0, 0.9), conf=0.6))      # 34 m further on: a second pothole
    cl, _ = hz.hazard_clusters(grid, cfg, o, now=NOW)
    assert len(cl) == 2


def test_old_potholes_fade_speed_breakers_do_not(grid, cfg):
    o = [obs(at_edge(0, 0, 1, 0), days=90), obs(at_edge(1, 0, 2, 0), "speed_breaker", days=900)]
    cl, _ = hz.hazard_clusters(grid, cfg, o, now=NOW)
    w = dict(zip(cl.cls, cl.weight))
    assert w["pothole"] == pytest.approx(0.5, abs=1e-3)
    assert w["speed_breaker"] == pytest.approx(1.0)


def test_later_clear_photo_marks_pothole_repaired(grid, cfg):
    p = at_edge(0, 0, 1, 0)
    o = [obs(p, days=30), obs(p, cls=None, kind="clear", days=5)]
    cl, seen = hz.hazard_clusters(grid, cfg, o, now=NOW)
    base = 0.5 ** (30 / 90)
    assert cl.weight[0] == pytest.approx(base * 0.5, abs=1e-3)
    assert seen[key((0, 0), (1, 0))] == 2
    o.append(obs(p, cls=None, kind="clear", days=60))       # an OLDER clear photo changes nothing
    cl, _ = hz.hazard_clusters(grid, cfg, o, now=NOW)
    assert cl.weight[0] == pytest.approx(base * 0.5, abs=1e-3)


def test_rejected_and_far_observations_ignored(grid, cfg):
    o = [obs(at_edge(0, 0, 1, 0), verified=False), obs(at_edge(0, 0, 1, 0, off=-60))]
    cl, _ = hz.hazard_clusters(grid, cfg, o, now=NOW)
    assert len(cl) == 0


def test_review_verdict_overrides_observation(grid, cfg):
    o = obs(at_edge(0, 0, 1, 0))
    hz.append_observations(cfg, [o])
    assert len(hz.hazard_clusters(grid, cfg, hz.load_observations(cfg), now=NOW)[0]) == 1
    hz.record_review(cfg, o["id"], False)
    assert len(hz.hazard_clusters(grid, cfg, hz.load_observations(cfg), now=NOW)[0]) == 0


def test_surface_flags():
    assert hz.surface_flag({"surface": "gravel"}) == "unpaved"
    assert hz.surface_flag({"surface": ["asphalt", "dirt"]}) == "unpaved"
    assert hz.surface_flag({"highway": "track"}) == "unpaved"
    assert hz.surface_flag({"smoothness": "bad", "surface": "asphalt"}) == "poor"
    assert hz.surface_flag({"surface": "asphalt"}) == ""


# --------------------------------------------------------------------------- routing
def test_safest_trades_detour_against_hazards(grid, cfg):
    s, t = (0, 0), (3, 0)
    # one pothole on the direct road: 300 + 150 < 500 m detour -> still the direct road
    hz.attach_hazards(grid, cfg, [obs(at_edge(1, 0, 2, 0, 0.5))], now=NOW)
    assert hz.safest(grid, s, t).path == shortest(grid, s, t).path
    # two potholes: 300 + 300 > 500 -> detour via the next street
    hz.attach_hazards(grid, cfg, [obs(at_edge(1, 0, 2, 0, 0.2)), obs(at_edge(1, 0, 2, 0, 0.8))],
                      now=NOW)
    r = hz.safest(grid, s, t)
    assert ((1, 0), (2, 0)) not in r.edges and r.distance_m == pytest.approx(500, abs=1)
    for _, _, d in grid.edges(data=True):
        assert d["safe_cost"] >= d["length"]


def test_stronger_pothole_avoidance_takes_the_detour(grid, cfg):
    s, t = (0, 0), (3, 0)
    cl = hz.attach_hazards(grid, cfg, [obs(at_edge(1, 0, 2, 0, 0.5))], now=NOW)
    sp = cfg["safety"]["surface_penalty"]
    hz.add_safety_variant(grid, "same", cfg["safety"]["penalty_m"], sp)
    for _, _, d in grid.edges(data=True):
        assert d["same"] == pytest.approx(d["safe_cost"])
    # normal: one pothole is not worth the 200 m detour; three times the penalty is
    assert ((1, 0), (2, 0)) in hz.safest(grid, s, t).edges
    strong = {c: 3 * p for c, p in cfg["safety"]["penalty_m"].items()}
    hz.add_safety_variant(grid, "strong", strong, sp)
    r = hz.safest(grid, s, t, "strong")
    assert ((1, 0), (2, 0)) not in r.edges and r.distance_m == pytest.approx(500, abs=1)
    ranked = hz.rank_routes(grid, hz.candidate_routes(grid, s, t, cost="strong"), cl, cost="strong")
    assert ranked[0]["pothole"] == 0
    for _, _, d in grid.edges(data=True):
        assert d["strong"] >= d["length"]


def test_unpaved_road_avoided(grid, cfg):
    grid[(1, 0)][(2, 0)]["surface"] = "dirt"
    grid[(2, 0)][(1, 0)]["surface"] = "dirt"
    hz.attach_hazards(grid, cfg, [], now=NOW)
    assert grid[(1, 0)][(2, 0)]["safe_cost"] == pytest.approx(150)
    # 100 m of dirt costs 50 m extra, a 200 m detour does not pay
    assert ((1, 0), (2, 0)) in hz.safest(grid, (0, 0), (3, 0)).edges


def test_rank_routes_puts_fewest_hazards_first(grid, cfg):
    o = [obs(at_edge(1, 0, 2, 0, f)) for f in (0.2, 0.8)]
    cl = hz.attach_hazards(grid, cfg, o, now=NOW)
    ranked = hz.rank_routes(grid, hz.candidate_routes(grid, (0, 0), (3, 0)), cl)
    assert ranked[0]["pothole"] == 0 and ranked[0]["rank"] == 1
    sh = next(x for x in ranked if "shortest" in x["name"])
    assert sh["pothole"] == pytest.approx(2.0) and len(sh["flags"]) == 2
    assert ranked[-1]["hazard_cost_m"] >= ranked[0]["hazard_cost_m"]


# --------------------------------------------------------------------------- agents
def test_exif_gps_is_read(tmp_path):
    from PIL import Image
    im = Image.new("RGB", (32, 32))
    ex = im.getexif()
    ex[0x8825] = {1: "N", 2: (12.0, 58.0, 18.0), 3: "E", 4: (77.0, 35.0, 40.0)}
    p = tmp_path / "a.jpg"
    im.save(p, exif=ex)
    lat, lon, _ = ag.exif_location(p)
    assert lat == pytest.approx(12.97167, abs=1e-4) and lon == pytest.approx(77.59444, abs=1e-4)


def test_ingest_review_and_training_labels(cfg, tmp_path):
    from PIL import Image
    bb = ag.Blackboard(cfg)
    src = tmp_path / "road.jpg"
    Image.new("RGB", (64, 64), "gray").save(src)
    src.with_suffix(".jpg.json").write_text(json.dumps({"lat": 12.97, "lon": 77.59}))
    rec = ag.IngestAgent(bb).add(src)
    assert rec and rec["status"] == "new"
    assert ag.IngestAgent(bb).add(src) is None            # same photo twice is ignored
    # fake a detector result: one confident pothole (on the map), one uncertain crack (queued)
    o = hz.make_obs(12.97, 77.59, "pothole", 0.8, "cv_upload", image=rec["id"])
    hz.append_observations(cfg, [o])
    det = {"image_id": rec["id"], "boxes": [
        {"cls": "pothole", "conf": 0.8, "xywhn": [0.5, 0.5, 0.2, 0.1], "obs_id": o["id"]},
        {"cls": "crack", "conf": 0.3, "xywhn": [0.2, 0.7, 0.1, 0.1], "queued": True}]}
    bb.detections_path.write_text(json.dumps(det) + "\n")
    bb.update_photo({"id": rec["id"], "status": "review"})
    rv = ag.ReviewAgent(bb)
    assert len(rv.pending()) == 1
    out = rv.decide(rec["id"], accept=[1], reject=[0])     # pothole was wrong, crack was right
    assert out["trainable"]
    lab = (bb.up / "labels" / f"{rec['id']}.txt").read_text().split()
    assert lab[0] == "1"                                    # crack = class 1
    seen = hz.load_observations(cfg, include_osm=False)
    assert [x["verified"] for x in seen if x["id"] == o["id"]] == [False]
    assert any(x["cls"] == "crack" and x["verified"] for x in seen)
    assert rv.pending() == []


def test_holdout_split_is_stable_and_about_20_percent():
    ids = [f"{i:012x}" for i in range(2000)]
    share = sum(ag.TrainerAgent.is_holdout(i) for i in ids) / len(ids)
    assert 0.17 < share < 0.23
    assert [ag.TrainerAgent.is_holdout(i) for i in ids[:50]] == \
           [ag.TrainerAgent.is_holdout(i) for i in ids[:50]]


def test_trainer_waits_for_enough_photos(cfg):
    out = ag.TrainerAgent(ag.Blackboard(cfg)).run()
    assert out["retrained"] is False


def test_tiles_cover_box_without_gaps():
    t = ag.tiles((77.50, 12.90, 77.62, 12.97), step=0.05)
    assert len(t) == 3 * 2
    assert all(e - w <= 0.05 + 1e-9 and n - s <= 0.05 + 1e-9 for w, s, e, n in t)
    assert min(x[0] for x in t) == 77.50 and max(x[2] for x in t) == pytest.approx(77.62)
    area = sum((e - w) * (n - s) for w, s, e, n in t)
    assert area == pytest.approx(0.12 * 0.07)


def test_mapillary_token_from_env_or_file(tmp_path, monkeypatch):
    f = tmp_path / "tok.txt"
    monkeypatch.setattr(ag, "TOKEN_FILE", f)
    monkeypatch.delenv("MAPILLARY_TOKEN", raising=False)
    assert ag.mapillary_token() is None
    f.write_text("\ufeffMLY|123|abc \n", encoding="utf-8")       # Notepad BOM + newline
    assert ag.mapillary_token() == "MLY|123|abc"
    monkeypatch.setenv("MAPILLARY_TOKEN", "MLY|env")
    assert ag.mapillary_token() == "MLY|env"


def test_metres_matches_known_distance():
    assert ag.metres(12.9716, 77.5946, 12.9716, 77.5946) == 0
    assert ag.metres(12.0, 77.0, 13.0, 77.0) == pytest.approx(111_195, rel=1e-3)


def test_collector_selection_spreads_over_sequences_and_space():
    def it(i, seq, lat, t):
        return {"id": str(i), "sequence": seq, "captured_at": t, "thumb_1024_url": "u",
                "geometry": {"coordinates": [77.60, lat]}}
    # sequence A: 40 photos 5 m apart (too close); B and C: 10 photos each, 100 m apart
    cands = [it(i, "A", 12.90 + i * 0.000045, 100 + i) for i in range(40)]
    cands += [it(100 + i, "B", 12.95 + i * 0.0009, 50) for i in range(10)]
    cands += [it(200 + i, "C", 12.97 + i * 0.0009, 40) for i in range(10)]
    sel = ag.CollectorAgent.select(cands, limit=12, min_spacing_m=25)
    seqs = [x["sequence"] for x in sel]
    assert len(sel) == 12                 # cap 3 each first, then raised to fill the request
    assert seqs[:9].count("A") == seqs[:9].count("B") == seqs[:9].count("C") == 3
    # sequence A's frames are 5 m apart, so at most one per 25 m stretch: A gives few photos
    pts = [(x["geometry"]["coordinates"][1], 77.60) for x in sel]
    assert all(ag.metres(*p, *q) >= 25 for i, p in enumerate(pts) for q in pts[i + 1:])


def test_forward_facing_keeps_dashcam_drops_side_camera():
    def it(i, seq, lat, cam, dt_ms=1000):
        return {"id": f"{seq}{i}", "sequence": seq, "captured_at": dt_ms * i, "compass_angle": cam,
                "geometry": {"coordinates": [77.60, lat]}}
    north = [it(i, "D", 12.90 + i * 0.0001, 2.0) for i in range(5)]     # driving north, looking north
    side = [it(i, "S", 12.91 + i * 0.0001, 90.0) for i in range(5)]     # driving north, looking east
    lonely = [it(0, "L", 12.95, 0.0)]                                   # no neighbour: unknown
    walker = [it(i, "W", 12.92 + i * 0.0001, 0.0, dt_ms=8000) for i in range(5)]  # 11 m / 8 s
    kept = ag.CollectorAgent.forward_facing(north + side + lonely + walker)
    assert {k["sequence"] for k in kept} == {"D"} and len(kept) == 5      # 11 m/s: a vehicle


def test_review_required_sources_stay_off_the_map(cfg, tmp_path):
    cfg["safety"]["review_required_sources"] = ["cv_mapillary"]
    bb = ag.Blackboard(cfg)

    class FakeBox:
        def __init__(self, c, conf):
            import torch
            self.cls, self.conf = torch.tensor([c]), torch.tensor([conf])
            self.xyxy = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
            self.xywhn = torch.tensor([[0.5, 0.5, 0.1, 0.1]])

    class FakeResult:
        names = {0: "pothole", 1: "crack", 2: "speed_breaker"}
        boxes = [FakeBox(2, 0.9)]

        def save(self, filename):
            pass

    class FakeModel:
        def predict(self, *a, **k):
            return [FakeResult()]

    d = ag.DetectorAgent(bb)
    d._model = FakeModel()
    photo = {"id": "abc", "file": "x.jpg", "lat": 12.97, "lon": 77.59, "ts": hz.now_iso(),
             "source": "cv_mapillary"}
    rec = d.detect(photo)
    assert rec["queued"] == 1 and "obs_id" not in rec["boxes"][0]
    assert hz.load_observations(cfg, include_osm=False) == []          # nothing on the map yet
    photo.update(id="def", source="cv_upload")
    assert d.detect(photo)["queued"] == 0                                # user photo: mapped
    assert len(hz.load_observations(cfg, include_osm=False)) == 1


def test_review_input_is_validated():
    rv = ag.ReviewAgent
    assert rv.parse_boxes("", 1) == [] and rv.parse_boxes("0", 1) == [0]
    assert rv.parse_boxes("2, 0 2", 3) == [0, 2]
    for bad in ("2 5", "1 9", "1"):
        with pytest.raises(ValueError):
            rv.parse_boxes(bad, 1)                 # the photo has only box 0
    with pytest.raises(ValueError):
        rv.parse_boxes("yes", 2)
    assert rv.parse_missed("") == "" and rv.parse_missed("n") == "" and rv.parse_missed("No") == ""
    assert rv.parse_missed("pot") == "pothole" and rv.parse_missed("speed breaker") == "speed_breaker"
    with pytest.raises(ValueError):
        rv.parse_missed("banana")


def test_confirm_clear_makes_negative_training_examples(cfg):
    bb = ag.Blackboard(cfg)
    img = bb.up / "images" / "aaa.jpg"
    from PIL import Image
    Image.new("RGB", (8, 8)).save(img)
    bb.update_photo({"id": "aaa", "file": str(img), "lat": 12.9, "lon": 77.6, "ts": hz.now_iso(),
                     "status": "detected"})
    bb.update_photo({"id": "bbb", "file": "x", "lat": 0, "lon": 0, "ts": hz.now_iso(), "status": "review"})
    rv = ag.ReviewAgent(bb)
    assert rv.confirm_clear(["aaa", "bbb", "zzz"], user="t") == 1   # only unflagged photos
    assert (bb.up / "labels" / "aaa.txt").read_text() == ""
    assert [v[0] for v in ag.TrainerAgent(bb).verified()] == ["aaa"]
    assert rv.confirm_clear(["aaa"]) == 0                            # not twice


def test_camera_artefact_follows_the_camera():
    photos = {f"p{i}": {"sequence": "S", "lat": 12.90 + i * 0.001, "lon": 77.6} for i in range(4)}
    photos["q"] = {"sequence": "T", "lat": 12.95, "lon": 77.6}
    dets = {f"p{i}": {"boxes": [{"cls": "pothole", "xywhn": [0.398, 0.795, 0.04, 0.05]}]} for i in range(4)}
    dets["p0"]["boxes"].append({"cls": "pothole", "xywhn": [0.70, 0.80, 0.05, 0.05]})   # a real one
    dets["q"] = {"boxes": [{"cls": "pothole", "xywhn": [0.398, 0.795, 0.04, 0.05]}]}   # other camera
    art = ag.camera_artefacts(photos, dets)
    assert {k for k in art} == {(f"p{i}", 0) for i in range(4)}
    assert ("p0", 1) not in art and ("q", 0) not in art


def test_in_road_view_drops_bonnet_and_handlebar_area():
    dash = [0.30, 0.58, 0.70, 0.70]
    assert ag.in_road_view([0.5, 0.65, 0.05, 0.04], dash)          # on the road ahead
    assert not ag.in_road_view([0.398, 0.795, 0.04, 0.05], dash)   # v2's windscreen-reflection spot
    assert ag.in_road_view([0.4, 0.95, 0.1, 0.1], None)            # unknown camera: keep


def test_map_threshold_per_class_override():
    sc = {"map_conf": 0.5, "map_conf_class": {"speed_breaker": 0.75}}
    assert ag.map_threshold(sc, "pothole") == 0.5
    assert ag.map_threshold(sc, "speed_breaker") == 0.75
    assert ag.map_threshold({"map_conf": 0.4}, "crack") == 0.4


def test_in_road_view_explicit_cut_line_for_handlebar_cameras():
    zone = [0.2, 0.4, 0.8, 0.5, 0.51]           # instrument cluster starts at ~0.5
    assert ag.in_road_view([0.5, 0.47, 0.1, 0.05], zone)
    assert not ag.in_road_view([0.56, 0.53, 0.15, 0.1], zone)   # the speedometer
    assert ag.in_road_view([0.56, 0.53, 0.15, 0.1], zone[:4])   # old rule let it through


def test_merge_route_rows_keeps_other_pairs(tmp_path):
    from src.road_network import merge_route_rows
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"routes": [{"pair": "a", "v": 1}, {"pair": "b", "v": 1}]}))
    out = merge_route_rows(p, [{"pair": "b", "v": 2}, {"pair": "custom", "v": 3}])
    assert out == [{"pair": "a", "v": 1}, {"pair": "b", "v": 2}, {"pair": "custom", "v": 3}]
    p.write_text(json.dumps([{"pair": "a", "v": 1}]))
    assert merge_route_rows(p, [{"pair": "a", "v": 5}], key=None) == [{"pair": "a", "v": 5}]
    assert merge_route_rows(tmp_path / "missing.json", [{"pair": "a"}]) == [{"pair": "a"}]
