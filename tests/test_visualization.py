"""Offline maps: CDN libraries are copied into the HTML, and nearby roads come from our graph."""
import networkx as nx

from src import visualization as vz


def test_inline_web_assets_replaces_cdn_tags(tmp_path, monkeypatch):
    web = tmp_path / "web"
    web.mkdir()
    (web / "leaflet.js").write_text("var L = 1; // </script> inside")
    (web / "leaflet.css").write_text(".leaflet{}")
    monkeypatch.setattr(vz, "WEB_ASSETS", web)
    page = tmp_path / "m.html"
    page.write_text('<script src="https://cdn.x/npm/leaflet@1.9.3/dist/leaflet.js"></script>\n'
                    '<link rel="stylesheet" href="https://cdn.x/dist/leaflet.css"/>\n'
                    '<script src="https://other/unknown.js"></script>')
    assert vz.inline_web_assets(page) == 2
    html = page.read_text()
    assert "<script>var L = 1; // <\\/script> inside</script>" in html
    assert "<style>.leaflet{}</style>" in html
    assert "https://other/unknown.js" in html          # unknown assets stay as they were


def test_road_context_splits_major_and_minor_and_clips_to_box():
    G = nx.DiGraph()
    for n, (lat, lon) in {1: (12.90, 77.50), 2: (12.91, 77.50), 3: (12.91, 77.51), 9: (13.5, 78.0)}.items():
        G.add_node(n, lat=lat, lon=lon)
    G.add_edge(1, 2, highway="primary")
    G.add_edge(2, 1, highway="primary")                # reverse direction drawn once
    G.add_edge(2, 3, highway="residential")
    G.add_edge(3, 9, highway="primary")                # leaves the box
    major, minor = vz.road_context(G, [12.90, 12.91], [77.50, 77.51])
    assert len(major) == 1 and len(minor) == 1
    assert vz.road_context(G, [12.90, 12.91], [77.50, 77.51], max_minor=0)[1] == []


def test_route_corridor_tiles_and_near():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "car", Path(__file__).resolve().parents[1] / "scripts" / "collect_along_routes.py")
    car = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(car)
    pts = car.densify([(12.900, 77.500), (12.900, 77.525)])      # ~2.7 km east-west
    assert len(pts) > 100
    tiles, near = car.corridor(pts)
    assert len(tiles) == 3                                        # crosses 77.50-77.51-77.52-77.53
    assert near(12.9003, 77.512, 40)                              # ~33 m north of the route
    assert not near(12.9010, 77.512, 40)                          # ~110 m away
