"""Folium (Leaflet) maps of routes on OpenStreetMap tiles, with ODbL attribution."""
from __future__ import annotations

import re
from pathlib import Path

import folium
import networkx as nx
from pyproj import Transformer

from src.road_network import OSM_ATTRIBUTION, PROJECT_ROOT
from src.routes import RouteResult


# Basemap (background) tile providers, all keyless. The ROUTE is always computed from our own
# OSM graph; the basemap is only the picture underneath.
# tile.openstreetmap.org (volunteer-run) blocks some clients - notably VS Code's HTML preview
# webview - with "Access blocked" 403 tiles, so the default is Esri's street map and the
# others are offered in the layer switcher (top-right). CARTO was tried and dropped: it now
# requires an API key.
TILE_PROVIDERS = {
    "esri_street": {
        "tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/"
                 "MapServer/tile/{z}/{y}/{x}",
        "attr": "Basemap tiles &copy; Esri &mdash; Sources: Esri, HERE, Garmin, USGS, "
                "OpenStreetMap contributors, and the GIS User Community",
        "name": "Esri World Street Map"},
    "osm": {
        "tiles": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        "attr": OSM_ATTRIBUTION, "name": "OpenStreetMap (blocked in VS Code preview)"},
    "osm_fr": {
        "tiles": "https://{s}.tile.openstreetmap.fr/osmfr/{z}/{x}/{y}.png",
        "attr": f"{OSM_ATTRIBUTION}, tiles by OpenStreetMap France", "name": "OSM France"},
}
DEFAULT_TILES = "esri_street"


# --------------------------------------------------------------------------- offline maps
# The maps must work in a demo without internet. Two things make that possible:
#  * the JavaScript/CSS libraries (Leaflet, its marker plugin, jQuery, Bootstrap) are copied INTO
#    each HTML file from assets/web/ instead of being loaded from a CDN;
#  * the main roads around the route are drawn from our own OSM graph ("roads (offline)"), so
#    the street layout shows even when the basemap tiles can't be downloaded.
WEB_ASSETS = PROJECT_ROOT / "assets" / "web"
MAJOR_ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary",
               "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}


def _is_major(hwy) -> bool:
    return any(h in MAJOR_ROADS for h in (hwy if isinstance(hwy, list) else [hwy]))


def road_context(G: nx.DiGraph, lats: list, lons: list, margin: float = 0.01,
                 max_minor: int = 12000) -> tuple[list, list]:
    """Straight segments [(lat, lon), (lat, lon)] of the roads inside the route's bounding box
    (plus `margin` degrees, ~1 km): the street layout to draw when basemap tiles are unavailable.
    Returns (major, minor); minor roads are included only if there are at most `max_minor` of
    them (short trips), so long cross-city maps stay small."""
    la0, la1, lo0, lo1 = min(lats) - margin, max(lats) + margin, min(lons) - margin, max(lons) + margin
    inside = {n for n, d in G.nodes(data=True)
              if "lat" in d and la0 <= d["lat"] <= la1 and lo0 <= d["lon"] <= lo1}
    major, minor, seen = [], [], set()
    for u, v, d in G.edges(data=True):
        if u in inside and v in inside and (v, u) not in seen:
            seen.add((u, v))
            seg = [(G.nodes[u]["lat"], G.nodes[u]["lon"]), (G.nodes[v]["lat"], G.nodes[v]["lon"])]
            (major if _is_major(d.get("highway")) else minor).append(seg)
    return major, (minor if len(minor) <= max_minor else [])


def _add_road_context(m: folium.Map, G: nx.DiGraph, lats: list, lons: list) -> None:
    major, minor = road_context(G, lats, lons)
    if major or minor:
        fg = folium.FeatureGroup(name="roads (offline, from our OSM graph)")
        if minor:
            folium.PolyLine(minor, color="#9ca3af", weight=1.5, opacity=0.9).add_to(fg)
        if major:
            folium.PolyLine(major, color="#6b7280", weight=3, opacity=0.9).add_to(fg)
        fg.add_to(m)


def inline_web_assets(html_path: Path) -> int:
    """Replace the CDN <script>/<link> tags of a saved folium map with the files in assets/web/,
    so the map draws without internet. Returns how many were inlined (fonts/icons stay remote)."""
    if not WEB_ASSETS.exists():
        return 0
    html, n = html_path.read_text(encoding="utf-8"), 0
    for f in WEB_ASSETS.iterdir():
        name = re.escape(f.name)
        body = f.read_text(encoding="utf-8")
        if f.suffix == ".js":
            body = body.replace("</script", "<\\/script")
            pat = r'<script src="[^"]*/' + name + r'"></script>'
            new = "<script>" + body + "</script>"
        elif f.suffix == ".css":
            pat = r'<link[^>]*href="[^"]*/' + name + r'"[^>]*/?>'
            new = "<style>" + body + "</style>"
        else:
            continue
        html, k = re.subn(pat, lambda _m, new=new: new, html)
        n += k
    html_path.write_text(html, encoding="utf-8")
    return n


def _save(m: folium.Map, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out_path))
    inline_web_assets(out_path)
    return out_path


def route_latlon(G: nx.DiGraph, route: RouteResult) -> list[tuple[float, float]]:
    """Route polyline in (lat, lon), following each edge's geometry where available."""
    tr = Transformer.from_crs(G.graph["crs"], "EPSG:4326", always_xy=True)
    pts: list[tuple[float, float]] = []
    for u, v in route.edges:
        geom = G[u][v].get("geometry")
        if geom is not None:
            seg = [(lat, lon) for lon, lat in (tr.transform(x, y) for x, y in geom.coords)]
        else:
            seg = [(G.nodes[u]["lat"], G.nodes[u]["lon"]), (G.nodes[v]["lat"], G.nodes[v]["lon"])]
        pts.extend(seg if not pts else seg[1:])
    if not pts and route.path:
        n = route.path[0]
        pts = [(G.nodes[n]["lat"], G.nodes[n]["lon"])]
    return pts


def compare_map(G: nx.DiGraph, routes: list[tuple[RouteResult, str, str]], out_path: str | Path,
                origin_label: str = "Origin", destination_label: str = "Destination",
                notes: str = "", tiles: str = DEFAULT_TILES, markers: list | None = None,
                data_note: str = "air quality: KSPCB CAAQMS (estimated per road)") -> Path:
    """Several routes on one map. routes: [(RouteResult, colour, label), ...].

    markers: optional [(lat, lon, colour, tooltip), ...] drawn as small circles (e.g. hazards)."""
    first = route_latlon(G, routes[0][0])
    m = folium.Map(location=first[len(first) // 2], zoom_start=13, tiles=None, control_scale=True)
    for key in [tiles] + [k for k in TILE_PROVIDERS if k != tiles]:
        tp = TILE_PROVIDERS[key]
        folium.TileLayer(tp["tiles"], attr=tp["attr"], name=tp["name"], max_zoom=19,
                         subdomains="abc", show=(key == tiles)).add_to(m)
    lats, lons, rows = [], [], []
    for r, _, _ in routes:
        pts_ = route_latlon(G, r)
        lats += [p[0] for p in pts_]
        lons += [p[1] for p in pts_]
    _add_road_context(m, G, lats, lons)
    for r, colour, label in routes:
        pts = route_latlon(G, r)
        fg = folium.FeatureGroup(name=label)
        folium.PolyLine(pts, color=colour, weight=6, opacity=0.8,
                        tooltip=f"{label}: {r.distance_m / 1000:.2f} km").add_to(fg)
        fg.add_to(m)
        rows.append(f'<span style="color:{colour}">&#9644;</span> {label}')
    if markers:
        fg = folium.FeatureGroup(name=f"flags ({len(markers)})")
        for lat, lon, colour, tip in markers:
            folium.CircleMarker((lat, lon), radius=5, color=colour, fill=True, fill_opacity=0.9,
                                weight=1, tooltip=tip).add_to(fg)
        fg.add_to(m)
    folium.Marker(first[0], tooltip=origin_label, icon=folium.Icon(color="green", icon="play")).add_to(m)
    folium.Marker(first[-1], tooltip=destination_label, icon=folium.Icon(color="red", icon="stop")).add_to(m)
    legend = ('<div style="position:fixed;bottom:30px;left:10px;z-index:9999;background:white;'
              'padding:8px 10px;border:1px solid #888;font:13px sans-serif;max-width:420px">'
              f'<b>{origin_label} &rarr; {destination_label}</b><br>' + "<br>".join(rows) +
              (f"<br>{notes}" if notes else "") +
              f'<br>Road graph {OSM_ATTRIBUTION}; {data_note}</div>')
    m.get_root().html.add_child(folium.Element(legend))
    folium.LayerControl(position="topright", collapsed=True).add_to(m)
    m.fit_bounds([(min(lats), min(lons)), (max(lats), max(lons))])
    return _save(m, out_path)


def route_map(G: nx.DiGraph, route: RouteResult, out_path: str | Path,
              origin_label: str = "Origin", destination_label: str = "Destination",
              query_points: tuple | None = None, color: str = "#2563eb",
              tiles: str = DEFAULT_TILES) -> Path:
    """Save an HTML map with the route, origin/destination markers and OSM attribution.

    query_points: optional ((lat, lon), (lat, lon)) of the un-snapped input coordinates.
    tiles: key of TILE_PROVIDERS (default works when the HTML is opened as a local file).
    """
    if tiles not in TILE_PROVIDERS:
        raise ValueError(f"unknown tiles {tiles!r}; choose from {list(TILE_PROVIDERS)}")
    pts = route_latlon(G, route)
    if not pts:
        raise ValueError("route has no path to draw")
    m = folium.Map(location=pts[len(pts) // 2], zoom_start=13, tiles=None, control_scale=True)
    # Selected basemap first and shown; the rest are switchable in the layer control.
    for key in [tiles] + [k for k in TILE_PROVIDERS if k != tiles]:
        tp = TILE_PROVIDERS[key]
        folium.TileLayer(tp["tiles"], attr=tp["attr"], name=tp["name"], max_zoom=19,
                         subdomains="abc", show=(key == tiles)).add_to(m)
    _add_road_context(m, G, [p[0] for p in pts], [p[1] for p in pts])
    tip = (f"{route.algorithm}: {route.distance_m / 1000:.2f} km, "
           f"~{route.time_s / 60:.1f} min (inferred speeds, no traffic)")
    folium.PolyLine(pts, color=color, weight=6, opacity=0.85, tooltip=tip).add_to(m)
    folium.Marker(pts[0], tooltip=f"{origin_label} (snapped node {route.origin})",
                  icon=folium.Icon(color="green", icon="play")).add_to(m)
    folium.Marker(pts[-1], tooltip=f"{destination_label} (snapped node {route.destination})",
                  icon=folium.Icon(color="red", icon="stop")).add_to(m)
    if query_points:
        for (lat, lon), lbl in zip(query_points, (origin_label, destination_label)):
            folium.CircleMarker((lat, lon), radius=5, color="black", fill=True,
                                tooltip=f"{lbl}: input coordinate (approximate)").add_to(m)
    legend = ('<div style="position:fixed;bottom:30px;left:10px;z-index:9999;background:white;'
              'padding:8px 10px;border:1px solid #888;font:13px sans-serif;">'
              f'<b>{origin_label} &rarr; {destination_label}</b><br>{tip}<br>'
              f'Road graph &amp; route data {OSM_ATTRIBUTION}</div>')
    m.get_root().html.add_child(folium.Element(legend))
    folium.LayerControl(position="topright", collapsed=True).add_to(m)
    lats = [p[0] for p in pts]
    lons = [p[1] for p in pts]
    m.fit_bounds([(min(lats), min(lons)), (max(lats), max(lons))])
    return _save(m, out_path)
