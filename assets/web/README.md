# Bundled web libraries (offline maps)

`src/visualization.py` copies these files into every saved route map, so the maps draw without
internet. They are the exact versions folium links from its CDNs.

| file | library | licence |
|---|---|---|
| leaflet.js, leaflet.css | Leaflet 1.9.3 | BSD-2-Clause |
| leaflet.awesome-markers.js/.css | Leaflet.awesome-markers 2.0.2 | MIT |
| leaflet.awesome.rotate.min.css | folium templates | MIT |
| jquery-3.7.1.min.js | jQuery 3.7.1 | MIT |
| bootstrap.bundle.min.js, bootstrap.min.css | Bootstrap 5.2.2 | MIT |

Not bundled (still loaded from the web, optional): the icon fonts (Font Awesome, Glyphicons)
used for the play/stop marker symbols, and the basemap tiles.
