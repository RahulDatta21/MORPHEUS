// Google-Maps-style extras (uses map, tiles, $, L, choose, MODE, ROUTE_CACHE ... from app.js):
//   Layers panel (Default / Satellite, Air quality on roads, Road hazards), "What's here?" in the
//   map-click popup, my location, scale bar, travel times on the mode buttons, Share links
//   (?from=&to=&mode=), and "/" to search.
"use strict";

const escM = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ------------------------------------------------------------------ base maps + scale
tiles["Satellite"] = L.layerGroup([
  L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    { maxZoom: 19, attribution: "Imagery &copy; Esri, Maxar, Earthstar Geographics | Road graph &copy; OpenStreetMap contributors (ODbL)" }),
  L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
    { maxZoom: 19 }),
]);
L.control.scale({ position: "bottomright", imperial: false }).addTo(map);
let BASE = "Street (Esri)";
function setBase(name) {
  if (name === BASE) return;
  map.removeLayer(tiles[BASE]);
  tiles[name].addTo(map);
  tiles[name].bringToBack && tiles[name].bringToBack();
  BASE = name;
}

// ------------------------------------------------------------------ overlays
// road colouring sits under the routes (overlayPane is z 400), hazard dots above them
map.createPane("aqiPane").style.zIndex = 350;
map.createPane("hazPane").style.zIndex = 450;
const canvas = L.canvas({ padding: 0.3, pane: "aqiPane" });
const hazCanvas = L.canvas({ padding: 0.3, pane: "hazPane" });
const aqiLayer = L.layerGroup();
const hazardLayer = L.layerGroup();
const AQI_BANDS = [[50, "#1e8e3e", "Good"], [100, "#7cb342", "Satisfactory"], [200, "#f9ab00", "Moderate"],
                   [300, "#e8710a", "Poor"], [400, "#d93025", "Very poor"], [1e9, "#8e24aa", "Severe"]];
const aqiColour = (a) => AQI_BANDS.find((b) => a <= b[0])[1];
let aqiOn = false, hazOn = false, aqiReq = 0;

async function refreshAqi() {
  if (!aqiOn) return;
  const note = $("#lay-aqi-note");
  if (map.getZoom() < 13) {
    aqiLayer.clearLayers();
    note.textContent = "Zoom in to see each road's air quality.";
    return;
  }
  const b = map.getBounds(), my = ++aqiReq;
  note.textContent = "Loading…";
  try {
    const r = await fetch(`/api/layer/aqi?s=${b.getSouth()}&w=${b.getWest()}&n=${b.getNorth()}&e=${b.getEast()}`);
    const d = await r.json();
    if (my !== aqiReq || !aqiOn) return;
    if (!r.ok) { note.textContent = d.error; return; }
    aqiLayer.clearLayers();
    for (const [la1, lo1, la2, lo2, a] of d.segments) {
      L.polyline([[la1, lo1], [la2, lo2]], { renderer: canvas, pane: "aqiPane", color: aqiColour(a), weight: 4, opacity: 0.85, interactive: false })
        .addTo(aqiLayer);
    }
    note.textContent = `Estimated AQI (${d.period}); ${d.shown < d.total_in_view ? `longest ${d.shown} of ${d.total_in_view}` : d.shown} road segments.`;
  } catch (e) { note.textContent = "Could not load the air-quality layer."; }
}
map.on("moveend", refreshAqi);

async function loadHazards() {
  const note = $("#lay-haz-note");
  note.textContent = "Loading…";
  try {
    const r = await fetch("/api/layer/hazards");
    const d = await r.json();
    if (!r.ok) { note.textContent = d.error; return; }
    hazardLayer.clearLayers();
    const n = {};
    for (const p of d.points) {
      n[p.cls] = (n[p.cls] || 0) + 1;
      const big = p.cls !== "speed_breaker";
      L.circleMarker([p.lat, p.lon], { renderer: hazCanvas, pane: "hazPane", radius: big ? 7 : 3.5, color: "#fff", weight: big ? 2 : 1,
        fillColor: d.colours[p.cls], fillOpacity: 0.95 })
        .bindPopup(`<b>${p.cls.replace("_", " ")}</b><br>confidence ${p.weight} · ${p.n_obs} observation(s)<br>` +
                   `source: ${escM(p.sources)}<br>last seen: ${escM(p.last_seen)}`)
        .addTo(hazardLayer);
    }
    note.textContent = `${n.pothole || 0} potholes, ${n.crack || 0} cracks, ${n.speed_breaker || 0} speed breakers.`;
  } catch (e) { note.textContent = "Could not load hazards."; }
}

// ------------------------------------------------------------------ Layers panel (bottom-left)
const LayersCtl = L.Control.extend({
  options: { position: "bottomleft" },
  onAdd() {
    const div = L.DomUtil.create("div", "layers-ctl");
    div.innerHTML = `
      <button class="layers-btn" title="Map type and details">&#9638; Layers</button>
      <div class="layers-panel" hidden>
        <div class="lp-title">Map type</div>
        <div class="lp-types">
          <button data-base="Street (Esri)" class="on"><span class="th th-map"></span>Default</button>
          <button data-base="Satellite"><span class="th th-sat"></span>Satellite</button>
          <button data-base="OpenStreetMap"><span class="th th-osm"></span>OSM</button>
        </div>
        <div class="lp-title">Map details</div>
        <label><input type="checkbox" id="lay-aqi"> Air quality on roads</label>
        <div class="lp-note" id="lay-aqi-note"></div>
        <div class="lp-legend" id="lay-aqi-legend" hidden>${AQI_BANDS.slice(0, 5).map((b) => `<span><i style="background:${b[1]}"></i>${b[2]}</span>`).join("")}</div>
        <label><input type="checkbox" id="lay-haz"> Potholes &amp; road hazards</label>
        <div class="lp-note" id="lay-haz-note"></div>
        <label><input type="checkbox" id="lay-places" checked> Area markers</label>
      </div>`;
    L.DomEvent.disableClickPropagation(div);
    L.DomEvent.disableScrollPropagation(div);
    const panel = div.querySelector(".layers-panel");
    div.querySelector(".layers-btn").onclick = () => { panel.hidden = !panel.hidden; };
    div.querySelectorAll("[data-base]").forEach((b) => b.onclick = () => {
      setBase(b.dataset.base);
      div.querySelectorAll("[data-base]").forEach((x) => x.classList.toggle("on", x === b));
    });
    div.querySelector("#lay-aqi").onchange = (e) => {
      aqiOn = e.target.checked;
      $("#lay-aqi-legend").hidden = !aqiOn;
      if (aqiOn) { aqiLayer.addTo(map); refreshAqi(); } else { map.removeLayer(aqiLayer); $("#lay-aqi-note").textContent = ""; }
    };
    div.querySelector("#lay-haz").onchange = (e) => {
      hazOn = e.target.checked;
      if (hazOn) { hazardLayer.addTo(map); loadHazards(); } else { map.removeLayer(hazardLayer); $("#lay-haz-note").textContent = ""; }
    };
    div.querySelector("#lay-places").onchange = (e) => (e.target.checked ? placeLayer.addTo(map) : map.removeLayer(placeLayer));
    return div;
  },
});
new LayersCtl().addTo(map);

// ------------------------------------------------------------------ my location
let meMarker = null;
const LocateCtl = L.Control.extend({
  options: { position: "bottomright" },
  onAdd() {
    const b = L.DomUtil.create("button", "locate-btn");
    b.title = "Show my location";
    b.innerHTML = "&#9678;";
    L.DomEvent.disableClickPropagation(b);
    b.onclick = () => {
      if (!navigator.geolocation) { msg("This browser cannot share your location.", "err"); return; }
      b.classList.add("busy");
      navigator.geolocation.getCurrentPosition((pos) => {
        b.classList.remove("busy");
        const ll = [pos.coords.latitude, pos.coords.longitude];
        meMarker && map.removeLayer(meMarker);
        meMarker = L.layerGroup([
          L.circle(ll, { radius: pos.coords.accuracy, color: "#1a73e8", weight: 1, fillOpacity: 0.12 }),
          L.circleMarker(ll, { radius: 8, color: "#fff", weight: 3, fillColor: "#1a73e8", fillOpacity: 1 }),
        ]).addTo(map);
        map.setView(ll, 16);
        const v = `${ll[0].toFixed(5)}, ${ll[1].toFixed(5)}`;
        if (!$("#from").value.trim()) choose("from", v);
        else msg(`Your location: ${v}. Click the blue dot to use it.`);
        meMarker.eachLayer((l) => l.on && l.on("click", (e) => map.fire("click", { latlng: e.latlng })));
      }, (err) => {
        b.classList.remove("busy");
        msg(`Could not get your location (${err.message}).`, "err");
      }, { enableHighAccuracy: true, timeout: 10000 });
    };
    return b;
  },
});
new LocateCtl().addTo(map);

// ------------------------------------------------------------------ What's here? (map click)
const prevPopup = window.extraPopup;
window.extraPopup = (div, ll) => {
  const info = document.createElement("div");
  info.className = "whats-here";
  info.textContent = "Looking up this spot…";
  div.insertBefore(info, div.children[1]);
  fetch(`/api/whatshere?lat=${ll.lat}&lon=${ll.lng}`).then((r) => r.json()).then((d) => {
    const parts = [];
    if (d.road) parts.push(`<b>${escM(d.road)}</b>${d.road_type ? ` <span class="wh-dim">(${escM(d.road_type)})</span>` : ""}`);
    else if (d.road_m != null) parts.push(`<b>Unnamed road</b>`);
    if (d.near_place) parts.push(`<span class="wh-dim">${d.near_place.m < 1000 ? `${d.near_place.m} m` : `${(d.near_place.m / 1000).toFixed(1)} km`} from ${escM(d.near_place.name)}</span>`);
    if (d.aqi != null) parts.push(`Air: <span class="aqi-chip" style="background:${aqiColour(d.aqi)}">AQI ${d.aqi}</span> ${escM(d.aqi_band)}` +
      ` <span class="wh-dim">· green cover ${escM(d.green_cover)}</span>`);
    const hz = d.hazards_400m || {};
    const hzText = ["pothole", "crack", "speed_breaker"].filter((c) => hz[c]).map((c) => `${hz[c]} ${c.replace("_", " ")}${hz[c] > 1 ? "s" : ""}`).join(", ");
    parts.push(`Within 400 m: ${hzText || "no mapped hazards"}`);
    info.innerHTML = parts.join("<br>");
  }).catch(() => { info.textContent = ""; });
  if (prevPopup) prevPopup(div, ll);
};

// ------------------------------------------------------------------ travel time on every mode button
// (not "optimal": a background NSGA-II run per trip would slow every other request)
const MODE_NAMES = ["shortest", "greenest", "safest"];
function setChip(mode, text) {
  const b = document.querySelector(`.mode[data-mode="${mode}"]`);
  let sp = b.querySelector(".eta");
  if (!sp) { sp = document.createElement("span"); sp.className = "eta"; b.appendChild(sp); }
  sp.textContent = text;
}
function clearChips() { document.querySelectorAll(".mode .eta").forEach((e) => e.remove()); }
["#from", "#to"].forEach((id) => $(id).addEventListener("input", clearChips));
let chipPair = "";
async function fillChips(data) {
  const from = $("#from").value, to = $("#to").value, pair = `${from}|${to}`;
  if (pair !== chipPair) { clearChips(); chipPair = pair; }
  setChip(data.mode, fmtTime(data.routes[0].time_min));
  for (const m of MODE_NAMES) {
    if (m === data.mode) continue;
    const url = routeUrl(m, from, to);
    let d = ROUTE_CACHE.get(url);
    if (!d) {
      setChip(m, "…");
      try {
        const r = await fetch(url);
        if (r.status === 503) {   // that road graph is still loading: try again shortly
          setTimeout(() => { if (`${$("#from").value}|${$("#to").value}` === pair) fillChips(data); }, 6000);
          continue;
        }
        if (!r.ok) { setChip(m, "–"); continue; }
        d = await r.json();
        ROUTE_CACHE.set(url, d);
      } catch (e) { setChip(m, ""); continue; }
    }
    if (`${$("#from").value}|${$("#to").value}` !== pair) return;   // user moved on
    setChip(m, fmtTime(d.routes[0].time_min));
  }
}

// ------------------------------------------------------------------ share links + URL state
function shareUrl(data) {
  const q = new URLSearchParams({ from: $("#from").value, to: $("#to").value, mode: data.mode });
  if (data.mode === "greenest") q.set("strength", STRENGTH);
  if (data.mode === "safest") q.set("avoid", AVOID);
  if (data.mode === "optimal") q.set("prefer", PREFER);
  return `${location.origin}/?${q}`;
}
window.afterDraw = (data, res) => {
  const url = shareUrl(data);
  history.replaceState(null, "", url.slice(location.origin.length));
  const btn = res.querySelector("#share");
  btn.onclick = async () => {
    try { await navigator.clipboard.writeText(url); btn.textContent = "✔ Link copied"; }
    catch (e) { prompt("Copy this link:", url); }
    setTimeout(() => (btn.innerHTML = "&#128279; Share"), 2000);
  };
  fillChips(data);
};

function applyUrl() {
  const q = new URLSearchParams(location.search);
  if (!q.get("from") || !q.get("to")) return;
  const go = () => {
    if (!PLACES.length) return setTimeout(go, 300);
    const seg = (id, v) => { const b = document.querySelector(`#${id} button[data-s="${v}"]`); b && b.click(); };
    if (q.get("strength")) seg("seg-strength", q.get("strength"));
    if (q.get("avoid")) seg("seg-avoid", q.get("avoid"));
    if (q.get("prefer")) seg("seg-prefer", q.get("prefer"));
    const mb = document.querySelector(`.mode[data-mode="${q.get("mode")}"]`);
    if (mb) mb.click();
    $("#from").value = q.get("from");
    $("#to").value = q.get("to");
    showEndpoints();
    route(true);
  };
  go();
}
applyUrl();

// ------------------------------------------------------------------ keyboard: "/" to search
document.addEventListener("keydown", (e) => {
  if (e.key === "/" && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) {
    e.preventDefault();
    $("#from").focus();
  }
});
