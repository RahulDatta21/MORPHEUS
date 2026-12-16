// Bengaluru Route Planner: map, live area suggestions and route display.
"use strict";

const $ = (s) => document.querySelector(s);
let PLACES = [];
let BY_KIND = [];   // PLACES with main areas first, for the unfiltered list
let MODE = "shortest";
let STRENGTH = "balanced";
let AVOID = "normal";
let PREFER = "balanced";
const PREFER_HINT = {
  balanced: "NSGA-II finds every Pareto-optimal route; this picks the one closest to the best on distance, time, clean air and safety. Takes 3–30 s the first time.",
  air: "Same Pareto front; clean air counts three times as much in the pick.",
  safety: "Same Pareto front; avoiding potholes and hazards counts three times as much.",
  time: "Same Pareto front; travel time counts three times as much.",
};
// measured on 23 trips whose shortest route crosses a mapped pothole (README, safest route)
const AVOID_HINT = {
  normal: "One pothole is worth a 1 km detour: avoids about 3 in 4 mapped potholes, about +4% distance.",
  strong: "One pothole is worth 3 km: avoids about 9 in 10, about +7% distance (up to +27%).",
  maximum: "Avoids every mapped pothole it can: about +13% distance (up to +50%).",
};
// measured on the 9 named trips (README, Green route); a guide, not a promise for every trip
const STRENGTH_HINT = {
  low: "Small detours only: about +2% distance, mean AQI about −2.",
  balanced: "About +5% distance for mean AQI about −5 (up to −15).",
  strong: "Avoids polluted roads hardest: about +8% distance (up to +35%), mean AQI about −6.",
};
const PIN_RE = /^\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?\s*$/;

// ------------------------------------------------------------------ map
const map = L.map("map", { zoomControl: false }).setView([12.9716, 77.5946], 12);
L.control.zoom({ position: "bottomright" }).addTo(map);
const tiles = {
  "Street (Esri)": L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
    { maxZoom: 19, attribution: "Tiles &copy; Esri | Road graph &copy; OpenStreetMap contributors (ODbL)" }),
  "OpenStreetMap": L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    { maxZoom: 19, attribution: "&copy; OpenStreetMap contributors" }),
};
tiles["Street (Esri)"].addTo(map);
// base maps and overlays are switched from the Layers panel in maps.js

const placeLayer = L.layerGroup().addTo(map);
const routeLayer = L.layerGroup().addTo(map);
const markerLayer = L.layerGroup().addTo(map);
let routeLines = [];

function endMarker(lat, lon, isSrc, label) {
  return L.circleMarker([lat, lon], {
    radius: 8, weight: 3, color: isSrc ? "#202124" : "#fff",
    fillColor: isSrc ? "#fff" : "#d93025", fillOpacity: 1,
  }).bindTooltip((isSrc ? "Source: " : "Destination: ") + label);
}

// keep routes clear of the panel: on the left on wide screens, at the bottom on narrow ones
function fitPad() {
  const panel = $("#panel");
  if (window.innerWidth <= 700)
    return { paddingTopLeft: [40, 50], paddingBottomRight: [40, panel.offsetHeight + 30] };
  return { paddingTopLeft: [panel.offsetWidth + 40, 50], paddingBottomRight: [50, 50] };
}

function showEndpoints() {
  markerLayer.clearLayers();
  const pts = [];
  for (const [id, isSrc] of [["from", true], ["to", false]]) {
    const p = lookup($("#" + id).value);
    if (p) { endMarker(p.lat, p.lon, isSrc, p.name).addTo(markerLayer); pts.push([p.lat, p.lon]); }
  }
  if (pts.length === 2 && !routeLines.length) map.fitBounds(pts, fitPad());
  else if (pts.length === 1 && !routeLines.length) map.setView(pts[0], 13);
}

// click on the map: drop a pin and offer it as source or destination
map.on("click", (e) => {
  const v = `${e.latlng.lat.toFixed(5)}, ${e.latlng.lng.toFixed(5)}`;
  const div = document.createElement("div");
  div.className = "pinpop";
  div.innerHTML = `<div>${v}</div>`;
  for (const [id, label] of [["from", "Set as source"], ["to", "Set as destination"]]) {
    const b = document.createElement("button");
    b.textContent = label;
    b.onclick = () => { choose(id, v); map.closePopup(); };
    div.appendChild(b);
  }
  if (window.extraPopup) window.extraPopup(div, e.latlng);   // feedback.js: report / flag road
  L.popup().setLatLng(e.latlng).setContent(div).openOn(map);
});

// ------------------------------------------------------------------ suggestions
function lookup(text) {
  text = (text || "").trim();
  if (PIN_RE.test(text)) {
    const [lat, lon] = text.split(",").map(Number);
    return { name: text, lat, lon, kind: "dropped pin" };
  }
  return PLACES.find((p) => p.name.toLowerCase() === text.toLowerCase()) || null;
}

// Score how well `query` matches `name`. Lower is better; null = no match.
// 0 name starts with query, 1 a word starts with it, 2 contains it, 3+ letters appear in order.
function score(name, query) {
  const n = name.toLowerCase(), q = query.toLowerCase();
  const i = n.indexOf(q);
  if (i === 0) return { s: 0, idx: range(0, q.length) };
  if (i > 0) {
    // prefer a later occurrence that starts a word ("Nagar" in "RT Nagar")
    let j = i;
    while (j > 0 && /[a-z0-9]/.test(n[j - 1])) { j = n.indexOf(q, j + 1); if (j < 0) break; }
    if (j > 0) return { s: 1, idx: range(j, j + q.length) };
    return { s: 2, idx: range(i, i + q.length) };
  }
  // fuzzy: every typed character in order (spaces ignored), e.g. "rtngr" -> "RT Nagar"
  const qs = q.replace(/\s+/g, "");
  const idx = [];
  let k = 0, gaps = 0, last = -1;
  for (let c = 0; c < n.length && k < qs.length; c++) {
    if (n[c] === qs[k]) { if (last >= 0) gaps += c - last - 1; idx.push(c); last = c; k++; }
  }
  if (k === qs.length && qs.length) return { s: 3 + gaps / 100, idx };
  return null;
}
const range = (a, b) => Array.from({ length: b - a }, (_, i) => a + i);

function highlight(name, idx) {
  const set = new Set(idx);
  let out = "";
  for (let i = 0; i < name.length; i++) {
    const ch = name[i].replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
    out += set.has(i) ? `<b>${ch}</b>` : ch;
  }
  return out;
}

const ICON = {
  "area": "&#9679;", "air-quality station": "&#9729;", "pothole demo": "&#9888;", "dropped pin": "&#128205;",
  "bus stop": "&#128655;", "park": "&#127795;", "lake": "&#128167;", "industrial area": "&#127981;",
};
// with equally good text matches, main areas come before landmarks and bus stops
const KIND_RANK = { "area": 0, "pothole demo": 1, "industrial area": 2, "park": 3, "lake": 3,
                    "air-quality station": 4, "bus stop": 5 };
const kr = (p) => KIND_RANK[p.kind] ?? 3;
const MAX_ROWS = 150;   // rows drawn at once; the header still counts every match

function suggestions(query) {
  query = query.trim();
  if (!query) {
    const rec = recents().map((n) => PLACES.find((p) => p.name === n) || (PIN_RE.test(n) ? lookup(n) : null)).filter(Boolean);
    const seen = new Set(rec.map((p) => p.name));
    const items = rec.map((p) => ({ p, idx: [], recent: true })).concat(BY_KIND.filter((p) => !seen.has(p.name)).map((p) => ({ p, idx: [] })));
    return { head: rec.length ? `Recent, then all ${PLACES.length} places` : `All available places (${PLACES.length})`, items };
  }
  if (PIN_RE.test(query)) return { head: "Map coordinates", items: [{ p: lookup(query), idx: [] }], matched: true };
  const hits = [];
  for (const p of PLACES) {
    const m = score(p.name, query);
    if (m) hits.push({ p, idx: m.idx, s: m.s });
  }
  hits.sort((a, b) => Math.floor(a.s) - Math.floor(b.s) || kr(a.p) - kr(b.p) || a.s - b.s ||
                      a.p.name.localeCompare(b.p.name));
  if (hits.length) return { head: `${hits.length} matching place${hits.length > 1 ? "s" : ""}`, items: hits, matched: true };
  // nothing matches: keep the list visible so the user can still pick an area
  return { head: `No place matches "${query}" – all available places`, items: BY_KIND.map((p) => ({ p, idx: [] })) };
}

function setupField(id) {
  const input = $("#" + id), list = $(`#${id}-list`);
  let active = -1, items = [], hasMatch = false;

  function render() {
    const { head, items: its, matched } = suggestions(input.value);
    items = its;
    hasMatch = !!matched;
    active = input.value.trim() && matched ? 0 : -1;   // a typo highlights nothing, so Enter picks nothing
    const shown = its.slice(0, MAX_ROWS);
    const more = its.length - shown.length;
    list.innerHTML = `<li class="head">${head.replace(/</g, "&lt;")}</li>` + shown.map((it, i) =>
      `<li role="option" data-i="${i}" class="${i === active ? "active" : ""}">
         <span class="pin">${it.recent ? "&#128339;" : ICON[it.p.kind] || "&#9679;"}</span>
         <span class="txt"><div class="nm">${highlight(it.p.name, it.idx)}</div>
         <div class="kind">${it.p.kind}</div></span></li>`).join("") +
      (more > 0 ? `<li class="head">+ ${more} more – keep typing to narrow down</li>` : "");
    open();
  }
  function open() { list.classList.add("open"); input.setAttribute("aria-expanded", "true"); }
  function close() { list.classList.remove("open"); input.setAttribute("aria-expanded", "false"); }
  function move(d) {
    if (!items.length) return;
    active = (active + d + items.length) % items.length;
    list.querySelectorAll("li[data-i]").forEach((li) => li.classList.toggle("active", +li.dataset.i === active));
    list.querySelector(`li[data-i="${active}"]`).scrollIntoView({ block: "nearest" });
  }

  input.addEventListener("input", render);          // re-filter on every character typed or deleted
  input.addEventListener("focus", render);
  input.addEventListener("click", render);
  input.addEventListener("blur", () => setTimeout(close, 150));
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); list.classList.contains("open") ? move(1) : render(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); move(-1); }
    else if (e.key === "Escape") close();
    else if (e.key === "Enter") {
      e.preventDefault();
      if (list.classList.contains("open") && active >= 0) choose(id, items[active].p.name);
      else if (lookup(input.value)) { close(); maybeRoute(); }
      else if (hasMatch) choose(id, items[0].p.name);
    }
  });
  list.addEventListener("mousedown", (e) => {
    const li = e.target.closest("li[data-i]");
    if (!li) return;
    e.preventDefault();
    choose(id, items[+li.dataset.i].p.name);
  });
  return { close };
}

const fields = { from: setupField("from"), to: setupField("to") };

const recents = () => JSON.parse(localStorage.getItem("recentPlaces") || "[]");
function addRecent(name) {
  const r = [name, ...recents().filter((n) => n !== name)].slice(0, 6);
  localStorage.setItem("recentPlaces", JSON.stringify(r));
}

function choose(id, name) {
  addRecent(name);
  $("#" + id).value = name;
  fields[id].close();
  clearRoutes();
  showEndpoints();
  if (id === "from" && !$("#to").value.trim()) $("#to").focus();
  else maybeRoute();
}

document.querySelectorAll(".clear").forEach((b) => b.addEventListener("click", () => {
  const input = $("#" + b.dataset.for);
  input.value = "";
  clearRoutes();
  showEndpoints();
  input.focus();
}));

$("#swap").addEventListener("click", () => {
  const a = $("#from").value;
  $("#from").value = $("#to").value;
  $("#to").value = a;
  clearRoutes();
  showEndpoints();
  maybeRoute();
});

document.querySelectorAll(".mode").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".mode").forEach((x) => x.classList.toggle("active", x === b));
  MODE = b.dataset.mode;
  showStrength();
  maybeRoute();
}));

$("#go").addEventListener("click", () => route(true));

function showStrength() {
  $("#strength").hidden = MODE !== "greenest";
  $("#strength-hint").textContent = STRENGTH_HINT[STRENGTH] || "";
  $("#avoid").hidden = MODE !== "safest";
  $("#avoid-hint").textContent = AVOID_HINT[AVOID] || "";
  $("#prefer").hidden = MODE !== "optimal";
  $("#prefer-hint").textContent = PREFER_HINT[PREFER] || "";
}
function segmented(id, set) {
  const buttons = document.querySelectorAll(`#${id} button`);
  buttons.forEach((b) => b.addEventListener("click", () => {
    set(b.dataset.s);
    buttons.forEach((x) => {
      x.classList.toggle("active", x === b);
      x.setAttribute("aria-checked", String(x === b));
    });
    showStrength();
    maybeRoute();
  }));
}
segmented("seg-strength", (v) => { STRENGTH = v; });
segmented("seg-avoid", (v) => { AVOID = v; });
segmented("seg-prefer", (v) => { PREFER = v; });

// ------------------------------------------------------------------ routing
function msg(text, cls = "info") { const m = $("#message"); m.className = cls; m.innerHTML = text; }

function clearRoutes() {
  LAST = null;
  routeLayer.clearLayers();
  routeLines = [];
  $("#results").innerHTML = "";
  msg("");
}

function maybeRoute() { if (lookup($("#from").value) && lookup($("#to").value)) route(false); }

// accept a typed name that is not exact by taking the best suggestion
function resolveField(id) {
  const input = $("#" + id);
  if (lookup(input.value)) return true;
  const s = suggestions(input.value);
  if (s.matched) { input.value = s.items[0].p.name; return true; }
  return false;
}

let reqId = 0;
// responses by URL: switching back to a mode (or a time already fetched for the mode chips) is instant
const ROUTE_CACHE = new Map();
function routeUrl(mode, from, to) {
  const extra = mode === "greenest" ? `&strength=${STRENGTH}` : mode === "safest" ? `&avoid=${AVOID}`
    : mode === "optimal" ? `&prefer=${PREFER}` : "";
  return `/api/route?mode=${mode}&from=${encodeURIComponent(from)}&to=${encodeURIComponent(to)}${extra}`;
}
async function route(explicit) {
  if (!resolveField("from") || !resolveField("to")) {
    if (explicit) msg("Choose a source and a destination from the suggestions.", "err");
    return;
  }
  showEndpoints();
  const from = $("#from").value, to = $("#to").value, my = ++reqId;
  $("#go").disabled = true;
  msg(MODE === "optimal" ? "Running NSGA-II: evolving routes towards the Pareto front…" : `Finding the ${MODE} route…`);
  try {
    const url = routeUrl(MODE, from, to);
    const hit = ROUTE_CACHE.get(url);
    if (hit) { draw(hit); return; }
    const r = await fetch(url);
    const data = await r.json();
    if (my !== reqId) return;
    if (r.status === 503 && data.loading) {
      clearRoutes();
      msg(`${data.error.replace("Try again in a moment.", "")} Retrying automatically…`);
      setTimeout(() => { if (my === reqId) route(false); }, 4000);
      return;
    }
    if (!r.ok) { clearRoutes(); msg(data.error, "err"); return; }
    ROUTE_CACHE.set(url, data);
    draw(data);
  } catch (e) {
    if (my === reqId) msg("Could not reach the route server. Is web/server.py running?", "err");
  } finally {
    if (my === reqId) $("#go").disabled = false;
  }
}

let LAST = null;   // last route response (for selecting alternatives, sharing, mode times)

// Google-style: the selected route is drawn in its colour on top, alternatives in grey; clicking
// a grey line or a card selects it.
function drawLines(data, sel) {
  routeLayer.clearLayers();
  const order = data.routes.map((_, i) => i).filter((i) => i !== sel).concat([sel]);
  for (const i of order) {
    const rt = data.routes[i], on = i === sel;
    routeLayer.addLayer(L.polyline(rt.line, { color: on ? "#fff" : "#9aa0a6", weight: on ? 10 : 8, opacity: on ? 1 : 0.7 }));
    const line = L.polyline(rt.line, { color: on ? rt.colour : "#bdc1c6", weight: on ? 6 : 5, opacity: 1 })
      .bindTooltip(`${rt.name}: ${fmtTime(rt.time_min)}, ${rt.dist_km} km`, { sticky: true })
      .on("click", (e) => { L.DomEvent.stopPropagation(e); selectRoute(i); });
    routeLayer.addLayer(line);
  }
  for (const h of data.hazards || []) {
    L.circleMarker([h.lat, h.lon], { radius: 5, color: "#fff", weight: 1, fillColor: h.colour, fillOpacity: 0.95 })
      .bindTooltip(`${h.cls.replace("_", " ")} (p=${h.weight})`).addTo(routeLayer);
  }
}

const STEP_ICON = { start: "&#11014;", straight: "&#11014;", "slight-right": "&#11008;", "slight-left": "&#11009;",
  right: "&#10162;", left: "&#11013;", uturn: "&#8630;", arrive: "&#128205;" };
function fmtDist(m) { return m >= 1000 ? `${(m / 1000).toFixed(1)} km` : `${Math.round(m / 10) * 10} m`; }

function selectRoute(i) {
  if (!LAST) return;
  LAST.sel = i;
  drawLines(LAST, i);
  document.querySelectorAll("#results .card").forEach((c) => c.classList.toggle("sel", +c.dataset.i === i));
}

function draw(data) {
  clearRoutes();
  LAST = data; data.sel = 0;
  drawLines(data, 0);
  routeLines = data.routes.map((rt, i) => i);
  const all = data.routes.flatMap((rt) => rt.line);
  showEndpoints();

  const res = $("#results");
  let html = `<div class="res-head"><span>${esc0(data.origin.name)} &rarr; ${esc0(data.destination.name)}</span>
    <button class="share" id="share" title="Copy a link to this route">&#128279; Share</button></div>`;
  if (data.note) html += `<div class="note">${data.note}</div>`;
  if (data.hazards && data.hazards.length)
    html += `<div class="legend"><span><i style="background:#dc2626"></i>pothole</span>
             <span><i style="background:#f59e0b"></i>crack</span>
             <span><i style="background:#7c3aed"></i>speed breaker</span></div>`;
  data.routes.forEach((rt, i) => {
    const stats = Object.entries(rt.stats).map(([k, v]) => `<span>${k}</span><span>${v}</span>`).join("");
    const steps = (rt.steps || []).map((st, k) => `<li data-k="${k}"><span class="si">${STEP_ICON[st.icon] || "&#8226;"}</span>
        <span class="st">${esc0(st.text)}</span><span class="sd">${st.dist_m ? fmtDist(st.dist_m) : ""}</span></li>`).join("");
    html += `<div class="card ${i === 0 ? "sel" : ""}" data-i="${i}" style="border-left-color:${rt.colour}">
      <div class="top"><span class="nm">${rt.name}</span><span class="tm">${fmtTime(rt.time_min)}</span></div>
      <div class="km">${rt.dist_km} km${i === 0 ? ' <span class="best">best</span>' : ""}</div>
      ${stats ? `<div class="stats">${stats}</div>` : ""}
      ${steps ? `<button class="steps-btn">Directions (${rt.steps.length - 1} steps) &#9662;</button><ol class="steps" hidden>${steps}</ol>` : ""}</div>`;
  });
  const graph = data.graph === "city" ? "Bengaluru Urban road graph" : "central Bengaluru road graph";
  html += `<div class="note">${graph}; computed in ${data.compute_s} s.` +
    (data.period ? ` Air quality: ${data.period}.` : "") +
    ` Points snapped ${data.snap_m[0]} m / ${data.snap_m[1]} m to the nearest road. Times are free-flow estimates (no traffic).</div>`;
  res.innerHTML = html;
  if (window.afterRoute) window.afterRoute(data, res);   // feedback.js: "which would you take?"
  if (window.afterDraw) window.afterDraw(data, res);     // maps.js: share, mode times, history
  if (all.length) map.fitBounds(all, fitPad());   // after the cards: the panel height is final
  msg("");

  res.querySelectorAll(".card").forEach((c) => c.addEventListener("click", (e) => {
    if (e.target.closest(".steps-btn, .steps")) return;
    const i = +c.dataset.i;
    selectRoute(i);
    map.fitBounds(data.routes[i].line, fitPad());
  }));
  res.querySelectorAll(".steps-btn").forEach((b) => b.addEventListener("click", () => {
    const ol = b.nextElementSibling;
    ol.hidden = !ol.hidden;
    b.textContent = b.textContent.replace(/[▾▴]$/, ol.hidden ? "▾" : "▴");
    selectRoute(+b.closest(".card").dataset.i);
  }));
  res.querySelectorAll(".steps li").forEach((li) => li.addEventListener("click", () => {
    const rt = data.routes[+li.closest(".card").dataset.i], st = rt.steps[+li.dataset.k];
    map.setView([st.lat, st.lon], 17);
    L.popup({ autoPan: false }).setLatLng([st.lat, st.lon]).setContent(esc0(st.text)).openOn(map);
  }));
}
const esc0 = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function fmtTime(min) {
  if (min == null) return "";
  return min >= 60 ? `${Math.floor(min / 60)} h ${Math.round(min % 60)} min` : `${Math.round(min)} min`;
}

// ------------------------------------------------------------------ startup
async function init() {
  try {
    PLACES = (await (await fetch("/api/places")).json()).places;
  } catch (e) {               // server not up yet: try again shortly
    $("#status").className = "status error";
    $("#status").textContent = "Server offline";
    setTimeout(init, 3000);
    return;
  }
  BY_KIND = PLACES.slice().sort((a, b) => kr(a) - kr(b) || a.name.localeCompare(b.name));
  for (const p of PLACES.filter((p) => p.kind === "area")) {   // dots for main areas only
    L.circleMarker([p.lat, p.lon], { radius: 4, color: "#5f6368", weight: 1, fillColor: "#fff", fillOpacity: 1 })
      .bindTooltip(p.name).on("click", (e) => {
        L.DomEvent.stopPropagation(e);
        const div = document.createElement("div");
        div.className = "pinpop";
        div.innerHTML = `<div><b>${p.name}</b></div>`;
        for (const [id, label] of [["from", "Set as source"], ["to", "Set as destination"]]) {
          const b = document.createElement("button");
          b.textContent = label;
          b.onclick = () => { choose(id, p.name); map.closePopup(); };
          div.appendChild(b);
        }
        L.popup().setLatLng([p.lat, p.lon]).setContent(div).openOn(map);
      }).addTo(placeLayer);
  }
  pollStatus();
}

async function pollStatus() {
  const el = $("#status");
  try {
    const s = await (await fetch("/api/status")).json();
    if (s.central === "ready" && ["ready", "disabled"].includes(s.city) && ["ready", "disabled", "error"].includes(s.city_green)) {
      el.className = "status ready";
      el.textContent = s.city !== "ready" ? "Central routes ready"
        : s.city_green === "ready" ? "All routes ready" : "City-wide green route unavailable";
      return;
    }
    if (s.central === "error" || s.city === "error") {
      el.className = "status error";
      el.textContent = s.central === "ready" ? "Safest route unavailable" : "Graph load error";
      return;
    }
    el.className = "status loading";
    el.textContent = s.central !== "ready" ? "Loading road graph…"
      : s.city !== "ready" ? "City-wide routes loading…" : "City-wide green route loading…";
  } catch (e) { el.className = "status error"; el.textContent = "Server offline"; }
  setTimeout(pollStatus, 3000);
}

init();
