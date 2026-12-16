// /models: one transit-style diagram for the four routes, then a panel per route with its
// model, its scores and the feedback that shapes it. Data: /api/model/overview, /api/model/green,
// /api/model/hazard. Charts: charts.js.
"use strict";

const $ = (s, r = document) => r.querySelector(s);
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const C = (n) => Charts.css(n);
const N = (x, d = 2) => Charts.fmtNum(x, d);
const pct = (x) => (x == null ? "–" : `${Math.round(100 * x)}%`);
const int = (x) => (x == null ? "–" : Math.round(x).toLocaleString("en-IN"));
const when = (ts) => esc((ts || "").slice(0, 16).replace("T", " "));
const who = (u) => {
  const t = String(u || "").replace(/^web:/, "") || "anonymous", m = t.match(/^([^:]+):(.+)$/);
  return esc(m ? `${m[1]} (${m[2].replace(/_/g, " ")})` : t);
};
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

const DATA = { ov: null, green: null, hz: null };
const LINES = [
  { key: "short", name: "Shortest", c: "--short" },
  { key: "green", name: "Greenest", c: "--green" },
  { key: "safe", name: "Safest", c: "--safe" },
  { key: "opt", name: "Optimal", c: "--opt" },
];

// ------------------------------------------------------------------ reviewer name, map theme
const user = () => localStorage.getItem("reviewer") || "";
$("#who").value = user();
$("#who").addEventListener("change", (e) => localStorage.setItem("reviewer", e.target.value.trim()));
const isDark = () => getComputedStyle(document.documentElement).colorScheme === "dark";
function syncThemeButton() {
  $("#theme-label").textContent = isDark() ? "Day map" : "Night map";
  $("#theme").setAttribute("aria-pressed", String(isDark()));
}
$("#theme").addEventListener("click", () => {
  document.documentElement.dataset.theme = isDark() ? "light" : "dark";
  localStorage.setItem("theme", document.documentElement.dataset.theme);
  syncThemeButton();
  renderAll();
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { syncThemeButton(); renderAll(); });
syncThemeButton();

async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user: user(), ...body }) });
  const d = await r.json().catch(() => ({ error: `The server answered ${r.status}.` }));
  if (!r.ok) throw new Error(d.error || `The server answered ${r.status}.`);
  return d;
}
async function getJSON(u) {
  const r = await fetch(u);
  if (!r.ok) throw new Error(`${u} answered ${r.status}`);
  return r.json();
}

// ------------------------------------------------------------------ tabs (line key + diagram)
let TAB = "green";
function showTab(name, scroll) {
  TAB = name;
  document.querySelectorAll("#key button").forEach((b) => {
    const on = b.dataset.tab === name;
    b.setAttribute("aria-selected", String(on));
    b.tabIndex = on ? 0 : -1;
  });
  document.querySelectorAll(".panel").forEach((p) => (p.hidden = p.id !== `panel-${name}`));
  history.replaceState(null, "", `#${name}`);
  renderDiagram();
  requestAnimationFrame(() => Charts.redraw());
  if (scroll) $(".key").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}
document.querySelectorAll("#key button").forEach((b) => {
  b.addEventListener("click", () => showTab(b.dataset.tab));
  b.addEventListener("keydown", (e) => {   // arrow keys move between tabs
    const keys = LINES.map((l) => l.key), i = keys.indexOf(b.dataset.tab);
    const j = e.key === "ArrowRight" ? (i + 1) % 4 : e.key === "ArrowLeft" ? (i + 3) % 4 : -1;
    if (j < 0) return;
    e.preventDefault();
    showTab(keys[j]);
    $(`#key button[data-tab="${keys[j]}"]`).focus();
  });
});

// ------------------------------------------------------------------ chart <-> numbers toggle
document.querySelectorAll(".view").forEach((b) => b.addEventListener("click", () => {
  const fig = b.closest(".fig"), tbl = $(".tbl", fig), showNumbers = tbl.hidden;
  tbl.hidden = !showNumbers;
  fig.querySelectorAll(":scope > .chart, :scope > .legend").forEach((e) => (e.hidden = showNumbers));
  b.textContent = showNumbers ? "Show chart" : "Show numbers";
  if (!showNumbers) Charts.redraw();
}));
function table(chartId, head, rows, numCols = []) {
  const fig = document.getElementById(chartId).closest(".fig");
  $(".tbl", fig).innerHTML = `<div class="tbl-wrap"><table><thead><tr>${head.map((h, i) =>
    `<th class="${numCols.includes(i) ? "num" : ""}" scope="col">${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows.map((r) =>
    `<tr>${r.map((c, i) => `<td class="${numCols.includes(i) ? "num" : ""}">${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
const draw = (id, type, opts) => Charts.draw(document.getElementById(id), type, opts);
const empty = (id, text) => { document.getElementById(id).innerHTML = `<p class="empty">${text}</p>`; };

// ------------------------------------------------------------------ the transit diagram
function lineFigures() {
  const o = DATA.ov, f = { short: "Loading…", green: "Loading…", safe: "Loading…", opt: "Loading…" };
  if (!o) return f;
  const b = o.benchmark?.summary;
  if (b) f.short = `A* searches ${b.expansion_reduction_median_ratio.toFixed(1)}× fewer junctions than Dijkstra, same answer`;
  if (o.ml) f.green = `AQI model explains ${pct(o.ml.r2.model)} of the variation at unseen stations; the city average ${pct(o.ml.r2.baseline)}`;
  const c = o.hazards?.classes || {};
  f.safe = `${int(c.pothole?.count ?? 0)} potholes, ${int(c.crack?.count ?? 0)} cracks and ${int(c.speed_breaker?.count ?? 0)} speed breakers on the map`;
  const t = o.optimal?.trips || [];
  f.opt = t.length ? `${int(t.reduce((a, x) => a + x.front_size, 0))} Pareto-optimal routes found on ${t.length} trips`
    : "Run scripts/run_optimal.py to see results";
  return f;
}
let drawnOnce = false;
function renderDiagram() {
  const svg = $("#diagram"), NS = "http://www.w3.org/2000/svg", figs = lineFigures();
  const mk = (parent, tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text != null) e.textContent = text;
    parent.appendChild(e);
    return e;
  };
  svg.innerHTML = "";
  if (!drawnOnce) { svg.classList.add("draw"); drawnOnce = true; } else svg.classList.remove("draw");
  const ys = [60, 130, 200, 270], y0 = [141, 157, 173, 189], X0 = 70, X1 = 1050, SX = 340;
  LINES.forEach((l, i) => {
    const ty = ys[i], s0 = y0[i], d0 = Math.abs(ty - s0);
    const d = `M${X0},${s0} H110 L${110 + d0},${ty} H${X1 - 40 - d0} L${X1 - 40},${s0} H${X1}`;
    const a = mk(svg, "a", { href: `#${l.key}`, "aria-label": `Open ${l.name}: ${figs[l.key]}` });
    if (TAB === l.key) a.setAttribute("aria-current", "true");
    a.addEventListener("click", (e) => { e.preventDefault(); showTab(l.key, true); });
    mk(a, "path", { d, class: "ln-hit" });
    mk(a, "path", { d, class: "ln", pathLength: 1, style: `stroke: var(${l.c})` });
    const on = TAB === l.key;
    mk(a, "circle", { cx: SX, cy: ty, r: on ? 9 : 7, class: "st", style: on ? `fill: var(${l.c}); stroke: var(--ink)` : "" });
    mk(a, "text", { x: SX + 22, y: ty - 26, class: "st-name" }, l.name);
    mk(a, "text", { x: SX + 22, y: ty - 10, class: "st-fig" }, figs[l.key]);
    if (on) mk(a, "text", { x: SX - 16, y: ty - 16, class: "here", "text-anchor": "end" }, "Showing");
  });
  mk(svg, "rect", { x: X0 - 13, y: 128, width: 26, height: 74, rx: 13, class: "term" });
  mk(svg, "rect", { x: X1 - 13, y: 128, width: 26, height: 74, rx: 13, class: "term" });
  mk(svg, "text", { x: X0, y: 226, "text-anchor": "middle", class: "term-label" }, "From");
  mk(svg, "text", { x: X1, y: 226, "text-anchor": "middle", class: "term-label" }, "To");
  // narrow screens: the same lines as a list
  $("#diagram-list").innerHTML = LINES.map((l) => `<li><a href="#${l.key}" data-tab="${l.key}">
    <span class="sw" style="background: var(${l.c})"></span><b>${l.name}</b><span>${esc(figs[l.key])}</span></a></li>`).join("");
  document.querySelectorAll("#diagram-list a").forEach((a) => a.addEventListener("click", (e) => {
    e.preventDefault(); showTab(a.dataset.tab, true);
  }));
}

function renderBadges() {
  const g = DATA.green, h = DATA.hz, t = DATA.ov?.optimal?.trips || [];
  $("#badge-green").textContent = g ? plural((g.feed || []).length, "response", "responses") : "";
  $("#badge-safe").textContent = h && h.pending_review ? `${h.pending_review} to review` : "";
  $("#badge-opt").textContent = t.length ? plural(t.length, "trip", "trips") : "";
}

// ------------------------------------------------------------------ SHORTEST
function renderShort() {
  const b = DATA.ov?.benchmark;
  if (!b || !b.summary) {
    $("#b-facts").innerHTML = "";
    empty("ch-bench", "No benchmark yet. Run scripts/run_benchmark.py.");
    empty("ch-bench-time", "No benchmark yet.");
    return;
  }
  const s = b.summary, same = b.pairs.filter((p) => p.same).length;
  $("#b-facts").innerHTML = `
    <div><b>${s.expansion_reduction_median_ratio.toFixed(1)}×</b><span>fewer junctions searched than Dijkstra (median trip)</span></div>
    <div><b>${s.speedup_ratio_of_medians.toFixed(1)}×</b><span>faster than Dijkstra (median search time)</span></div>
    <div><b>${same} of ${s.n_pairs}</b><span>trips with exactly the same route length from all three</span></div>
    <div><b>${N(s.max_cost_diff_astar_dijkstra_m, 1)} m</b><span>largest difference between A* and Dijkstra</span></div>`;
  const pts = b.pairs.flatMap((p, i) => {
    const tip = `<div>Trip ${i + 1}: ${N(p.km, 1)} km in a straight line</div><div>A*: <b>${int(p.astar)}</b> junctions, ${N(p.astar_ms, 0)} ms</div>` +
      `<div>Dijkstra: <b>${int(p.dijkstra)}</b> junctions, ${N(p.dijkstra_ms, 0)} ms</div>`;
    return [{ x: p.km, y: p.dijkstra, g: "dij", tip }, { x: p.km, y: p.astar, g: "astar", tip }];
  });
  draw("ch-bench", "scatter", { title: "Junctions searched per trip", height: 330, points: pts,
    xLabel: "Straight-line distance of the trip (km)", yLabel: "Junctions searched",
    groups: [{ key: "dij", name: "Dijkstra", color: C("--neutral"), r: 3.6, ring: 1 },
      { key: "astar", name: "A*", color: C("--short"), r: 3.6, ring: 1 }] });
  table("ch-bench", ["Trip", "Straight line (km)", "A* junctions", "Dijkstra junctions", "A* ms", "Dijkstra ms", "networkx ms", "Same length"],
    b.pairs.map((p, i) => [i + 1, N(p.km, 2), int(p.astar), int(p.dijkstra), N(p.astar_ms, 1), N(p.dijkstra_ms, 1), N(p.nx_ms, 1), p.same ? "yes" : "no"]),
    [0, 1, 2, 3, 4, 5, 6]);
  $("#bench-cap").textContent = `${s.n_pairs} random trips at least 2 km apart. Median: A* ${int(s.astar_expanded_median)} junctions, Dijkstra ${int(s.dijkstra_expanded_median)}. Dijkstra spreads out in every direction; A* heads for the destination.`;
  const rows = [["A* (ours)", s.astar_runtime_ms_median, s.astar_runtime_ms_p95, C("--short")],
    ["Dijkstra (ours)", s.dijkstra_runtime_ms_median, s.dijkstra_runtime_ms_p95, C("--neutral")],
    ["networkx Dijkstra", s.nx_runtime_ms_median, s.nx_runtime_ms_p95, C("--neutral")]];
  draw("ch-bench-time", "hbar", { title: "Median search time", series: [{ name: "Median", color: C("--neutral") }],
    rows: rows.map(([l, m, p95, c]) => ({ label: l, values: [m], colors: [c], note: `1 in 20 trips takes over ${N(p95, 0)} ms` })),
    fmt: (v) => `${N(v, 0)} ms`, fmtTick: (v) => N(v, 0), barH: 16 });
  table("ch-bench-time", ["Search", "Median ms", "95th percentile ms"], rows.map(([l, m, p]) => [l, N(m, 1), N(p, 1)]), [1, 2]);
}

// ------------------------------------------------------------------ GREENEST
const W = ["alpha", "beta", "gamma"];
const WSYM = { alpha: "α", beta: "β", gamma: "γ" };
const WNAME = { alpha: "Pollution above the clean level", beta: "Lack of greenery", gamma: "Chance of AQI over 100" };
const GREEN_RAMP = { light: ["#e3f1e8", "#c3e2cd", "#97cba8", "#64ae80", "#3b9262", "#1e7b4f", "#135a38"],
  dark: ["#14251c", "#173826", "#1d5235", "#256d46", "#33905c", "#57b07c", "#91d1a9"] };

function renderGreen() {
  const s = DATA.green;
  if (!s) { empty("ch-weights", "Could not load the green model status."); return; }
  $("#g-formula").textContent = `cost = length × (1 + α·max(0, AQI − ${s.clean_aqi})/100 + β·(1 − green cover) + γ·P(AQI > 100))`;
  draw("ch-weights", "hbar", { title: "Route weights",
    series: [{ name: "In use", color: C("--green") }, { name: "Default", color: C("--neutral") }],
    rows: W.map((k) => ({ label: `${WSYM[k]}  ${WNAME[k]}`, values: [+s.weights[k], +s.defaults[k]] })), fmt: (v) => N(v) });
  table("ch-weights", ["Weight", "What it prices", "In use", "Default"], W.map((k) => [WSYM[k], WNAME[k], N(+s.weights[k], 3), N(+s.defaults[k], 3)]), [2, 3]);
  const by = s.learned && s.learned.reviewed_by ? `, applied by ${String(s.learned.reviewed_by).replace(/^web:/, "")}${s.learned.edited_by_hand ? " after editing by hand" : ""}` : "";
  $("#g-source").textContent = `How much detour one unit of each factor is worth. In use: ${s.source}${by}.`;

  renderFeedSummary(s);
  const fit = $("#g-fit");
  fit.disabled = s.n_preferences < 3;
  fit.title = s.n_preferences < 3 ? "Needs at least 3 route choices" : "";
  $("#g-flags").textContent = s.apply.pending_flags ? `Apply ${plural(s.apply.pending_flags, "new road report", "new road reports")}` : "Apply road reports";
  $("#g-reset").disabled = !s.learned;
  $("#g-reset").title = s.learned ? "" : "Already using the defaults";
  const m = $("#g-msg");
  if (!m.dataset.sticky) m.textContent = s.apply.status === "running" ? "Updating the routes…" : s.apply.last ? `Last applied ${s.apply.last.at}.` : "";

  renderFeed();
}

// ------------------------------------------------------------------ feedback: tally, charts, timeline
// Times are shown in Bengaluru time. Demo records (scripts/make_demo_feedback.py) carry no per-entry tag;
// only real feedback reaches the models.
const TZ = "Asia/Kolkata";
const dayKey = (ts) => new Date(ts).toLocaleDateString("en-CA", { timeZone: TZ });          // 2026-12-16
const dayLong = (k) => new Date(`${k}T12:00:00+05:30`).toLocaleDateString("en-GB", { timeZone: TZ, weekday: "short", day: "numeric", month: "short" });
const clock = (ts) => new Date(ts).toLocaleTimeString("en-GB", { timeZone: TZ, hour: "2-digit", minute: "2-digit" });
let FEED_FILTER = "all", FEED_SHOWN = 30;

function renderFeedSummary(s) {
  const feed = s.feed || [];
  const ch = feed.filter((x) => x.kind === "choice"), rp = feed.filter((x) => x.kind === "report");
  const people = new Set(feed.map((x) => x.user)).size;
  $("#g-tally").innerHTML = `<div><b>${ch.length}</b><span>route choices</span></div>
    <div><b>${rp.length}</b><span>road reports</span></div><div title="Anonymous feedback counts as one person"><b>${people}</b><span>people</span></div>`;
  if (ch.length) {
    const g = ch.filter((x) => x.chosen === "greenest").length;
    draw("ch-choices", "segbar", { title: "Route choices", parts: [
      { label: "Took the greenest", value: g, color: C("--green"), ink: isDark() ? "#10171b" : "#ffffff" },
      { label: "Took the shortest", value: ch.length - g, color: C("--neutral"), ink: "#1c2b33" }] });
  } else empty("ch-choices", "No route choices yet. Ask the planner for a greenest route and answer “Which route would you take?”");
  if (rp.length) {
    const gr = rp.filter((x) => x.label === "green").length;
    draw("ch-report-split", "segbar", { title: "Road reports", parts: [
      { label: "Greener than the map", value: gr, color: C("--green"), ink: isDark() ? "#10171b" : "#ffffff" },
      { label: "Dirtier than the map", value: rp.length - gr, color: C("--safe"), ink: isDark() ? "#10171b" : "#ffffff" }] });
  } else empty("ch-report-split", "No road reports yet. Click a road on the map to report one.");
  const demo = (s.demo?.choices || 0) + (s.demo?.reports || 0);
  $("#g-choice-cap").textContent = (demo ? `Includes ${demo} generated demo records. ` : "") +
    `Fitting new weights uses only the ${plural(s.n_preferences, "real route choice", "real route choices")}` +
    (s.n_preferences < 3 ? ` and needs at least 3.` : ".");
}

function renderFeed() {
  const s = DATA.green;
  if (!s) return;
  const feed = s.feed || [];
  const demo = feed.filter((x) => x.synthetic).length;
  $("#g-feed-note").textContent = demo
    ? `Newest first, in Bengaluru time. Includes ${demo} generated demo entries; the route weights and road costs learn only from the ${feed.length - demo} real ${feed.length - demo === 1 ? "entry" : "entries"}.`
    : `${feed.length} entries, newest first. Times are Bengaluru time.`;

  // ---- per day, stacked
  if (feed.length) {
    const keys = feed.map((x) => dayKey(x.ts)).sort();
    const days = [];
    for (let d = new Date(`${keys[0]}T12:00:00+05:30`); dayKey(d) <= keys[keys.length - 1]; d = new Date(d.getTime() + 864e5)) days.push(dayKey(d));
    const count = (k, kind) => feed.filter((x) => x.kind === kind && dayKey(x.ts) === k).length;
    const ch = days.map((k) => count(k, "choice")), rp = days.map((k) => count(k, "report"));
    draw("ch-feed-days", "vbar", { title: "Feedback per day", height: 230, stacked: true, labelEvery: 3, labels: false,
      cats: days.map((k) => ({ label: new Date(`${k}T12:00:00+05:30`).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: TZ }), note: dayLong(k) })),
      series: [{ name: "Route choices", color: C("--green"), values: ch }, { name: "Road reports", color: C("--safe"), values: rp }], fmt: (v) => N(v, 0) });
    table("ch-feed-days", ["Day", "Route choices", "Road reports", "Total"], days.map((k, i) => [dayLong(k), ch[i], rp[i], ch[i] + rp[i]]), [1, 2, 3]);
    const tot = days.map((_, i) => ch[i] + rp[i]), peak = tot.indexOf(Math.max(...tot)), zero = tot.filter((v) => v === 0).length;
    $("#feed-days-cap").textContent = `${dayLong(days[0])} to ${dayLong(days[days.length - 1])}. Busiest day ${dayLong(days[peak])} with ${tot[peak]}; ${plural(zero, "day", "days")} with none.`;
  } else empty("ch-feed-days", "No feedback yet.");

  // ---- readings against the model
  const rd = feed.filter((x) => x.kind === "report" && x.aqi != null && x.model_aqi != null);
  if (rd.length) {
    const pts = rd.map((x) => ({ x: x.model_aqi, y: x.aqi, g: x.label === "green" ? "greener" : "dirtier",
      tip: `<div>${esc(x.place ? `Near ${x.place}` : "Road report")}${x.road ? `, ${esc(x.road)}` : ""}</div><div>Their reading <b>${N(x.aqi, 0)}</b>, model <b>${N(x.model_aqi, 0)}</b></div>` +
        (x.note ? `<div class="tip-note">“${esc(x.note)}”</div>` : "") + `<div class="tip-note">${dayLong(dayKey(x.ts))}</div>` }));
    draw("ch-readings", "scatter", { title: "Readings against the model", height: 300, points: pts, diag: "same as the model",
      xLabel: "Model AQI for that road", yLabel: "Reading from the person",
      groups: [{ key: "greener", name: "Reported greener", color: C("--green"), r: 5 }, { key: "dirtier", name: "Reported dirtier", color: C("--safe"), r: 5 }] });
    table("ch-readings", ["Day", "Near", "Said", "Their reading", "Model", "Note"], rd.map((x) => [dayLong(dayKey(x.ts)), x.place || "–",
      x.label === "green" ? "greener" : "dirtier", N(x.aqi, 0), N(x.model_aqi, 0), x.note || ""]), [3, 4]);
    const over = rd.filter((x) => x.label !== "green" && x.aqi > x.model_aqi).length, nd = rd.filter((x) => x.label !== "green").length;
    const hi = rd.reduce((a, b) => (b.aqi > a.aqi ? b : a));
    $("#readings-cap").textContent = `${plural(rd.length, "report", "reports")} came with a reading from a portable monitor. ${over} of ${nd} people who said “dirtier” measured more than the model. Highest: ${N(hi.aqi, 0)}${hi.place ? ` near ${hi.place}` : ""}. Readings are shown next to the model, but only the greener or dirtier label changes a road's cost.`;
  } else empty("ch-readings", "No road report has come with an AQI reading yet.");

  // ---- share taking the greener route, by detour
  const ch = feed.filter((x) => x.kind === "choice" && x.extra_pct != null);
  if (ch.length) {
    const B = [["Under 1%", -Infinity, 1], ["1 to 3%", 1, 3], ["3 to 6%", 3, 6], ["Over 6%", 6, Infinity]];
    const rows = B.map(([l, lo, hi]) => { const g = ch.filter((x) => x.extra_pct >= lo && x.extra_pct < hi); return [l, g.length, g.filter((x) => x.chosen === "greenest").length]; });
    draw("ch-detour", "vbar", { title: "Greener route taken", height: 236, max: 1,
      cats: rows.map(([l, n]) => ({ label: l, sub: `${n} ${n === 1 ? "trip" : "trips"}`, note: `${n} route choices with this extra distance` })),
      series: [{ name: "Took the greenest", color: C("--green"), values: rows.map(([, n, g]) => (n ? g / n : null)) }],
      fmt: (v) => pct(v), fmtTick: (v) => pct(v) });
    table("ch-detour", ["Extra distance of the greener route", "Choices", "Took the greenest", "Share"], rows.map(([l, n, g]) => [l, n, g, n ? pct(g / n) : "–"]), [1, 2, 3]);
    // say what the data shows, not what we expect: compare the smallest and largest detours
    const filled = rows.filter(([, n]) => n >= 3);
    let trend = "Too few choices yet to see a pattern.";
    if (filled.length >= 2) {
      const a = filled[0][2] / filled[0][1], b = filled[filled.length - 1][2] / filled[filled.length - 1][1];
      trend = b < a - 0.1 ? `People take it less often as the detour grows: ${pct(a)} for the smallest detours, ${pct(b)} for the largest.`
        : b > a + 0.1 ? `Oddly, people take it more often when the detour is larger (${pct(a)} against ${pct(b)}).`
        : `No clear link between the detour and the choice yet (${pct(a)} against ${pct(b)}).`;
    }
    $("#detour-cap").textContent = `Grouped by how much longer the greener route is than the shortest. ${trend}`;
  } else empty("ch-detour", "No route choices yet.");

  renderTimeline();
}

function entryHTML(x) {
  const by = `<p class="who">${who(x.user)}</p>`;
  if (x.kind === "choice") {
    const g = x.chosen === "greenest";
    const gain = x.aqi_shortest != null && x.aqi_greenest != null ? x.aqi_shortest - x.aqi_greenest : null;
    const detail = x.extra_pct != null ? ` The greener route was <span class="num-chip">${x.extra_pct > 0 ? "+" : ""}${N(x.extra_pct, 1)}%</span> distance` +
      (gain != null ? ` for <span class="num-chip">${gain >= 0 ? "−" : "+"}${N(Math.abs(gain), 1)}</span> average AQI.` : ".") : "";
    return `<li class="entry choice" style="--dot: var(${g ? "--green" : "--neutral"})"><time datetime="${esc(x.ts)}">${clock(x.ts)}</time><div>
      <p class="what">Took the <b>${x.chosen}</b> route from ${esc(x.from || "?")} to ${esc(x.to || "?")}.${detail}</p>
      ${x.comment ? `<p class="said"><q>${esc(x.comment)}</q></p>` : ""}${by}</div></li>`;
  }
  const green = x.label === "green";
  const where = [x.road, x.place ? `near ${x.place}` : null].filter(Boolean).join(", ") || "an unnamed road";
  const reading = x.aqi != null ? ` Their reading <span class="num-chip">${N(x.aqi, 0)}</span>, model <span class="num-chip">${N(x.model_aqi, 0)}</span>.`
    : x.model_aqi != null ? ` Model says <span class="num-chip">${N(x.model_aqi, 0)}</span>.` : "";
  return `<li class="entry report" style="--dot: var(${green ? "--green" : "--safe"})"><time datetime="${esc(x.ts)}">${clock(x.ts)}</time><div>
    <p class="what">Reported <b>${green ? "greener" : "dirtier"}</b> than the map: ${esc(where)}.${reading}</p>
    ${x.note ? `<p class="said"><q>${esc(x.note)}</q></p>` : ""}${by}</div></li>`;
}

function renderTimeline() {
  const feed = (DATA.green?.feed || []).filter((x) =>
    FEED_FILTER === "all" ? true : FEED_FILTER === "choice" || FEED_FILTER === "report" ? x.kind === FEED_FILTER
      : FEED_FILTER === "dirtier" ? x.kind === "report" && x.label !== "green"
      : FEED_FILTER === "greener" ? x.kind === "report" && x.label === "green"
      : Boolean(x.comment || x.note));
  if (!feed.length) { $("#g-feed").innerHTML = `<p class="empty">Nothing here yet.</p>`; $("#g-feed-more").hidden = true; return; }
  const shown = feed.slice(0, FEED_SHOWN), groups = [];
  for (const x of shown) {
    const k = dayKey(x.ts);
    if (!groups.length || groups[groups.length - 1].k !== k) groups.push({ k, items: [] });
    groups[groups.length - 1].items.push(x);
  }
  const perDay = {};
  feed.forEach((x) => { const k = dayKey(x.ts); perDay[k] = (perDay[k] || 0) + 1; });
  $("#g-feed").innerHTML = groups.map((g) => `<section class="feed-day"><h4>${dayLong(g.k)}<span>${plural(perDay[g.k], "entry", "entries")}</span></h4>
    <ol>${g.items.map(entryHTML).join("")}</ol></section>`).join("");
  const more = $("#g-feed-more");
  more.hidden = feed.length <= FEED_SHOWN;
  more.textContent = `Show ${Math.min(30, feed.length - FEED_SHOWN)} more of ${feed.length - FEED_SHOWN}`;
}
document.querySelectorAll(".feed-filters button").forEach((b) => b.addEventListener("click", () => {
  FEED_FILTER = b.dataset.f; FEED_SHOWN = 30;
  document.querySelectorAll(".feed-filters button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  renderTimeline();
}));
$("#g-feed-more").addEventListener("click", () => { FEED_SHOWN += 30; renderTimeline(); });

function renderAir() {
  const o = DATA.ov;
  if (!o || !o.air) { for (const id of ["ch-air", "ch-stations"]) empty(id, "No station data found."); return; }
  const M = o.air.months;
  const mon = (m) => new Date(`${m}-01T00:00`).toLocaleString("en-GB", { month: "short" });
  const full = (m) => new Date(`${m}-01T00:00`).toLocaleString("en-GB", { month: "long", year: "numeric" });
  draw("ch-air", "line", { title: "City AQI per month", height: 270, x: M.map((m) => mon(m.month)), xFull: M.map((m) => full(m.month)),
    series: [{ name: "City average", color: C("--green"), values: M.map((m) => m.mean) }],
    band: { lo: M.map((m) => m.min), hi: M.map((m) => m.max), color: C("--green"), name: "Cleanest to dirtiest station" },
    ref: { value: 100, label: "AQI 100" }, fmt: (v) => N(v, 0) });
  table("ch-air", ["Month", "City average", "Cleanest station", "Dirtiest station", "Stations"],
    M.map((m) => [full(m.month), N(m.mean, 1), N(m.min, 1), N(m.max, 1), m.stations]), [1, 2, 3, 4]);
  const worst = M.reduce((a, b) => (b.mean > a.mean ? b : a)), best = M.reduce((a, b) => (b.mean < a.mean ? b : a));
  $("#air-cap").textContent = `From ${int(o.air.days)} station-days. ${full(worst.month)} was the worst month (${N(worst.mean, 0)}) and ${full(best.month)} the cleanest (${N(best.mean, 0)}), when the monsoon washes the air.`;

  const S = o.air.stations;
  draw("ch-stations", "hbar", { title: "Average AQI by station", series: [{ name: "Average AQI", color: C("--green") }],
    rows: S.map((x) => ({ label: x.name, values: [x.mean_aqi], note: `${x.days} days of data` })),
    fmt: (v) => N(v, 0), ref: { value: 100, label: "AQI 100" }, barH: 12 });
  table("ch-stations", ["Station", "Average AQI", "Days"], S.map((x) => [x.name, N(x.mean_aqi, 1), x.days]), [1, 2]);

  const ml = o.ml;
  if (!ml) { for (const id of ["ch-ml", "ch-importance", "ch-confusion"]) empty(id, "No model report found."); return; }
  draw("ch-ml", "vbar", { title: "Model against the city average", height: 236, labelAll: true, max: 0.6,
    cats: [{ label: "R²", note: "Share of the AQI variation explained" }, { label: "Macro-F1", note: "Getting the AQI class right: good, satisfactory or moderate" }],
    series: [{ name: "Our model", color: C("--green"), values: [ml.r2.model, ml.macro_f1.model] },
      { name: "City average", color: C("--neutral"), values: [ml.r2.baseline, ml.macro_f1.baseline] }], fmt: (v) => N(v) });
  table("ch-ml", ["Score", "Our model", "City average"], [["R²", N(ml.r2.model, 3), N(ml.r2.baseline, 3)],
    ["Error, RMSE in AQI points", N(ml.rmse.model, 1), N(ml.rmse.baseline, 1)], ["Macro-F1", N(ml.macro_f1.model, 3), N(ml.macro_f1.baseline, 3)]], [1, 2]);
  $("#ml-cap").textContent = `Each station is hidden from training, then predicted. Typical error ${N(ml.rmse.model, 1)} AQI points against ${N(ml.rmse.baseline, 1)}. Higher bars are better.`;

  const imp = ml.importance.filter((x) => x.value >= 0.001);
  draw("ch-importance", "hbar", { title: "Feature importance", series: [{ name: "Error increase", color: C("--green") }],
    rows: imp.map((x) => ({ label: x.feature[0].toUpperCase() + x.feature.slice(1), values: [x.value] })), fmt: (v) => N(v, 3), barH: 12 });
  table("ch-importance", ["Feature", "Error increase when shuffled"], ml.importance.map((x) => [x.feature, N(x.value, 4)]), [1]);

  if (ml.confusion) {
    const cls = ["Good", "Satisfactory", "Moderate"];
    const vals = cls.map((p) => cls.map((t) => ml.confusion[`pred ${p}`]?.[`true ${t}`] ?? 0));
    draw("ch-confusion", "heatmap", { title: "Predicted against real AQI class", ramp: GREEN_RAMP,
      rows: cls.map((c) => `Said ${c.toLowerCase()}`), cols: cls.map((c) => `Was ${c.toLowerCase()}`), values: vals,
      tip: (i, j, v) => `<b>Predicted ${cls[i].toLowerCase()}, really ${cls[j].toLowerCase()}</b><div>${int(v)} station-days</div>` });
    table("ch-confusion", ["Predicted", ...cls.map((c) => `Really ${c.toLowerCase()}`)], cls.map((p, i) => [p, ...vals[i].map(int)]), [1, 2, 3]);
  }
}

async function fitGreen() {
  const box = $("#g-fitbox");
  box.innerHTML = `<div class="fitbox msg">Fitting weights to the recorded choices…</div>`;
  try {
    const f = await post("/api/model/green/fit", {});
    box.innerHTML = `<div class="fitbox">
      <p class="sub-title">Proposed weights from ${plural(f.n_preferences, "choice", "choices")}</p>
      <p class="why">Check them, change any value if you disagree, then apply.</p>
      <div class="tbl-wrap"><table><thead><tr><th>Weight</th><th>What it prices</th><th class="num">In use</th><th class="num">Proposed</th></tr></thead><tbody>
      ${W.map((k) => `<tr><td>${WSYM[k]}</td><td>${WNAME[k]}</td><td class="num">${(+f.current[k]).toFixed(3)}</td>
        <td class="num"><input type="number" id="w-${k}" min="0" max="20" step="0.05" value="${f.proposed[k]}" aria-label="Proposed ${WNAME[k]}"></td></tr>`).join("")}
      <tr><td></td><td>Agrees with the recorded choices</td><td class="num">${pct(f.current_accuracy)}</td><td class="num">${pct(f.proposed_accuracy)}</td></tr></tbody></table></div>
      <p class="why">The fit stays close to the weights in use, so a few answers move it only a little.${f.converged ? "" : " The optimiser did not fully converge; treat the proposal with care."}</p>
      <div class="actions"><button class="btn primary" id="g-apply" type="button">Apply these weights</button><button class="btn" id="g-cancel" type="button">Keep the current weights</button></div></div>`;
    $("#g-cancel").onclick = () => (box.innerHTML = "");
    $("#g-apply").onclick = () => {
      const w = Object.fromEntries(W.map((k) => [k, +$(`#w-${k}`).value]));
      if (W.some((k) => !(w[k] >= 0 && w[k] <= 20))) { $("#g-msg").className = "msg err"; $("#g-msg").textContent = "Each weight must be between 0 and 20."; return; }
      box.innerHTML = "";
      applyGreen({ weights: w, edited: W.some((k) => Math.abs(w[k] - f.proposed[k]) > 1e-9) }, "Weights applied. The greenest route uses them now.");
    };
  } catch (e) { box.innerHTML = `<div class="fitbox msg err">${esc(e.message)}</div>`; }
}
async function applyGreen(body, done) {
  const m = $("#g-msg");
  m.dataset.sticky = "1";
  try { await post("/api/model/green/apply", body); } catch (e) { m.className = "msg err"; m.textContent = e.message; return; }
  m.className = "msg"; m.textContent = "Updating the routes…";
  const poll = async () => {
    try { DATA.green = await getJSON("/api/model/green"); } catch (e) { m.className = "msg err"; m.textContent = e.message; return; }
    if (DATA.green.apply.status === "running") return setTimeout(poll, 2000);
    const err = DATA.green.apply.status === "error";
    m.className = err ? "msg err" : "msg ok";
    m.textContent = err ? DATA.green.apply.error : done;
    renderGreen(); renderBadges();
  };
  setTimeout(poll, 1200);
}
$("#g-fit").onclick = fitGreen;
$("#g-flags").onclick = () => applyGreen({}, "Road reports applied to the greenest route.");
$("#g-reset").onclick = async () => {
  if (!confirm("Stop using the learned weights and go back to the defaults in config.yaml?")) return;
  try { await post("/api/model/green/reset", {}); } catch (e) { $("#g-msg").className = "msg err"; $("#g-msg").textContent = e.message; return; }
  applyGreen({}, "Defaults restored.");
};

// ------------------------------------------------------------------ SAFEST
function versionScores(h, fair) {
  const fm = (fair && fair.models) || {};
  return h.versions.map((v) => {
    const m = v.metrics || {}, mm = v.metrics_map50 || {}, fe = fm[`v${v.version}`] || {};
    const active = v.path === h.champion;
    return { v: v.version, active,
      all: m.base_test_mAP50 ?? mm.base_test ?? mm.challenger_base ?? fe.base_mAP50 ?? null,
      pothole: m.base_pothole ?? mm.base_test_pothole ?? fe.base_pothole_mAP50 ?? null,
      status: active ? "active" : v.promoted ? "was active" : v.demoted ? "withdrawn" : v.version === 1 ? "base model" : "not promoted",
      note: v.demoted || v.decision || v.note || "" };
  });
}
const STATUS_PILL = { active: "pill on", "was active": "pill", withdrawn: "pill bad", "base model": "pill", "not promoted": "pill" };

function renderSafe() {
  const h = DATA.hz, o = DATA.ov;
  if (!h) { empty("ch-versions", "Could not load the detector status."); return; }
  const cls = o?.hazards?.classes || {};
  $("#s-facts").innerHTML = `
    <div><b>${int(h.potholes_on_map)}</b><span>potholes on the map</span></div>
    <div><b>${int(cls.crack?.count)}</b><span>cracks on the map</span></div>
    <div><b>${int(h.pending_review)}</b><span>${h.pending_review === 1 ? "detection waits" : "detections wait"} for a person</span></div>
    <div><b>${int(o?.hazards?.roads_with_photos)}</b><span>road segments photographed</span></div>`;
  const active = h.versions.find((v) => v.path === h.champion);
  const frac = Math.min(1, h.new_since_last_training / h.retrain_min_new);
  $("#s-progress-txt").innerHTML = `Detector <b>v${active?.version ?? "?"}</b> is active. ${h.new_since_last_training} of the ${h.retrain_min_new} new verified photos needed for the next retraining are in.`;
  $("#s-progress").style.width = `${100 * frac}%`;
  const meter = $("#s-meter");
  meter.setAttribute("aria-valuemax", h.retrain_min_new);
  meter.setAttribute("aria-valuenow", h.new_since_last_training);
  const rv = $("#s-review");
  rv.textContent = h.pending_review ? `Review ${plural(h.pending_review, "detection", "detections")}` : "Open the review queue";
  rv.className = h.pending_review ? "btn primary" : "btn";
  const left = Math.max(0, h.retrain_min_new - h.new_since_last_training), running = h.train.status === "running";
  const tb = $("#h-train");
  tb.disabled = running;
  tb.textContent = running ? "Training…" : left ? `Retrain now (${left} photos short)` : "Retrain the detector";
  const mb = $("#h-map");
  mb.disabled = h.map.status === "running";
  mb.textContent = h.map.status === "running" ? "Updating the map…" : h.map.reviewed_since_update
    ? `Add ${plural(h.map.reviewed_since_update, "review", "reviews")} to the map` : "Update the map";
  const msg = $("#h-msg");
  if (!msg.dataset.sticky) {
    msg.className = h.train.status === "failed" ? "msg err" : "msg";
    msg.textContent = h.train.status === "done" ? `Last training finished ${h.train.finished}.` :
      h.train.status === "failed" ? `The last training failed (exit code ${h.train.returncode}). See the log below.` : "";
  }

  const vs = versionScores(h, o?.fair_eval);
  draw("ch-versions", "vbar", { title: "Detector versions", height: 250, max: 0.7,
    cats: vs.map((x) => ({ label: `v${x.v}`, sub: x.status, note: x.note.slice(0, 180) })),
    series: [{ name: "All hazards", color: C("--safe"), values: vs.map((x) => x.all) },
      { name: "Potholes only", color: C("--neutral"), values: vs.map((x) => x.pothole) }], fmt: (v) => N(v, 3) });
  table("ch-versions", ["Version", "Status", "All hazards mAP50", "Potholes mAP50"], vs.map((x) => [`v${x.v}`, x.status, N(x.all, 3), N(x.pothole, 3)]), [2, 3]);

  const fair = o?.fair_eval;
  if (fair) {
    const ks = Object.keys(fair.models);
    draw("ch-fair", "vbar", { title: "Fair test", height: 250, labelAll: true,
      cats: ks.map((k) => ({ label: k, sub: `${fair.models[k].imgsz} px`, note: `Finds ${pct(fair.models[k].recall_real)} of real hazards; ${pct(fair.models[k].precision_real)} of its boxes are real` })),
      series: [{ name: "Real hazards found", color: C("--safe"), values: ks.map((k) => fair.models[k].real_found) },
        { name: "False alarms", color: C("--neutral"), values: ks.map((k) => fair.models[k].false_alarms) }], fmt: (v) => N(v, 0) });
    table("ch-fair", ["Version", "Found", "Real hazards", "Share found", "False alarms", "Boxes that are real"],
      ks.map((k) => { const m = fair.models[k]; return [k, m.real_found, m.real_total, pct(m.recall_real), m.false_alarms, pct(m.precision_real)]; }), [1, 2, 3, 4, 5]);
    $("#fair-cap").textContent = `${int(fair.test_photos)} photos from 8 Bengaluru areas that no version was trained on, holding ${fair.real_hazards_pooled} real hazards. Detection threshold 0.25.`;
  } else empty("ch-fair", "No fair test results found.");

  const src = o?.hazards?.sources;
  if (src) {
    const dark = isDark();
    const slots = dark ? ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"] : ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"];
    const parts = Object.entries(src).filter(([, v]) => v > 0).map(([label, value], i) => ({ label, value, color: slots[i], ink: i === 0 ? "#ffffff" : "#16212a" }));
    draw("ch-evidence", "segbar", { title: "Evidence sources", parts });
    const tot = parts.reduce((a, p) => a + p.value, 0);
    $("#ev-legend").innerHTML = parts.map((p) => `<span><i style="background:${p.color}"></i>${esc(p.label)}, ${int(p.value)}</span>`).join("");
    $("#ev-cap").textContent = `${int(tot)} observations; the layer was last rebuilt on ${(o.hazards.updated || "").slice(0, 10)}. Photos of clear road count too: a later clear photo fades an old pothole. OpenStreetMap adds ${int(o.hazards.unpaved_km)} km of unpaved road.`;
    table("ch-evidence", ["Source", "Observations", "Share"], parts.map((p) => [p.label, int(p.value), `${(100 * p.value / tot).toFixed(1)}%`]), [1, 2]);
  }

  const rows = h.versions.slice().reverse().map((v) => {
    const x = vs.find((q) => q.v === v.version);
    return `<tr><td><b>v${v.version}</b></td><td>${esc((v.created || "").slice(0, 10))}</td>
      <td class="num">${v.trained_on_uploads ?? 0}</td><td class="num">${N(x?.all, 3)}</td>
      <td><span class="${STATUS_PILL[x.status]}">${x.status}</span><p class="why">${esc(x.note).slice(0, 280)}</p></td>
      <td>${x.active ? "" : `<button class="btn promote" type="button" data-v="${v.version}">Make active</button>`}</td></tr>`;
  }).join("");
  $("#s-versions").innerHTML = `<div class="tbl-wrap"><table><thead><tr><th>Version</th><th>Created</th><th class="num">Bengaluru photos</th>
    <th class="num">mAP50</th><th>Status</th><th><span class="skip">Action</span></th></tr></thead><tbody>${rows}</tbody></table></div>`;
  $("#s-log").innerHTML = running || h.log.length ? `<p class="sub-title">Training log${running ? `, running since ${esc(h.train.started)}` : ""}</p><pre class="log">${esc(h.log.join("\n"))}</pre>` : "";
  document.querySelectorAll(".promote").forEach((b) => b.addEventListener("click", async () => {
    if (!confirm(`Make v${b.dataset.v} the active detector? New photos will be checked with it.`)) return;
    try { await post("/api/model/hazard/promote", { version: +b.dataset.v }); stickyMsg($("#h-msg"), `v${b.dataset.v} is now the active detector.`, "ok"); await reloadHz(); }
    catch (e) { stickyMsg($("#h-msg"), e.message, "err"); }
  }));
  safely(renderHazardFeed);
  if (running || h.map.status === "running") setTimeout(reloadHz, 5000);
}
function stickyMsg(el, text, kind) { el.dataset.sticky = "1"; el.className = `msg ${kind || ""}`; el.textContent = text; }
async function reloadHz() {
  try { [DATA.hz, DATA.ov] = await Promise.all([getJSON("/api/model/hazard"), getJSON("/api/model/overview")]); }
  catch (e) { stickyMsg($("#h-msg"), e.message, "err"); return; }
  renderSafe(); renderBadges(); renderDiagram();
}
$("#h-map").onclick = async () => {
  try { await post("/api/review/update-map", {}); } catch (e) { stickyMsg($("#h-msg"), e.message, "err"); return; }
  stickyMsg($("#h-msg"), "Updating the map. The safest route will avoid the confirmed hazards when it finishes.");
  await reloadHz();
};
$("#h-train").onclick = async () => {
  const h = DATA.hz, left = Math.max(0, h.retrain_min_new - h.new_since_last_training), force = left > 0;
  if (!confirm(force ? `Only ${h.new_since_last_training} new verified photos; ${h.retrain_min_new} are recommended. Retrain anyway? It uses the GPU for several minutes.`
    : "Retrain the detector now? It uses the GPU for several minutes, and the new version is tested before it becomes active.")) return;
  try { await post("/api/model/hazard/train", { force }); } catch (e) { stickyMsg($("#h-msg"), e.message, "err"); return; }
  stickyMsg($("#h-msg"), "Training started. The log appears below.");
  reloadHz();
};

// ------------------------------------------------------------------ OPTIMAL
const OBJ = { dist_km: "Distance (km)", time_min: "Travel time (min)", air_km: "Air-pollution penalty (km)", risk_km: "Hazard risk (km)" };
const tripName = (t) => {
  const a = t.origin[0].replace(/\s*\(.*\)$/, ""), b = t.destination[0].replace(/\s*\(.*\)$/, "");
  return a === b ? `${a} pothole trip` : `${t.origin[0]} to ${t.destination[0]}`;
};

function renderOpt() {
  const o = DATA.ov;
  if (!o) return;
  const st = o.optimal.settings, trips = o.optimal.trips;
  $("#o-settings").innerHTML = `This run: population <b>${st.population}</b>, <b>${st.generations}</b> generations, crossover <b>${st.crossover_prob}</b>, mutation <b>${st.mutation_prob}</b>, detours up to <b>${st.max_detour}×</b> the shortest. The running planner has computed <b>${plural(o.optimal.cached_in_web, "trip", "trips")}</b> so far.`;
  if (!trips.length) {
    for (const id of ["ch-front", "ch-hv", "ch-size", "ch-conv"]) empty(id, "No results yet. Run scripts/run_optimal.py --all-pairs --demo.");
    return;
  }
  draw("ch-hv", "dumbbell", { title: "Trade-off space covered", names: ["Lines 1 to 3 alone", "After NSGA-II"], colors: [C("--neutral"), C("--opt")],
    rows: trips.map((t) => ({ label: tripName(t), a: t.hypervolume.routes_1_3, b: t.hypervolume.nsga2,
      note: `${(100 * (t.hypervolume.nsga2 - t.hypervolume.routes_1_3)).toFixed(0)} points more` })), fmt: (v) => N(v), max: 1 });
  table("ch-hv", ["Trip", "Lines 1 to 3", "After NSGA-II", "Gain (points)"], trips.map((t) => [tripName(t), N(t.hypervolume.routes_1_3, 3),
    N(t.hypervolume.nsga2, 3), (100 * (t.hypervolume.nsga2 - t.hypervolume.routes_1_3)).toFixed(1)]), [1, 2, 3]);
  draw("ch-size", "hbar", { title: "Pareto-optimal routes per trip", series: [{ name: "Pareto-optimal routes", color: C("--opt") }],
    rows: trips.map((t) => ({ label: tripName(t), values: [t.front_size], note: `${int(t.evaluations)} routes evaluated in ${t.runtime_s} s` })),
    fmt: (v) => N(v, 0), barH: 12 });
  table("ch-size", ["Trip", "Pareto-optimal routes", "Routes evaluated", "Seconds"], trips.map((t) => [tripName(t), t.front_size, t.evaluations, t.runtime_s]), [1, 2, 3]);

  const sel = $("#o-trip");
  if (!sel.options.length) {
    sel.innerHTML = trips.map((t, i) => `<option value="${i}">${esc(tripName(t))}</option>`).join("");
    const pick = trips.findIndex((t) => /banashankari_3rd/.test(t.pair));
    sel.value = String(pick >= 0 ? pick : 0);
    for (const [id, def] of [["o-x", "dist_km"], ["o-y", "air_km"]]) {
      $(`#${id}`).innerHTML = Object.entries(OBJ).map(([k, v]) => `<option value="${k}">${v}</option>`).join("");
      $(`#${id}`).value = def;
    }
    for (const id of ["o-trip", "o-x", "o-y"]) $(`#${id}`).addEventListener("change", renderFront);
  }
  renderFront();
}

function renderFront() {
  const t = DATA.ov.optimal.trips[+$("#o-trip").value];
  if (!t) return;
  const xk = $("#o-x").value, yk = $("#o-y").value;
  const recIdx = (t.representatives.find((r) => r.label.startsWith("Recommended")) || {}).front_index;
  const roles = {};
  const addRole = (i, r) => { if (i != null) (roles[i] ||= []).includes(r) || roles[i].push(r); };
  t.routes_1_3.forEach((s) => addRole(s.front_index, s.route));
  t.representatives.forEach((r) => addRole(r.front_index, `shown in the planner as ${r.label.replace(/^Recommended.*$/, "the recommended route")}`));
  const group = (i) => {
    if (i === recIdx) return "rec";
    const r = (roles[i] || []).join(" "), g2 = /Route 2/.test(r), g3 = /Route 3/.test(r);
    return g2 && g3 ? "green+safe" : g3 ? "safe" : g2 ? "green" : /Route 1/.test(r) ? "short" : "front";
  };
  const pts = t.front.map((f, i) => ({ x: f[xk], y: f[yk], g: group(i),
    tip: (roles[i] ? `<div class="tip-note">${esc(roles[i].join("; "))}</div>` : "") +
      Object.entries(OBJ).map(([k, v]) => `<div>${esc(v)}: <b>${N(f[k])}</b></div>`).join("") +
      `<div class="tip-note">Found by ${esc(f.found_by)}</div>` }));
  const groups = [{ key: "front", name: "Other Pareto-optimal routes", color: C("--neutral"), r: 4.5, css: "var(--neutral)" },
    { key: "short", name: "Shortest line's route", color: C("--short"), r: 6, css: "var(--short)" },
    { key: "green", name: "Greenest line's route", color: C("--green"), r: 6, css: "var(--green)" },
    { key: "safe", name: "Safest line's route", color: C("--safe"), r: 6, css: "var(--safe)" },
    { key: "green+safe", name: "Greenest and safest lines' route", color: C("--green"), ringColor: C("--safe"), r: 5, css: "var(--green)", ringCss: "var(--safe)" },
    { key: "rec", name: "Recommended", color: C("--opt"), r: 6.5, shape: "diamond", css: "var(--opt)" }];
  const present = new Set(pts.map((p) => p.g));
  $("#o-legend").innerHTML = groups.filter((g) => present.has(g.key)).map((g) =>
    `<span><i class="${g.shape === "diamond" ? "dia" : "dot"}${g.ringCss ? " ringed" : ""}" style="background:${g.css}${g.ringCss ? `; --ring: ${g.ringCss}` : ""}"></i>${esc(g.name)}</span>`).join("");
  draw("ch-front", "scatter", { title: "Pareto front", height: 360, points: pts, xLabel: OBJ[xk], yLabel: OBJ[yk], groups });
  table("ch-front", ["Route", ...Object.values(OBJ), "Found by", "Also"], t.front.map((f, i) => [i + 1, N(f.dist_km), N(f.time_min, 1),
    N(f.air_km), N(f.risk_km), f.found_by, (roles[i] || []).join("; ")]), [0, 1, 2, 3, 4]);
  $("#o-cap").textContent = `${plural(t.front_size, "Pareto-optimal route", "Pareto-optimal routes")} out of ${int(t.evaluations)} evaluated in ${t.runtime_s} s, searching ${int(t.corridor_junctions)} junctions around the trip. Lower is better on both axes; hover over a dot for all four costs.`;

  const sh = t.representatives.find((r) => /shortest/i.test(r.label)) || t.representatives[0];
  const cell = (r, k, d) => {
    const v = r[k];
    if (v == null) return `<td class="num">–</td>`;
    const dv = r === sh ? 0 : v - sh[k], show = Math.abs(dv) >= 0.5 * 10 ** -d;
    return `<td class="num">${N(v, d)}${show ? `<span class="diff ${dv < 0 ? "better" : "worse"}">${dv > 0 ? "+" : "−"}${N(Math.abs(dv), d)}</span>` : ""}</td>`;
  };
  $("#o-reps").innerHTML = `<p class="sub-title">The routes the planner shows for this trip, compared with the shortest</p>
    <div class="tbl-wrap"><table><thead><tr><th>Route</th><th class="num">km</th><th class="num">Minutes</th><th class="num">Average AQI</th>
    <th class="num">Green roadside</th><th class="num">Potholes</th><th class="num">Speed breakers</th></tr></thead><tbody>${t.representatives.map((r) => {
      const rec = r.label.startsWith("Recommended"), also = (r.label.match(/\(also (.*)\)/) || [])[1];
      const name = rec ? `<span class="pill on" style="--c: var(--opt); --wash: var(--opt-wash)">Recommended</span>${also ? ` <span class="why" style="display:inline">also ${esc(also)}</span>` : ""}` : esc(r.label);
      return `<tr><td>${name}</td>${cell(r, "dist_km", 2)}${cell(r, "time_min", 1)}${cell(r, "mean_aqi", 0)}
        <td class="num">${r.green_share != null ? pct(r.green_share) : "–"}</td>${cell(r, "pothole", 1)}${cell(r, "speed_breaker", 1)}</tr>`;
    }).join("")}</tbody></table></div>
    <p class="why">Green numbers are better than the shortest route, red ones worse. Potholes and speed breakers are expected counts.</p>`;

  const H = t.history || [];
  $("#conv-title").textContent = `Front quality, generation by generation: ${tripName(t)}`;
  const hvAll = [t.hypervolume.routes_1_3, ...H.map((x) => x.hypervolume)];
  draw("ch-conv", "line", { title: "Convergence", height: 230, yMin: Math.max(0, Math.floor(Math.min(...hvAll) * 10) / 10 - 0.1),
    x: ["0", ...H.map((x) => String(x.generation))],
    xFull: ["Generation 0: lines 1 to 3 only", ...H.map((x) => `Generation ${x.generation}: ${x.front_size} Pareto-optimal routes, ${x.evaluations} evaluated`)],
    series: [{ name: "Hypervolume", color: C("--opt"), values: [t.hypervolume.routes_1_3, ...H.map((x) => x.hypervolume)] }], fmt: (v) => N(v, 3) });
  table("ch-conv", ["Generation", "Hypervolume", "Pareto-optimal routes", "Routes evaluated"], [["0", N(t.hypervolume.routes_1_3, 3), "–", "–"],
    ...H.map((x) => [x.generation, N(x.hypervolume, 3), x.front_size, x.evaluations])], [0, 1, 2, 3]);
}

// ------------------------------------------------------------------ safest route: feedback charts and timeline
const HZ = { pothole: { name: "pothole", plural: "potholes", c: "--pothole" }, crack: { name: "crack", plural: "cracks", c: "--crack" },
  speed_breaker: { name: "speed breaker", plural: "speed breakers", c: "--breaker" } };
const hzName = (c, n = 1) => (HZ[c] ? (n === 1 ? HZ[c].name : HZ[c].plural) : c);
let HZ_FILTER = "all", HZ_SHOWN = 30;

function renderHazardFeed() {
  const h = DATA.hz;
  if (!h || !h.feed) return;
  const feed = h.feed, photos = feed.filter((x) => x.kind === "photo"), reviews = feed.filter((x) => x.kind === "review");
  const repaired = feed.filter((x) => x.kind === "repaired");
  const judged = feed.flatMap((x) => (x.boxes || []).filter((b) => b.verdict));
  const people = new Set(feed.map((x) => x.user)).size;
  $("#hz-tally").innerHTML = `<div><b>${photos.length + repaired.length}</b><span>photos reported</span></div>
    <div><b>${judged.length}</b><span>detections judged</span></div><div title="Anonymous feedback counts as one person"><b>${people}</b><span>people</span></div>`;

  // what the photos showed: confirmed hazard classes, clear roads, repaired potholes
  const shown = { pothole: 0, speed_breaker: 0, crack: 0, clear: 0, repaired: repaired.length, pending: 0 };
  for (const x of photos) {
    if (x.outcome === "waiting for review") { shown.pending++; continue; }
    const real = (x.boxes || []).filter((b) => b.verdict === "real").map((b) => b.cls);
    if (x.missed) real.push(x.missed);
    if (!real.length) { shown.clear++; continue; }
    const top = ["pothole", "speed_breaker", "crack"].find((c) => real.includes(c));
    shown[top]++;
  }
  const parts = [["Pothole", shown.pothole, C("--pothole"), "#ffffff"], ["Speed breaker", shown.speed_breaker, C("--breaker"), "#ffffff"],
    ["Crack", shown.crack, C("--crack"), "#16212a"], ["Clear road", shown.clear, C("--neutral"), "#16212a"],
    ["Pothole repaired", shown.repaired, C("--green"), "#ffffff"], ["Waiting for review", shown.pending, C("--ink-3"), "#16212a"]]
    .filter((p) => p[1] > 0).map(([label, value, color, ink]) => ({ label, value, color, ink: isDark() && ink === "#ffffff" ? "#10171b" : ink }));
  if (parts.length) {
    draw("ch-hz-split", "segbar", { title: "What the photos showed", parts });
    $("#hz-split-legend").innerHTML = parts.map((p) => `<span><i style="background:${p.color}"></i>${esc(p.label)}, ${p.value}</span>`).join("");
  } else empty("ch-hz-split", "No photos reported yet.");
  $("#hz-split-cap").textContent = (h.demo ? `Includes ${h.demo} generated demo events. ` : "") +
    "The hazard map and retraining use only real photos and reviews.";

  // agreement per class
  const cls = ["pothole", "speed_breaker", "crack"];
  const real = cls.map((c) => judged.filter((b) => b.cls === c && b.verdict === "real").length);
  const wrong = cls.map((c) => judged.filter((b) => b.cls === c && b.verdict === "wrong").length);
  if (judged.length) {
    draw("ch-hz-agree", "vbar", { title: "People's verdicts", height: 240, labelAll: true,
      cats: cls.map((c, i) => ({ label: hzName(c, 2)[0].toUpperCase() + hzName(c, 2).slice(1), sub: `${pct(real[i] / Math.max(1, real[i] + wrong[i]))} real`,
        note: `${real[i] + wrong[i]} ${hzName(c, 2)} judged` })),
      series: [{ name: "Real", color: C("--safe"), values: real }, { name: "Wrong", color: C("--neutral"), values: wrong }], fmt: (v) => N(v, 0) });
    table("ch-hz-agree", ["Detected as", "Real", "Wrong", "Share real"], cls.map((c, i) => [hzName(c, 2), real[i], wrong[i], pct(real[i] / Math.max(1, real[i] + wrong[i]))]), [1, 2, 3]);
    const all = real.reduce((a, b) => a + b, 0);
    $("#hz-agree-cap").textContent = `People confirmed ${all} of ${judged.length} detections (${pct(all / judged.length)}). This is why uncertain detections, and every one from Mapillary photos, wait for a person.`;
  } else empty("ch-hz-agree", "No detections judged yet.");

  // share real by detector confidence
  const withConf = judged.filter((b) => b.conf != null);
  if (withConf.length) {
    const B = [["0.25–0.40", 0.25, 0.4], ["0.40–0.50", 0.4, 0.5], ["0.50–0.65", 0.5, 0.65], ["0.65 and up", 0.65, 1.01]];
    const rows = B.map(([l, lo, hi]) => { const g = withConf.filter((b) => b.conf >= lo && b.conf < hi); return [l, g.length, g.filter((b) => b.verdict === "real").length]; });
    draw("ch-hz-conf", "vbar", { title: "Share real by confidence", height: 240, max: 1,
      cats: rows.map(([l, n]) => ({ label: l, sub: `${n} boxes`, note: `${n} detections with this confidence` })),
      series: [{ name: "Confirmed real", color: C("--safe"), values: rows.map(([, n, r]) => (n ? r / n : null)) }],
      fmt: (v) => pct(v), fmtTick: (v) => pct(v) });
    table("ch-hz-conf", ["Detector confidence", "Detections", "Confirmed real", "Share"], rows.map(([l, n, r]) => [l, n, r, n ? pct(r / n) : "–"]), [1, 2, 3]);
    const lo = rows[0], hi = rows[rows.length - 1];
    $("#hz-conf-cap").textContent = lo[1] && hi[1]
      ? `Below 0.40 confidence ${pct(lo[2] / lo[1])} of boxes were real; from 0.65 up, ${pct(hi[2] / hi[1])}. On uploaded photos the map counts a detection on its own from 0.50 (speed breakers from 0.75); lower ones, and all Mapillary detections, wait for a person.`
      : "Grouped by the detector's confidence in each box.";
  } else empty("ch-hz-conf", "No judged detections with a confidence yet.");

  // rejection reasons
  const reasons = {};
  judged.filter((b) => b.verdict === "wrong" && b.reason).forEach((b) => { reasons[b.reason] = (reasons[b.reason] || 0) + 1; });
  const rs = Object.entries(reasons).sort((a, b) => b[1] - a[1]);
  if (rs.length) {
    draw("ch-hz-reasons", "hbar", { title: "Why detections were wrong", series: [{ name: "Times given", color: C("--neutral") }],
      rows: rs.map(([r, n], i) => ({ label: r[0].toUpperCase() + r.slice(1), values: [n], colors: [i === 0 ? C("--safe") : C("--neutral")] })),
      fmt: (v) => N(v, 0), barH: 12 });
    table("ch-hz-reasons", ["Reason", "Times given"], rs.map(([r, n]) => [r, n]), [1]);
    $("#hz-reasons-cap").textContent = `Reasons reviewers gave when they rejected a box. “${rs[0][0]}” comes up most: a known weakness to fix in the next training round.`;
  } else empty("ch-hz-reasons", "No reasons recorded yet.");

  // per day
  if (feed.length) {
    const keys = feed.map((x) => dayKey(x.ts)).filter((k) => k >= "2026-11-01").sort();
    const days = [];
    for (let d = new Date(`${keys[0]}T12:00:00+05:30`); dayKey(d) <= keys[keys.length - 1]; d = new Date(d.getTime() + 864e5)) days.push(dayKey(d));
    const cnt = (k, kind) => feed.filter((x) => x.kind === kind && dayKey(x.ts) === k).length;
    const ph = days.map((k) => cnt(k, "photo")), rv = days.map((k) => cnt(k, "review")), rp = days.map((k) => cnt(k, "repaired"));
    draw("ch-hz-days", "vbar", { title: "Feedback per day", height: 230, stacked: true, labelEvery: 3, labels: false,
      cats: days.map((k) => ({ label: new Date(`${k}T12:00:00+05:30`).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: TZ }), note: dayLong(k) })),
      series: [{ name: "Photo reports", color: C("--safe"), values: ph }, { name: "Review sessions", color: C("--neutral"), values: rv },
        { name: "Repaired potholes", color: C("--green"), values: rp }], fmt: (v) => N(v, 0) });
    table("ch-hz-days", ["Day", "Photo reports", "Review sessions", "Repaired", "Total"], days.map((k, i) => [dayLong(k), ph[i], rv[i], rp[i], ph[i] + rv[i] + rp[i]]), [1, 2, 3, 4]);
    const tot = days.map((_, i) => ph[i] + rv[i] + rp[i]), peak = tot.indexOf(Math.max(...tot));
    $("#hz-days-cap").textContent = `Busiest day ${dayLong(days[peak])} with ${tot[peak]}. Photo reports jump in the days after heavy rain, when new potholes open up.`;
  }
  $("#hz-feed-note").textContent = h.demo
    ? `Newest first, in Bengaluru time. Includes ${h.demo} generated demo events; the hazard map, the safest route and retraining use only the ${feed.length - h.demo} real ones.`
    : "Newest first, in Bengaluru time.";
  renderHazardTimeline();
}

function hzEntry(x) {
  const where = x.road ? `on ${x.road}${x.area ? `, near ${x.area}` : ""}` : x.area ? `near ${x.area}` : "";
  const by = `<p class="who">${who(x.user)}</p>`, note = x.note ? `<p class="said"><q>${esc(x.note)}</q></p>` : "";
  if (x.kind === "repaired")
    return `<li class="entry" style="--dot: var(--green)"><time datetime="${esc(x.ts)}">${clock(x.ts)}</time><div>
      <p class="what">Reported a <b>repaired</b> pothole${where ? ` ${esc(where)}` : ""}. A later clear photo makes the old pothole fade from the map.</p>${note}${by}</div></li>`;
  const boxes = x.boxes || [];
  if (x.kind === "review") {
    const r = boxes.filter((b) => b.verdict === "real"), w = boxes.filter((b) => b.verdict === "wrong");
    const byCls = (list) => Object.entries(list.reduce((a, b) => ({ ...a, [b.cls]: (a[b.cls] || 0) + 1 }), {})).map(([c, n]) => `${n} ${hzName(c, n)}`).join(", ");
    const why = Object.entries(w.filter((b) => b.reason).reduce((a, b) => ({ ...a, [b.reason]: (a[b.reason] || 0) + 1 }), {}))
      .sort((a, b) => b[1] - a[1]).slice(0, 3).map(([t, n]) => (n > 1 ? `${t} ×${n}` : t)).join("; ");
    return `<li class="entry report" style="--dot: var(--ink-3)"><time datetime="${esc(x.ts)}">${clock(x.ts)}</time><div>
      <p class="what">Reviewed <b>${plural(boxes.length, "detection", "detections")}</b>: ${r.length} real${r.length ? ` (${byCls(r)})` : ""}, ${w.length} wrong${why ? ` (${esc(why)})` : ""}.</p>${note}${by}</div></li>`;
  }
  const real = boxes.filter((b) => b.verdict === "real"), wrong = boxes.filter((b) => b.verdict === "wrong");
  const main = x.missed || (real[0] && real[0].cls) || (boxes[0] && boxes[0].cls) || "pothole";
  const dot = x.outcome === "clear road" ? "--neutral" : HZ[main] ? HZ[main].c : "--safe";
  let what;
  if (x.outcome === "waiting for review" || x.outcome === "reviewed")
    what = `Uploaded a photo${where ? ` ${esc(where)}` : ""}. The detector drew ${plural(boxes.length, "box", "boxes")}` +
      (boxes.length ? ` (${boxes.slice(0, 4).map((b) => `${hzName(b.cls)} ${Math.round(100 * b.conf)}%`).join(", ")})` : "") +
      (x.outcome === "waiting for review" ? "; waiting for review." : "; reviewed.");
  else if (x.missed && !real.length)
    what = `Reported a <b>${hzName(x.missed)}</b> the detector missed${where ? ` ${esc(where)}` : ""}.`;
  else if (x.outcome === "clear road")
    what = `Sent a photo${where ? ` ${esc(where)}` : ""}: the detector's box was wrong and the road is <b>clear</b>.`;
  else
    what = `Reported a <b>${hzName(main)}</b>${where ? ` ${esc(where)}` : ""}. The detector drew ${plural(boxes.length, "box", "boxes")}: ${real.length} real` +
      (wrong.length ? `, ${wrong.length} wrong` : "") + (x.missed ? `, and it missed a ${hzName(x.missed)}` : "") + ".";
  return `<li class="entry" style="--dot: var(${dot})"><time datetime="${esc(x.ts)}">${clock(x.ts)}</time><div><p class="what">${what}</p>${note}${by}</div></li>`;
}

function renderHazardTimeline() {
  const all = DATA.hz?.feed || [];
  const feed = all.filter((x) => HZ_FILTER === "all" ? true
    : HZ_FILTER === "pothole" ? (x.missed === "pothole" || (x.boxes || []).some((b) => b.cls === "pothole" && b.verdict !== "wrong")) && x.kind === "photo"
    : HZ_FILTER === "note" ? Boolean(x.note) : x.kind === HZ_FILTER);
  if (!feed.length) { $("#hz-feed").innerHTML = `<p class="empty">Nothing here yet.</p>`; $("#hz-feed-more").hidden = true; return; }
  const per = {};
  feed.forEach((x) => { const k = dayKey(x.ts); per[k] = (per[k] || 0) + 1; });
  const groups = [];
  for (const x of feed.slice(0, HZ_SHOWN)) {
    const k = dayKey(x.ts);
    if (!groups.length || groups[groups.length - 1].k !== k) groups.push({ k, items: [] });
    groups[groups.length - 1].items.push(x);
  }
  $("#hz-feed").innerHTML = groups.map((g) => `<section class="feed-day"><h4>${dayLong(g.k)}<span>${plural(per[g.k], "entry", "entries")}</span></h4>
    <ol>${g.items.map(hzEntry).join("")}</ol></section>`).join("");
  const more = $("#hz-feed-more");
  more.hidden = feed.length <= HZ_SHOWN;
  more.textContent = `Show ${Math.min(30, feed.length - HZ_SHOWN)} more of ${feed.length - HZ_SHOWN}`;
}
document.querySelectorAll(".hz-filters button").forEach((b) => b.addEventListener("click", () => {
  HZ_FILTER = b.dataset.f; HZ_SHOWN = 30;
  document.querySelectorAll(".hz-filters button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  renderHazardTimeline();
}));
$("#hz-feed-more").addEventListener("click", () => { HZ_SHOWN += 30; renderHazardTimeline(); });

// ------------------------------------------------------------------ report a road problem (top of the safest panel)
let HZ_HERE = null, HZ_PHOTO = null;
function placeLatLon(text) {
  const m = text.match(/^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$/);
  if (m) return [+m[1], +m[2]];
  const p = PLACE_LIST.find((q) => q.name.toLowerCase() === text.trim().toLowerCase());
  return p ? [p.lat, p.lon] : null;
}
$("#f-photo-here").addEventListener("click", () => {
  const msg = $("#f-photo-msg");
  if (!navigator.geolocation) return say(msg, "This browser cannot share your location. Type a place instead.", "err");
  say(msg, "Finding your location…");
  navigator.geolocation.getCurrentPosition((p) => {
    HZ_HERE = [p.coords.latitude, p.coords.longitude];
    $("#f-photo").place.value = `${HZ_HERE[0].toFixed(5)}, ${HZ_HERE[1].toFixed(5)}`;
    say(msg, "Location set.");
  }, () => say(msg, "Location is blocked or unavailable. Type a place instead.", "err"), { timeout: 10000 });
});
$("#f-photo").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = e.target, msg = $("#f-photo-msg"), out = $("#f-photo-result"), file = f.photo.files[0];
  if (!file) return say(msg, "Choose a photo first.", "err");
  if (file.size > 25e6) return say(msg, "That photo is larger than 25 MB.", "err");
  const place = f.place.value.trim();
  const ll = place ? placeLatLon(place) : null;
  if (place && !ll) return say(msg, "Pick a place from the suggestions, use your location, or type lat,lon.", "err");
  const q = new URLSearchParams({ name: file.name, user: user() });
  if (ll) { q.set("lat", ll[0]); q.set("lon", ll[1]); }
  const btn = f.querySelector("button[type=submit]");
  btn.disabled = true;
  say(msg, "Uploading and running the detector…");
  try {
    const r = await fetch(`/api/report/photo?${q}`, { method: "POST", body: file });
    const d = await r.json().catch(() => ({ error: `The server answered ${r.status}.` }));
    if (!r.ok) return say(msg, d.need_location ? "This photo has no GPS location. Type where it was taken, or use your location." : d.error, "err");
    HZ_PHOTO = d;
    const url = URL.createObjectURL(file);
    const boxes = d.boxes.map((b, i) => {
      const [cx, cy, w, h] = b.xywhn;
      return `<div class="bx" style="--b: var(${HZ[b.cls]?.c || "--safe"}); left:${100 * (cx - w / 2)}%; top:${100 * (cy - h / 2)}%; width:${100 * w}%; height:${100 * h}%"><span>${i + 1} ${hzName(b.cls)}</span></div>`;
    }).join("");
    const list = d.boxes.map((b, i) => `<li style="--b: var(${HZ[b.cls]?.c || "--safe"})"><i></i><label><input type="checkbox" data-i="${i}" ${d.reviewed ? "disabled" : ""}>
      Box ${i + 1}: ${hzName(b.cls)}, ${Math.round(100 * b.conf)}% sure. It is real</label></li>`).join("");
    out.innerHTML = `<p class="sub-title">What the detector sees</p><div class="shot"><img alt="Your photo" src="${url}">${boxes}</div>
      ${d.reviewed ? `<p class="why">This photo was already reviewed.</p>` : `
      <ul class="judge">${list || `<li>The detector found nothing.</li>`}
        <li><label for="f-missed">It missed</label><select id="f-missed"><option value="">nothing</option><option value="pothole">a pothole</option>
          <option value="crack">a crack</option><option value="speed_breaker">a speed breaker</option></select></li></ul>
      <div class="actions"><button class="btn primary" type="button" id="f-photo-save">Save what is real</button></div>
      <p class="why">${d.boxes.length ? "Tick only the boxes that show a real hazard." : "If the road is clear (for example a repaired pothole), just save."}</p>`}`;
    say(msg, d.boxes.length ? `The detector drew ${plural(d.boxes.length, "box", "boxes")}. Check them on the right.` : "The detector found nothing. Say if it missed something.");
    const save = $("#f-photo-save");
    if (save) save.addEventListener("click", async () => {
      save.disabled = true;
      const accept = [...out.querySelectorAll(".judge input:checked")].map((x) => +x.dataset.i);
      try {
        const res = await post("/api/report/confirm", { id: HZ_PHOTO.id, accept, missed: $("#f-missed").value });
        out.innerHTML = `<p class="sub-title">What the detector sees</p><p class="msg ok">Saved: ${accept.length ? plural(accept.length, "hazard", "hazards") + " confirmed" : res.missed ? `a missed ${hzName(res.missed)} added` : "the road is clear"}. It reaches the map after Update the map.</p>`;
        f.reset(); HZ_HERE = null; say(msg, "");
        reloadHz();
      } catch (err) { save.disabled = false; say(msg, err.message, "err"); }
    });
  } catch (err) { say(msg, "Could not reach the server. Is web/server.py running?", "err"); }
  finally { btn.disabled = false; }
});

// ------------------------------------------------------------------ give feedback (top of the greenest panel)
// The same two loops as the map page, saved to the real feedback files the models learn from.
let PLACE_LIST = [];
async function loadPlaces() {
  try {
    const d = await getJSON("/api/places");
    PLACE_LIST = d.places;
    $("#place-list").innerHTML = d.places.map((p) => `<option value="${esc(p.name)}"></option>`).join("");
  } catch (e) { console.error(e); }
}
async function refreshFeedback() {
  try { DATA.green = await getJSON("/api/model/green"); safely(renderGreen); safely(renderBadges); } catch (e) { console.error(e); }
}
function say(el, text, kind) { el.className = `msg ${kind || ""}`; el.textContent = text; }

let PAIR = null;   // {feedback_id, from, to}
$("#f-choice").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = e.target, msg = $("#f-choice-msg"), box = $("#f-choice-opts");
  const from = f.from.value.trim(), to = f.to.value.trim();
  box.innerHTML = ""; PAIR = null;
  if (!from || !to) return say(msg, "Choose a place to start from and a place to go to.", "err");
  if (from.toLowerCase() === to.toLowerCase()) return say(msg, "Start and destination are the same place.", "err");
  say(msg, "Finding the shortest and the greenest route…");
  const btn = f.querySelector("button[type=submit]");
  btn.disabled = true;
  try {
    const r = await fetch(`/api/route?mode=greenest&from=${encodeURIComponent(from)}&to=${encodeURIComponent(to)}`);
    const d = await r.json();
    if (!r.ok) return say(msg, d.loading ? "The road graph is still loading. Try again in a moment." : d.error, "err");
    if (!d.feedback_id) return say(msg, "Here the greenest route is the same as the shortest, so there is nothing to choose. Try another trip.");
    PAIR = { id: d.feedback_id, from: d.origin.name, to: d.destination.name };
    const opt = (rt, key, cvar) => `<button type="button" class="opt" data-c="${key}" aria-pressed="false" style="--oc: var(${cvar})">
      <b>${rt.name}</b><span><span class="num-chip">${rt.dist_km} km</span>, <span class="num-chip">${Math.round(rt.time_min)} min</span></span>
      <span>Average AQI <span class="num-chip">${rt.stats["Mean AQI"] ?? "–"}</span>, green roadside <span class="num-chip">${rt.stats["Green driveway"] ?? "–"}</span></span></button>`;
    const g = d.routes.find((x) => x.name === "Greenest"), sh = d.routes.find((x) => x.name === "Shortest");
    box.innerHTML = `<div class="opts">${opt(g, "greenest", "--green")}${opt(sh, "shortest", "--neutral")}</div>
      <div class="desk-row"><label class="grow">Why? <input id="f-choice-comment" maxlength="300" placeholder="optional"></label>
      <button class="btn primary" type="button" id="f-choice-save" disabled>Save my choice</button></div>`;
    say(msg, `${d.note || ""} Pick the route you would take.`.trim());
    box.querySelectorAll(".opt").forEach((b) => b.addEventListener("click", () => {
      box.querySelectorAll(".opt").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      $("#f-choice-save").disabled = false;
    }));
    $("#f-choice-save").addEventListener("click", async () => {
      const pick = box.querySelector('.opt[aria-pressed="true"]');
      if (!pick || !PAIR) return;
      $("#f-choice-save").disabled = true;
      try {
        await post("/api/green/choice", { feedback_id: PAIR.id, chosen: pick.dataset.c, comment: $("#f-choice-comment").value });
        box.innerHTML = "";
        say(msg, `Saved: you would take the ${pick.dataset.c} route from ${PAIR.from} to ${PAIR.to}. It is at the top of the timeline below.`, "ok");
        PAIR = null;
        refreshFeedback();
      } catch (err) { $("#f-choice-save").disabled = false; say(msg, err.message, "err"); }
    });
  } catch (err) { say(msg, "Could not reach the route server. Is web/server.py running?", "err"); }
  finally { btn.disabled = false; }
});

let HERE = null;   // [lat, lon] from the browser, used instead of a place name
$("#f-here").addEventListener("click", () => {
  const msg = $("#f-report-msg");
  if (!navigator.geolocation) return say(msg, "This browser cannot share your location. Type a place instead.", "err");
  say(msg, "Finding your location…");
  navigator.geolocation.getCurrentPosition((p) => {
    HERE = [p.coords.latitude, p.coords.longitude];
    $("#f-report").place.value = `${HERE[0].toFixed(5)}, ${HERE[1].toFixed(5)}`;
    say(msg, "Location set. The report goes to the nearest road.");
  }, () => say(msg, "Location is blocked or unavailable. Type a place instead.", "err"), { timeout: 10000 });
});
$("#f-report").place.addEventListener("input", () => { HERE = null; });
$("#f-report").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = e.target, msg = $("#f-report-msg");
  const place = f.place.value.trim(), label = f.label.value, aqi = f.aqi.value.trim();
  if (!place) return say(msg, "Say where the road is: a place, your location, or lat,lon.", "err");
  if (!label) return say(msg, "Choose whether the road looks greener or dirtier than the map.", "err");
  if (aqi && !(+aqi >= 0 && +aqi <= 1000)) return say(msg, "An AQI reading is between 0 and 1000.", "err");
  const btn = f.querySelector("button[type=submit]");
  btn.disabled = true;
  say(msg, "Saving…");
  try {
    const d = await post("/api/green/flag", { place, label, aqi: aqi || null, note: f.note.value.trim() });
    say(msg, `Saved: ${d.road || "the road"} looks ${label === "green" ? "greener" : "dirtier"} than the map` +
      (d.model_aqi != null ? ` (the model says AQI ${d.model_aqi})` : "") + ". It changes that road's cost after Apply road reports (below) or the next server start.", "ok");
    f.reset(); HERE = null;
    refreshFeedback();
  } catch (err) { say(msg, err.message, "err"); }
  finally { btn.disabled = false; }
});
$("#who").addEventListener("input", (e) => localStorage.setItem("reviewer", e.target.value.trim()));

// ------------------------------------------------------------------ load
function safely(fn) { try { fn(); } catch (e) { console.error(e); } }
function renderAll() {
  for (const fn of [renderDiagram, renderBadges, renderShort, renderGreen, renderAir, renderSafe, renderOpt]) safely(fn);
}
async function load() {
  loadPlaces();
  showTab(["short", "green", "safe", "opt"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "green");
  // each panel draws as soon as its own data arrives (the hazard status can be slow while the
  // server is still loading the city graph)
  let failed = 0;
  const fail = (e) => {
    console.error(e);
    if (++failed === 1) $("#foot").insertAdjacentHTML("afterbegin", `<p class="msg err" id="load-err">Some figures could not load. Check that web/server.py is running, then reload the page.</p>`);
  };
  const jobs = [
    getJSON("/api/model/overview").then((d) => { DATA.ov = d; for (const fn of [renderDiagram, renderShort, renderAir, renderOpt]) safely(fn); }),
    getJSON("/api/model/green").then((d) => { DATA.green = d; safely(renderGreen); }),
    getJSON("/api/model/hazard").then((d) => { DATA.hz = d; }),
  ].map((p) => p.catch(fail).then(() => { safely(renderBadges); if (DATA.hz) safely(renderSafe); }));
  await Promise.all(jobs);
  if (!DATA.green) empty("ch-weights", "Could not load the green model status.");
  if (!DATA.hz) empty("ch-versions", "Could not load the detector status.");
}
load();
