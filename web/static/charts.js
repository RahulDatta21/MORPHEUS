// Small SVG chart kit for the /models dashboard (no libraries, works offline).
// Every chart reads its colours from CSS variables, so light / dark mode re-renders correctly.
// Specs: bars <= 22px with a 4px rounded data-end, 2px lines, >= 8px dots with a 2px surface
// ring, hairline grid, dashed reference lines, hover tooltip on every mark.
"use strict";

const Charts = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const registry = new Map();   // element -> [type, opts], re-drawn on resize / theme change

  // ---------------------------------------------------------------- tooltip
  let tipEl = null;
  function tip(html, ev) {
    if (!tipEl) {
      tipEl = document.createElement("div");
      tipEl.className = "chart-tip";
      tipEl.setAttribute("role", "status");
      document.body.appendChild(tipEl);
    }
    tipEl.innerHTML = html;
    tipEl.style.display = "block";
    const r = tipEl.getBoundingClientRect();
    let x = ev.clientX + 14, y = ev.clientY + 14;
    if (x + r.width > innerWidth - 8) x = ev.clientX - r.width - 14;
    if (y + r.height > innerHeight - 8) y = ev.clientY - r.height - 14;
    tipEl.style.left = `${Math.max(8, x)}px`;
    tipEl.style.top = `${Math.max(8, y)}px`;
  }
  function hide() { if (tipEl) tipEl.style.display = "none"; }

  // ---------------------------------------------------------------- helpers
  function el(parent, tag, attrs = {}, text) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
    if (text != null) e.textContent = text;
    parent.appendChild(e);
    return e;
  }
  function frame(host, h, label) {
    host.innerHTML = "";
    const w = Math.max(260, host.clientWidth || 600);
    const s = el(host, "svg", { viewBox: `0 0 ${w} ${h}`, width: "100%", height: h, role: "img",
      "aria-label": label || "", class: "chart-svg" });
    s.addEventListener("mouseleave", hide);
    return [s, w];
  }
  function nice(max, n = 4) {
    if (!(max > 0)) return [0, 1];
    const raw = max / n, p = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw);
    const out = [];
    for (let v = 0; v <= max + step * 0.999; v += step) out.push(+v.toFixed(10));
    return out;
  }
  const fmtNum = (v, d = 2) => (v == null || !isFinite(v) ? "–" : Math.abs(v) >= 1000
    ? Math.round(v).toLocaleString() : (+v.toFixed(d)).toString());
  const textW = (s, px = 12) => String(s).length * px * 0.56;
  // bar with a 4px rounded data-end, square at the baseline
  function hbarPath(x0, y, w, h, r = 4) {
    r = Math.max(0, Math.min(r, w, h / 2));
    return `M${x0},${y}h${w - r}a${r},${r} 0 0 1 ${r},${r}v${h - 2 * r}a${r},${r} 0 0 1 ${-r},${r}h${-(w - r)}Z`;
  }
  function vbarPath(x, y0, w, h, r = 4) {
    r = Math.max(0, Math.min(r, h, w / 2));
    return `M${x},${y0}v${-(h - r)}a${r},${r} 0 0 1 ${r},${-r}h${w - 2 * r}a${r},${r} 0 0 1 ${r},${r}v${h - r}Z`;
  }
  function trunc(s, maxPx, px = 12) {
    s = String(s);
    while (s.length > 3 && textW(s, px) > maxPx) s = s.slice(0, -2);
    return s === String(s) ? s : s;
  }
  function label(s, maxPx, px = 12) {
    const t = trunc(s, maxPx, px);
    return t.length < String(s).length ? t.slice(0, -1) + "…" : t;
  }

  // ---------------------------------------------------------------- horizontal bars
  // opts: rows [{label, values:[...], note}], series [{name, color}], fmt, max, ref {value, label}
  function hbar(host, o) {
    const S = o.series, bh = o.barH || 14, gap = 2, pad = 12;
    const groupH = S.length * bh + (S.length - 1) * gap;
    const top = o.ref ? 20 : 6, bottom = 24;
    const h = top + o.rows.length * (groupH + pad) + bottom;
    const [s, w] = frame(host, h, o.title);
    const labW = Math.min(w * 0.42, Math.max(...o.rows.map((r) => textW(r.label))) + 12);
    const valW = 46;
    const x0 = labW, x1 = w - valW;
    const max = o.max ?? Math.max(...o.rows.flatMap((r) => r.values.filter((v) => v != null)), o.ref?.value ?? 0);
    const ticks = nice(max);
    const sx = (v) => x0 + (x1 - x0) * (v / ticks[ticks.length - 1]);
    const plotB = h - bottom;
    for (const t of ticks) {
      el(s, "line", { x1: sx(t), x2: sx(t), y1: top - 2, y2: plotB, stroke: css("--grid"), "stroke-width": 1 });
      el(s, "text", { x: sx(t), y: plotB + 16, "text-anchor": "middle", class: "tick" }, (o.fmtTick || fmtNum)(t));
    }
    o.rows.forEach((r, i) => {
      const gy = top + pad / 2 + i * (groupH + pad);
      el(s, "text", { x: 0, y: gy + groupH / 2 + 4, class: "row-label" }, label(r.label, labW - 10));
      r.values.forEach((v, k) => {
        if (v == null) return;
        const y = gy + k * (bh + gap);
        el(s, "path", { d: hbarPath(x0, y, Math.max(0.5, sx(v) - x0), bh), fill: r.colors?.[k] || S[k].color });
        if (o.labels !== false) el(s, "text", { x: sx(v) + 5, y: y + bh / 2 + 4, class: "val" }, (o.fmt || fmtNum)(v));
      });
      const hit = el(s, "rect", { x: 0, y: gy - pad / 2, width: w, height: groupH + pad, fill: "transparent" });
      hit.addEventListener("mousemove", (ev) => tip(`<b>${esc(r.label)}</b>` + r.values.map((v, k) =>
        `<div><i style="background:${r.colors?.[k] || S[k].color}"></i>${esc(S[k].name)}: <b>${(o.fmt || fmtNum)(v)}</b></div>`).join("") +
        (r.note ? `<div class="tip-note">${esc(r.note)}</div>` : ""), ev));
    });
    if (o.ref) refV(s, sx(o.ref.value), top - 4, plotB, o.ref.label);
  }
  function refV(s, x, y0, y1, text) {
    el(s, "line", { x1: x, x2: x, y1: y0, y2: y1, stroke: css("--ink-2"), "stroke-width": 1.5, "stroke-dasharray": "6 4" });
    el(s, "text", { x, y: y0 - 4, "text-anchor": "middle", class: "ref-label" }, text);
  }

  // ---------------------------------------------------------------- columns (grouped)
  // opts: cats [{label, sub, note}], series [{name, color, values}], fmt, max, yLabel,
  //       stacked (series stacked in one column, 2px surface gap), labelEvery (category labels)
  function vbar(host, o) {
    const h = o.height || 240, top = 18, bottom = o.cats.some((c) => c.sub) ? 44 : 28, left = 40, right = 8;
    const [s, w] = frame(host, h, o.title);
    const max = o.max ?? (o.stacked
      ? Math.max(1, ...o.cats.map((_, i) => o.series.reduce((a, x) => a + (x.values[i] || 0), 0)))
      : Math.max(...o.series.flatMap((x) => x.values.filter((v) => v != null))));
    const ticks = nice(max);
    const sy = (v) => h - bottom - (h - bottom - top) * (v / ticks[ticks.length - 1]);
    for (const t of ticks) {
      el(s, "line", { x1: left, x2: w - right, y1: sy(t), y2: sy(t), stroke: css("--grid"), "stroke-width": 1 });
      el(s, "text", { x: left - 6, y: sy(t) + 4, "text-anchor": "end", class: "tick" }, (o.fmtTick || fmtNum)(t));
    }
    const band = (w - left - right) / o.cats.length;
    const n = o.series.length, gap = 2;
    const bw = Math.min(22, (band * 0.7 - gap * (n - 1)) / n);
    const gw = n * bw + (n - 1) * gap;
    o.cats.forEach((c, i) => {
      const cx = left + band * i + band / 2;
      if (o.stacked) {
        const sw = Math.min(22, band * 0.72);
        const parts = o.series.map((ser) => ser.values[i] || 0);
        const last = parts.reduce((a, v, k) => (v > 0 ? k : a), -1);
        let acc = 0;
        parts.forEach((v, k) => {
          if (v <= 0) return;
          const y0 = sy(acc) - (acc > 0 ? 2 : 0), hh = Math.max(0.5, sy(0) - sy(v) - (acc > 0 ? 2 : 0));
          const fill = o.series[k].colors?.[i] || o.series[k].color;
          if (k === last) el(s, "path", { d: vbarPath(cx - sw / 2, y0, sw, hh), fill });
          else el(s, "rect", { x: cx - sw / 2, y: y0 - hh, width: sw, height: hh, fill });
          acc += v;
        });
      } else o.series.forEach((ser, k) => {
        const v = ser.values[i];
        if (v == null) return;
        const x = cx - gw / 2 + k * (bw + gap);
        el(s, "path", { d: vbarPath(x, sy(0), bw, Math.max(0.5, sy(0) - sy(v))), fill: ser.colors?.[i] || ser.color });
        if (o.labels !== false && (n === 1 || o.labelAll)) el(s, "text", { x: x + bw / 2, y: sy(v) - 5, "text-anchor": "middle", class: "val" }, (o.fmt || fmtNum)(v));
      });
      if (!o.labelEvery || i % o.labelEvery === 0)
        el(s, "text", { x: cx, y: h - bottom + 16, "text-anchor": "middle", class: o.labelEvery ? "tick" : "row-label" }, label(c.label, o.labelEvery ? band * o.labelEvery : band - 4));
      if (c.sub) el(s, "text", { x: cx, y: h - bottom + 31, "text-anchor": "middle", class: "tick" }, label(c.sub, band - 4, 11));
      const hit = el(s, "rect", { x: cx - band / 2, y: top, width: band, height: h - bottom - top, fill: "transparent" });
      hit.addEventListener("mousemove", (ev) => tip(`<b>${esc(c.label)}</b>` + o.series.map((ser) =>
        `<div><i style="background:${ser.colors?.[i] || ser.color}"></i>${esc(ser.name)}: <b>${(o.fmt || fmtNum)(ser.values[i])}</b></div>`).join("") +
        (c.note ? `<div class="tip-note">${esc(c.note)}</div>` : ""), ev));
    });
    if (o.yLabel) el(s, "text", { x: left, y: 10, class: "tick" }, o.yLabel);
    el(s, "line", { x1: left, x2: w - right, y1: sy(0), y2: sy(0), stroke: css("--ink-3"), "stroke-width": 1 });
  }

  // ---------------------------------------------------------------- line with band
  // opts: x [labels], series [{name, color, values}], band {lo, hi, color, name}, ref {value, label}, fmt
  function line(host, o) {
    const h = o.height || 260, top = 14, bottom = 28, left = 40, right = 56;
    const [s, w] = frame(host, h, o.title);
    const all = o.series.flatMap((x) => x.values).concat(o.band ? o.band.hi : [], o.ref ? [o.ref.value] : []);
    // y from 0 unless o.yMin is given (a line, unlike a bar, may start above zero)
    const y0 = o.yMin ?? 0;
    const span = nice(Math.max(...all) - y0);
    const ticks = span.map((t) => +(y0 + t).toFixed(10));
    const top_ = ticks[ticks.length - 1];
    const tickFmt = o.fmtTick || ((v) => fmtNum(v, top_ - y0 <= 2 ? 2 : 0));
    const n = o.x.length;
    const sx = (i) => left + (w - left - right) * (n === 1 ? 0.5 : i / (n - 1));
    const sy = (v) => h - bottom - (h - bottom - top) * ((v - y0) / (top_ - y0));
    for (const t of ticks) {
      el(s, "line", { x1: left, x2: w - right, y1: sy(t), y2: sy(t), stroke: css("--grid"), "stroke-width": 1 });
      el(s, "text", { x: left - 6, y: sy(t) + 4, "text-anchor": "end", class: "tick" }, tickFmt(t));
    }
    const every = Math.ceil(n / Math.max(2, Math.floor((w - left - right) / 54)));
    o.x.forEach((lab, i) => { if (i % every === 0 || i === n - 1) el(s, "text", { x: sx(i), y: h - 8, "text-anchor": "middle", class: "tick" }, lab); });
    if (o.band) {
      const pts = o.band.hi.map((v, i) => `${sx(i)},${sy(v)}`).concat(o.band.lo.map((v, i) => `${sx(i)},${sy(v)}`).reverse());
      el(s, "polygon", { points: pts.join(" "), fill: o.band.color, "fill-opacity": 0.12 });
    }
    if (o.ref) {
      el(s, "line", { x1: left, x2: w - right, y1: sy(o.ref.value), y2: sy(o.ref.value), stroke: css("--ink-2"), "stroke-width": 1.5, "stroke-dasharray": "6 4" });
      el(s, "text", { x: w - right + 4, y: sy(o.ref.value) + 4, class: "ref-label" }, o.ref.label);
    }
    for (const ser of o.series) {
      el(s, "polyline", { points: ser.values.map((v, i) => `${sx(i)},${sy(v)}`).join(" "), fill: "none",
        stroke: ser.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
      const last = ser.values.length - 1;
      el(s, "circle", { cx: sx(last), cy: sy(ser.values[last]), r: 4, fill: ser.color, stroke: css("--sheet"), "stroke-width": 2 });
      el(s, "text", { x: sx(last) + 8, y: sy(ser.values[last]) - 6, class: "val" }, (o.fmt || ((v) => fmtNum(v, 0)))(ser.values[last]));
    }
    const cross = el(s, "line", { y1: top, y2: h - bottom, stroke: css("--ink-3"), "stroke-width": 1, visibility: "hidden" });
    const dots = o.series.map((ser) => el(s, "circle", { r: 4, fill: ser.color, stroke: css("--sheet"), "stroke-width": 2, visibility: "hidden" }));
    const hit = el(s, "rect", { x: left, y: top, width: w - left - right, height: h - bottom - top, fill: "transparent" });
    hit.addEventListener("mousemove", (ev) => {
      const box = s.getBoundingClientRect();
      const px = (ev.clientX - box.left) * (w / box.width);
      const i = Math.max(0, Math.min(n - 1, Math.round((px - left) / ((w - left - right) / Math.max(1, n - 1)))));
      cross.setAttribute("x1", sx(i)); cross.setAttribute("x2", sx(i)); cross.setAttribute("visibility", "visible");
      dots.forEach((d, k) => { d.setAttribute("cx", sx(i)); d.setAttribute("cy", sy(o.series[k].values[i])); d.setAttribute("visibility", "visible"); });
      tip(`<b>${esc(o.xFull ? o.xFull[i] : o.x[i])}</b>` + o.series.map((ser) =>
        `<div><i style="background:${ser.color}"></i>${esc(ser.name)}: <b>${(o.fmt || fmtNum)(ser.values[i])}</b></div>`).join("") +
        (o.band ? `<div class="tip-note">${esc(o.band.name)}: ${fmtNum(o.band.lo[i], 0)}–${fmtNum(o.band.hi[i], 0)}</div>` : ""), ev);
    });
    hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); });
  }

  // ---------------------------------------------------------------- dumbbell (before -> after)
  // opts: rows [{label, a, b, note}], names [a, b], colors [a, b], fmt, max
  function dumbbell(host, o) {
    const rowH = 26, top = 6, bottom = 24;
    const h = top + o.rows.length * rowH + bottom;
    const [s, w] = frame(host, h, o.title);
    const labW = Math.min(w * 0.42, Math.max(...o.rows.map((r) => textW(r.label))) + 12);
    const x0 = labW + 6, x1 = w - 40;
    const ticks = nice(o.max ?? Math.max(...o.rows.map((r) => Math.max(r.a, r.b))));
    const sx = (v) => x0 + (x1 - x0) * (v / ticks[ticks.length - 1]);
    const plotB = h - bottom;
    for (const t of ticks) {
      el(s, "line", { x1: sx(t), x2: sx(t), y1: top, y2: plotB, stroke: css("--grid"), "stroke-width": 1 });
      el(s, "text", { x: sx(t), y: plotB + 16, "text-anchor": "middle", class: "tick" }, (o.fmtTick || fmtNum)(t));
    }
    o.rows.forEach((r, i) => {
      const y = top + i * rowH + rowH / 2;
      el(s, "text", { x: 0, y: y + 4, class: "row-label" }, label(r.label, labW - 6));
      el(s, "line", { x1: sx(r.a), x2: sx(r.b), y1: y, y2: y, stroke: css("--neutral"), "stroke-width": 2, "stroke-linecap": "round" });
      el(s, "circle", { cx: sx(r.a), cy: y, r: 5, fill: o.colors[0], stroke: css("--sheet"), "stroke-width": 2 });
      el(s, "circle", { cx: sx(r.b), cy: y, r: 5, fill: o.colors[1], stroke: css("--sheet"), "stroke-width": 2 });
      el(s, "text", { x: Math.max(sx(r.a), sx(r.b)) + 9, y: y + 4, class: "val" }, (o.fmt || fmtNum)(r.b));
      const hit = el(s, "rect", { x: 0, y: y - rowH / 2, width: w, height: rowH, fill: "transparent" });
      hit.addEventListener("mousemove", (ev) => tip(`<b>${esc(r.label)}</b>` +
        `<div><i style="background:${o.colors[0]}"></i>${esc(o.names[0])}: <b>${(o.fmt || fmtNum)(r.a)}</b></div>` +
        `<div><i style="background:${o.colors[1]}"></i>${esc(o.names[1])}: <b>${(o.fmt || fmtNum)(r.b)}</b></div>` +
        (r.note ? `<div class="tip-note">${esc(r.note)}</div>` : ""), ev));
    });
  }

  // ---------------------------------------------------------------- scatter
  // opts: groups [{key, name, color, r}] (drawn in order), points [{x, y, g, tip}], xLabel, yLabel
  function scatter(host, o) {
    const h = o.height || 320, top = 12, bottom = 40, left = 54, right = 14;
    const [s, w] = frame(host, h, o.title);
    const xs = o.points.map((p) => p.x), ys = o.points.map((p) => p.y);
    const pad = (lo, hi) => { const d = (hi - lo) || Math.abs(hi) * 0.05 || 1; return [lo - d * 0.08, hi + d * 0.08]; };
    const [xl, xh] = pad(Math.min(...xs), Math.max(...xs)), [yl, yh] = pad(Math.min(...ys), Math.max(...ys));
    const sx = (v) => left + (w - left - right) * (v - xl) / (xh - xl);
    const sy = (v) => h - bottom - (h - bottom - top) * (v - yl) / (yh - yl);
    const ticksOf = (lo, hi) => { const st = nice(hi - lo, 4); const step = st[1] - st[0];
      const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) out.push(+v.toFixed(10)); return out; };
    for (const t of ticksOf(yl, yh)) {
      el(s, "line", { x1: left, x2: w - right, y1: sy(t), y2: sy(t), stroke: css("--grid"), "stroke-width": 1 });
      el(s, "text", { x: left - 6, y: sy(t) + 4, "text-anchor": "end", class: "tick" }, fmtNum(t));
    }
    for (const t of ticksOf(xl, xh)) {
      el(s, "line", { x1: sx(t), x2: sx(t), y1: top, y2: h - bottom, stroke: css("--grid"), "stroke-width": 1 });
      el(s, "text", { x: sx(t), y: h - bottom + 16, "text-anchor": "middle", class: "tick" }, fmtNum(t));
    }
    if (o.diag) {   // y = x reference, e.g. "reading equals the model"
      const a = Math.max(xl, yl), b = Math.min(xh, yh);
      if (b > a) {
        el(s, "line", { x1: sx(a), y1: sy(a), x2: sx(b), y2: sy(b), stroke: css("--ink-2"), "stroke-width": 1.5, "stroke-dasharray": "6 4" });
        el(s, "text", { x: sx(b) - 4, y: sy(b) - 6, "text-anchor": "end", class: "ref-label" }, o.diag);
      }
    }
    el(s, "text", { x: (left + w - right) / 2, y: h - 6, "text-anchor": "middle", class: "axis-label" }, o.xLabel);
    el(s, "text", { x: 12, y: (top + h - bottom) / 2, "text-anchor": "middle", class: "axis-label",
      transform: `rotate(-90 12 ${(top + h - bottom) / 2})` }, o.yLabel);
    const drawn = [];
    for (const g of o.groups) {
      for (const p of o.points.filter((q) => q.g === g.key)) {
        const cx = sx(p.x), cy = sy(p.y), r = g.r || 4.5;
        if (g.shape === "diamond") {
          const d = r * 1.35;
          el(s, "path", { d: `M${cx},${cy - d}L${cx + d},${cy}L${cx},${cy + d}L${cx - d},${cy}Z`, fill: g.color,
            stroke: css("--sheet"), "stroke-width": 2, "stroke-linejoin": "round", opacity: g.opacity });
        } else {
          if (g.ringColor) el(s, "circle", { cx, cy, r: r + 3.5, fill: g.ringColor, stroke: css("--sheet"), "stroke-width": 2 });
          el(s, "circle", { cx, cy, r, fill: g.color, stroke: css("--sheet"), "stroke-width": g.ring ?? 2, opacity: g.opacity });
        }
        drawn.push({ p, g, x: cx, y: cy });
      }
    }
    const ring = el(s, "circle", { r: 8, fill: "none", stroke: css("--ink"), "stroke-width": 1.5, visibility: "hidden" });
    const hit = el(s, "rect", { x: left, y: top, width: w - left - right, height: h - bottom - top, fill: "transparent" });
    hit.addEventListener("mousemove", (ev) => {
      const box = s.getBoundingClientRect(), k = w / box.width;
      const mx = (ev.clientX - box.left) * k, my = (ev.clientY - box.top) * k;
      let best = null, bd = 16 * 16;
      for (let i = drawn.length - 1; i >= 0; i--) {         // top-most first
        const d = (drawn[i].x - mx) ** 2 + (drawn[i].y - my) ** 2;
        if (d < bd) { bd = d; best = drawn[i]; }
      }
      if (!best) { ring.setAttribute("visibility", "hidden"); return hide(); }
      ring.setAttribute("cx", best.x); ring.setAttribute("cy", best.y); ring.setAttribute("visibility", "visible");
      tip(`<div><i style="background:${best.g.color}"></i><b>${esc(best.g.name)}</b></div>${best.p.tip || ""}`, ev);
      if (o.onHover) o.onHover(best.p);
    });
    hit.addEventListener("mouseleave", () => { ring.setAttribute("visibility", "hidden"); hide(); });
  }

  // ---------------------------------------------------------------- heatmap (sequential blue)
  const RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
  // dark surface: low values sit near the surface (dark blue), high values are the brightest
  const RAMP_DARK = ["#16263c", "#0f4a96", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7"];
  function heatmap(host, o) {
    const dark = getComputedStyle(document.documentElement).colorScheme === "dark";
    const ramp = dark ? (o.ramp?.dark || RAMP_DARK) : (o.ramp?.light || RAMP);
    const cell = 46, left = Math.max(...o.rows.map((r) => textW(r))) + 14, top = 22;
    const h = top + o.rows.length * cell + 4;
    const [s, w] = frame(host, h, o.title);
    const cw = Math.min(110, (w - left) / o.cols.length);
    const max = Math.max(...o.values.flat());
    o.cols.forEach((c, j) => el(s, "text", { x: left + cw * j + cw / 2, y: 14, "text-anchor": "middle", class: "tick" }, c));
    o.rows.forEach((r, i) => {
      el(s, "text", { x: left - 8, y: top + cell * i + cell / 2 + 4, "text-anchor": "end", class: "row-label" }, r);
      o.cols.forEach((c, j) => {
        const v = o.values[i][j], k = Math.min(ramp.length - 1, Math.floor((v / max) * (ramp.length - 0.001)));
        el(s, "rect", { x: left + cw * j + 1, y: top + cell * i + 1, width: cw - 2, height: cell - 2, rx: 4, fill: ramp[k] });
        el(s, "text", { x: left + cw * j + cw / 2, y: top + cell * i + cell / 2 + 4, "text-anchor": "middle",
          class: "cell-val", fill: (dark ? k <= 4 : k >= 3) ? "#ffffff" : "#191919" }, fmtNum(v, 0));
        const hit = el(s, "rect", { x: left + cw * j, y: top + cell * i, width: cw, height: cell, fill: "transparent" });
        hit.addEventListener("mousemove", (ev) => tip(o.tip(i, j, v), ev));
      });
    });
  }

  // ---------------------------------------------------------------- tall segmented bar
  function segbar(host, o) {
    const h = 28;
    const [s, w] = frame(host, h, o.title);
    const total = o.parts.reduce((a, p) => a + p.value, 0) || 1;
    let x = 0;
    o.parts.forEach((p, i) => {
      if (!p.value) return;
      const pw = (w - 2 * (o.parts.filter((q) => q.value).length - 1)) * p.value / total;
      el(s, "rect", { x, y: 0, width: Math.max(1, pw), height: h, rx: 4, fill: p.color });
      const lab = `${Math.round(100 * p.value / total)}%`;
      if (textW(lab) + 12 < pw) el(s, "text", { x: x + 7, y: h / 2 + 4, class: "cell-val", fill: p.ink || "#ffffff" }, lab);
      const hit = el(s, "rect", { x, y: 0, width: Math.max(1, pw), height: h, fill: "transparent" });
      hit.addEventListener("mousemove", (ev) => tip(`<div><i style="background:${p.color}"></i><b>${esc(p.label)}</b></div>` +
        `<div>${p.value.toLocaleString()} (${(100 * p.value / total).toFixed(1)}%)</div>`, ev));
      x += pw + 2;
    });
  }

  const TYPES = { hbar, vbar, line, dumbbell, scatter, heatmap, segbar };
  function draw(host, type, opts) {
    registry.set(host, [type, opts]);
    TYPES[type](host, opts);
  }
  function redraw() {
    for (const [host, [type, opts]] of registry) {
      if (!host.isConnected) { registry.delete(host); continue; }
      if (host.offsetParent !== null) TYPES[type](host, opts);
    }
  }
  let t = 0;
  addEventListener("resize", () => { clearTimeout(t); t = setTimeout(redraw, 120); });
  const esc = (x) => String(x ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  return { draw, redraw, css, fmtNum, hide };
})();
