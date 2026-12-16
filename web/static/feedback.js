// Human feedback loops on the route planner page (uses map, $ and L from app.js).
//  * Report a road problem: upload a photo -> the detector boxes it -> you confirm what is real
//    -> Update map -> the safest route avoids it (and the photo trains the next detector).
//  * Click a road: say it is greener / more polluted than shown (optionally your AQI reading).
//  * Greenest results: say which route you would take -> the green weights are refitted
//    from these choices on the Feedback & models page.
"use strict";

const FB_COLOUR = { pothole: "#dc2626", crack: "#f59e0b", speed_breaker: "#7c3aed" };
const userName = () => localStorage.getItem("reviewer") || "";
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function postJSON(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user: userName(), ...body }) });
  const d = await r.json().catch(() => ({ error: `HTTP ${r.status}` }));
  if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`);
  return d;
}

// ------------------------------------------------------------------ modal helpers
const modal = $("#report"), body = $("#report-body");
function openModal(title, html) {
  modal.querySelector(".sheet-head b").textContent = title;
  body.innerHTML = html;
  modal.hidden = false;
  modal.classList.remove("picking");
}
function closeModal() { modal.hidden = true; pickMarker && map.removeLayer(pickMarker); pickMarker = null; }
$("#report-close").onclick = closeModal;
modal.addEventListener("click", (e) => { if (e.target === modal) closeModal(); });

let pickMarker = null;
function pickOnMap(text) {
  return new Promise((resolve) => {
    modal.classList.add("picking");
    const banner = document.createElement("div");
    banner.className = "pick-banner";
    banner.innerHTML = `${esc(text)} <a href="#" style="color:#8ab4f8;margin-left:8px">cancel</a>`;
    document.body.appendChild(banner);
    const done = (ll) => {
      banner.remove();
      map.off("click", onClick);
      modal.classList.remove("picking");
      setTimeout(() => map.closePopup(), 0);   // the normal click popup must not open
      resolve(ll);
    };
    const onClick = (e) => done(e.latlng);
    banner.querySelector("a").onclick = (e) => { e.preventDefault(); done(null); };
    map.on("click", onClick);
  });
}
function showPick(ll) {
  pickMarker && map.removeLayer(pickMarker);
  pickMarker = L.circleMarker(ll, { radius: 8, color: "#e8710a", weight: 3, fillColor: "#fff", fillOpacity: 1 })
    .bindTooltip("photo location").addTo(map);
}

// ------------------------------------------------------------------ report a road problem
function reportForm(preset) {
  let loc = preset ? { lat: preset.lat, lon: preset.lng } : null;
  openModal("Report a road problem", `
    <p class="small">Upload a photo of a pothole, crack or speed breaker taken from the road. The hazard
      detector marks what it sees, you confirm what is real, and the safest route then goes around it.
      Confirmed photos also teach the detector.</p>
    <label>Photo</label>
    <input type="file" id="r-file" accept="image/jpeg,image/png,image/webp" capture="environment">
    <label>Where was it taken?</label>
    <div class="small" id="r-loc">${loc ? `On the map: ${loc.lat.toFixed(5)}, ${loc.lon.toFixed(5)}` :
      "From the photo's GPS (phone photos with location on). If it has none, you'll be asked to click the map."}</div>
    <div class="btns"><button class="btn" id="r-pick">${loc ? "Change place on map" : "Pick the place on the map instead"}</button></div>
    <label>Your name (optional)</label>
    <input type="text" id="r-user" value="${esc(userName())}" placeholder="anonymous">
    <div class="btns"><button class="btn primary" id="r-send">Upload and check</button></div>
    <p id="r-msg"></p>`);
  if (loc) showPick([loc.lat, loc.lon]);
  $("#r-user").onchange = () => localStorage.setItem("reviewer", $("#r-user").value.trim());
  $("#r-pick").onclick = async () => {
    const ll = await pickOnMap("Click the map where the photo was taken");
    if (!ll) return;
    loc = { lat: ll.lat, lon: ll.lng };
    showPick(ll);
    $("#r-loc").textContent = `On the map: ${loc.lat.toFixed(5)}, ${loc.lon.toFixed(5)}`;
    $("#r-pick").textContent = "Change place on map";
  };
  $("#r-send").onclick = async () => {
    const f = $("#r-file").files[0];
    if (!f) { $("#r-msg").className = "err"; $("#r-msg").textContent = "Choose a photo first."; return; }
    localStorage.setItem("reviewer", $("#r-user").value.trim());
    $("#r-send").disabled = true;
    $("#r-msg").className = "small";
    $("#r-msg").textContent = "Uploading and running the hazard detector…";
    const q = new URLSearchParams({ name: f.name, user: userName() });
    if (loc) { q.set("lat", loc.lat); q.set("lon", loc.lon); }
    try {
      const r = await fetch(`/api/report/photo?${q}`, { method: "POST", body: f });
      const d = await r.json();
      if (!r.ok) {
        $("#r-send").disabled = false;
        $("#r-msg").className = "err";
        $("#r-msg").textContent = d.error;
        if (d.need_location) $("#r-pick").click();
        return;
      }
      confirmForm(d, URL.createObjectURL(f));
    } catch (e) {
      $("#r-send").disabled = false;
      $("#r-msg").className = "err";
      $("#r-msg").textContent = "Upload failed: " + e.message;
    }
  };
}

function confirmForm(d, imgUrl) {
  showPick([d.lat, d.lon]);
  map.setView([d.lat, d.lon], Math.max(map.getZoom(), 15));
  if (d.reviewed) {
    openModal("Already reported", `<p class="small">This photo was uploaded and reviewed before. Nothing more to do.</p>`);
    return;
  }
  const real = new Set(d.boxes.map((b, i) => (b.on_map ? i : -1)).filter((i) => i >= 0));
  const rows = d.boxes.map((b, i) => `
    <div class="boxrow" data-i="${i}"><b style="color:${FB_COLOUR[b.cls]}">${i}</b>
      <span>${b.cls.replace("_", " ")} <span class="small">${Math.round(100 * b.conf)}% sure</span></span><span class="chk"></span></div>`).join("");
  openModal("Is this right?", `
    <div class="rphoto"><img src="${imgUrl}" alt=""><svg viewBox="0 0 1 1" preserveAspectRatio="none">${d.boxes.map((b, i) => {
      const [cx, cy, w, h] = b.xywhn;
      return `<rect data-i="${i}" x="${cx - w / 2}" y="${cy - h / 2}" width="${w}" height="${h}" stroke="${FB_COLOUR[b.cls] || "#000"}"></rect>`;
    }).join("")}</svg></div>
    ${d.boxes.length ? `<p class="small">The detector marked ${d.boxes.length} thing${d.boxes.length > 1 ? "s" : ""}.
      Tick the ones that are really there (click the row or the box); the rest are saved as false alarms.</p>${rows}
      <label>Something it missed?</label>`
    : `<p class="small">The detector found nothing in this photo. What does it show?</p><label>The photo shows</label>`}
    <select id="r-missed"><option value="">${d.boxes.length ? "nothing else" : "a clear road (no hazard)"}</option>
      <option value="pothole">a pothole</option><option value="crack">a crack</option><option value="speed_breaker">a speed breaker</option></select>
    <div class="btns"><button class="btn primary" id="r-ok">Save</button></div><p id="r-msg"></p>`);
  const paint = () => {
    body.querySelectorAll("[data-i]").forEach((e) => e.classList.toggle("real", real.has(+e.dataset.i)));
    body.querySelectorAll(".boxrow .chk").forEach((e, i) => { e.textContent = real.has(i) ? "✔" : ""; });
  };
  body.querySelectorAll("[data-i]").forEach((e) => e.addEventListener("click", () => {
    const i = +e.dataset.i;
    real.has(i) ? real.delete(i) : real.add(i);
    paint();
  }));
  paint();
  $("#r-ok").onclick = async () => {
    $("#r-ok").disabled = true;
    try {
      await postJSON("/api/report/confirm", { id: d.id, accept: [...real], missed: $("#r-missed").value });
      thanksHazard(real.size || $("#r-missed").value);
    } catch (e) {
      $("#r-ok").disabled = false;
      $("#r-msg").className = "err";
      $("#r-msg").textContent = e.message;
    }
  };
}

async function thanksHazard(found) {
  const s = await (await fetch("/api/model/hazard")).json();
  const left = Math.max(0, s.retrain_min_new - s.new_since_last_training);
  openModal("Thank you", `
    <p class="ok">Saved. ${found ? "The hazard is recorded." : "Recorded as a false alarm / clear road, which also teaches the detector."}</p>
    <p class="small">${s.map.reviewed_since_update} review(s) are waiting to go on the map.
      ${found ? "Update the map so the safest route avoids it now." : ""}</p>
    <p class="small">Detector: ${s.new_since_last_training} new verified photo(s) since it was last trained;
      ${left ? `${left} more and it can retrain itself.` : "enough to retrain it (Feedback & models page)."}</p>
    <div class="btns"><button class="btn primary" id="r-map">Update map now</button>
      <button class="btn" id="r-more">Report another</button></div><p id="r-msg"></p>`);
  $("#r-more").onclick = () => reportForm();
  $("#r-map").onclick = () => updateHazardMap($("#r-map"), $("#r-msg"));
}

async function updateHazardMap(btn, out) {
  btn.disabled = true;
  out.className = "small";
  out.textContent = "Updating the hazard map (about a minute)…";
  try {
    await postJSON("/api/review/update-map", {});
  } catch (e) {
    if (!/already/.test(e.message)) { out.className = "err"; out.textContent = e.message; btn.disabled = false; return; }
  }
  const poll = async () => {
    const s = await (await fetch("/api/model/hazard")).json();
    if (s.map.status === "running") return setTimeout(poll, 3000);
    if (s.map.status === "error") { out.className = "err"; out.textContent = "Map update failed: " + s.map.error; return; }
    ROUTE_CACHE.clear();   // routes computed before the update are stale
    out.className = "ok";
    out.textContent = `Map updated: ${s.potholes_on_map} potholes on the map. Ask for a Safest route to use it.`;
  };
  setTimeout(poll, 3000);
}

$("#report-btn").onclick = () => reportForm();

// ------------------------------------------------------------------ road flags (green model)
function flagForm(ll, label) {
  openModal(label === "green" ? "This road is greener / cleaner than shown" : "This road is more polluted than shown", `
    <p class="small">Your report changes this road's cost for the greenest route once the green model is
      updated. Several reports on the same road count more than one.</p>
    <label>Your AQI reading here (optional, e.g. from a portable monitor or app)</label>
    <input type="number" id="f-aqi" min="0" max="1000" step="1" placeholder="e.g. 120">
    <label>What did you notice? (optional)</label>
    <input type="text" id="f-note" maxlength="300" placeholder="${label === "green" ? "tree cover, park, little traffic…" : "traffic jam, dust, burning, factory smoke…"}">
    <label>Your name (optional)</label>
    <input type="text" id="f-user" value="${esc(userName())}" placeholder="anonymous">
    <div class="btns"><button class="btn primary" id="f-send">Send</button></div><p id="f-msg"></p>`);
  showPick(ll);
  $("#f-send").onclick = async () => {
    localStorage.setItem("reviewer", $("#f-user").value.trim());
    $("#f-send").disabled = true;
    try {
      const d = await postJSON("/api/green/flag", { lat: ll.lat, lon: ll.lng, label,
        aqi: $("#f-aqi").value, note: $("#f-note").value });
      openModal("Thank you", `
        <p class="ok">Recorded for ${d.road ? esc(d.road) : "this road"} (${d.distance_m} m from where you clicked).</p>
        <p class="small">Model estimate here: AQI ${d.model_aqi ?? "unknown"}${d.your_aqi != null ? `; your reading: AQI ${d.your_aqi}` : ""}.</p>
        <p class="small">It takes effect when the green model is updated.</p>
        <div class="btns"><button class="btn primary" id="f-apply">Update green model now</button>
          <a class="btn" href="/models">Review all feedback</a></div><p id="f-msg"></p>`);
      $("#f-apply").onclick = () => applyGreen($("#f-apply"), $("#f-msg"));
    } catch (e) {
      $("#f-send").disabled = false;
      $("#f-msg").className = "err";
      $("#f-msg").textContent = e.message;
    }
  };
}

async function applyGreen(btn, out) {
  btn.disabled = true;
  out.className = "small";
  out.textContent = "Updating the green model…";
  try { await postJSON("/api/model/green/apply", {}); } catch (e) {
    out.className = "err"; out.textContent = e.message; btn.disabled = false; return;
  }
  const poll = async () => {
    const s = await (await fetch("/api/model/green")).json();
    if (s.apply.status === "running") return setTimeout(poll, 2000);
    if (s.apply.status === "error") { out.className = "err"; out.textContent = s.apply.error; return; }
    ROUTE_CACHE.clear();
    out.className = "ok";
    out.textContent = "Green model updated. Greenest routes now use your report.";
  };
  setTimeout(poll, 2000);
}

window.extraPopup = (div, ll) => {
  const sep = document.createElement("div");
  sep.className = "sep";
  sep.textContent = "Feedback";
  div.appendChild(sep);
  for (const [label, fn] of [["Report a hazard here", () => reportForm(ll)],
                             ["Road is greener than shown", () => flagForm(ll, "green")],
                             ["Road is more polluted than shown", () => flagForm(ll, "polluted")]]) {
    const b = document.createElement("button");
    b.textContent = label;
    b.onclick = () => { map.closePopup(); fn(); };
    div.appendChild(b);
  }
};

// ------------------------------------------------------------------ route choice (green model)
window.afterRoute = (data, res) => {
  if (data.mode !== "greenest" || !data.feedback_id) return;
  const box = document.createElement("div");
  box.className = "choice";
  box.innerHTML = `<b>Which route would you take?</b>
    <div class="btns"><button data-c="greenest">Greenest</button><button data-c="shortest">Shortest</button></div>
    <div class="small">Your choice teaches the planner how much detour cleaner air is worth to people.</div>`;
  res.insertBefore(box, res.querySelector(".card"));
  box.querySelectorAll("button").forEach((b) => b.onclick = async () => {
    box.querySelectorAll("button").forEach((x) => (x.disabled = true));
    try {
      const d = await postJSON("/api/green/choice", { feedback_id: data.feedback_id, chosen: b.dataset.c });
      box.innerHTML = `<b>Thanks: you chose the ${d.recorded} route.</b>
        <div class="small">${d.n_preferences} choice(s) recorded so far. <a href="/models">Refit the green model</a> from them.</div>`;
    } catch (e) {
      box.querySelector(".small").textContent = e.message;
    }
  });
};
