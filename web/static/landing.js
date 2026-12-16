// Side panel touches that are not routing: the chosen route type's colour and button wording,
// and the example trips shown before the first route. Uses $, choose and MODE from app.js.
"use strict";
(function () {
  const panel = $("#panel"), go = $("#go");
  const ACTION = { shortest: "Get the shortest route", greenest: "Get the greenest route",
    safest: "Get the safest route", optimal: "Find the optimal route" };
  function sync() {
    const m = (document.querySelector(".mode.active") || {}).dataset?.mode || "shortest";
    panel.dataset.mode = m;
    go.textContent = ACTION[m] || "Get directions";
  }
  // app.js switches the active class on click (also when a shared link selects a type)
  document.querySelectorAll(".mode").forEach((b) => b.addEventListener("click", () => setTimeout(sync, 0)));
  sync();
  // night / day: saved choice (shared with /models via localStorage "theme"), else the OS setting
  const root = document.documentElement, btn = $("#theme");
  const media = matchMedia("(prefers-color-scheme: dark)");
  function applyTheme() {
    const t = localStorage.getItem("theme");
    const dark = t ? t === "dark" : media.matches;
    root.classList.toggle("dark", dark);
    btn.setAttribute("aria-pressed", String(dark));
    btn.title = dark ? "Switch to the day map" : "Switch to the night map";
    $("#theme-label").textContent = dark ? "Day map" : "Night map";
  }
  btn.addEventListener("click", () => {
    localStorage.setItem("theme", root.classList.contains("dark") ? "light" : "dark");
    applyTheme();
  });
  media.addEventListener("change", applyTheme);
  applyTheme();

  document.querySelectorAll("#start button").forEach((b) => b.addEventListener("click", () => {
    const tile = document.querySelector(`.mode[data-mode="${b.dataset.mode}"]`);
    if (tile && !tile.classList.contains("active")) tile.click();
    choose("from", b.dataset.from);
    choose("to", b.dataset.to);
  }));
})();
