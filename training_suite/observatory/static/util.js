// Shared helpers: escaping, durations, stable entity colors, tooltip, sparklines with hover.
"use strict";
const SERIES = ["--series-1", "--series-2", "--series-3", "--series-4", "--series-5", "--series-6", "--series-7", "--series-8"];
const STATUS = {
  running: ["--series-1", "▶", "running"], done: ["--good", "✓", "done"], failed: ["--critical", "✕", "failed"],
  stale: ["--warning", "!", "stale"], paused: ["--warning", "‖", "paused"], waiting: ["--warning", "…", "waiting"],
  pending: ["--text-faint", "○", "pending"], skipped: ["--text-faint", "–", "skipped"],
};

function esc(text) {
  return String(text ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}
function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function duration(seconds) {
  if (seconds == null) return "—";
  seconds = Math.max(0, Math.round(seconds));
  if (seconds < 90) return seconds + "s";
  if (seconds < 5400) return Math.round(seconds / 60) + "m";
  return Math.floor(seconds / 3600) + "h" + String(Math.round((seconds % 3600) / 60)).padStart(2, "0") + "m";
}
function clock(t) { return new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }); }
function mib(v) { return v == null ? "—" : v >= 1024 ? (v / 1024).toFixed(1) + " GiB" : Math.round(v) + " MiB"; }

// A color follows its workflow for the life of the window (and across reloads), never its rank.
const palette = JSON.parse(localStorage.getItem("observatory-colors") || "{}");
function colorOf(workflowId) {
  if (!(workflowId in palette)) {
    const used = new Set(Object.values(palette));
    const slot = SERIES.find(s => !used.has(s));
    palette[workflowId] = slot || null;  // past eight: neutral, never a generated hue
    localStorage.setItem("observatory-colors", JSON.stringify(palette));
  }
  return palette[workflowId] ? cssVar(palette[workflowId]) : cssVar("--neutral-a");
}
function statusBadge(status) {
  const [color, icon, label] = STATUS[status] || STATUS.pending;
  return `<span class="status"><b style="background:${cssVar(color)}"></b>${icon} ${esc(label)}</span>`;
}

const tip = {
  el: null,
  show(html, event) {
    this.el = this.el || document.getElementById("tip");
    this.el.innerHTML = html;
    this.el.classList.add("on");
    this.move(event);
  },
  move(event) {
    if (!this.el) return;
    const pad = 14, rect = this.el.getBoundingClientRect();
    let x = event.clientX + pad, y = event.clientY + pad;
    if (x + rect.width > innerWidth - 8) x = event.clientX - rect.width - pad;
    if (y + rect.height > innerHeight - 8) y = event.clientY - rect.height - pad;
    this.el.style.left = x + "px"; this.el.style.top = y + "px";
  },
  hide() { this.el && this.el.classList.remove("on"); },
};
document.addEventListener("mouseover", e => {
  const target = e.target.closest("[data-tip]");
  if (target) tip.show(target.dataset.tip, e);
});
document.addEventListener("mousemove", e => { if (e.target.closest("[data-tip]")) tip.move(e); });
document.addEventListener("mouseout", e => { if (e.target.closest("[data-tip]")) tip.hide(); });

// Sparkline: points [[t, v], ...]; 2px line, faint area, crosshair + tooltip on hover.
function sparkline(points, { width = 210, height = 48, color, max = null, format = v => v, label = "" } = {}) {
  if (!points || points.length < 2) return `<svg class="spark" viewBox="0 0 ${width} ${height}"></svg>`;
  const t0 = points[0][0], t1 = points[points.length - 1][0] || t0 + 1;
  const top = max ?? (Math.max(...points.map(p => p[1])) * 1.1 || 1);
  const x = t => 2 + ((t - t0) / (t1 - t0 || 1)) * (width - 4);
  const y = v => height - 3 - (v / top) * (height - 8);
  const line = points.map((p, i) => (i ? "L" : "M") + x(p[0]).toFixed(1) + "," + y(p[1]).toFixed(1)).join("");
  const data = esc(JSON.stringify(points.map(p => [p[0], p[1]])));
  return `<svg class="spark" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none" data-points="${data}"
      data-label="${esc(label)}" data-fmt="${format === undefined ? "" : esc(format.name)}" data-max="${top}">
    <path d="${line}L${x(t1)},${height}L${x(t0)},${height}Z" fill="${color}" opacity=".12"/>
    <path d="${line}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>
    <line class="cross" x1="0" x2="0" y1="0" y2="${height}" stroke="#9c9c9c" stroke-width="1" opacity="0" vector-effect="non-scaling-stroke"/>
  </svg>`;
}
const FORMATS = { pct: v => Math.round(v) + "%", count: v => (+v).toFixed(0), rate: v => (+v).toFixed(2) + "/min", raw: v => String(+v.toFixed ? +v.toFixed(3) : v) };
document.addEventListener("mousemove", e => {
  const svg = e.target.closest && e.target.closest("svg.spark[data-points]");
  document.querySelectorAll("svg.spark .cross").forEach(l => { if (!svg || !svg.contains(l)) l.setAttribute("opacity", 0); });
  if (!svg) { if (!e.target.closest || !e.target.closest("[data-tip]")) tip.hide(); return; }
  const points = JSON.parse(svg.dataset.points), rect = svg.getBoundingClientRect(), box = svg.viewBox.baseVal;
  const t0 = points[0][0], t1 = points[points.length - 1][0];
  const at = t0 + ((e.clientX - rect.left) / rect.width) * (t1 - t0);
  const nearest = points.reduce((a, b) => Math.abs(b[0] - at) < Math.abs(a[0] - at) ? b : a);
  const cross = svg.querySelector(".cross"), px = 2 + ((nearest[0] - t0) / (t1 - t0 || 1)) * (box.width - 4);
  cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("opacity", .6);
  const fmt = FORMATS[svg.dataset.fmt] || FORMATS.raw;
  tip.show(`<b>${esc(svg.dataset.label)}</b> ${esc(fmt(nearest[1]))}<div class="m">${clock(nearest[0])}</div>`, e);
});
