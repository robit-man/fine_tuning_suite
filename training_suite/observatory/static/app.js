// Live state from the daemon (server-sent events), rendering, and the threads joining workflows to resources.
"use strict";
let latest = null, hovered = null;
let selectedRun = new URLSearchParams(location.search).get("run");
let threadFrame = 0;
const olderRun = document.getElementById("older-run"), newerRun = document.getElementById("newer-run");

function selectRun(offset) {
  if (!latest) return;
  const {curricula} = latest;
  const index = Math.max(0, curricula.findIndex(c => c.id === selectedRun)) + offset;
  if (!curricula[index]) return;
  selectedRun = index === 0 ? null : curricula[index].id;
  const url = new URL(location.href);
  if (selectedRun) url.searchParams.set("run", selectedRun);
  else url.searchParams.delete("run");
  history.pushState(null, "", url);
  render(latest);
  window.scrollTo(0, 0);
}
olderRun.addEventListener("click", () => selectRun(1));
newerRun.addEventListener("click", () => selectRun(-1));
addEventListener("popstate", () => {
  selectedRun = new URLSearchParams(location.search).get("run");
  if (latest) render(latest);
});

function render(state) {
  latest = state;
  const {curricula} = state;
  const index = Math.max(0, curricula.findIndex(c => c.id === selectedRun));
  const curriculum = curricula[index];
  document.getElementById("run-navigation").hidden = curricula.length < 2;
  olderRun.disabled = index >= curricula.length - 1;
  newerRun.disabled = index === 0;
  document.getElementById("run-position").textContent = `${index + 1} of ${curricula.length}`;
  if (curriculum) {
    const linked = new Set(curriculum.stages.flatMap(stage => stage.workflows || []));
    const workflows = Object.fromEntries(Object.entries(state.workflows).filter(([id, workflow]) =>
      workflow.curriculum === curriculum.id || linked.has(id)));
    state = {...state, curricula: [curriculum], workflows};
  }
  const claims = claimsOf(state);
  renderCurricula(state);
  renderWorkflows(state);
  renderGpus(state, claims);
  renderPorts(state, claims);
  renderSources(state);
  renderHost(state);
  renderBroker(state);
  updateHighlights();
  scheduleThreads();
}

function scheduleThreads() {
  if (threadFrame) return;
  threadFrame = requestAnimationFrame(() => {
    threadFrame = 0;
    drawThreads();
  });
}

function drawThreads() {
  const svg = document.getElementById("threads");
  const visible = el => !el.closest("details:not([open])") && el.getClientRects().length;
  const cards = [...document.querySelectorAll("#workflows .workflow[data-workflow]")].filter(visible);
  const targets = [...document.querySelectorAll(".right [data-holders]")].filter(visible);
  const owners = card => targets.filter(target => target.dataset.holders.split(" ").includes(card.dataset.workflow));
  const selected = cards.find(card => card.dataset.workflow === hovered && owners(card).length)
    || cards.find(card => owners(card).length);
  const viewport = svg.getBoundingClientRect();
  if (!selected || !viewport.width || !viewport.height) {
    svg.replaceChildren();
    return;
  }

  // CSS zoom scales viewport boxes and the SVG together.
  const scaleX = svg.clientWidth / viewport.width, scaleY = svg.clientHeight / viewport.height;
  const bounds = element => {
    const rectangle = element.getBoundingClientRect();
    return {left: (rectangle.left - viewport.left) * scaleX,
      right: (rectangle.right - viewport.left) * scaleX,
      y: (rectangle.top - viewport.top) * scaleY + Math.min(22, rectangle.height * scaleY / 2)};
  };
  const id = selected.dataset.workflow;
  const from = bounds(selected);
  const endpoints = owners(selected).map(bounds);
  const leftmost = Math.min(...endpoints.map(to => to.left));
  const across = leftmost > from.right + 4;
  const start = across ? from.right : from.left;
  const lane = across ? (start + leftmost) / 2 : Math.max(4, Math.min(start, leftmost) - 14);
  const positions = [from.y, ...endpoints.map(to => to.y)];
  const trunk = `M${start},${from.y}H${lane} M${lane},${Math.min(...positions)}V${Math.max(...positions)}`;
  const branches = endpoints.map(to => `M${lane},${to.y}H${to.left}`).join(" ");
  svg.innerHTML = `<path class="${hovered === id ? "hot" : ""}" data-for="${esc(id)}" stroke="${colorOf(id)}" d="${trunk} ${branches}"/>`;
}

function updateHighlights() {
  document.querySelectorAll(".workflow, .gpu, .port").forEach(card => {
    const on = hovered && (card.dataset.workflow === hovered || (card.dataset.holders || "").split(" ").includes(hovered));
    card.classList.toggle("hot", !!on);
    if (on && !card.dataset.workflow) card.style.setProperty("--hl", colorOf(hovered));
  });
}

function highlightFrom(event) {
  const card = event.target.closest(".workflow, .gpu, .port");
  const id = card?.dataset.workflow || card?.dataset.holders?.split(" ")[0] || null;
  if (id === hovered) return;
  hovered = id;
  updateHighlights();
  scheduleThreads();
}
document.addEventListener("mouseover", highlightFrom);
document.addEventListener("focusin", highlightFrom);
addEventListener("resize", scheduleThreads);
new ResizeObserver(scheduleThreads).observe(document.getElementById("grid"));
document.addEventListener("toggle", scheduleThreads, true);

function connect() {
  const live = document.getElementById("live"), text = document.getElementById("live-text");
  const stream = new EventSource("/api/stream");
  stream.onmessage = e => {
    renderLive(JSON.parse(e.data));
  };
  stream.onerror = () => { live.classList.remove("on"); text.textContent = "reconnecting"; };
}
function renderLive(state) {
  render(state);
  const live = document.getElementById("live"), text = document.getElementById("live-text");
  const current = state.resources.time > 0 && state.time - state.resources.time < 20;
  live.classList.toggle("on", current);
  text.textContent = current ? "live" : "resource data delayed";
}
const mirrorPath = document.documentElement.dataset.observatoryState;
async function pollMirror() {
  const live = document.getElementById("live"), text = document.getElementById("live-text");
  try {
    const response = await fetch(mirrorPath, {cache: "no-store", signal: AbortSignal.timeout(6000)});
    if (!response.ok) throw new Error("Observatory state unavailable");
    renderLive(await response.json());
  } catch {
    live.classList.remove("on");
    text.textContent = "reconnecting";
  } finally {
    setTimeout(pollMirror, 1500);
  }
}
setInterval(() => {
  document.getElementById("clock").textContent = new Date().toLocaleTimeString();
}, 1000);
if (mirrorPath) pollMirror();
else fetch("/api/state").then(r => r.json()).then(render).finally(connect);

// Interface scale: + / - buttons and Ctrl +, Ctrl -, Ctrl 0; remembered between sessions.
const SCALES = [0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.25, 1.4, 1.6, 1.8, 2];
let scale = +(localStorage.getItem("observatory-scale") || 1);
function applyScale(next) {
  scale = SCALES.reduce((a, b) => Math.abs(b - next) < Math.abs(a - next) ? b : a);
  document.documentElement.style.zoom = scale;
  document.getElementById("zoom-level").textContent = Math.round(scale * 100) + "%";
  localStorage.setItem("observatory-scale", scale);
  scheduleThreads();
}
function stepScale(direction) { applyScale(SCALES[Math.max(0, Math.min(SCALES.length - 1, SCALES.indexOf(scale) + direction))]); }
document.getElementById("zoom-in").addEventListener("click", () => stepScale(1));
document.getElementById("zoom-out").addEventListener("click", () => stepScale(-1));
addEventListener("keydown", e => {
  if (!(e.ctrlKey || e.metaKey)) return;
  if (e.key === "+" || e.key === "=") { stepScale(1); e.preventDefault(); }
  else if (e.key === "-" || e.key === "_") { stepScale(-1); e.preventDefault(); }
  else if (e.key === "0") { applyScale(1); e.preventDefault(); }
});
applyScale(scale);
