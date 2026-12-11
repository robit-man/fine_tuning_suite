// Live state from the daemon (server-sent events), rendering, and the threads joining workflows to resources.
"use strict";
let latest = null, hovered = null;
let selectedRun = null;
const olderRun = document.getElementById("older-run"), newerRun = document.getElementById("newer-run");

function selectRun(offset) {
  if (!latest) return;
  const {curricula} = latest;
  const index = Math.max(0, curricula.findIndex(c => c.id === selectedRun)) + offset;
  if (!curricula[index]) return;
  selectedRun = index === 0 ? null : curricula[index].id;
  render(latest);
  window.scrollTo(0, 0);
}
olderRun.addEventListener("click", () => selectRun(1));
newerRun.addEventListener("click", () => selectRun(-1));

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
  requestAnimationFrame(drawThreads);
}

// A box in the grid's own layout coordinates, so threads stay put at any interface scale.
function box(el, grid) {
  let left = 0, top = 0, node = el;
  while (node && node !== grid) { left += node.offsetLeft; top += node.offsetTop; node = node.offsetParent; }
  return { left, top, right: left + el.offsetWidth, height: el.offsetHeight };
}

function drawThreads() {
  const svg = document.getElementById("threads"), grid = document.getElementById("grid");
  const paths = [], origin = { left: 0, top: 0 };
  document.querySelectorAll(".workflow[data-workflow]").forEach(card => {
    if (!card.getClientRects().length) return;
    const id = card.dataset.workflow, from = box(card, grid);
    document.querySelectorAll(`[data-holders~="${CSS.escape(id)}"]`).forEach(target => {
      const to = box(target, grid);
      const y1 = from.top + 22 - origin.top, y2 = to.top + Math.min(22, to.height / 2) - origin.top;
      let d;
      if (to.left > from.right - 4) {  // side by side: arc across the gap
        const x1 = from.right, x2 = to.left, bend = Math.max(40, (x2 - x1) / 2);
        d = `M${x1},${y1} C${x1 + bend},${y1} ${x2 - bend},${y2} ${x2},${y2}`;
      } else {  // stacked: run down the left gutter, one lane per workflow
        const lane = 8 + 7 * (Object.keys(palette).indexOf(id) % 4);
        const x1 = from.left, x2 = to.left, gx = Math.min(x1, x2) - lane - 6;
        d = `M${x1},${y1} C${gx},${y1} ${gx},${y1} ${gx},${y1 + 18} L${gx},${y2 - 18} C${gx},${y2} ${gx},${y2} ${x2},${y2}`;
      }
      paths.push(`<path class="${hovered === id ? "hot" : ""}" data-for="${esc(id)}" stroke="${colorOf(id)}" d="${d}"/>`);
    });
  });
  svg.innerHTML = paths.join("");
}

function highlight(id) {
  hovered = id;
  document.querySelectorAll(".threads path").forEach(p => p.classList.toggle("hot", p.dataset.for === id));
  document.querySelectorAll(".workflow, .gpu").forEach(card => {
    const on = id && (card.dataset.workflow === id || (card.dataset.holders || "").split(" ").includes(id));
    card.classList.toggle("hot", !!on);
    if (on && !card.dataset.workflow) card.style.setProperty("--hl", colorOf(id));
  });
}
document.addEventListener("mouseover", e => {
  const card = e.target.closest(".workflow, .gpu, .port");
  const id = card ? (card.dataset.workflow || (card.dataset.holders || "").split(" ")[0] || null) : null;
  if (id !== hovered) highlight(id);
});
addEventListener("resize", () => requestAnimationFrame(drawThreads));
addEventListener("scroll", () => requestAnimationFrame(drawThreads), true);
document.addEventListener("toggle", () => requestAnimationFrame(drawThreads), true);

function connect() {
  const live = document.getElementById("live"), text = document.getElementById("live-text");
  const stream = new EventSource("/api/stream");
  stream.onmessage = e => {
    live.classList.add("on");
    text.textContent = "live";
    render(JSON.parse(e.data));
  };
  stream.onerror = () => { live.classList.remove("on"); text.textContent = "reconnecting"; };
}
const mirrorPath = document.documentElement.dataset.observatoryState;
async function pollMirror() {
  const live = document.getElementById("live"), text = document.getElementById("live-text");
  try {
    const response = await fetch(mirrorPath, {cache: "no-store", signal: AbortSignal.timeout(6000)});
    if (!response.ok) throw new Error("Observatory state unavailable");
    render(await response.json());
    live.classList.add("on");
    text.textContent = "live";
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
  requestAnimationFrame(drawThreads);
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
