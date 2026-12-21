// Live state from the daemon (server-sent events), rendering, and the threads joining workflows to resources.
"use strict";
let latest = null, hovered = null;
let selectedRun = new URLSearchParams(location.search).get("run");
let threadFrame = 0, receivedAt = 0;
const pageQuery = {};
const olderRun = document.getElementById("older-run"), newerRun = document.getElementById("newer-run");
const runSelect = document.getElementById("run-select");

function chooseRun(id) {
  selectedRun = id;
  for (const key of Object.keys(pageQuery)) delete pageQuery[key];
  document.querySelectorAll("[data-search]").forEach(input => { input.value = ""; });
  const url = new URL(location.href);
  if (id) url.searchParams.set("run", id);
  else url.searchParams.delete("run");
  history.pushState(null, "", url);
  refresh();
  window.scrollTo(0, 0);
}
function selectRun(offset) {
  if (!latest) return;
  const index = latest.runs.findIndex(c => c.id === latest.curricula[0]?.id) + offset;
  if (latest.runs[index]) chooseRun(latest.runs[index].id);
}
olderRun.addEventListener("click", () => selectRun(1));
newerRun.addEventListener("click", () => selectRun(-1));
runSelect.addEventListener("change", () => chooseRun(runSelect.value));
document.getElementById("latest-run").addEventListener("click", () => chooseRun(null));
addEventListener("popstate", () => {
  selectedRun = new URLSearchParams(location.search).get("run");
  refresh();
});

function renderPager(name, page) {
  const el = document.getElementById(`pager-${name}`);
  const count = Math.max(1, Math.ceil(page.total / page.size));
  setHTML(el, count > 1 ? `<button data-page="${name}" data-value="${page.page - 1}" ${page.page <= 0 ? "disabled" : ""} aria-label="Previous ${name} page">←</button>
    <span>${page.page * page.size + 1}–${Math.min(page.total, (page.page + 1) * page.size)} of ${page.total}</span>
    <button data-page="${name}" data-value="${page.page + 1}" ${page.page + 1 >= count ? "disabled" : ""} aria-label="Next ${name} page">→</button>
    <label class="page-jump">Page <input type="number" min="1" max="${count}" value="${page.page + 1}" data-jump="${name}" aria-label="${name} page number"> / ${count}</label>` : "");
}
document.addEventListener("click", event => {
  const button = event.target.closest("button[data-page]");
  if (!button || button.disabled) return;
  pageQuery[button.dataset.page] = Number(button.dataset.value);
  refresh();
});
document.addEventListener("change", event => {
  if (!event.target.dataset.jump) return;
  pageQuery[event.target.dataset.jump] = Math.max(0, Number(event.target.value) - 1);
  refresh();
});
let searchTimeout;
document.addEventListener("input", event => {
  const section = event.target.dataset.search;
  if (!section) return;
  pageQuery[`${section}_q`] = event.target.value;
  pageQuery[section] = 0;
  clearTimeout(searchTimeout);
  searchTimeout = setTimeout(refresh, 180);
});

// Older report servers still supply the complete shared snapshot. Keep their UI bounded as well.
function legacyDashboard(state) {
  const curricula = state.curricula;
  const runs = curricula.map(c => ({id: c.id, title: c.title || c.id,
    running: c.running.filter(i => state.workflows[i]?.status === "running").length,
    waiting: c.running.filter(i => state.workflows[i]?.status === "waiting").length}));
  const current = curricula.find(c => c.id === selectedRun) || curricula[0];
  if (!current) return {...state, runs, pages: {}};
  const c = {...current};
  const linked = new Set(c.stages.flatMap(stage => stage.workflows || []));
  const workflows = Object.fromEntries(Object.entries(state.workflows).filter(([id, w]) => w.curriculum === c.id || linked.has(id)));
  const jobs = Object.values(workflows).sort((a, b) => (b.updated || 0) - (a.updated || 0));
  const running = jobs.filter(w => w.status === "running"), waiting = jobs.filter(w => w.status === "waiting");
  const active = new Set(running.filter(w => w.kind !== "server").map(w => w.id));
  const currentStages = c.stages.filter(s => !["done", "failed", "skipped"].includes(s.status) && (s.workflows || []).some(id => active.has(id)));
  const upcoming = c.stages.filter(s => ["planned", "pending", "waiting"].includes(s.status));
  c.stage_counts = {total: c.stages.length};
  for (const stage of c.stages) c.stage_counts[stage.status] = (c.stage_counts[stage.status] || 0) + 1;
  c.active_stages = currentStages.slice(0, 4);
  c.active_stage_count = currentStages.length;
  const after = Math.max(-1, ...currentStages.map(s => c.stages.indexOf(s)));
  c.next_stage = c.stages.slice(after + 1).find(s => ["planned", "pending"].includes(s.status));
  c.active_estimates = currentStages.filter(s => s.estimated_workflow);
  const stageIds = new Set(currentStages.concat(upcoming).map(s => s.id));
  const liveStageIds = new Set(currentStages.map(s => s.id));
  const ordered = currentStages.concat(upcoming.filter(s => !liveStageIds.has(s.id)), c.stages.slice().reverse().filter(s => !stageIds.has(s.id)));
  const pages = {};
  for (const [name, list, size] of [["current", running, 8], ["waiting", waiting, 8], ["history", jobs.filter(w => !["running", "waiting"].includes(w.status)), 12], ["stages", ordered, 20], ["feeds", jobs, 25]]) {
    const search = String(pageQuery[`${name}_q`] || "").trim().toLowerCase();
    const rows = search ? list.filter(w => [w.id, w.title, w.stage, w.note, w.status, w.via].join(" ").toLowerCase().includes(search)) : list;
    const page = Math.max(0, Math.min(pageQuery[name] || 0, Math.max(0, Math.ceil(rows.length / size) - 1)));
    const items = rows.slice(page * size, (page + 1) * size);
    pages[name] = {ids: items.map(row => row.id), total: rows.length, page, size};
    if (name === "stages") c.stages = items;
  }
  return {...state, runs, curricula: [c], workflows, pages};
}

function render(state) {
  if (!state.pages) state = legacyDashboard(state);
  latest = state;
  const index = Math.max(0, state.runs.findIndex(c => c.id === state.curricula[0]?.id));
  document.getElementById("run-navigation").hidden = !state.runs.length;
  olderRun.disabled = index >= state.runs.length - 1;
  newerRun.disabled = index === 0;
  document.getElementById("latest-run").disabled = !selectedRun;
  document.getElementById("run-position").textContent = `${index + 1} / ${state.runs.length}`;
  setHTML(runSelect, state.runs.map(c => `<option value="${esc(c.id)}">${esc(c.title)}${c.running ? ` · ${c.running} live` : c.waiting ? ` · ${c.waiting} waiting` : ""}</option>`).join(""));
  runSelect.value = state.curricula[0]?.id || "";
  const claims = claimsOf(state);
  renderCurricula(state);
  renderWorkflows(state);
  renderGpus(state, claims);
  if (document.getElementById("panel-ports").open) renderPorts(state, claims);
  if (state.pages.feeds && document.getElementById("panel-feeds").open) renderSources(state);
  renderHost(state);
  if (document.getElementById("panel-broker").open) renderBroker(state);
  document.getElementById("grid").hidden = false;
  updateAudition(state);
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
if (window.ResizeObserver) new ResizeObserver(scheduleThreads).observe(document.getElementById("grid"));
document.addEventListener("toggle", event => {
  if (event.target.matches(".panel") && latest) render(latest);
  scheduleThreads();
}, true);

// One bounded request at a time. A slow or failed connection retains the last working view.
const mirrorPath = document.documentElement.dataset.observatoryState;
let requestNumber = 0, pollingTimer, controller;
const live = document.getElementById("live"), liveText = document.getElementById("live-text");
const notice = document.getElementById("connection-notice");
async function refresh() {
  const number = ++requestNumber;
  clearTimeout(pollingTimer);
  if (controller) controller.abort();
  controller = new AbortController();
  const timeout = setTimeout(() => { if (number === requestNumber) controller.abort(); }, 10000);
  try {
    const url = new URL(mirrorPath || "/api/dashboard", location.href);
    if (mirrorPath) url.searchParams.set("view", "dashboard");
    if (selectedRun) url.searchParams.set("run", selectedRun);
    for (const [key, value] of Object.entries(pageQuery)) url.searchParams.set(key, value);
    const response = await fetch(url, {cache: "no-store", signal: controller.signal});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const state = await response.json();
    if (number !== requestNumber) return;
    if (!state.curricula || !state.workflows || !state.resources) throw new Error("Invalid state response");
    render(state);
    receivedAt = performance.now();
    const current = state.resources.time > 0 && state.time - state.resources.time < 20;
    live.classList.toggle("on", current);
    liveText.textContent = current ? "live" : "resource data delayed";
    notice.hidden = true;
  } catch (error) {
    if (number !== requestNumber) return;
    live.classList.remove("on");
    liveText.textContent = "reconnecting";
    notice.hidden = false;
    notice.textContent = `Observatory update failed (${error.message || error.name}). ${latest ? "Showing the last received state. " : ""}Retrying automatically…`;
  } finally {
    clearTimeout(timeout);
    if (number === requestNumber) pollingTimer = setTimeout(refresh, 1500);
  }
}
function tick() {
  document.getElementById("clock").textContent = new Date().toLocaleTimeString();
  if (!latest) return;
  const now = latest.time + (performance.now() - receivedAt) / 1000;
  document.querySelectorAll("[data-age]").forEach(el => { el.textContent = duration(now - Number(el.dataset.age)); });
}
setInterval(tick, 1000);
tick();

// Interface scale: + / - buttons and Ctrl +, Ctrl -, Ctrl 0; remembered between sessions.
const SCALES = [0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.25, 1.4, 1.6, 1.8, 2];
let scale = Number(readPreference("observatory-scale", "1")) || 1;
function applyScale(next) {
  scale = SCALES.reduce((a, b) => Math.abs(b - next) < Math.abs(a - next) ? b : a);
  document.documentElement.style.zoom = scale;
  document.getElementById("zoom-level").textContent = Math.round(scale * 100) + "%";
  savePreference("observatory-scale", scale);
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


// Original-level local audition; the shared report is read-only and has no generation route.
const auditionPanel = document.getElementById("panel-audition");
let auditionCheckpoint = null, auditionJobs = [], auditionPolling = false, auditionSending = false;
let selectedRecording = null, auditionError = "";
const auditionStyles = ["anger", "breath", "cadence", "fear", "intimate", "joy", "laugh", "relief", "restraint", "sadness", "sigh", "sly", "speech_laugh", "suggestive", "sultry", "surprise", "teasing", "whisper"];
function updateAudition(state) {
  if (!auditionPanel) return;
  const visible = !mirrorPath && state.curricula[0]?.id === "phosphor-voice";
  if (!visible && !auditionPanel.hidden) document.getElementById("audition-audio").pause();
  auditionPanel.hidden = !visible;
  document.getElementById("audition-jump").hidden = !visible;
  if (visible && auditionPanel.open) pollAudition();
}
function renderAudition(data) {
  auditionCheckpoint = data.checkpoint;
  auditionJobs = data.jobs || [];
  const c = auditionCheckpoint, name = document.getElementById("audition-name");
  name.textContent = c ? c.label : "No sealed native acoustic checkpoint available";
  document.getElementById("audition-pin").textContent = c ? `${c.id.slice(0, 12)} · ${c.updates ?? "—"} updates · ${c.training_cases ?? "—"} fitting cases` : "";
  document.getElementById("audition-qualification").textContent = c?.status || "";
  const strengths = document.getElementById("audition-strength"), previousStrength = strengths.value;
  setHTML(strengths, (c?.strengths || []).map(value => `<option value="${value}">${value === 0 ? "0 · original" : `${Math.round(100 * value)}% · candidate`}</option>`).join(""));
  if (c?.strengths.includes(Number(previousStrength)) && previousStrength !== "") strengths.value = previousStrength;
  else if (c) strengths.value = String(c.strengths.includes(0.5) ? 0.5 : c.strengths[c.strengths.length - 1]);
  const affect = document.getElementById("audition-affect"), priorAffect = affect.value;
  setHTML(affect, `<option value="">Neutral</option>${(c?.affect_sha256 ? auditionStyles : []).map(s => `<option value="${s}">${s.replaceAll("_", " ")}</option>`).join("")}`);
  affect.value = priorAffect;
  document.getElementById("audition-grade").disabled = !affect.value;
  const active = auditionJobs.find(job => ["queued", "waiting", "running"].includes(job.status));
  const mostRecent = auditionJobs[0];
  const indicator = document.getElementById("audition-indicator");
  indicator.textContent = active ? active.status : mostRecent?.status === "done" ? "ready" : "";
  indicator.classList.toggle("audition-active", !!active);
  document.getElementById("audition-generate").disabled = !c || !!active || auditionSending;
  document.getElementById("audition-state").textContent = auditionError || (active ? `${active.message} · ${duration(Date.now() / 1000 - active.created)} elapsed` : mostRecent?.message || "Generate a fresh sample from the latest native checkpoint.");
  const complete = auditionJobs.filter(job => job.status === "done");
  const recording = document.getElementById("audition-recording");
  setHTML(recording, complete.map(job => `<option value="${job.id}">${esc(new Date(job.created * 1000).toLocaleString())} · ${job.checkpoint.id.slice(0, 8)} · ${Math.round(job.strength * 100)}%</option>`).join(""));
  const chosen = complete.find(job => job.id === selectedRecording) || complete[0];
  document.getElementById("audition-playback").hidden = !chosen;
  if (!chosen) return;
  recording.value = chosen.id;
  const audio = document.getElementById("audition-audio");
  if (audio.dataset.recording !== chosen.id) {
    audio.dataset.recording = chosen.id;
    audio.src = `/api/audition/audio/${chosen.id}`;
    audio.volume = 1;
  }
  document.getElementById("audition-receipt").textContent = `${chosen.text} · ${chosen.seconds.toFixed(2)}s · seed ${chosen.seed} · ${chosen.checkpoint.status}`;
}
async function pollAudition() {
  if (auditionPolling || auditionSending) return;
  auditionPolling = true;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 8000);
  try {
    const response = await fetch("/api/audition", {cache: "no-store", signal: controller.signal});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    renderAudition(await response.json());
  } catch (error) {
    document.getElementById("audition-state").textContent = `Audition state unavailable (${error.message}). Retrying…`;
  } finally {
    clearTimeout(timeout);
    auditionPolling = false;
  }
}
if (auditionPanel) {
  document.getElementById("audition-jump").addEventListener("click", () => {
    auditionPanel.open = true;
    auditionPanel.scrollIntoView({block: "start", behavior: "smooth"});
    pollAudition();
  });
  document.getElementById("audition-affect").addEventListener("change", event => {
    document.getElementById("audition-grade").disabled = !event.target.value;
  });
  document.getElementById("audition-recording").addEventListener("change", event => {
    selectedRecording = event.target.value;
    renderAudition({checkpoint: auditionCheckpoint, jobs: auditionJobs});
  });
  document.getElementById("audition-form").addEventListener("submit", async event => {
    event.preventDefault();
    if (auditionSending || !auditionCheckpoint) return;
    let text = document.getElementById("audition-text").value.trim();
    const affect = document.getElementById("audition-affect").value;
    if (affect) text = `[affect=${affect}:${document.getElementById("audition-grade").value}] ` + text.replace(/^\[affect=[^\]]+\]\s*/, "");
    const seed = document.getElementById("audition-seed").value;
    const request = {text, checkpoint: auditionCheckpoint.id, strength: Number(document.getElementById("audition-strength").value), language: "en", seed: seed === "" ? null : Number(seed)};
    auditionSending = true;
    auditionError = "";
    document.getElementById("audition-generate").disabled = true;
    document.getElementById("audition-state").textContent = "Submitting sample…";
    try {
      const response = await fetch("/api/audition", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(request)});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
      selectedRecording = null;
    } catch (error) {
      auditionError = error.message;
    } finally {
      auditionSending = false;
      pollAudition();
    }
  });
}
refresh();
