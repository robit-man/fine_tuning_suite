// Curricula (goal, targets, stage rail, time to goal) and workflow cards.
"use strict";

function renderCurricula(state) {
  const el = document.getElementById("curricula");
  const current = state.curricula[0];
  const previous = el.querySelector("details");
  const open = !previous || previous.dataset.curriculum !== current?.id || previous.open;
  el.innerHTML = current ? curriculumCard(current, state, open) : `<div class="empty">No curriculum yet.</div>`;
}

function curriculumCard(c, state, open) {
    const done = c.stages.filter(s => s.status === "done" || s.status === "skipped").length;
    const remaining = duration(c.remaining_seconds) + (c.remaining_complete ? "" : "+");
    const targets = (c.targets || []).map(t => `<div class="target"><div class="k">${esc(t.name)}</div>
        <div class="v">${esc(t.target)}</div><div class="c">${esc(t.current || "")}</div></div>`).join("");
    const stages = c.stages.map((s, i) => stageRow(s, i, state)).join("");
    const split = `${c.measured_seconds ? duration(c.measured_seconds) + " measured" : "nothing measured"} · ` +
      `${duration(c.planned_seconds || 0)} planned`;
    const idle = c.idle_since != null || !c.running.length
      ? `<div class="idle" data-tip="Planned estimates only shrink while a stage runs. Start or attach the next workflow.">▲ clock stopped · nothing running${
          c.idle_since ? " since " + clock(c.idle_since) : ""}</div>`
      : `<div class="moving">▶ ${c.running.map(esc).join(", ")}</div>`;
    return `<details class="card curriculum" data-curriculum="${esc(c.id)}"${open ? " open" : ""}>
      <summary class="cur-head"><span><span class="cur-title">${esc(c.title)}</span><span class="cur-goal">${esc(c.goal || "")}</span></span>
        <div class="hero" data-tip="Measured: stage ETAs from live workflow rates. Planned: hand estimates for stages not started, or an estimate minus time run.${
          c.remaining_complete ? "" : " Some stages have no estimate, so this is a lower bound."}">
          <div class="n">~${esc(remaining)}</div><div class="l">to goal · ${done}/${c.stages.length} stages</div>
          <div class="l">${esc(split)}</div>${idle}</div></summary>
      ${targets ? `<div class="targets">${targets}</div>` : ""}
      <div class="rail">${stages}</div></details>`;
}

function stageRow(stage, index, state) {
  const status = stage.status || "pending";
  const [, icon] = STATUS[status] || STATUS.pending;
  const linked = (stage.workflows || []).map(id => state.workflows[id]).filter(Boolean);
  const bars = linked.filter(w => w.total).map(w => {
    const pct = Math.min(100, (100 * (w.done || 0)) / w.total);
    return `<div class="mini" data-tip="<b>${esc(w.title)}</b> ${w.done || 0}/${w.total} ${esc(w.unit || "")}"><i style="width:${pct}%;background:${colorOf(w.id)}"></i></div>`;
  }).join("");
  let eta = "";
  if (status === "done") eta = stage.actual_seconds != null
    ? `done · took ${duration(stage.actual_seconds)}${stage.estimate_minutes ? " (est " + duration(stage.estimate_minutes * 60) + ")" : ""}` : "done";
  else if (stage.eta_seconds != null) eta = "eta " + duration(stage.eta_seconds) + " · measured";
  else if (stage.eta_kind === "estimate-elapsed") eta = stage.over_estimate ? "▲ over estimate" : "~" + duration(stage.left_seconds) + " left · est";
  else if (stage.estimate_minutes != null) eta = "planned " + duration(stage.estimate_minutes * 60);
  return `<div class="stage ${esc(status)}"><div class="node" aria-label="${esc(status)}">${status === "pending" ? index + 1 : icon}</div>
    <div><div class="t">${esc(stage.title)}</div>${stage.note ? `<div class="note">${esc(stage.note)}</div>` : ""}${bars}</div>
    <div class="eta" title="${esc(status)}">${esc(eta)}</div></div>`;
}

function renderWorkflows(state) {
  const el = document.getElementById("workflows");
  const list = Object.values(state.workflows).sort((a, b) =>
    (a.status === "running" ? 0 : 1) - (b.status === "running" ? 0 : 1) || (b.updated || 0) - (a.updated || 0));
  el.innerHTML = list.map(w => workflowCard(w, state.time)).join("") || `<div class="empty">No workflows for this run.</div>`;
}

function workflowCard(w, now) {
  const color = colorOf(w.id);
  const total = w.total || 0, done = w.done || 0;
  let bar = "";
  if (total) {
    if (w.passed != null) {
      const pass = (100 * w.passed) / total, fail = (100 * (w.failed || 0)) / total;
      bar = `<i style="width:${pass}%;background:${color}" data-tip="<b>passed</b> ${w.passed}"></i>` +
        `<i style="width:${fail}%;background:${cssVar("--critical")}" data-tip="<b>failed</b> ${w.failed || 0}"></i>`;
    } else {
      bar = `<i style="width:${Math.min(100, (100 * done) / total)}%;background:${color}"></i>`;
    }
  }
  const passRate = w.passed != null && (w.passed + (w.failed || 0))
    ? `<span>pass <b>${w.passed}/${w.passed + (w.failed || 0)}</b></span>` : "";
  const eta = w.status === "running" && w.eta_seconds != null
    ? `<span data-tip="${esc(`from ${w.eta_samples} timed increments${w.eta_early ? "; early, it will move" : ""}`)}">eta <b>${duration(w.eta_seconds)}</b>${w.eta_early ? " early" : ""}</span>` : "";
  const rate = w.per_minute ? `<span><b>${w.per_minute.toFixed(2)}</b>/min</span>` : "";
  const age = w.updated ? `<span>updated <b>${duration(now - w.updated)}</b> ago</span>` : "";
  const progress = total ? `<span><b>${done}</b>/${total} ${esc(w.unit || "")}</span>` : done ? `<span><b>${done}</b> ${esc(w.unit || "")}</span>` : "";
  const throughput = (w.history || []).length > 1 ? sparkline(w.history, { color, label: "done", format: FORMATS.count }) : metricSpark(w, color);
  const log = (w.log || []).slice(-6).map(([t, m]) => `<div title="${esc(m)}"><span style="color:var(--text-faint)">${clock(t)}</span> ${esc(m)}</div>`).join("");
  const feed = `<div class="feed" title="${esc(w.via || "push")}">fed by ${esc(w.via || "push")}${w.agent ? " · " + esc(w.agent) : ""}</div>`;
  const chips = (w.resources || []).map(r => `<span class="chip" data-resource="${esc(r)}">${esc(r)}</span>`).join("");
  return `<div class="card workflow" data-workflow="${esc(w.id)}" style="--hl:${color}">
    <div class="wf-head"><span class="swatch" style="background:${color}"></span><span class="wf-title">${esc(w.title || w.id)}</span>
      <span class="wf-id">${esc(w.id)}${w.stage ? " · " + esc(w.stage) : ""}${w.kind ? " · " + esc(w.kind) : ""}</span>${statusBadge(w.status)}</div>
    ${total ? `<div class="progress">${bar}</div>` : ""}
    <div class="stats">${progress}${passRate}${rate}${eta}${age}</div>
    <div class="wf-body"><div class="log">${log}</div>${throughput}</div>
    ${feed}${chips ? `<div class="chips">${chips}</div>` : ""}</div>`;
}

function metricSpark(w, color) {
  const name = Object.keys(w.metrics || {}).find(k => ["loss", "reward", "accuracy"].includes(k)) || Object.keys(w.metrics || {})[0];
  return name ? sparkline(w.metrics[name], { color, label: name, format: FORMATS.raw }) : "";
}
