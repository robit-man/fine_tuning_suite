// Curricula (goal, targets, stage rail, time to goal) and workflow cards.
"use strict";

function renderCurricula(state) {
  const el = document.getElementById("curricula");
  if (!state.curricula.length) {
    el.innerHTML = `<div class="empty">No curriculum yet. Add one under training_suite/observatory/curricula/ or with observe_curriculum.</div>`;
    return;
  }
  el.innerHTML = state.curricula.map(c => {
    const done = c.stages.filter(s => s.status === "done" || s.status === "skipped").length;
    const remaining = duration(c.remaining_seconds) + (c.remaining_complete ? "" : "+");
    const anyEstimate = c.stages.some(s => s.eta_is_estimate);
    const targets = (c.targets || []).map(t => `<div class="target"><div class="k">${esc(t.name)}</div>
        <div class="v">${esc(t.target)}</div><div class="c">${esc(t.current || "")}</div></div>`).join("");
    const stages = c.stages.map((s, i) => stageRow(s, i, state)).join("");
    return `<div class="card curriculum">
      <div class="cur-head"><div><div class="cur-title">${esc(c.title)}</div><div class="cur-goal">${esc(c.goal || "")}</div></div>
        <div class="hero" data-tip="Sum of measured stage ETAs${anyEstimate ? " and planned estimates for stages not yet started" : ""}.
          ${c.remaining_complete ? "" : " Some stages have no estimate, so this is a lower bound."}">
          <div class="n">~${esc(remaining)}</div><div class="l">to goal · ${done}/${c.stages.length} stages${anyEstimate ? " · estimate" : ""}</div></div></div>
      ${targets ? `<div class="targets">${targets}</div>` : ""}
      <div class="rail">${stages}</div></div>`;
  }).join("");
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
  if (status === "done") eta = "done";
  else if (stage.eta_seconds != null) eta = "eta " + duration(stage.eta_seconds);
  else if (stage.estimate_minutes != null) eta = "est " + duration(stage.estimate_minutes * 60);
  return `<div class="stage ${esc(status)}"><div class="node" aria-label="${esc(status)}">${status === "pending" ? index + 1 : icon}</div>
    <div><div class="t">${esc(stage.title)}</div>${stage.note ? `<div class="note">${esc(stage.note)}</div>` : ""}${bars}</div>
    <div class="eta" title="${esc(status)}">${esc(eta)}</div></div>`;
}

function renderWorkflows(state) {
  const el = document.getElementById("workflows");
  const list = Object.values(state.workflows).sort((a, b) =>
    (a.status === "running" ? 0 : 1) - (b.status === "running" ? 0 : 1) || (b.updated || 0) - (a.updated || 0));
  if (!list.length) {
    el.innerHTML = `<div class="empty">Nothing reported yet. <code>python -m training_suite.observatory push my-run done=1 total=10</code></div>`;
    return;
  }
  el.innerHTML = list.map(w => workflowCard(w, state.time)).join("");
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
  const eta = w.status === "running" && w.eta_seconds != null ? `<span>eta <b>${duration(w.eta_seconds)}</b></span>` : "";
  const rate = w.per_minute ? `<span><b>${w.per_minute.toFixed(2)}</b>/min</span>` : "";
  const age = w.updated ? `<span>updated <b>${duration(now - w.updated)}</b> ago</span>` : "";
  const progress = total ? `<span><b>${done}</b>/${total} ${esc(w.unit || "")}</span>` : done ? `<span><b>${done}</b> ${esc(w.unit || "")}</span>` : "";
  const throughput = (w.history || []).length > 1 ? sparkline(w.history, { color, label: "done", format: FORMATS.count }) : metricSpark(w, color);
  const log = (w.log || []).slice(-6).map(([t, m]) => `<div title="${esc(m)}"><span style="color:var(--text-faint)">${clock(t)}</span> ${esc(m)}</div>`).join("");
  const chips = (w.resources || []).map(r => `<span class="chip" data-resource="${esc(r)}">${esc(r)}</span>`).join("");
  return `<div class="card workflow" data-workflow="${esc(w.id)}" style="--hl:${color}">
    <div class="wf-head"><span class="swatch" style="background:${color}"></span><span class="wf-title">${esc(w.title || w.id)}</span>
      <span class="wf-id">${esc(w.id)}${w.stage ? " · " + esc(w.stage) : ""}${w.kind ? " · " + esc(w.kind) : ""}</span>${statusBadge(w.status)}</div>
    ${total ? `<div class="progress">${bar}</div>` : ""}
    <div class="stats">${progress}${passRate}${rate}${eta}${age}</div>
    <div class="wf-body"><div class="log">${log}</div>${throughput}</div>
    ${chips ? `<div class="chips">${chips}</div>` : ""}</div>`;
}

function metricSpark(w, color) {
  const name = Object.keys(w.metrics || {}).find(k => ["loss", "reward", "accuracy"].includes(k)) || Object.keys(w.metrics || {})[0];
  return name ? sparkline(w.metrics[name], { color, label: name, format: FORMATS.raw }) : "";
}
