// Curricula (goal, targets, stage rail, time to goal) and workflow cards.
"use strict";

function renderCurricula(state) {
  const el = document.getElementById("curricula");
  const stages = document.getElementById("curriculum-stages");
  const current = state.curricula[0];
  if (!current) {
    el.innerHTML = `<div class="empty">No curriculum yet.</div>`;
    stages.innerHTML = "";
    return;
  }
  el.innerHTML = curriculumCard(current, state.workflows);
  const targets = (current.targets || []).map(t => `<div class="target"><div class="k">${esc(t.name)}</div>
      <div class="v">${esc(t.target)}</div><div class="c">${esc(t.current || "")}</div></div>`).join("");
  stages.innerHTML = `${targets ? `<div class="targets">${targets}</div>` : ""}
    <div class="rail">${current.stages.map((stage, index) => stageRow(stage, index, state)).join("")}</div>`;
}

function curriculumCard(c, workflows) {
  const done = c.stages.filter(s => s.status === "done").length;
  const skipped = c.stages.filter(s => s.status === "skipped").length;
  const complete = done + skipped === c.stages.length && !c.running.length;
  const remaining = c.remaining_seconds > 0 ? duration(c.remaining_seconds) : "";
  const running = c.running.map(id => workflows[id]).filter(w => w?.status === "running");
  const measured = Math.max(0, ...running.map(w => w.eta_seconds || 0));
  const measuredWork = !remaining && measured > 0;
  const activeEstimate = remaining || (measuredWork ? duration(measured) : "ETA unavailable");
  const heading = complete ? "Run ended" : c.running.length ? activeEstimate : "Clock stopped";
  const progress = [`${done}/${c.stages.length} stages done`];
  if (skipped) progress.push(`${skipped} skipped`);
  if (remaining && c.running.length) progress.push(c.remaining_complete ? "estimated time to goal" : "partial estimate");
  if (measuredWork) progress.push("active work estimate");
  const split = [c.measured_seconds && `${duration(c.measured_seconds)} measured`,
    c.planned_seconds && `${duration(c.planned_seconds)} planned`].filter(Boolean).join(" · ");
  const active = new Set(c.running);
  const current = c.stages.filter(stage => (stage.workflows || []).some(id => active.has(id)));
  const next = !complete && !current.length && c.stages.find(s => s.status === "waiting" || s.status === "planned" || s.status === "pending");
  const displayed = current.length ? current : next ? [next] : [];
  const queued = c.running.length - running.length;
  const counts = [running.length && `${running.length} running`, queued && `${queued} waiting`].filter(Boolean).join(" · ");
  const activity = counts ? `<div class="moving">${counts}</div>`
    : complete ? "" : `<div class="idle">Idle${c.idle_since ? " since " + clock(c.idle_since) : ""}</div>`;
  return `<section class="card curriculum" data-curriculum="${esc(c.id)}">
    <div class="cur-head"><div><h1 class="cur-title">${esc(c.title)}</h1><p class="cur-goal">${esc(c.goal || "")}</p></div>
      <div class="hero"><div class="n">${esc(heading)}</div>
        <div class="l">${progress.join(" · ")}</div>
        ${split ? `<div class="l">${esc(split)}${!c.remaining_complete ? " · some stages unestimated" : ""}</div>` : ""}
        ${activity}</div></div>
    ${displayed.map(stage => `<div class="next-stage"><b>${current.length ? "Current stage" : "Next stage"}</b> ${esc(stage.title)}${stage.note ? `<div>${esc(stage.note)}</div>` : ""}</div>`).join("")}
  </section>`;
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
  else if (["estimate-elapsed", "revised-estimate", "revised-live"].includes(stage.eta_kind))
    eta = stage.over_estimate ? "▲ over estimate" : "~" + duration(stage.left_seconds) + " left · est";
  else if (stage.eta_seconds > 0) eta = "eta " + duration(stage.eta_seconds) + (stage.eta_partial ? " · partial" : " · measured");
  else if (status !== "failed" && stage.estimate_minutes != null) eta = "planned " + duration(stage.estimate_minutes * 60);
  return `<div class="stage ${esc(status)}"><div class="node" aria-label="${esc(status)}">${status === "pending" ? index + 1 : icon}</div>
    <div><div class="t">${esc(stage.title)}</div>${stage.note ? `<div class="note">${esc(stage.note)}</div>` : ""}${bars}</div>
    <div class="eta" title="${esc(status)}">${esc(eta)}</div></div>`;
}

function renderWorkflows(state) {
  const el = document.getElementById("workflows");
  const focused = document.activeElement?.closest("#workflows .workflow")?.dataset.workflow;
  const history = document.getElementById("workflow-history");
  const list = Object.values(state.workflows).sort((a, b) => (b.updated || 0) - (a.updated || 0));
  const jobs = list.filter(w => w.kind !== "server");
  const running = jobs.filter(w => w.status === "running");
  const waiting = jobs.filter(w => w.status === "waiting");
  const active = [...running, ...waiting];
  const featured = active.length ? active : jobs.slice(0, 1);
  const featuredIds = new Set(featured.map(w => w.id));
  const estimates = new Map(state.curricula.flatMap(c => c.stages
    .filter(s => ["revised-estimate", "revised-live"].includes(s.eta_kind) && s.estimated_workflow)
    .map(s => [s.estimated_workflow, s])));
  document.getElementById("current-work-title").textContent = active.length ? "Current work" : "Latest activity";
  el.innerHTML = featured.map(w => workflowCard(w, state.time, true, estimates.get(w.id))).join("") || `<div class="empty">No work reported for this run.</div>`;
  history.innerHTML = list.filter(w => !featuredIds.has(w.id)).map(w => workflowCard(w, state.time)).join("") ||
    `<div class="empty">No earlier workflow reports for this run.</div>`;
  if (focused) el.querySelector(`[data-workflow="${CSS.escape(focused)}"]`)?.focus({preventScroll: true});
}

function workflowCard(w, now, featured = false, stageEstimate) {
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
  const eta = w.status === "running" ? workflowEta(w, stageEstimate) : "";
  const rate = w.status === "running" && w.per_minute ? `<span><b>${w.per_minute.toFixed(2)}</b>/min</span>` : "";
  const age = w.updated ? `<span>updated <b>${duration(now - w.updated)}</b> ago</span>` : "";
  const progress = total ? `<span><b>${done}</b>/${total} ${esc(w.unit || "")}</span>` : done ? `<span><b>${done}</b> ${esc(w.unit || "")}</span>` : "";
  const throughput = (w.history || []).length > 1 ? sparkline(w.history, { color, label: "done", format: FORMATS.count }) : metricSpark(w, color);
  const messages = w.log || [];
  const last = messages[messages.length - 1];
  const latest = featured && last ? `<div class="latest-update"><time>${clock(last[0])}</time> ${esc(last[1])}</div>` : "";
  const log = featured ? "" : messages.slice(-6).map(([t, m]) => `<div title="${esc(m)}"><span style="color:var(--text-faint)">${clock(t)}</span> ${esc(m)}</div>`).join("");
  const body = (featured ? latest : `<div class="log">${log}</div>`) + throughput;
  const feed = `<div class="feed" title="${esc(w.via || "push")}">fed by ${esc(w.via || "push")}${w.agent ? " · " + esc(w.agent) : ""}</div>`;
  const chips = (w.resources || []).map(r => `<span class="chip" data-resource="${esc(r)}">${esc(r)}</span>`).join("");
  return `<div class="card workflow" data-workflow="${esc(w.id)}" style="--hl:${color}"${featured ? ' tabindex="0"' : ""}>
    <div class="wf-head"><span class="swatch" style="background:${color}"></span><span class="wf-title">${esc(w.title || w.id)}</span>${statusBadge(w.status)}</div>
    <div class="wf-id">${esc(w.id)}${w.stage ? " · " + esc(w.stage) : ""}${w.kind ? " · " + esc(w.kind) : ""}</div>
    ${total ? `<div class="progress">${bar}</div>` : ""}
    <div class="stats">${progress}${passRate}${rate}${eta}${age}</div>
    ${body ? `<div class="wf-body">${body}</div>` : ""}
    ${feed}${chips ? `<div class="chips">${chips}</div>` : ""}</div>`;
}

function workflowEta(workflow, stageEstimate) {
  if (stageEstimate?.over_estimate) return `<span>Over planned ETA</span>`;
  if (stageEstimate?.eta_kind === "revised-live") {
    const planned = stageEstimate.left_seconds - stageEstimate.eta_seconds;
    if (!planned) return `<span>Measured ETA <b>${duration(stageEstimate.left_seconds)}</b></span>`;
    const breakdown = `${duration(stageEstimate.eta_seconds)} measured · ${duration(planned)} planned`;
    return `<span data-tip="${esc(breakdown)}">ETA <b>${duration(stageEstimate.left_seconds)}</b></span>`;
  }
  if (stageEstimate?.left_seconds > 0) return `<span>Planned ETA <b>${duration(stageEstimate.left_seconds)}</b></span>`;
  if (workflow.eta_seconds > 0) {
    return `<span data-tip="${esc(`From ${workflow.eta_samples} timed increments`)}">Measured ETA <b>${duration(workflow.eta_seconds)}</b>${workflow.eta_early ? " early" : ""}</span>`;
  }
  return "";
}

function metricSpark(w, color) {
  const name = Object.keys(w.metrics || {}).find(k => ["loss", "reward", "accuracy"].includes(k)) || Object.keys(w.metrics || {})[0];
  return name ? sparkline(w.metrics[name], { color, label: name, format: FORMATS.raw }) : "";
}
