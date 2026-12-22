// Curricula (goal, targets, stage rail, time to goal) and workflow cards.
"use strict";

function renderCurricula(state) {
  const el = document.getElementById("curricula"), stages = document.getElementById("curriculum-stages");
  const current = state.curricula[0];
  if (!current) {
    setHTML(el, `<div class="empty">No curriculum yet.</div>`);
    setHTML(stages, "");
    return;
  }
  const expandedNotes = new Set([...el.querySelectorAll("details[data-stage-note][open]")].map(node => node.dataset.stageNote));
  setHTML(el, curriculumCard(current, state.workflows));
  el.querySelectorAll("details[data-stage-note]").forEach(node => { node.open = expandedNotes.has(node.dataset.stageNote); });
  const counts = current.stage_counts;
  document.getElementById("stage-count").textContent = `${counts.total} stages`;
  if (!document.getElementById("panel-stages").open) return;
  const targets = (current.targets || []).map(t => `<div class="target"><div class="k">${esc(t.name)}</div>
      <div class="v">${esc(t.target)}</div><div class="c">${esc(t.current || "")}</div></div>`).join("");
  setHTML(stages, `${targets ? `<div class="targets">${targets}</div>` : ""}
    <div class="rail">${current.stages.map((stage, index) => stageRow(stage, index + state.pages.stages.page * state.pages.stages.size, state)).join("") || '<div class="empty">No matching stages.</div>'}</div>`);
  renderPager("stages", state.pages.stages);
}

function curriculumCard(c, workflows) {
  const {done = 0, skipped = 0, failed = 0, total = 0} = c.stage_counts;
  const complete = total > 0 && done + skipped === total && !c.running.length;
  const running = c.running.map(id => workflows[id]).filter(w => w?.status === "running");
  const measured = Math.max(0, ...running.map(w => w.eta_seconds || 0));
  const remaining = c.remaining_seconds > 0 ? c.remaining_seconds : measured;
  const clockActive = running.length > 0 || c.timed_waiting;
  const heading = complete ? "Run ended" : clockActive ? (remaining ? duration(remaining) : "ETA unavailable") : "Clock stopped";
  const queued = c.running.length - running.length;
  const progress = total ? `${done} / ${total} stages done` : "";
  const displayed = c.active_stages || [];
  const next = c.next_stage;
  const completion = total ? 100 * (done + skipped) / total : 0;
  return `<section class="card curriculum" data-curriculum="${esc(c.id)}">
    <div class="cur-head"><div><h1 class="cur-title">${esc(c.title)}</h1><p class="cur-goal">${esc(c.goal || "")}</p></div>
      <div class="hero"><div class="l hero-label">${clockActive && remaining ? (c.remaining_complete ? "Estimated time to goal" : "Time to goal · partial estimate") : "Run state"}</div>
        <div class="n">${esc(heading)}</div>
        <div class="hero-counts">${running.length ? `<span class="moving"><i class="live-point"></i>${running.length} running</span>` : ""}${queued ? `<span class="queued">${queued} waiting</span>` : ""}</div></div></div>
    ${clockActive && remaining ? `<div class="eta-breakdown"><div><span>Measured work</span><strong>${duration(c.measured_seconds || measured)}</strong></div><div><span>Planned work</span><strong>${duration(c.planned_seconds || 0)}</strong></div></div>` : ""}
    ${total ? `<div class="completion-head"><span>${progress}</span><span>${skipped ? `${skipped} skipped · ` : ""}${failed ? `${failed} failed · ` : ""}${completion.toFixed(1)}% done or skipped</span></div><div class="completion-track"><i style="width:${completion}%"></i></div>` : ""}
    ${displayed.map(stage => `<div class="next-stage"><b><i class="live-point"></i> Current stage</b><div class="stage-title">${esc(stage.title)}</div>${stage.note ? `<details class="stage-notes" data-stage-note="${esc(stage.id)}"><summary>Stage notes</summary><div class="stage-description">${esc(stage.note)}</div></details>` : ""}</div>`).join("")}
    ${c.active_stage_count > displayed.length ? `<p class="stage-description">${c.active_stage_count - displayed.length} more active stages in Curriculum stages.</p>` : ""}
    ${!complete && next ? `<div class="next-stage upcoming"><b>Next planned stage</b><div class="stage-title">${esc(next.title)}</div>${next.estimate_minutes ? `<div class="stage-description">Estimated ${duration(next.estimate_minutes * 60)}</div>` : ""}</div>` : ""}
  </section>`;
}

function stageRow(stage, index, state) {
  const status = stage.status || "pending";
  const [, icon] = STATUS[status] || STATUS.pending;
  const linked = (stage.workflows || []).map(id => state.workflows[id]).filter(Boolean);
  const bars = linked.filter(w => w.total).slice(0, 8).map(w => {
    const pct = Math.min(100, (100 * (w.done || 0)) / w.total);
    return `<div class="mini" data-tip="${esc(`<b>${esc(w.title)}</b> ${w.done || 0}/${w.total} ${esc(w.unit || "")}`)}"><i style="width:${pct}%;background:${colorOf(w.id)}"></i></div>`;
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
  const active = state.pages.current, waiting = state.pages.waiting, history = state.pages.history;
  if (!active) return;
  const estimates = new Map(state.curricula.flatMap(c => (c.active_estimates || [])
    .filter(s => ["revised-estimate", "revised-live"].includes(s.eta_kind) && s.estimated_workflow)
    .map(s => [s.estimated_workflow, s])));
  document.getElementById("current-count").textContent = `${active.total} running`;
  document.getElementById("current-signal").classList.toggle("active", active.total > 0);
  document.getElementById("waiting-count").textContent = waiting.total;
  document.getElementById("history-count").textContent = history.total;
  document.getElementById("feed-count").textContent = state.pages.feeds.total;
  const groups = [["current", "workflows", active, "No active workflows for this run."],
    ["waiting", "waiting-workflows", waiting, "Nothing waiting."],
    ["history", "workflow-history", history, "No matching workflow reports."]];
  for (const [name, id, page, empty] of groups) {
    if (!document.getElementById(`panel-${name}`).open) continue;
    setHTML(document.getElementById(id), page.ids.map(i => state.workflows[i]).filter(Boolean)
      .map(w => workflowCard(w, state.time, name === "current", estimates.get(w.id))).join("") || `<div class="empty">${empty}</div>`);
    renderPager(name, page);
  }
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
  const age = w.updated ? `<span>updated <b data-age="${w.updated}">${duration(now - w.updated)}</b> ago</span>` : "";
  const progress = total ? `<span><b>${done}</b>/${total} ${esc(w.unit || "")}</span><span class="progress-percent">${(100 * done / total).toFixed(1)}%</span>` : done ? `<span><b>${done}</b> ${esc(w.unit || "")}</span>` : "";
  const throughput = (w.history || []).length > 1 ? sparkline(w.history, { color, label: "done", format: FORMATS.count }) : metricSpark(w, color);
  const messages = w.log || [];
  const last = messages[messages.length - 1];
  const latest = featured && last ? `<div class="latest-update"><time>${clock(last[0])}</time> ${esc(last[1])}</div>` : "";
  const log = featured ? "" : messages.slice(-6).map(([t, m]) => `<div title="${esc(m)}"><span style="color:var(--text-faint)">${clock(t)}</span> ${esc(m)}</div>`).join("");
  const body = (featured ? latest : `<div class="log">${log}</div>`) + throughput;
  const feed = `<div class="feed" title="${esc(w.via || "push")}">fed by ${esc(w.via || "push")}${w.agent ? " · " + esc(w.agent) : ""}</div>`;
  const chips = (w.resources || []).map(r => `<span class="chip" data-resource="${esc(r)}">${esc(r)}</span>`).join("");
  return `<div class="card workflow ${esc(w.status)}" data-workflow="${esc(w.id)}" style="--hl:${color}"${featured ? ' tabindex="0"' : ""}>
    <div class="wf-head"><span class="swatch" style="background:${color}"></span><span class="wf-title">${esc(w.title || w.id)}</span>${statusBadge(w.status)}</div>
    <div class="wf-id">${esc(w.id)}${w.stage ? " · " + esc(w.stage) : ""}${w.kind ? " · " + esc(w.kind) : ""}</div>
    ${total ? `<div class="progress">${bar}</div>` : w.status === "running" ? `<div class="progress indeterminate"><i></i></div>` : ""}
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
