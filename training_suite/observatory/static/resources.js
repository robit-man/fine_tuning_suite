// Accelerators (memory by broker lease, utilization, processes), ports and sources, linked to workflows by claims.
"use strict";

// claims: "gpu:0" | "gpu:<uuid>" | "lease:<owner>" | "port:<n>" -> workflow ids holding them
function claimsOf(state) {
  const claims = {};
  const gpus = new Map();
  const leaseOwners = new Set();
  for (const gpu of state.resources.gpus || []) {
    const owners = new Set(gpu.leases.map(lease => lease.owner));
    gpus.set(`gpu:${gpu.index}`, owners);
    gpus.set(`gpu:${gpu.uuid}`, owners);
    for (const owner of owners) leaseOwners.add(`lease:${owner}`);
  }
  const ports = new Set((state.resources.ports || []).map(port => `port:${port.port}`));
  for (const w of Object.values(state.workflows)) {
    if (!["running", "waiting", "stale"].includes(w.status)) continue;
    const resources = w.resources || [];
    const requestedLeases = resources.filter(resource => resource.startsWith("lease:"));
    for (const resource of new Set(resources)) {
      const gpu = gpus.get(resource);
      const gpuHeld = gpu && (requestedLeases.length
        ? requestedLeases.some(lease => gpu.has(lease.slice(6))) : w.status !== "waiting");
      if (gpuHeld || leaseOwners.has(resource) || ports.has(resource)) (claims[resource] ||= []).push(w.id);
    }
  }
  return claims;
}

function renderGpus(state, claims) {
  const scoped = state.curricula.length > 0;
  const gpus = (state.resources.gpus || []).filter(g => !scoped || claims["gpu:" + g.index] || claims["gpu:" + g.uuid] ||
    g.leases.some(lease => claims["lease:" + lease.owner]));
  const el = document.getElementById("gpus");
  document.getElementById("gpu-live-count").textContent = `${gpus.length} in scope`;
  if (!gpus.length) {
    el.innerHTML = `<div class="empty">${scoped ? "This run has no active GPU claims." : "No GPUs visible."}</div>`;
    return;
  }
  const neutrals = [cssVar("--neutral-a"), cssVar("--neutral-b")];
  el.innerHTML = gpus.map(g => {
    const holders = new Set([...(claims["gpu:" + g.index] || []), ...(claims["gpu:" + g.uuid] || [])]);
    const leased = g.leases.reduce((a, l) => a + (l.mib || 0), 0);
    const scale = Math.max(g.total_mib, leased, g.used_mib);
    const visibleLeases = g.leases.filter(l => !scoped || claims["lease:" + l.owner]);
    const shared = leased - visibleLeases.reduce((sum, lease) => sum + (lease.mib || 0), 0);
    let n = 0;
    const segments = visibleLeases.map(l => {
      const owner = (claims["lease:" + l.owner] || [])[0];
      if (owner) holders.add(owner);
      const color = owner ? colorOf(owner) : neutrals[n++ % 2];
      const tipText = `<b>${esc(l.owner)}</b> ${mib(l.mib)} committed<div class="m">${esc(l.why || "")}</div>` +
        `<div class="m">${l.horizon === "overdue" ? "⚠ past expected release " : ""}${esc(l.release || "no release time")}${owner ? " · " + esc(owner) : ""}</div>`;
      return `<i style="width:${(100 * (l.mib || 0)) / scale}%;background:${color}" data-tip="${esc(tipText)}" data-lease="${esc(l.owner)}"></i>`;
    });
    const lanes = g.ollama || [];
    if (shared) segments.push(`<i style="width:${100 * shared / scale}%;background:${neutrals[0]}" data-tip="Other GPU leases · ${mib(shared)}"></i>`);
    for (const m of lanes) segments.push(`<i class="ollama" style="width:${100 * m.mib / scale}%" data-tip="${esc(
      scoped ? `Ollama · ${mib(m.mib)}` : `<b>Ollama · ${esc(m.name)}</b> ${mib(m.mib)} without a lease<div class="m">${esc(m.lane || "")} · context ${m.context ?? "—"}</div>`)}"></i>`);
    const ollamaMib = (g.ollama || []).reduce((a, m) => a + m.mib, 0);
    const extra = Math.max(0, g.used_mib - leased - ollamaMib);
    if (extra > 256) segments.push(`<i class="unleased" style="width:${(100 * extra) / scale}%" data-tip="${esc(`<b>in use without a lease</b> ${mib(extra)}`)}"></i>`);
    const legend = visibleLeases.map((l, i) => {
      const owner = (claims["lease:" + l.owner] || [])[0];
      const color = owner ? colorOf(owner) : neutrals[visibleLeases.slice(0, i).filter(x => !(claims["lease:" + x.owner] || []).length).length % 2];
      return `<span class="${l.horizon === "overdue" ? "overdue" : ""}"><i style="background:${color}"></i>${esc(l.owner)} ${mib(l.mib)}${l.horizon === "overdue" ? " ⚠" : ""}</span>`;
    }).join("");
    const ollamaLegend = scoped && ollamaMib
      ? `<span class="ol"><i class="ollama"></i>Ollama ${mib(ollamaMib)}</span>`
      : lanes.map(m => `<span class="ol"><i class="ollama"></i>Ollama ${esc(m.name)} ${mib(m.mib)}</span>`).join("");
    const sharedLegend = shared ? `<span><i style="background:${neutrals[0]}"></i>Other GPU leases ${mib(shared)}</span>` : "";
    const room = g.available_mib == null ? "" : `<div class="room" data-tip="${esc(
      "<b>left for new work</b><div class='m'>estimated headroom after GPU use, lease and Ollama reservations, and a 1 GiB margin</div>")}">` +
      `<b>${mib(g.available_mib)}</b> left for new work</div>`;
    const procs = scoped ? "" : g.processes.slice(0, 4).map(p => `<div title="${esc(p.command)}">${p.ollama ? "◆ " : ""}${p.pid} · ${mib(p.mib)} · ${esc(p.command)}</div>`).join("");
    const history = (g.history || []).map(h => [h[0], h[1] ?? 0]);
    const tone = holders.size ? colorOf([...holders][0]) : cssVar("--text-secondary");
    return `<div class="card gpu" data-gpu="${g.index}" data-holders="${esc([...holders].join(" "))}">
      <div class="gpu-head"><span class="gpu-idx">GPU ${g.index}</span><span class="gpu-name">${esc(g.name)}</span>
        <span class="gpu-num">${mib(g.used_mib)} / ${mib(g.total_mib)} · ${g.util ?? "—"}% · ${g.temp ?? "—"}°C${g.power ? " · " + Math.round(g.power) + " W" : ""}</span></div>
      <div class="vram">${segments.join("")}</div>
      <div class="util-meter"><span>Compute</span><div><i style="width:${Math.min(100, Math.max(0, g.util || 0))}%"></i></div><b>${g.util ?? "—"}%</b></div>
      <div class="legend">${legend || "<span>No leases held by this run</span>"}${sharedLegend}${ollamaLegend}</div>${room}
      <div class="gpu-foot"><div class="procs">${procs}</div>${sparkline(history, { width: 220, height: 44, color: tone, max: 100, label: "utilization", format: FORMATS.pct })}</div>
    </div>`;
  }).join("");
}

function renderPorts(state, claims) {
  const el = document.getElementById("ports");
  const scoped = state.curricula.length > 0;
  const gpuPids = new Set((state.resources.gpus || []).flatMap(g => g.processes.map(p => p.pid)));
  const all = (state.resources.ports || []).filter(p => p.port >= 1024 && (!scoped || claims["port:" + p.port]));
  const notable = p => claims["port:" + p.port] || gpuPids.has(p.pid);
  const ports = showAllPorts ? all : all.filter(notable);
  const hidden = all.length - ports.length;
  el.innerHTML = ports.map(p => {
    const owner = (claims["port:" + p.port] || [])[0];
    const style = owner ? `style="color:${colorOf(owner)}"` : "";
    const tipText = `<b>:${p.port}</b> ${esc(p.address)}<div class="m">${p.pid || ""} ${esc(p.command || "process not visible")}</div>${owner ? `<div class="m">held by ${esc(owner)}</div>` : ""}`;
    return `<span class="port ${owner ? "claimed" : ""}" ${style} title="" data-port="${p.port}" data-holders="${esc((claims["port:" + p.port] || []).join(" "))}" data-tip="${esc(tipText)}">${p.port}</span>`;
  }).join("") + (!scoped && (hidden || showAllPorts)
    ? `<span class="port more" id="ports-toggle">${showAllPorts ? "show fewer" : `+${hidden} other ports`}</span>` : "")
    || `<div class="empty">${scoped ? "This run has no active port claims." : "No listening ports visible."}</div>`;
}
let showAllPorts = false;
document.addEventListener("click", e => {
  if (e.target.id === "ports-toggle") { showAllPorts = !showAllPorts; latest && render(latest); }
});

function renderSources(state) {
  const el = document.getElementById("sources");
  const now = state.time;
  const rows = (state.pages.feeds.ids || []).map(id => state.workflows[id]).filter(Boolean).map(w => {
    const age = w.updated ? duration(now - w.updated) + " ago" : "never";
    const quiet = ["running", "waiting"].includes(w.status) && now - (w.updated || 0) > 600;
    return `<tr class="${quiet ? "quiet" : ""}"><td><i class="sw" style="background:${colorOf(w.id)}"></i>${esc(w.id)}</td>
      <td>${esc(w.curriculum ? (w.curriculum + " / " + (w.stage || "no stage")) : "not linked")}</td>
      <td title="${esc(w.via || "push")}">${esc(w.via || "push")}</td><td>${quiet ? "▲ " : ""}${age}</td></tr>`;
  }).join("");
  el.innerHTML = `<table class="feeds"><thead><tr><th>workflow</th><th>curriculum / stage</th><th>fed by</th><th>last state</th></tr></thead>
    <tbody>${rows || `<tr><td colspan="4">No workflows yet.</td></tr>`}</tbody></table>
    <details class="plug"><summary>How to plug a workflow in</summary><pre>
# a running job, untouched: tail its log, count files, or watch its process
python -m training_suite.observatory attach '{"id":"run-1","workflow":"run-1","type":"jsonl","path":"/path/log.jsonl",
  "require":"id","pass_field":"passed","total":100,"process":"[m]y_job.py","curriculum":"CUR","stage":"STAGE",
  "resources":["gpu:0","lease:OWNER","port:N"]}'
# a job you drive: push states (message= adds a log line; unknown keys come back as "ignored")
python -m training_suite.observatory push run-1 curriculum=CUR stage=STAGE done=5 total=100 message="..."
# stages and the plan
python -m training_suite.observatory stage CUR STAGE status=done note="..."
# MCP: observe_attach, observe_report, observe_stage, observe_fit · README: training_suite/observatory/README.md</pre></details>`;
  renderPager("feeds", state.pages.feeds);
}

function renderHost(state) {
  const h = state.resources.host || {};
  if (!h.cpus) return;
  document.getElementById("host").textContent =
    `load ${h.load.join(" ")} / ${h.cpus} cpu · ram ${mib(h.mem_used_mib)} / ${mib(h.mem_total_mib)}`;
}

function renderBroker(state) {
  const el = document.getElementById("broker");
  if (!el) return;
  const b = state.resources.broker || {};
  const flags = [
    b.available === false ? ["critical", "✕", "broker unreachable"] : null,
    b.blocked ? ["critical", "✕", "admission blocked"] : null,
    b.hold ? ["warning", "▲", "inference hold active"] : null,
    (b.handoffs || []).length ? ["warning", "▲", `${b.handoffs.length} handoff request(s)`] : null,
    (b.resume_queue || []).length ? ["warning", "▲", `${b.resume_queue.length} lease(s) queued to resume`] : null,
    (b.quarantine || []).length ? ["critical", "✕", `${b.quarantine.length} GPU(s) quarantined`] : null,
  ].filter(Boolean);
  const head = flags.length
    ? flags.map(([tone, icon, text]) => `<span class="flag ${tone}">${icon} ${esc(text)}</span>`).join("")
    : `<span class="flag good">✓ broker healthy, no handoffs pending</span>`;
  const leases = Object.values(state.workflows).flatMap(workflow => (workflow.resources || [])
    .filter(resource => resource.startsWith("lease:")).map(resource => resource.slice(6)));
  const scoped = state.curricula.length > 0;
  const events = (state.resources.events || []).filter(event => !scoped || leases.some(owner =>
    event.text.includes(`lease ${owner} `))).slice(-12).reverse().map(e =>
    `<div class="ev ${e.tone}"><span>${new Date(e.time * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>${esc(e.text)}</div>`).join("")
    || `<div class="ev"><span></span>${scoped ? "No recent lease changes for this run." : "No recent broker changes."}</div>`;
  el.innerHTML = `<div class="flags">${head}</div><div class="events">${events}</div>`;
}
