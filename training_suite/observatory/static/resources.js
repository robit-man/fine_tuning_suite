// Accelerators (memory by broker lease, utilization, processes), ports and sources, linked to workflows by claims.
"use strict";

// claims: "gpu:0" | "gpu:<uuid>" | "lease:<owner>" | "port:<n>" -> workflow ids holding them
function claimsOf(state) {
  const claims = {};
  for (const w of Object.values(state.workflows)) {
    if (["done", "failed"].includes(w.status)) continue;
    for (const r of w.resources || []) (claims[r] = claims[r] || []).push(w.id);
  }
  return claims;
}

function renderGpus(state, claims) {
  const gpus = state.resources.gpus || [];
  const el = document.getElementById("gpus");
  if (!gpus.length) { el.innerHTML = `<div class="empty">No GPUs visible (nvidia-smi not found).</div>`; return; }
  const neutrals = [cssVar("--neutral-a"), cssVar("--neutral-b")];
  el.innerHTML = gpus.map(g => {
    const holders = new Set([...(claims["gpu:" + g.index] || []), ...(claims["gpu:" + g.uuid] || [])]);
    const leased = g.leases.reduce((a, l) => a + (l.mib || 0), 0);
    const scale = Math.max(g.total_mib, leased, g.used_mib);
    let n = 0;
    const segments = g.leases.map(l => {
      const owner = (claims["lease:" + l.owner] || [])[0];
      if (owner) holders.add(owner);
      const color = owner ? colorOf(owner) : neutrals[n++ % 2];
      const tipText = `<b>${esc(l.owner)}</b> ${mib(l.mib)} committed<div class="m">${esc(l.why || "")}</div>` +
        `<div class="m">${l.horizon === "overdue" ? "⚠ past expected release " : ""}${esc(l.release || "no release time")}${owner ? " · " + esc(owner) : ""}</div>`;
      return `<i style="width:${(100 * (l.mib || 0)) / scale}%;background:${color}" data-tip="${esc(tipText)}" data-lease="${esc(l.owner)}"></i>`;
    });
    const extra = Math.max(0, g.used_mib - leased);
    if (extra > 256) segments.push(`<i class="unleased" style="width:${(100 * extra) / scale}%" data-tip="${esc(`<b>in use without a lease</b> ${mib(extra)}`)}"></i>`);
    const legend = g.leases.map((l, i) => {
      const owner = (claims["lease:" + l.owner] || [])[0];
      const color = owner ? colorOf(owner) : neutrals[g.leases.slice(0, i).filter(x => !(claims["lease:" + x.owner] || []).length).length % 2];
      return `<span class="${l.horizon === "overdue" ? "overdue" : ""}"><i style="background:${color}"></i>${esc(l.owner)} ${mib(l.mib)}${l.horizon === "overdue" ? " ⚠" : ""}</span>`;
    }).join("");
    const procs = g.processes.slice(0, 4).map(p => `<div title="${esc(p.command)}">${p.pid} · ${mib(p.mib)} · ${esc(p.command)}</div>`).join("");
    const history = (g.history || []).map(h => [h[0], h[1] ?? 0]);
    const tone = holders.size ? colorOf([...holders][0]) : cssVar("--text-secondary");
    return `<div class="card gpu" data-gpu="${g.index}" data-holders="${esc([...holders].join(" "))}">
      <div class="gpu-head"><span class="gpu-idx">GPU ${g.index}</span><span class="gpu-name">${esc(g.name)}</span>
        <span class="gpu-num">${mib(g.used_mib)} / ${mib(g.total_mib)} · ${g.util ?? "—"}% · ${g.temp ?? "—"}°C${g.power ? " · " + Math.round(g.power) + " W" : ""}</span></div>
      <div class="vram">${segments.join("")}</div>
      <div class="legend">${legend || "<span>no broker leases</span>"}</div>
      <div class="gpu-foot"><div class="procs">${procs}</div>${sparkline(history, { width: 220, height: 44, color: tone, max: 100, label: "utilization", format: FORMATS.pct })}</div>
    </div>`;
  }).join("");
}

function renderPorts(state, claims) {
  const el = document.getElementById("ports");
  const gpuPids = new Set((state.resources.gpus || []).flatMap(g => g.processes.map(p => p.pid)));
  const all = (state.resources.ports || []).filter(p => p.port >= 1024);
  const notable = p => claims["port:" + p.port] || gpuPids.has(p.pid);
  const ports = showAllPorts ? all : all.filter(notable);
  const hidden = all.length - ports.length;
  el.innerHTML = ports.map(p => {
    const owner = (claims["port:" + p.port] || [])[0];
    const style = owner ? `style="color:${colorOf(owner)}"` : "";
    const tipText = `<b>:${p.port}</b> ${esc(p.address)}<div class="m">${p.pid || ""} ${esc(p.command || "process not visible")}</div>${owner ? `<div class="m">held by ${esc(owner)}</div>` : ""}`;
    return `<span class="port ${owner ? "claimed" : ""}" ${style} title="" data-port="${p.port}" data-holders="${esc((claims["port:" + p.port] || []).join(" "))}" data-tip="${esc(tipText)}">${p.port}</span>`;
  }).join("") + (hidden || showAllPorts
    ? `<span class="port more" id="ports-toggle">${showAllPorts ? "show fewer" : `+${hidden} other ports`}</span>` : "")
    || `<div class="empty">No listening ports visible.</div>`;
}
let showAllPorts = false;
document.addEventListener("click", e => {
  if (e.target.id === "ports-toggle") { showAllPorts = !showAllPorts; latest && render(latest); }
});

function renderSources(state) {
  const el = document.getElementById("sources");
  el.innerHTML = (state.sources || []).map(s => `<div>• ${esc(s.id)} → ${esc(s.workflow)} · ${esc(s.type)} ${esc(s.path || s.pattern || "")}${s.process ? " · while " + esc(s.process) : ""}</div>`).join("")
    || `<div class="empty">No attached sources.</div>`;
}

function renderHost(state) {
  const h = state.resources.host || {};
  if (!h.cpus) return;
  document.getElementById("host").textContent =
    `load ${h.load.join(" ")} / ${h.cpus} cpu · ram ${mib(h.mem_used_mib)} / ${mib(h.mem_total_mib)}`;
}
