"""Bounded, run-scoped snapshots for the interactive Observatory dashboard."""

from collections import Counter


PAGE_SIZES = {"current": 8, "waiting": 8, "history": 12, "stages": 20, "feeds": 25}
OTHER_RUN = "__other__"


def dashboard_view(state, query):
    """Keep complete state available to agents; send the browser only its visible pages."""
    workflows = state["workflows"]
    curricula = state["curricula"]
    linked = {workflow_id for curriculum in curricula for stage in curriculum["stages"]
              for workflow_id in stage.get("workflows", [])}
    known = {curriculum["id"] for curriculum in curricula}
    loose = [w for w in workflows.values() if w.get("curriculum") not in known and w["id"] not in linked]
    if loose:
        curricula = [*curricula, {"id": OTHER_RUN, "title": "Other workflows", "stages": [],
                                "running": [w["id"] for w in loose if w["status"] in ("running", "waiting")
                                            and w.get("kind") != "server"], "remaining_seconds": 0}]

    def priority(curriculum):
        active = [workflows[i] for i in curriculum.get("running", []) if i in workflows
                  and workflows[i]["status"] == "running"]
        training = any(w.get("kind") == "train" for w in active)
        gpu_compute = any(w.get("kind") in ("train", "eval", "collect") and
                          any(r.startswith("gpu:") for r in w.get("resources", [])) for w in active)
        return not training, not gpu_compute, not active, curriculum["id"] == OTHER_RUN

    curricula = sorted(curricula, key=priority)
    runs = [{"id": c["id"], "title": c.get("title", c["id"]),
             "running": sum(workflows.get(i, {}).get("status") == "running" for i in c.get("running", [])),
             "waiting": sum(workflows.get(i, {}).get("status") == "waiting" for i in c.get("running", []))}
            for c in curricula]
    selected = next((c for c in curricula if c["id"] == query.get("run")), curricula[0] if curricula else None)
    if selected is None:
        return {**state, "runs": [], "pages": {}, "workflows": {}}
    selected = dict(selected)
    stages = selected["stages"]
    stage_links = {i for stage in stages for i in stage.get("workflows", [])}
    jobs = loose if selected["id"] == OTHER_RUN else [w for w in workflows.values()
           if w.get("curriculum") == selected["id"] or w["id"] in stage_links]
    jobs = sorted(jobs, key=lambda w: w.get("updated", 0), reverse=True)
    running = sorted((w for w in jobs if w["status"] == "running"), key=lambda w: w.get("kind") == "server")
    waiting = [w for w in jobs if w["status"] == "waiting"]
    history = [w for w in jobs if w["status"] not in ("running", "waiting")]
    active_ids = {w["id"] for w in running if w.get("kind") != "server"}
    current_stages = [stage for stage in stages if stage.get("status") not in ("done", "failed", "skipped")
                      and active_ids.intersection(stage.get("workflows", []))]
    upcoming = [stage for stage in stages if stage.get("status") in ("planned", "pending", "waiting")]
    # Active work first, then upcoming stages, then complete historical stages in reverse order.
    foreground = {stage["id"] for stage in current_stages + upcoming}
    current_stage_ids = {s["id"] for s in current_stages}
    ordered_stages = current_stages + [s for s in upcoming if s["id"] not in current_stage_ids]
    ordered_stages += [s for s in reversed(stages) if s["id"] not in foreground]
    selected["stage_counts"] = {**Counter(s.get("status", "pending") for s in stages), "total": len(stages)}
    selected["active_stages"] = current_stages[:4]
    selected["active_stage_count"] = len(current_stages)
    # Prefer the next planned stage after the latest active stage. Older unresolved
    # placeholders remain searchable in the full curriculum.
    after = max((index for index, stage in enumerate(stages) if stage["id"] in current_stage_ids), default=-1)
    selected["next_stage"] = next((s for s in stages[after + 1:] if s.get("status") in ("planned", "pending")), None)
    selected["active_estimates"] = [s for s in current_stages if s.get("estimated_workflow")]

    pages = {}
    visible = set()
    # Only a fixed number of detailed records per section, even for very large archives.
    for name, rows in (("current", running), ("waiting", waiting), ("history", history),
                       ("stages", ordered_stages), ("feeds", jobs)):
        search = str(query.get(name + "_q", "")).strip().casefold()
        if search:
            rows = [row for row in rows if search in " ".join(str(row.get(k, "")) for k in
                    ("id", "title", "stage", "status", "note", "via")).casefold()]
        size = PAGE_SIZES[name]
        try:
            page = int(query.get(name, 0))
        except (TypeError, ValueError):
            page = 0
        page = max(0, min(page, max(0, (len(rows) - 1) // size)))
        page_rows = rows[page * size:(page + 1) * size]
        pages[name] = {"ids": [row["id"] for row in page_rows], "page": page, "size": size, "total": len(rows)}
        if name == "stages":
            selected["stages"] = page_rows
        elif name != "feeds":
            visible.update(pages[name]["ids"])

    # Resource claims and curriculum clocks are independent of the selected card page.
    compact_ids = {w["id"] for w in running + waiting}
    compact_ids.update(pages["feeds"]["ids"])
    compact_ids.update(i for stage in selected["stages"] for i in stage.get("workflows", []))
    brief = ("id", "title", "kind", "stage", "curriculum", "status", "resources", "done", "total", "unit",
             "eta_seconds", "updated", "via")
    visible_workflows = {i: workflows[i] if i in visible else {k: workflows[i][k] for k in brief if k in workflows[i]}
                         for i in visible | compact_ids if i in workflows}
    return {"version": state["version"], "time": state["time"], "runs": runs, "curricula": [selected],
            "workflows": visible_workflows, "resources": state["resources"], "pages": pages}
