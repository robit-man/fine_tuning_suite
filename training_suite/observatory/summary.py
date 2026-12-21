"""A compact text view of the observatory state, for terminals and agents."""

from __future__ import annotations

import time


def duration(seconds) -> str:
    if seconds is None:
        return "unknown"
    hours, seconds = divmod(max(0, round(seconds)), 3600)
    minutes, seconds = divmod(seconds, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def workflow_line(workflow: dict, *, show_eta: bool = True) -> str:
    done, total = workflow.get("done"), workflow.get("total")
    progress = f"{done:g}/{total:g}" if done is not None and total else (f"{done:g}" if done is not None else "")
    passed = f" pass {workflow['passed']:g}/{workflow['passed'] + workflow.get('failed', 0):g}" if "passed" in workflow else ""
    eta = f" eta {duration(workflow['eta_seconds'])}" if show_eta and workflow.get("eta_seconds") and workflow["status"] == "running" else ""
    age = f" (updated {duration(time.time() - workflow['updated'])} ago)" if workflow.get("updated") else ""
    return f"  [{workflow['status']}] {workflow['id']}: {workflow.get('title', '')} {progress}{passed}{eta}{age}"


def summary(state: dict) -> str:
    if "error" in state:
        return state["error"]
    lines = []
    linked = set()
    for curriculum in state.get("curricula", []):
        if not curriculum.get("running") and all(stage.get("status") in ("done", "skipped") for stage in curriculum["stages"]):
            remaining = "complete"
        elif curriculum["remaining_seconds"] > 0:
            remaining = f"remaining ~{duration(curriculum['remaining_seconds'])}"
            if not curriculum["remaining_complete"]:
                remaining += " (partial estimate)"
        else:
            remaining = "ETA unavailable"
        clock = (f"running: {', '.join(curriculum['running'])}" if curriculum.get("running")
                 else "CLOCK STOPPED: nothing running" + (f" since {time.strftime('%H:%M', time.localtime(curriculum['idle_since']))}"
                                                          if curriculum.get("idle_since") else ""))
        lines.append(f"{curriculum['title']}  ({remaining}: {duration(curriculum.get('measured_seconds', 0))} measured, "
                     f"{duration(curriculum.get('planned_seconds', 0))} planned; {clock})")
        for stage in curriculum["stages"]:
            eta = stage.get("eta_seconds")
            note = ""
            if stage.get("eta_is_estimate"):
                note = (" over estimate" if stage.get("over_estimate")
                        else f" est {duration(stage['left_seconds'])} left")
            elif eta:
                note = f" eta {duration(eta)}" + (" (partial)" if stage.get("eta_partial") else "")
            lines.append(f"  {stage['status']:>8}  {stage['title']}{note}")
            estimate_owner = (stage.get("estimated_workflow")
                              if stage.get("eta_kind") in ("revised-estimate", "revised-live") else None)
            for workflow_id in stage.get("workflows", []):
                linked.add(workflow_id)
                if workflow_id in state["workflows"]:
                    lines.append("      " + workflow_line(state["workflows"][workflow_id],
                                                          show_eta=workflow_id != estimate_owner).strip())
    loose = [w for k, w in state.get("workflows", {}).items() if k not in linked]
    if loose:
        lines.append("Other workflows")
        lines += [workflow_line(w) for w in loose]
    gpus = state.get("resources", {}).get("gpus", [])
    if gpus:
        lines.append("GPUs")
        for gpu in gpus:
            owners = ", ".join(lease["owner"] for lease in gpu["leases"]) or "no leases"
            lines.append(f"  {gpu['index']} {gpu['name']}: {gpu['used_mib']:.0f}/{gpu['total_mib']:.0f} MiB, "
                         f"{gpu['util']:.0f}% - {owners}")
    return "\n".join(lines)
