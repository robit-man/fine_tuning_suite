"""The observatory's state: curricula, workflows and their progress, kept in memory and snapshotted to disk."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from training_suite.observatory.estimate import Rate

STATUSES = ("pending", "waiting", "running", "paused", "done", "failed", "stale")
FIELDS = ("title", "kind", "curriculum", "stage", "status", "unit", "message", "host", "pid", "command")
HISTORY = 240


class Store:
    def __init__(self, snapshot: Path | None = None):
        self.lock = threading.Condition()
        self.version = 0
        self.workflows: dict[str, dict] = {}
        self.curricula: dict[str, dict] = {}
        self.rates: dict[str, Rate] = {}
        self.snapshot = snapshot
        if snapshot is not None and snapshot.exists():
            try:
                saved = json.loads(snapshot.read_text())
                self.workflows, self.curricula = saved.get("workflows", {}), saved.get("curricula", {})
            except ValueError:
                pass
        for workflow_id, workflow in self.workflows.items():
            rate = self.rates[workflow_id] = Rate()
            for when, done in workflow.get("history", [])[-20:]:
                rate.add(done, when)

    def _bump(self) -> None:
        self.version += 1
        self.lock.notify_all()

    def report(self, event: dict) -> dict:
        """Merge one progress state into its workflow; unknown keys go to metrics if numeric, else are ignored."""
        workflow_id = str(event.get("workflow") or "").strip()
        if not workflow_id:
            raise ValueError("a report needs a workflow id")
        now = float(event.get("time") or time.time())
        with self.lock:
            workflow = self.workflows.setdefault(workflow_id, {
                "id": workflow_id, "title": workflow_id, "kind": "other", "status": "running", "started": now,
                "metrics": {}, "resources": [], "history": [], "log": [],
            })
            for key in FIELDS:
                if event.get(key) is not None:
                    workflow[key] = event[key]
            if workflow.get("status") not in STATUSES:
                workflow["status"] = "running"
            for key in ("done", "total", "passed", "failed"):
                if event.get(key) is not None:
                    workflow[key] = float(event[key])
            if event.get("increment"):
                workflow["done"] = workflow.get("done", 0) + float(event["increment"])
            for key, value in (event.get("metrics") or {}).items():
                if isinstance(value, (int, float)):
                    series = workflow["metrics"].setdefault(key, [])
                    series.append([now, value])
                    del series[:-HISTORY]
            if event.get("resources") is not None:
                workflow["resources"] = sorted({str(r) for r in event["resources"]})
            if event.get("message") and not (workflow["log"] and workflow["log"][-1][1] == str(event["message"])[:400]):
                workflow["log"].append([now, str(event["message"])[:400]])
                del workflow["log"][:-40]
            if "done" in workflow:
                rate = self.rates.setdefault(workflow_id, Rate())
                rate.add(workflow["done"], now)
                if not workflow["history"] or workflow["history"][-1][1] != workflow["done"]:
                    workflow["history"].append([now, workflow["done"]])
                    del workflow["history"][:-HISTORY]
                eta = rate.eta_seconds(workflow["done"], workflow.get("total"))
                workflow["eta_seconds"] = None if eta is None else round(eta)
                workflow["per_minute"] = None if not rate.per_second else round(rate.per_second * 60, 3)
            if workflow.get("total") and workflow.get("done", 0) >= workflow["total"] and event.get("status") is None:
                workflow["status"] = "done"
            workflow["updated"] = now
            self._bump()
            return dict(workflow)

    def curriculum(self, curriculum: dict) -> None:
        if not curriculum.get("id"):
            raise ValueError("a curriculum needs an id")
        with self.lock:
            self.curricula[curriculum["id"]] = curriculum
            self._bump()

    def stage(self, curriculum_id: str, stage_id: str, **fields) -> None:
        with self.lock:
            for stage in self.curricula[curriculum_id]["stages"]:
                if stage["id"] == stage_id:
                    stage.update({k: v for k, v in fields.items() if v is not None})
                    self._bump()
                    return
        raise KeyError(stage_id)

    def forget(self, workflow_id: str) -> None:
        with self.lock:
            self.workflows.pop(workflow_id, None)
            self.rates.pop(workflow_id, None)
            self._bump()

    def view(self) -> dict:
        """Curricula with each stage's live status and estimate resolved from its workflows."""
        with self.lock:
            now = time.time()
            workflows = {k: dict(v) for k, v in self.workflows.items()}
            for workflow in workflows.values():
                if workflow["status"] == "running" and now - workflow.get("updated", now) > workflow.get("stale_after", 900):
                    workflow["status"] = "stale"
            curricula = []
            for curriculum in self.curricula.values():
                stages, remaining, known = [], 0.0, True
                for stage in curriculum.get("stages", []):
                    stage = dict(stage)
                    linked = [workflows[w] for w in stage.get("workflows", []) if w in workflows]
                    if linked and stage.get("status") not in ("done", "skipped"):
                        states = {w["status"] for w in linked}
                        stage["status"] = ("failed" if "failed" in states else "running" if states & {"running", "stale"}
                                           else "done" if states == {"done"} else stage.get("status", "pending"))
                        etas = [w.get("eta_seconds") for w in linked if w["status"] != "done"]
                        stage["eta_seconds"] = max(etas) if etas and None not in etas else None
                    if stage.get("status") not in ("done", "skipped"):
                        if stage.get("eta_seconds") is not None:
                            remaining += stage["eta_seconds"]
                        elif stage.get("estimate_minutes") is not None:
                            remaining += stage["estimate_minutes"] * 60
                            stage["eta_is_estimate"] = True
                        else:
                            known = False
                    stages.append(stage)
                curricula.append({**curriculum, "stages": stages, "remaining_seconds": round(remaining),
                                  "remaining_complete": known})
            return {"version": self.version, "time": now, "curricula": curricula, "workflows": workflows}

    def save(self) -> None:
        if self.snapshot is None:
            return
        with self.lock:
            data = json.dumps({"workflows": self.workflows, "curricula": self.curricula})
        temporary = self.snapshot.with_suffix(".tmp")
        temporary.write_text(data)
        temporary.replace(self.snapshot)

    def wait(self, version: int, timeout: float) -> int:
        with self.lock:
            self.lock.wait_for(lambda: self.version != version, timeout)
            return self.version
