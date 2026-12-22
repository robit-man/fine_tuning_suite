"""The observatory's state: curricula, workflows and their progress, kept in memory and snapshotted to disk."""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

from training_suite.observatory.estimate import Rate

STATUSES = ("pending", "waiting", "running", "paused", "done", "failed", "skipped", "stale")
TERMINAL = ("done", "failed", "skipped")
FIELDS = ("title", "kind", "curriculum", "stage", "status", "unit", "message", "host", "pid", "command", "via", "agent")
KNOWN = set(FIELDS) | {"workflow", "time", "done", "total", "passed", "failed", "increment", "metrics", "resources",
                       "log", "note", "source", "backfill", "complete_on_total"}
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
            for when, done in workflow.get("history", []):
                if when >= workflow.get("rate_since", 0):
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
        event = dict(event)
        for alias in ("log", "note"):  # common names for a log line
            if event.get(alias) and not event.get("message"):
                event["message"] = event[alias]
        ignored = sorted(key for key in event if key not in KNOWN and not key.startswith("_"))
        with self.lock:
            workflow = self.workflows.setdefault(workflow_id, {
                "id": workflow_id, "title": workflow_id, "kind": "other", "status": "running", "started": now,
                "metrics": {}, "resources": [], "history": [], "log": [],
            })
            attached = bool(event.get("source"))
            if attached and workflow.get("_reported_terminal"):
                return dict(workflow)
            if not attached and event.get("status") in STATUSES:
                if event["status"] in TERMINAL:
                    workflow["_reported_terminal"] = True
                else:
                    workflow.pop("_reported_terminal", None)
            previous_done = workflow.get("done")
            previous_unit = workflow.get("unit")
            previous_status = workflow["status"]
            previous_source = workflow.get("via")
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
            if (attached and previous_status == "pending" and event.get("status") is None
                    and not event.get("backfill") and workflow.get("done", 0) > (previous_done or 0)):
                workflow["status"] = "running"
            if workflow["status"] == "running":
                running_since = now if previous_status in ("pending", "waiting") else workflow["started"]
                workflow.setdefault("_running_since", running_since)
            for key, value in (event.get("metrics") or {}).items():
                if isinstance(value, (int, float)):
                    series = workflow["metrics"].setdefault(key, [])
                    series.append([now, value])
                    del series[:-HISTORY]
            resources = event.get("resources")
            if isinstance(resources, str):
                resources = [part.strip() for part in resources.split(",") if part.strip()]
            if resources is not None:
                workflow["resources"] = sorted({str(resource) for resource in resources})
            if event.get("message") and not (workflow["log"] and workflow["log"][-1][1] == str(event["message"])[:400]):
                workflow["log"].append([now, str(event["message"])[:400]])
                del workflow["log"][:-40]
            if "done" in workflow:
                resumed = (previous_status in ("pending", "waiting", "paused", "stale")
                           and workflow["status"] == "running")
                unchanged_backfill = (event.get("backfill") and previous_done == workflow["done"]
                                      and previous_unit == workflow.get("unit")
                                      and previous_source == workflow.get("via") and not resumed)
                if ((event.get("backfill") and not unchanged_backfill) or previous_unit != workflow.get("unit")
                        or (previous_done is not None and workflow["done"] < previous_done) or resumed):
                    self.rates[workflow_id] = Rate()
                    workflow["rate_since"] = now
                rate = self.rates.setdefault(workflow_id, Rate())
                if not unchanged_backfill and (event.get("done") is not None or event.get("increment")):
                    rate.add(workflow["done"], now)
                    history = workflow["history"]
                    if (not history or history[-1][1] != workflow["done"]
                            or history[-1][0] < workflow.get("rate_since", 0)):
                        history.append([now, workflow["done"]])
                        del history[:-HISTORY]
                eta = rate.eta_seconds(workflow["done"], workflow.get("total"))
                workflow["eta_seconds"] = None if eta is None else round(eta)
                workflow["eta_samples"] = rate.live
                workflow["eta_early"] = eta is not None and rate.live < 5 and workflow.get("done", 0) < workflow.get("total", 0)
                workflow["per_minute"] = None if not rate.per_second else round(rate.per_second * 60, 3)
            if (event.get("complete_on_total", True) and event.get("status") is None
                    and workflow.get("total") and workflow.get("done", 0) >= workflow["total"]):
                workflow["status"] = "done"
            archived = (event.get("backfill") and previous_status in TERMINAL
                        and workflow["status"] == previous_status and "updated" in workflow)
            if not archived:
                workflow["updated"] = now
            workflow.setdefault("via", "push")
            self._bump()
            result = dict(workflow)
            if ignored:
                result["ignored"] = ignored
            return result

    def curriculum(self, curriculum: dict) -> None:
        if not curriculum.get("id"):
            raise ValueError("a curriculum needs an id")
        with self.lock:
            self.curricula[curriculum["id"]] = curriculum
            self._bump()

    def stage(self, curriculum_id: str, stage_id: str, *, remaining_minutes: float | None = None,
              remaining_workflow: str | None = None, measured_remaining_seconds: float | None = None,
              remaining_includes_wait: bool = False, **fields) -> None:
        if remaining_minutes is not None and (not isinstance(remaining_minutes, (int, float))
                                              or not math.isfinite(remaining_minutes) or remaining_minutes < 0):
            raise ValueError("remaining_minutes must be a finite nonnegative number")
        if remaining_workflow is not None and (not isinstance(remaining_workflow, str)
                                               or not remaining_workflow.strip() or not remaining_minutes):
            raise ValueError("remaining_workflow requires a workflow id and positive remaining_minutes")
        if measured_remaining_seconds is not None and (
            not remaining_minutes or not isinstance(measured_remaining_seconds, (int, float))
            or not math.isfinite(measured_remaining_seconds)
            or not 0 <= measured_remaining_seconds <= round(remaining_minutes * 60, 6)
        ):
            raise ValueError("measured_remaining_seconds must fit within a positive remaining_minutes estimate")
        if not isinstance(remaining_includes_wait, bool) or (remaining_includes_wait and not remaining_minutes):
            raise ValueError("remaining_includes_wait requires a boolean and a positive remaining_minutes estimate")
        with self.lock:
            for stage in self.curricula[curriculum_id]["stages"]:
                if stage["id"] == stage_id:
                    estimate_note = fields.pop("note", None) if remaining_workflow else None
                    stage.update({k: v for k, v in fields.items() if v is not None})
                    if remaining_minutes:
                        now = time.time()
                        stage["estimated_end"] = now + remaining_minutes * 60
                        if remaining_includes_wait:
                            stage["estimated_includes_wait"] = True
                        else:
                            stage.pop("estimated_includes_wait", None)
                        stage.pop("estimated_measured_end", None)
                        if measured_remaining_seconds is not None:
                            stage["estimated_measured_end"] = now + measured_remaining_seconds
                        stage.pop("estimated_note", None)
                        if remaining_workflow is not None:
                            stage["estimated_workflow"] = remaining_workflow
                            if estimate_note is not None:
                                stage["estimated_note"] = estimate_note
                        else:
                            stage.pop("estimated_workflow", None)
                    elif remaining_minutes == 0 or fields.get("status") in ("done", "skipped", "failed"):
                        stage.pop("estimated_end", None)
                        stage.pop("estimated_includes_wait", None)
                        stage.pop("estimated_measured_end", None)
                        stage.pop("estimated_workflow", None)
                        stage.pop("estimated_note", None)
                    self._bump()
                    break
            else:
                raise KeyError(stage_id)
        self.save()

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
                workflow.pop("_reported_terminal", None)
                if workflow["status"] == "running" and now - workflow.get("updated", now) > workflow.get("stale_after", 900):
                    workflow["status"] = "stale"
            curricula = [self._resolve(curriculum, workflows, now) for curriculum in self.curricula.values()]
            def order(curriculum):
                active = [workflows[workflow_id] for workflow_id in curriculum["running"]]
                training = any(workflow.get("kind") == "train" for workflow in active)
                latest = max((workflow.get("started", 0) for workflow in active), default=curriculum["idle_since"] or 0)
                return not training, not active, -latest

            curricula.sort(key=order)
            return {"version": self.version, "time": now, "curricula": curricula, "workflows": workflows}

    @staticmethod
    def _resolve(curriculum: dict, workflows: dict, now: float) -> dict:
        """Stage status and time left from linked workflows; the time to goal split into measured and planned.

        A stage links the workflows it lists and any workflow reporting this curriculum and stage. A running stage
        with no measured rate counts its estimate minus the time it has run. Planned estimates for stages not yet
        started do not shrink with the clock. Running stages overlap. A live revision is timed from the report
        that supplied it.
        """
        stages, measured, planned, known = [], 0.0, 0.0, True
        running_total = running_measured = 0.0
        timed_waiting = False
        active = [w for w in workflows.values() if w.get("curriculum") == curriculum["id"]]
        by_stage = {}
        for workflow in active:
            by_stage.setdefault(workflow.get("stage"), []).append(workflow["id"])
        for stage in curriculum.get("stages", []):
            stage = dict(stage)
            stage_measured, stage_planned = 0.0, 0.0
            ids = list(dict.fromkeys(list(stage.get("workflows") or []) +
                                     by_stage.get(stage["id"], [])))
            linked = [workflows[w] for w in ids if w in workflows]
            progress = [w for w in linked if w.get("kind") != "server"]
            status_workflows = progress or linked
            stage["workflows"] = ids
            estimate_owner = stage.get("estimated_workflow")
            estimated_end = stage.get("estimated_end")
            estimated_measured_end = stage.pop("estimated_measured_end", None)
            estimate_note = stage.pop("estimated_note", None)
            includes_wait = stage.get("estimated_includes_wait", False)
            estimate_states = ("running", "waiting") if includes_wait else ("running",)
            active_estimate = estimated_end is not None and (
                estimate_owner is None or any(w["id"] == estimate_owner and w["status"] in estimate_states for w in linked)
            )
            current = [w for w in status_workflows if w["status"] in ("running", "stale")]
            started = current or [w for w in status_workflows if w["status"] not in ("pending", "waiting")]
            if started:
                stage["started"] = min(w.get("_running_since", w.get("started", now)) for w in started)
            if status_workflows and stage.get("status") not in ("done", "skipped", "failed"):
                states = {w["status"] for w in status_workflows}
                if current:
                    stage["status"] = "running"
                elif "waiting" in states:
                    stage["status"] = "waiting"
                    if not (includes_wait and active_estimate):
                        known = False
                elif stage.get("status") != "waiting":
                    if "failed" in states:
                        stage["status"] = "failed"
                    elif states <= {"done", "skipped"}:
                        stage["status"] = "done" if "done" in states else "skipped"
                    else:
                        stage.setdefault("status", "pending")
                if stage["status"] == "done":
                    stage["finished"] = max(w.get("updated", now) for w in status_workflows)
                etas = [w.get("eta_seconds") if w["status"] == "running" else None for w in progress
                        if w["status"] in ("pending", "running", "stale", "waiting")]
                stage["eta_seconds"] = max((eta for eta in etas if eta is not None), default=None)
                stage["eta_partial"] = stage["eta_seconds"] is not None and None in etas
            # Only an explicit estimate covering the entire queue and work
            # may count down while waiting. It overlaps other active stages;
            # ordinary queued estimates keep their full planned durations.
            waiting_estimate = stage.get("status") == "waiting" and includes_wait and active_estimate
            planned_left = stage.get("estimate_minutes")
            elapsed_plan = stage.get("status") == "running" and stage.get("started") is not None
            if planned_left is not None:
                planned_left = planned_left * 60 - (now - stage["started"] if elapsed_plan else 0)
            if stage.get("status") == "failed":
                known = False
            elif stage.get("status") in ("done", "skipped"):
                if stage.get("started") and stage.get("finished"):
                    stage["actual_seconds"] = round(stage["finished"] - stage["started"])
            elif (stage.get("status") == "running" or waiting_estimate) and active_estimate and (
                estimated_end > now or stage.get("eta_seconds") is None
            ):
                left = estimated_end - now
                stage["over_estimate"] = left < 0
                stage["eta_kind"] = "revised-estimate"
                stage["eta_is_estimate"] = True
                stage["left_seconds"] = round(max(left, 0))
                timed_waiting = timed_waiting or (waiting_estimate and left > 0)
                if estimate_note is not None:
                    stage["note"] = estimate_note
                stage_planned = max(left, 0)
                if estimated_measured_end is not None:
                    stage_measured = min(stage_planned, max(0, estimated_measured_end - now))
                    stage_planned -= stage_measured
                    if round(stage_measured) > 0:
                        stage["eta_kind"] = "revised-live"
                        stage["eta_seconds"] = round(stage_measured)
                covers_other_work = estimate_owner is None or not any(
                    w["id"] != estimate_owner and w["status"] in ("pending", "running", "waiting", "stale")
                    and w.get("kind") != "server" for w in linked
                )
                known = known and left > 0 and covers_other_work
            elif stage.get("eta_seconds") is not None and (
                not stage.get("eta_partial") or planned_left is None or stage["eta_seconds"] >= planned_left
            ):
                stage_measured = stage["eta_seconds"]
                stage["eta_kind"] = "measured"
                known = known and not stage.get("eta_partial")
            elif planned_left is not None:
                stage["over_estimate"] = planned_left < 0
                stage["eta_kind"] = "estimate-elapsed" if elapsed_plan else "planned"
                stage["eta_is_estimate"] = True
                stage_planned = max(planned_left, 0)
                stage["left_seconds"] = round(stage_planned)
                if stage.get("eta_partial"):
                    stage_measured = stage["eta_seconds"]
                    stage_planned -= stage_measured
                    known = False
            else:
                known = False
            if stage.get("status") == "running" or waiting_estimate:
                running_total = max(running_total, stage_measured + stage_planned)
                running_measured = max(running_measured, stage_measured)
            else:
                measured += stage_measured
                planned += stage_planned
            stages.append(stage)
        # Parallel stages share elapsed time. The longest active path sets the
        # total, while measured work remains visible even if an unmeasured
        # concurrent stage has the longer planned estimate.
        measured += running_measured
        planned += max(0.0, running_total - running_measured)
        running = [w for w in active if w["status"] in ("running", "waiting") and w.get("kind") != "server"]
        last = max((w.get("updated", 0) for w in active if w.get("kind") != "server"), default=None)
        return {**curriculum, "stages": stages, "remaining_seconds": round(measured + planned),
                "measured_seconds": round(measured), "planned_seconds": round(planned), "remaining_complete": known,
                "timed_waiting": timed_waiting,
                "running": [w["id"] for w in running], "idle_since": None if running else last}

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
