"""Attachable sources: observe a workflow from outside (log tails, file counts, process liveness), no restart.

A source is a small JSON description:

  {"id": "teacher", "workflow": "teacher-demos", "type": "jsonl", "path": "/x/teacher.log",
   "require": "id", "pass_field": "passed", "total": 231, "process": "run_eval.py collect"}
  {"type": "regex", "path": "/x/train.log", "pattern": "step (?P<done>\\d+)/(?P<total>\\d+) loss (?P<loss>[\\d.]+)"}
  {"type": "glob", "pattern": "/x/out/*.json", "total": 300}
  {"type": "process", "process": "fit_adapter"}

Every type accepts "process" (a pgrep -f pattern: running while it matches, then "on_exit", default done) and
report fields such as title, kind, curriculum, stage, unit, resources. Files are read from the start on attach,
so counts include what happened before the observatory existed.
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

PASSTHROUGH = ("title", "kind", "curriculum", "stage", "unit", "resources", "total", "complete_on_total")
PROCESS_HEARTBEAT_SECONDS = 60


class Tail:
    """Lines appended to a file since the last read; restarts from the top if the file is replaced or cut."""

    def __init__(self, path: str):
        self.path, self.offset, self.inode, self.partial = path, 0, None, ""
        self.modified: float | None = None

    def lines(self) -> list[str]:
        try:
            info = os.stat(self.path)
        except OSError:
            return []
        self.modified = info.st_mtime
        if info.st_ino != self.inode or info.st_size < self.offset:
            self.inode, self.offset, self.partial = info.st_ino, 0, ""
        with open(self.path, "rb") as handle:
            handle.seek(self.offset)
            chunk = handle.read(4 << 20)
        self.offset += len(chunk)
        text = self.partial + chunk.decode("utf-8", "replace").replace("\r", "\n")
        *complete, self.partial = text.split("\n")
        return complete


def alive(pattern: str) -> bool:
    found = subprocess.run(["pgrep", "-f", "--", pattern], capture_output=True, text=True)
    own = {str(os.getpid())}
    return any(pid and pid not in own for pid in found.stdout.split())


class Source:
    def __init__(self, spec: dict):
        if spec.get("type") not in ("jsonl", "regex", "glob", "process"):
            raise ValueError(f"unknown source type {spec.get('type')!r}")
        if not spec.get("workflow"):
            raise ValueError("a source needs a workflow id")
        self.spec = dict(spec)
        if spec["type"] == "process":
            # Older process attachments used the regex-style pattern field.
            self.spec["process"] = spec.get("process") or spec.get("pattern")
            if not self.spec["process"]:
                raise ValueError("a process source needs a process pattern")
        self.tail = Tail(spec["path"]) if spec["type"] in ("jsonl", "regex") else None
        self.pattern = re.compile(spec["pattern"]) if spec["type"] == "regex" else None
        self.counts = {"done": 0, "passed": 0, "failed": 0}
        self.total = spec.get("total")
        self.matched = False
        self.process_reported_at = None

    def poll(self) -> dict | None:
        spec, event = self.spec, {"workflow": self.spec["workflow"], "source": self.spec.get("id")}
        first = not getattr(self, "reported", False)
        event.update({key: spec[key] for key in PASSTHROUGH if key in spec})
        where = spec.get("path") or spec.get("pattern") or ""
        event["via"] = f"attached {spec['type']} {where}" + (f" · while {spec['process']}" if spec.get("process") else "")
        changed = False
        if self.tail is not None:
            before = self.tail.inode
            lines = self.tail.lines()
            if self.tail.inode != before and before is not None:
                self.counts = {"done": 0, "passed": 0, "failed": 0}
                self.seen = set()
                self.total = spec.get("total")
                self.matched = False
            for line in lines:
                matched = self._line(line, event)
                self.matched |= matched
                changed |= matched
        if spec["type"] == "glob":
            count = len(glob.glob(spec["pattern"]))
            if count != self.counts["done"]:
                self.counts["done"], changed = count, True
        if spec["type"] in ("jsonl", "glob") and (changed or first):
            event["done"] = self.counts["done"]
            if spec.get("pass_field"):
                event["passed"], event["failed"] = self.counts["passed"], self.counts["failed"]
        if spec.get("process"):
            complete = spec.get("complete_on_total", True) and self.total and self.counts["done"] >= self.total
            worker_alive = not complete and alive(spec["process"])
            running = worker_alive and (not spec.get("start_on_progress") or self.matched)
            self.ran = getattr(self, "ran", False) or worker_alive
            if complete:
                status = "done"
            elif running:
                status = "running"
            elif worker_alive or (not self.ran and not self.counts["done"]):
                status = "pending"
            else:
                status = spec.get("on_exit", "done")
            if status != getattr(self, "status", None):
                self.status, changed = status, True
            if running:
                now = time.monotonic()
                if self.process_reported_at is None or changed or now - self.process_reported_at >= PROCESS_HEARTBEAT_SECONDS:
                    self.process_reported_at = now
                    changed = True
            event["status"] = status
        self.reported = True
        if first and ("done" in event or spec["type"] == "process"):
            event["backfill"] = True
        if first and self.tail is not None and event.get("status") != "running":
            event["time"] = self.tail.modified
        return event if changed or first else None

    def _line(self, line: str, event: dict) -> bool:
        spec = self.spec
        if spec["type"] == "jsonl":
            if not line.startswith("{"):
                return False
            try:
                row = json.loads(line)
            except ValueError:
                return False
            if not isinstance(row, dict) or (spec.get("require") and spec["require"] not in row):
                return False
            if spec.get("unique"):  # progress counts distinct values of this field, e.g. seeds with several tries
                seen = self.__dict__.setdefault("seen", set())
                if row.get(spec["unique"]) not in seen:
                    seen.add(row.get(spec["unique"]))
                    self.counts["done"] += 1
            else:
                self.counts["done"] += 1
            field = spec.get("pass_field")
            if field:
                self.counts["passed" if row.get(field) else "failed"] += 1
            event["message"] = " ".join(f"{k}={v}" for k, v in row.items())[:300]
            numbers = {k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            if numbers:
                event.setdefault("metrics", {}).update(numbers)
            return True
        found = self.pattern.search(line)
        if not found:
            return False
        for key, value in found.groupdict().items():
            if value is None:
                continue
            if key in ("done", "total", "passed", "failed"):
                event[key] = float(value)
                if key == "total":
                    self.total = event[key]
                else:
                    self.counts[key] = event[key]
            elif key in ("stage", "message"):
                event[key] = value
            else:
                try:
                    event.setdefault("metrics", {})[key] = float(value)
                except ValueError:
                    pass
        return True


class Watcher(threading.Thread):
    """Polls every attached source and feeds changes to the store; persists the attachment list."""

    def __init__(self, store, saved: Path, interval: float = 2.0):
        super().__init__(daemon=True, name="observatory-sources")
        self.store, self.saved, self.interval = store, saved, interval
        self.sources: dict[str, Source] = {}
        self.lock = threading.Lock()
        if saved.exists():
            for spec in json.loads(saved.read_text() or "[]"):
                try:
                    self.attach(spec, persist=False)
                except (ValueError, KeyError, re.error):
                    pass

    def attach(self, spec: dict, persist: bool = True) -> str:
        spec = dict(spec)
        spec.setdefault("id", spec["workflow"] + ":" + spec["type"])
        source = Source(spec)
        if spec["type"] == "process":
            with self.store.lock:
                previous = self.store.workflows.get(spec["workflow"], {})
                source.ran = previous.get("status") in ("running", "done", "failed", "stale", "paused")
        with self.lock:
            self.sources[spec["id"]] = source
        if persist:
            self._persist()
        return spec["id"]

    def detach(self, source_id: str) -> bool:
        with self.lock:
            found = self.sources.pop(source_id, None) is not None
        self._persist()
        return found

    def specs(self) -> list[dict]:
        with self.lock:
            return [source.spec for source in self.sources.values()]

    def _persist(self) -> None:
        self.saved.write_text(json.dumps(self.specs(), indent=1))

    def run(self) -> None:
        while True:
            with self.lock:
                sources = list(self.sources.values())
            for source in sources:
                try:
                    event = source.poll()
                    if event is not None:
                        self.store.report(event)
                except Exception as error:  # a broken source must never stop the others
                    self.store.report({"workflow": source.spec["workflow"], "source": source.spec["id"],
                                       "message": f"source error: {error}"})
            time.sleep(self.interval)
