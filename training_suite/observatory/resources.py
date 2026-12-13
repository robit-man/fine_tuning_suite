"""Machine resources as the observatory sees them: GPUs, their processes and broker leases, ports, CPU, memory.

Every probe is read-only and best-effort: a missing tool yields an empty section, never an error.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

from training_suite.observatory.broker import Events, annotate, discover, ollama_models, reservation_headroom, status, summary

HISTORY = 180


def _run(command: list[str], timeout: float = 8.0) -> str:
    if not shutil.which(command[0]):
        return ""
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def command_line(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return ""
    words = [w.decode("utf-8", "replace") for w in raw if w]
    short = [os.path.basename(w) if w.startswith("/") and i == 0 else w for i, w in enumerate(words)]
    return " ".join(short)[:240]


def _number(text: str) -> float | None:
    try:
        return float(re.sub(r"[^\d.]", "", text))
    except ValueError:
        return None


def gpus(broker: dict | None = None) -> list[dict]:
    fields = "index,uuid,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw"
    rows = []
    for line in _run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]).splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 8:
            rows.append({"index": int(parts[0]), "uuid": parts[1], "name": parts[2], "used_mib": _number(parts[3]),
                         "total_mib": _number(parts[4]), "util": _number(parts[5]), "temp": _number(parts[6]),
                         "power": _number(parts[7]), "processes": [], "leases": []})
    by_uuid = {gpu["uuid"]: gpu for gpu in rows}
    apps = _run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader,nounits"])
    for line in apps.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[1] in by_uuid and parts[0].isdigit():
            by_uuid[parts[1]]["processes"].append({"pid": int(parts[0]), "mib": _number(parts[2]),
                                                   "command": command_line(int(parts[0]))})
    if broker is None:
        try:
            broker = json.loads(_run(["docker", "gpu", "discover"]) or "{}")
        except ValueError:
            broker = {}
    for lease in broker.get("active_leases", []) + broker.get("idle_leases", []):
        for uuid in lease.get("gpu_uuids") or []:
            if uuid in by_uuid:
                by_uuid[uuid]["leases"].append({
                    "owner": lease.get("owner"), "mib": lease.get("committed_mib"), "state": lease.get("state"),
                    "why": lease.get("justification"), "horizon": lease.get("horizon_status"),
                    "release": lease.get("expected_release_utc"), "exclusive": lease.get("exclusive")})
    return rows


def ports() -> list[dict]:
    found = []
    for line in _run(["ss", "-H", "-ltnp"]).splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        address = parts[3]
        port = address.rsplit(":", 1)[-1]
        pid = re.search(r"pid=(\d+)", line)
        if not port.isdigit():
            continue
        found.append({"port": int(port), "address": address.rsplit(":", 1)[0], "pid": int(pid.group(1)) if pid else None,
                      "command": command_line(int(pid.group(1))) if pid else ""})
    return sorted({p["port"]: p for p in found}.values(), key=lambda p: p["port"])


def host() -> dict:
    load = os.getloadavg()
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        memory[key] = int(value.split()[0]) // 1024
    return {"cpus": os.cpu_count(), "load": [round(x, 2) for x in load],
            "mem_total_mib": memory.get("MemTotal"), "mem_used_mib": memory.get("MemTotal", 0) - memory.get("MemAvailable", 0)}


class Probe(threading.Thread):
    """Samples resources every interval and keeps short utilization histories per GPU."""

    def __init__(self, interval: float = 5.0):
        super().__init__(daemon=True, name="observatory-resources")
        self.interval, self.lock = interval, threading.Lock()
        self.latest: dict = {"gpus": [], "ports": [], "host": {}, "broker": {}, "events": [], "time": 0}
        self.history: dict[str, list] = {}
        self.events = Events()

    def sample(self) -> dict:
        state = discover()
        rows = gpus(state)
        annotate(rows, state, ollama_models(), reservations=reservation_headroom(status(), rows))
        brokered = summary(state)
        snapshot = {"gpus": rows, "ports": ports(), "host": host(), "broker": brokered,
                    "events": self.events.update(rows, brokered), "time": time.time()}
        with self.lock:
            for gpu in snapshot["gpus"]:
                series = self.history.setdefault(gpu["uuid"], [])
                series.append([round(snapshot["time"]), gpu["util"], gpu["used_mib"]])
                del series[:-HISTORY]
                gpu["history"] = list(series)
            self.latest = snapshot
        return snapshot

    def view(self) -> dict:
        with self.lock:
            return self.latest

    def run(self) -> None:
        while True:
            try:
                self.sample()
            except Exception:  # probes are best-effort
                pass
            time.sleep(self.interval)
