"""The GPU broker and Ollama as the observatory sees them, plus how much memory is left for new work.

Read-only and best-effort, like every probe. `fit` sizes a new lease to what Ollama and existing leases
are not using, so workflows adapt to Ollama instead of evicting it; it reads the machine directly and
never needs the observatory daemon.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.request

OLLAMA = "http://127.0.0.1:11434"
MARGIN_MIB = 1024


def discover() -> dict:
    if not shutil.which("docker"):
        return {}
    try:
        out = subprocess.run(["docker", "gpu", "discover"], capture_output=True, text=True, timeout=8).stdout
        return json.loads(out or "{}")
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}


def ollama_models() -> list[dict]:
    try:
        with urllib.request.urlopen(OLLAMA + "/api/ps", timeout=3) as response:
            models = json.load(response).get("models", [])
    except (OSError, ValueError):
        return []
    return [{"name": m.get("name"), "mib": round((m.get("size_vram") or 0) / 2**20),
             "gpus": m.get("ollama_unify_gpu_uuids") or [m.get("ollama_unify_gpu_uuid")],
             "lane": m.get("ollama_unify_lane"), "context": m.get("context_length"), "expires": m.get("expires_at")}
            for m in models]


def summary(state: dict) -> dict:
    """Broker-wide signals worth showing: handoffs, queues, quarantine, holds, health."""
    return {"handoffs": state.get("lease_handoff_requests") or [], "resume_queue": state.get("lease_resume_queue") or [],
            "quarantine": state.get("unregistered_gpu_quarantine") or [],
            "hold": bool((state.get("inference_hold") or {}).get("active")),
            "blocked": bool((state.get("gpu_health") or {}).get("admission_blocked")),
            "available": state.get("available", bool(state))}


def available_mib(gpu: dict) -> int:
    """Memory a new lease can take without touching Ollama models or other leases."""
    leases = gpu.get("leases", [])
    if any(lease.get("state") == "revoking" or
           (lease.get("exclusive") and lease.get("state") in ("pending", "active")) for lease in leases):
        return 0
    leased = sum(lease.get("mib") or 0 for lease in leases)
    taken = max(gpu.get("used_mib") or 0, leased + sum(m["mib"] for m in gpu.get("ollama", [])))
    return max(0, int((gpu.get("total_mib") or 0) - taken - MARGIN_MIB))


def annotate(gpus: list[dict], state: dict, models: list[dict]) -> None:
    free = {g.get("uuid"): g.get("free_mib") for g in state.get("gpus", [])}
    for gpu in gpus:
        gpu["ollama"] = [m for m in models if gpu["uuid"] in m["gpus"]]
        ollama_pids = [p for p in gpu["processes"] if "llama-server" in p["command"] or "ollama" in p["command"]]
        for process in ollama_pids:
            process["ollama"] = True
        gpu["broker_free_mib"] = free.get(gpu["uuid"])
        gpu["available_mib"] = available_mib(gpu)


class Events:
    """Turns successive samples into a short log: Ollama loads and unloads, leases taken and released."""

    def __init__(self, keep: int = 80):
        self.keep, self.items, self.last = keep, [], None

    def update(self, gpus: list[dict], broker: dict) -> list[dict]:
        now = {g["index"]: ({m["name"]: m["mib"] for m in g.get("ollama", [])},
                            {l["owner"]: l.get("mib") for l in g["leases"]}) for g in gpus}
        if self.last is not None:
            for index, (models, leases) in now.items():
                old_models, old_leases = self.last.get(index, ({}, {}))
                for name in models.keys() - old_models.keys():
                    self._add(f"GPU {index}: Ollama loaded {name} ({models[name]} MiB)", "ollama")
                for name in old_models.keys() - models.keys():
                    self._add(f"GPU {index}: Ollama unloaded {name}", "ollama")
                for owner in leases.keys() - old_leases.keys():
                    self._add(f"GPU {index}: lease {owner} took {leases[owner]} MiB", "lease")
                for owner in old_leases.keys() - leases.keys():
                    self._add(f"GPU {index}: lease {owner} released", "lease")
        for request in broker.get("handoffs", []):
            self._add(f"handoff requested: {json.dumps(request)[:160]}", "warning", once=True)
        if broker.get("quarantine"):
            self._add(f"broker quarantine: {json.dumps(broker['quarantine'])[:160]}", "warning", once=True)
        self.last = now
        return list(self.items)

    def _add(self, text: str, tone: str, once: bool = False) -> None:
        if once and any(item["text"] == text for item in self.items[-10:]):
            return
        self.items.append({"time": time.time(), "text": text, "tone": tone})
        del self.items[:-self.keep]


def fit(want: int, floor: int, choices: list[str] | None = None) -> dict | None:
    """The GPU (by index or uuid, from choices) with the most memory Ollama and leases leave free.

    Returns {"index", "uuid", "mib"} with mib = min(want, available), or None if nothing reaches floor.
    """
    from training_suite.observatory.resources import gpus as probe

    state = discover()
    rows = probe(state)
    annotate(rows, state, ollama_models())
    picks = [g for g in rows if not choices or str(g["index"]) in choices or g["uuid"] in choices]
    best = max(picks, key=lambda g: g["available_mib"], default=None)
    if not best or best["available_mib"] < floor:
        return None
    return {"index": best["index"], "uuid": best["uuid"], "mib": min(want, best["available_mib"]),
            "available_mib": best["available_mib"]}
