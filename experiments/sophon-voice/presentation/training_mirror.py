"""Read the local Observatory and publish the Phosphor curriculum to preview visitors."""

import asyncio
import re
from time import monotonic

from aiohttp import ClientError, ClientSession, ClientTimeout, web

from training_suite.observatory.paths import base_url
from training_suite.observatory.dashboard import dashboard_view


CURRICULA = {"phosphor-voice", "phosphor-prism-computer-use", "phosphor-harness-capabilities"}
WORKFLOW_FIELDS = ("id", "title", "kind", "curriculum", "stage", "status", "unit", "message", "via", "started",
                   "updated", "done", "total", "passed", "failed", "history", "metrics", "rate_since",
                   "eta_seconds", "eta_samples", "eta_early", "per_minute")
LOCAL_PATH = re.compile(r"(?<!\w)/(?:eval|work|home|tmp|var|run|usr|etc|opt|srv|mnt|dev|lib)(?:/[^\s\"'<>]+)+")
CREDENTIAL = re.compile(r"\b(?:hf_[A-Za-z0-9]{16,}|sk-[\w-]{16,}|gh[pousr]_[\w]{24,})\b|"
                        r"(?i:(?<=bearer )[\w.-]{16,}|\b(?:password|token|api[_ -]?key)\s*[=:]\s*\S+)|"
                        r"/preview(?:\?[^\s#]*)?#[\w-]{32,}|(?<=#preview-key=)[\w-]{32,}")


def safe_text(value):
    return LOCAL_PATH.sub("[local path]", CREDENTIAL.sub("[redacted]", value))


def fields(source, names):
    return {name: safe_text(source[name]) if isinstance(source[name], str) else source[name]
            for name in names if name in source}


def shared_state(snapshot):
    curricula = []
    workflow_ids = set()
    for incoming in snapshot["curricula"]:
        if incoming["id"] not in CURRICULA:
            continue
        curriculum = fields(incoming, ("id", "title", "goal", "revision", "idle_since", "measured_seconds", "planned_seconds",
                                       "remaining_seconds", "remaining_complete", "running"))
        curriculum["targets"] = [fields(target, ("name", "target", "current")) for target in incoming.get("targets", [])]
        curriculum["stages"] = [fields(stage, ("id", "title", "note", "status", "workflows", "started", "finished",
                                               "estimate_minutes", "eta_partial", "eta_seconds", "actual_seconds",
                                               "eta_kind", "over_estimate", "left_seconds", "estimated_workflow"))
                                for stage in incoming["stages"]]
        workflow_ids.update(incoming.get("running", []))
        workflow_ids.update(w for stage in curriculum["stages"] for w in stage.get("workflows", []))
        curricula.append(curriculum)

    workflows = {}
    claims = set()
    for key, incoming in snapshot["workflows"].items():
        if incoming.get("curriculum") not in CURRICULA and key not in workflow_ids:
            continue
        workflow = fields(incoming, WORKFLOW_FIELDS)
        workflow["log"] = [[when, safe_text(message)] for when, message in incoming.get("log", [])]
        workflow["resources"] = [claim for claim in incoming.get("resources", []) if claim.startswith(("gpu:", "port:", "lease:"))]
        workflows[key] = workflow
        claims.update(workflow["resources"])

    original = snapshot["resources"]
    gpus = []
    for incoming in original.get("gpus", []):
        claimed = f"gpu:{incoming['index']}" in claims or f"gpu:{incoming['uuid']}" in claims
        if not claimed and not any(f"lease:{lease['owner']}" in claims for lease in incoming["leases"]):
            continue
        gpu = fields(incoming, ("index", "uuid", "name", "total_mib", "used_mib", "available_mib", "util", "temp", "power", "history"))
        gpu["leases"] = [fields(lease, ("owner", "mib", "state", "horizon", "release", "why")) if f"lease:{lease['owner']}" in claims
                         else {"owner": "Other workloads", "mib": lease["mib"]} for lease in incoming["leases"]]
        gpu["ollama"] = [fields(lane, ("mib",)) for lane in incoming.get("ollama", [])]
        gpu["processes"] = []
        gpus.append(gpu)

    incoming_broker = original.get("broker", {})
    broker = fields(incoming_broker, ("available", "blocked"))
    broker["hold"] = bool(incoming_broker.get("hold"))
    for flag in ("handoffs", "quarantine", "resume_queue"):
        broker[flag] = [None] * len(incoming_broker.get(flag) or [])
    leases = [claim.removeprefix("lease:") for claim in claims if claim.startswith("lease:")]
    events = [fields(event, ("time", "tone", "text")) for event in original.get("events", [])
              if any(f"lease {owner} " in event["text"] for owner in leases)]
    resources = {"time": original.get("time", 0),
                 "host": fields(original.get("host", {}), ("cpus", "load", "mem_total_mib", "mem_used_mib")),
                 "gpus": gpus, "broker": broker, "events": events,
                 "ports": [{"port": port["port"], "address": "Local service"} for port in original.get("ports", [])
                           if f"port:{port['port']}" in claims]}
    return {"version": snapshot["version"], "time": snapshot["time"], "curricula": curricula,
            "workflows": workflows, "resources": resources, "sources": []}


class TrainingMirror:
    def __init__(self):
        self.lock = asyncio.Lock()
        self.data = None
        self.updated = 0.

    async def state(self, request):
        async with self.lock:
            if self.data is None or monotonic() - self.updated >= 1:
                try:
                    async with ClientSession(timeout=ClientTimeout(total=3)) as client:
                        async with client.get(base_url() + "/api/state", allow_redirects=False) as response:
                            response.raise_for_status()
                            self.data = shared_state(await response.json())
                    self.updated = monotonic()
                except (ClientError, TimeoutError, ValueError, KeyError, TypeError):
                    raise web.HTTPServiceUnavailable(text="The local Observatory is unavailable") from None
        data = dashboard_view(self.data, request.query) if request.query.get("view") == "dashboard" else self.data
        response = web.json_response(data, headers={"Cache-Control": "private, no-store"})
        response.enable_compression()
        return response
