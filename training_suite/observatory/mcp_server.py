"""MCP server (stdio, JSON-RPC 2.0) exposing the observatory to agents. Registered in the repo's .mcp.json.

Starting the server launches the daemon and opens the window on this machine's display, so a user here always
sees what agents in the repo are running. Every tool talks to the daemon over HTTP and never touches workflows.
"""

from __future__ import annotations

import json
import sys

from training_suite.observatory import client
from training_suite.observatory.summary import summary

PROTOCOL = "2025-06-18"
REPORT_FIELDS = {
    "workflow": {"type": "string", "description": "stable id, e.g. teacher-demos-r1 or fit-adapter-r1"},
    "title": {"type": "string"}, "kind": {"type": "string", "description": "train, eval, collect, build, serve or other"},
    "curriculum": {"type": "string"}, "stage": {"type": "string", "description": "curriculum stage id"},
    "status": {"type": "string", "enum": ["pending", "waiting", "running", "paused", "done", "failed", "skipped"]},
    "done": {"type": "number"}, "total": {"type": "number"}, "increment": {"type": "number"},
    "unit": {"type": "string", "description": "what done counts: steps, episodes, cases"},
    "passed": {"type": "number"}, "failed": {"type": "number"}, "message": {"type": "string"},
    "metrics": {"type": "object", "description": "numeric series, e.g. {\"loss\": 0.41}"},
    "resources": {"type": "array", "items": {"type": "string"},
                  "description": "what it holds: gpu:0, port:19895, lease:<owner>, path:/dir"},
    "pid": {"type": "number"}, "command": {"type": "string"},
}
TOOLS = [
    ("observe_launch", "Start the observatory daemon and open its window on this machine (idempotent). Call at the "
     "start of any work in this repo.", {"window": {"type": "boolean"}}, []),
    ("observe_state", "Curricula, stages, workflows with progress and ETAs, and GPU use, as text.",
     {"json": {"type": "boolean", "description": "full JSON instead of text"}}, []),
    ("observe_report", "Push the state of a workflow you run or watch (merged into what is known).",
     REPORT_FIELDS, ["workflow"]),
    ("observe_attach", "Watch a running workflow from outside without restarting it: tail a JSONL or regex log, "
     "count files, or follow a process. Spec fields: workflow, type (jsonl|regex|glob|process), path, pattern, "
     "require, pass_field, total, process, on_exit, title, kind, curriculum, stage, unit, resources.",
     {"spec": {"type": "object"}}, ["spec"]),
    ("observe_detach", "Stop watching an attached source.", {"id": {"type": "string"}}, ["id"]),
    ("observe_stage", "Set a curriculum stage's status, note, linked workflows or estimate.",
     {"curriculum": {"type": "string"}, "stage": {"type": "string"},
      "status": {"type": "string", "enum": ["pending", "waiting", "running", "done", "failed", "skipped"]},
      "note": {"type": "string"}, "workflows": {"type": "array", "items": {"type": "string"}},
      "estimate_minutes": {"type": "number"},
      "remaining_minutes": {"type": "number", "minimum": 0,
                            "description": "Revised stage estimate from now. Zero clears it."},
      "measured_remaining_seconds": {"type": "number", "minimum": 0,
                                     "description": "Part of the revised ETA measured from the current phase's live rate."},
      "remaining_workflow": {"type": "string", "description": "Apply the revision only while this workflow runs (or waits with a queue-inclusive estimate)."},
      "remaining_includes_wait": {"type": "boolean", "description": "True when the revised estimate covers both the queue from now and subsequent work; overlap other active stages."}},
     ["curriculum", "stage"]),
    ("observe_curriculum", "Define or replace a curriculum: id, title, goal, targets, stages "
     "[{id,title,status,workflows,estimate_minutes,note}], optional sources.",
     {"curriculum": {"type": "object"}}, ["curriculum"]),
    ("observe_forget", "Remove a finished or mistaken workflow from the view.", {"workflow": {"type": "string"}},
     ["workflow"]),
    ("observe_fit", "Size a GPU lease to the memory Ollama models and existing leases leave free (never evict Ollama). "
     "Returns {index, uuid, mib, available_mib} or an error when nothing reaches floor. Works without the daemon.",
     {"want": {"type": "integer"}, "floor": {"type": "integer"},
      "gpus": {"type": "array", "items": {"type": "string"}, "description": "indexes or uuids to choose from"}},
     ["want", "floor"]),
]


def call_tool(name: str, args: dict):
    if name == "observe_launch":
        return client.launch(window=args.get("window", True))
    if name == "observe_fit":
        from training_suite.observatory.broker import fit

        chosen = fit(int(args["want"]), int(args["floor"]), [str(g) for g in args.get("gpus") or []] or None)
        return chosen or {"error": f"no GPU has {args['floor']} MiB free of Ollama and leases"}
    client.ensure_running()
    if name == "observe_state":
        state = client.call("/api/state", timeout=10)
        return state if args.get("json") else summary(state)
    if name == "observe_report":
        return client.call("/api/report", {k: v for k, v in args.items() if v is not None})
    if name == "observe_attach":
        return client.call("/api/attach", args["spec"])
    if name == "observe_detach":
        return client.call("/api/detach", {"id": args["id"]})
    if name == "observe_stage":
        return client.call("/api/stage", args)
    if name == "observe_curriculum":
        return client.call("/api/curriculum", args["curriculum"])
    if name == "observe_forget":
        return client.call("/api/forget", {"workflow": args["workflow"]})
    raise KeyError(name)


def respond(message: dict) -> dict | None:
    method, ident = message.get("method"), message.get("id")
    if ident is None:
        return None  # notifications need no answer
    if method == "initialize":
        client.launch(window=True)
        result = {"protocolVersion": message.get("params", {}).get("protocolVersion", PROTOCOL),
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "fine-tuning-observatory", "version": "1.0.0"},
                  "instructions": "Report every training, eval, collection or long workflow you start here with "
                                  "observe_report, or observe_attach its log if it is already running."}
    elif method == "tools/list":
        result = {"tools": [{"name": n, "description": d,
                             "inputSchema": {"type": "object", "properties": p, "required": r}}
                            for n, d, p, r in TOOLS]}
    elif method == "tools/call":
        params = message.get("params", {})
        try:
            value = call_tool(params.get("name"), params.get("arguments") or {})
            text = value if isinstance(value, str) else json.dumps(value)
            result = {"content": [{"type": "text", "text": text}], "isError": isinstance(value, dict) and "error" in value}
        except (KeyError, TypeError, ValueError) as error:
            result = {"content": [{"type": "text", "text": f"error: {error}"}], "isError": True}
    elif method == "ping":
        result = {}
    else:
        return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": f"unknown method {method}"}}
    return {"jsonrpc": "2.0", "id": ident, "result": result}


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            answer = respond(json.loads(line))
        except ValueError:
            answer = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        if answer is not None:
            sys.stdout.write(json.dumps(answer) + "\n")
            sys.stdout.flush()
