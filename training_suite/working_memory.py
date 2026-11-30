"""Task-local evidence with a read-only native chat tool."""

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from itertools import islice
import json
import math
from threading import Lock
from time import monotonic, perf_counter


MAX_EDGES = 128
MAX_STEPS = 12
MAX_IDENTIFIER = 96
TOOL_NAME = "lookup_working_memory"
TOOL = {"type": "function", "function": {
    "name": TOOL_NAME,
    "description": "Follow an ordered sequence of relations over the current task's verified evidence. "
                   "Returns the endpoint and supporting edges, a missing step, or ambiguity.",
    "parameters": {"type": "object", "additionalProperties": False, "required": ["start", "relations"],
                   "properties": {"start": {"type": "string", "description": "Starting entity identifier"},
                                  "relations": {"type": "array", "items": {"type": "string"},
                                                "minItems": 1, "maxItems": MAX_STEPS,
                                                "description": "Ordered relation identifiers, one per step"}}},
}}


def _identifier(value, limit=MAX_IDENTIFIER):
    return isinstance(value, str) and 0 < len(value) <= limit and value == value.strip() and value.isprintable()


@dataclass(frozen=True)
class Edge:
    id: str
    source: str
    relation: str
    target: str
    source_ref: str

    def __post_init__(self):
        if any(not _identifier(value) for value in (self.id, self.source, self.relation, self.target)):
            raise ValueError("invalid edge identifier")
        if not _identifier(self.source_ref, limit=256):
            raise ValueError("an edge requires a source reference")


class StaleRevision(ValueError):
    """The host attempted to replace a superseded snapshot."""


class TaskClosed(ValueError):
    """The task is closed or expired."""


class TaskMemory:
    def __init__(self, ttl_seconds=900, *, clock=monotonic):
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("task lifetime must be positive and finite")
        self._clock = clock
        self._deadline = clock() + ttl_seconds
        self._lock = Lock()
        self._revision = 0
        self._edges = ()
        self._closed = False

    def _open(self):
        if not self._closed and self._clock() >= self._deadline:
            self._closed = True
            self._edges = ()
        return not self._closed

    def close(self):
        with self._lock:
            self._closed = True
            self._edges = ()

    def current_revision(self):
        with self._lock:
            return self._revision if self._open() else None

    def is_current(self, revision):
        return type(revision) is int and self.current_revision() == revision

    def replace(self, edges, *, expected_revision):
        """Replace this task's verified evidence with compare-and-swap semantics."""
        snapshot = tuple(islice(edges, MAX_EDGES + 1))
        if len(snapshot) > MAX_EDGES or any(not isinstance(edge, Edge) for edge in snapshot):
            raise ValueError(f"snapshot requires at most {MAX_EDGES} verified edges")
        if len({edge.id for edge in snapshot}) != len(snapshot):
            raise ValueError("duplicate evidence ID")
        if len({(edge.source, edge.relation, edge.target) for edge in snapshot}) != len(snapshot):
            raise ValueError("duplicate relation")
        with self._lock:
            if not self._open():
                raise TaskClosed("working memory is closed")
            if type(expected_revision) is not int or self._revision != expected_revision:
                raise StaleRevision("working memory revision has changed")
            self._edges = snapshot
            self._revision += 1
            return self._revision

    def lookup(self, start, relations):
        if (not _identifier(start) or not isinstance(relations, list) or not 1 <= len(relations) <= MAX_STEPS
                or any(not _identifier(relation) for relation in relations)):
            return {"status": "invalid_request"}
        with self._lock:
            if not self._open():
                return {"status": "closed"}
            revision, edges = self._revision, self._edges
        links = defaultdict(list)
        for edge in edges:
            links[edge.source, edge.relation].append(edge)
        paths = {start: [()]}
        for step, relation in enumerate(relations, 1):
            next_paths = defaultdict(list)
            for entity, prefixes in paths.items():
                for edge in links[entity, relation]:
                    for prefix in prefixes:
                        if len(next_paths[edge.target]) < 2:
                            next_paths[edge.target].append((*prefix, edge))
            if not next_paths:
                return {"status": "missing", "revision": revision, "blocked_step": step, "relation": relation}
            paths = next_paths
        candidates = list(islice((path for group in paths.values() for path in group), 2))
        if len(candidates) > 1:
            return {"status": "ambiguous", "revision": revision}
        path = candidates[0]
        return {"status": "found", "revision": revision, "endpoint": path[-1].target,
                "path": [asdict(edge) for edge in path]}

    def call(self, name, arguments):
        """Dispatch one model tool call in this task's scope."""
        if name != TOOL_NAME or not isinstance(arguments, dict) or arguments.keys() != {"start", "relations"}:
            return {"status": "invalid_request"}
        return self.lookup(arguments["start"], arguments["relations"])


@dataclass(frozen=True)
class ChatTurn:
    status: str
    reply: dict | None
    messages: tuple[dict, ...]
    lookups: tuple[dict, ...]
    requests: tuple[dict, ...]
    _memory: TaskMemory | None = field(repr=False, compare=False)

    def current_evidence(self):
        revision = self._memory.current_revision() if self._memory is not None else None
        if revision is None:
            return ()
        return tuple(entry["result"] for entry in self.lookups
                     if entry["result"].get("revision") == revision)


def complete_turn(complete, history, memory=None):
    """Wrap ordinary chat, returning only a final turn with current evidence.

    `complete(messages, tools)` returns content, calls, HTTP status and error.
    The caller appends returned messages to its history only on completion.
    """
    added = []
    requests = []
    lookups = []
    prefix = list(history)
    tools = [TOOL] if memory is not None else []
    status = "tool_protocol_error"
    for attempt in range(3):
        reply = complete(prefix + added, tools)
        requests.append(reply)
        if reply["http"] != 200 or reply["error"]:
            status = "model_error"
            break
        calls = reply["calls"] or []
        message = {"role": "assistant", "content": reply["content"]}
        if not calls:
            if lookups and {entry["result"]["revision"] for entry in lookups} != {memory.current_revision()}:
                status = "stale"
                break
            if not reply["content"].strip():
                status = "empty_reply"
                break
            return ChatTurn("complete", reply, (*added, message), tuple(lookups), tuple(requests), memory)
        if memory is None or len(calls) != 1 or attempt == 2:
            break
        call = calls[0]
        function = call.get("function", {})
        name, arguments = function.get("name"), function.get("arguments")
        started = perf_counter()
        result = memory.call(name, arguments)
        lookups.append({"name": name, "arguments": arguments, "result": result,
                        "graph_ms": (perf_counter() - started) * 1000})
        if "revision" not in result:
            status = result["status"]
            break
        added.extend([{**message, "tool_calls": calls},
                      {"role": "tool", "tool_name": TOOL_NAME, "tool_call_id": call.get("id", ""),
                       "content": json.dumps(result)}])
    return ChatTurn(status, None, (), tuple(lookups), tuple(requests), memory)
