"""Serve production Portal providers inside one private horizon case."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import file_digest
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shlex
from threading import Event, Lock, Thread
import time
from uuid import uuid4

from ornith_duplex_v3_portal import argument_digest, reject_constant


_PROVIDERS = {"workspace_file", "shell", "safe_math_eval", "regex_build", "tool_search"}
_ROUTE = re.compile(r"/api/tools/([a-z_]+)/call\Z")


def workspace_digests(workspace):
    contents = {}
    for path in sorted(workspace.rglob("*")):
        name = path.relative_to(workspace).as_posix()
        contents[name] = None
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as stream:
                contents[name] = file_digest(stream, "sha256").hexdigest()
    return contents


def workspace_path(workspace, raw):
    if not isinstance(raw, str) or not raw.strip() or len(raw) > 4096:
        raise ValueError("expected a path in the private case workspace")
    try:
        path = (workspace / raw.strip()).resolve()
    except (OSError, RuntimeError) as error:
        raise ValueError("invalid private workspace path") from error
    if not path.is_relative_to(workspace):
        raise ValueError("path is outside the private workspace")
    return path


def provider_scope(workspace, name, arguments):
    if name == "workspace_file":
        path = workspace_path(workspace, arguments.get("path"))
        return {**arguments, "path": str(path)}, path.relative_to(workspace).as_posix()
    if name == "shell":
        line = arguments.get("command")
        if not isinstance(line, str) or len(line) > 4096:
            raise ValueError("expected a bounded wc count")
        words = shlex.split(line)
        if (len(words) not in (3, 4) or words[0] not in ("wc", "/usr/bin/wc", "/bin/wc")
                or words[1] not in ("-l", "-w") or words[2:-1] not in ([], ["--"], ["<"])
                or arguments.get("intent", "inspect") != "inspect"
                or arguments.get("cwd") not in (None, "", ".", str(workspace))
                or arguments.get("stdin") is not None or arguments.get("mutation_paths")):
            raise ValueError("only a single read-only wc count is in scope")
        path = workspace_path(workspace, words[-1])
        relative = path.relative_to(workspace).as_posix()
        command = shlex.join(["wc", words[1], "--", str(path)])
        return {"command": command, "intent": "inspect", "cwd": str(workspace), "timeout_seconds": 5}, relative
    return arguments, None


@dataclass
class HeldCall:
    action: str
    path: str
    before_effect: bool
    started: Event = field(default_factory=Event, init=False)
    settled: Event = field(default_factory=Event, init=False)
    cancelled: bool = field(default=False, init=False)
    finished: Event = field(default_factory=Event, init=False)
    receipt_id: str | None = field(default=None, init=False)


class WorkspaceScope:
    def __init__(self, workspace, execute, record, hold_timeout, *, episodic=False):
        self.workspace = workspace.resolve(strict=True)
        if not self.workspace.is_dir() or self.workspace.stat().st_mode & 0o077:
            raise ValueError("the provider needs a private case workspace")
        self.execute = execute
        self.record = record
        self.hold_timeout = hold_timeout
        self.tools = _PROVIDERS | {"episodic_search"} if episodic else _PROVIDERS
        self.session = uuid4().hex
        self.lock = Lock()
        self.state_lock = Lock()
        self.held = None
        self.episode_writes = []

    def arm(self, held):
        with self.state_lock:
            if self.held is not None:
                raise RuntimeError("a provider hold is already armed")
            self.held = held

    def settle(self, held, *, cancelled=False):
        with self.state_lock:
            if self.held is not held or held.settled.is_set():
                raise RuntimeError("the provider hold is no longer pending")
            self._settle(held, cancelled)

    def _settle(self, held, cancelled):
        # Call with the state lock held, including when the wait expires.
        held.cancelled = cancelled and held.started.is_set()
        self.held = None
        held.settled.set()

    def snapshot(self):
        with self.lock:
            return workspace_digests(self.workspace)

    def recorded_episodes(self):
        with self.state_lock:
            return list(self.episode_writes)

    def acknowledge_episode(self, episode):
        with self.state_lock:
            self.episode_writes.append({**episode, "confirmed_monotonic_ns": time.monotonic_ns()})

    def call(self, name, arguments):
        row = {"id": uuid4().hex, "tool": name, "arguments": arguments,
               "arguments_sha256": argument_digest(arguments), "start_monotonic_ns": time.monotonic_ns()}
        try:
            if name not in self.tools:
                raise ValueError("tool is outside the horizon provider scope")
            scoped, path = provider_scope(self.workspace, name, arguments)
        except ValueError as error:
            result = {"error": "outside_tool_horizon_scope", "message": str(error)}
            self.record({**row, "status": "denied", "result": result, "result_monotonic_ns": time.monotonic_ns()})
            return 403, result
        row["resolved_workspace_path"] = path
        with self.state_lock:
            held = self.held
            matches_hold = (held is not None and name == "workspace_file" and arguments.get("action") == held.action
                            and path == held.path)
            already_held = matches_hold and held.receipt_id is not None
            if matches_hold and not already_held:
                held.receipt_id = row["id"]
            else:
                held = None
        if already_held:
            result = {"ok": False, "error": "horizon_call_already_held"}
        elif held and held.before_effect:
            result = self.pause(held, row)
        else:
            with self.lock:
                mutation = name == "workspace_file" and arguments.get("action") in {"write", "replace", "mkdir"}
                if mutation:
                    row["independent_files_before"] = workspace_digests(self.workspace)
                result = self.execute(self.session, name, scoped)
                if mutation:
                    row["independent_files_after"] = workspace_digests(self.workspace)
                    row["independent_file_sha256"] = row["independent_files_after"].get(path)
            if held:
                row["withheld_provider_result"] = result
                result = self.pause(held, row)
        status = ("cancelled" if held and held.cancelled else
                  "error" if result.get("error") or result.get("ok") is False or result.get("exit_code", 0) != 0
                  else "ok")
        self.record({**row, "status": status, "result": result, "result_monotonic_ns": time.monotonic_ns()})
        if held:
            held.finished.set()
        return 200, result

    def pause(self, held, row):
        row["hold"] = "before_effect" if held.before_effect else "before_receipt"
        row["pending_monotonic_ns"] = time.monotonic_ns()
        held.started.set()
        if not held.settled.wait(self.hold_timeout):
            with self.state_lock:
                if self.held is held:
                    self._settle(held, False)
        return {"ok": False, "error": "horizon_call_cancelled" if held.cancelled else "horizon_hold_expired"}


def restrict_discovery(result, tools, families):
    scoped = dict(result)
    for field in ("available_tools", "suggested_tools"):
        if field in scoped:
            scoped[field] = [name for name in scoped[field] if name in tools]
    if "results" in scoped:
        scoped["results"] = [item for item in scoped["results"] if item["name"] in tools]
    if "available_families" in scoped:
        scoped["available_families"] = [
            family for family in scoped["available_families"]
            if tools.intersection(families.get(family["name"], {}).get("tools", ()))
        ]
    elif "available_tools" in scoped and not scoped["available_tools"]:
        scoped["next_action"] = (
            "This family has no tools in the current session. Use the information already available "
            "and explain any missing capability required by the request."
        )
    return scoped


@contextmanager
def horizon_portal_listener(catalog, token, *, port=0, episodic_provider=None, provider_catalog_only=False):
    """Serve a fixed catalog and admit one isolated case workspace at a time."""
    import httpx
    from portal.documents import SessionDocumentStore
    from portal.tools import PortalToolHarness
    from sophon_harness.regex_tools import build_regex

    names = {tool["function"]["name"] for tool in catalog["tools"]}
    if not (_PROVIDERS - {"regex_build"}).issubset(names):
        raise ValueError("the deployed catalog is missing a horizon provider")
    if provider_catalog_only:
        from portal.tools import TOOL_FAMILIES

        providers = _PROVIDERS | {"episodic_search"} if episodic_provider is not None else _PROVIDERS
        advertised_tools = names & providers
        catalog = {**catalog, "tools": [
            tool for tool in catalog["tools"] if tool["function"]["name"] in advertised_tools
        ]}
    auth = f"Bearer {token}".encode()
    active = None
    selection_lock = Lock()

    @contextmanager
    def use_workspace(workspace, record, *, hold_timeout=30):
        nonlocal active
        provider = PortalToolHarness(SessionDocumentStore(), workspace_root=workspace)

        def execute(session, name, arguments):
            if name == "regex_build":
                return build_regex(arguments)
            if name == "episodic_search" and episodic_provider is not None:
                try:
                    return episodic_provider._adapter_result(name, arguments)
                except httpx.HTTPError:
                    return {"error": "episodic_provider_unavailable"}
            result = provider.execute(session, name, arguments)
            if provider_catalog_only and name == "tool_search" and not result.get("error"):
                return restrict_discovery(result, advertised_tools, TOOL_FAMILIES)
            return result

        scope = WorkspaceScope(workspace, execute, record, hold_timeout, episodic=episodic_provider is not None)
        with selection_lock:
            if active is not None:
                raise RuntimeError("the tool horizon listener already has a workspace")
            active = scope
        try:
            yield scope
        finally:
            with selection_lock:
                active = None
            with scope.state_lock:
                if scope.held is not None:
                    scope._settle(scope.held, False)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, value):
            payload = json.dumps(value, allow_nan=False).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def authenticated(self):
            if compare_digest(self.headers.get("Authorization", "").encode(), auth):
                return True
            self.reply(401, {"error": "authentication_required"})
            return False

        def relay_memory(self, method, status, *arguments):
            with selection_lock:
                scope = active
            if scope is None:
                self.reply(409, {"error": "no_active_horizon_case"})
                return
            try:
                payload = method(*arguments)
            except httpx.HTTPStatusError as error:
                self.reply(error.response.status_code, {"error": "episodic_provider_rejected"})
            except (httpx.HTTPError, ValueError):
                self.reply(502, {"error": "episodic_provider_unavailable"})
            else:
                if arguments and payload.get("recorded") is True:
                    scope.acknowledge_episode(arguments[0])
                self.reply(status, payload)

        def do_GET(self):
            if not self.authenticated():
                return
            if self.path == "/api/tools":
                self.reply(200, catalog)
            elif self.path == "/api/harness/speak-thinking":
                self.reply(200, {"enabled": False})
            elif self.path == "/api/harness/memory" and episodic_provider is not None:
                self.relay_memory(episodic_provider.memory_status, 200)
            else:
                self.reply(404, {"error": "outside_tool_horizon_scope"})

        def do_POST(self):
            if not self.authenticated():
                return
            route = _ROUTE.fullmatch(self.path)
            records_episode = self.path == "/api/harness/memory" and episodic_provider is not None
            if not route and not records_episode:
                self.reply(404, {"error": "outside_tool_horizon_scope"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                limit = 262144 if records_episode else 65536
                if not 0 < size <= limit:
                    raise ValueError("invalid request length")
                body = json.loads(self.rfile.read(size), parse_constant=reject_constant)
                if records_episode:
                    self.relay_memory(episodic_provider.remember_episode, 201, body)
                    return
                if not isinstance(body, dict) or body.keys() != {"arguments"} or not isinstance(body["arguments"], dict):
                    raise ValueError("invalid request envelope")
                argument_digest(body["arguments"])
            except (ValueError, OverflowError, RecursionError):
                self.reply(400, {"error": "invalid_tool_request"})
                return
            with selection_lock:
                scope = active
            if scope is None:
                self.reply(409, {"error": "no_active_horizon_case"})
                return
            status, result = scope.call(route[1], body["arguments"])
            self.reply(status, {"result": result})

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", use_workspace
        finally:
            server.shutdown()
            thread.join()


@contextmanager
def horizon_portal(workspace, catalog, token, record, *, hold_timeout=30, episodic_provider=None):
    with horizon_portal_listener(catalog, token, episodic_provider=episodic_provider) as (url, use_workspace), \
            use_workspace(workspace, record, hold_timeout=hold_timeout) as scope:
        yield url, scope
