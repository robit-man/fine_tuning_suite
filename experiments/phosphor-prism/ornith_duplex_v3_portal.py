"""Serve the pinned v3 simulations in the deployed Ornith tool API format."""

from contextlib import ExitStack, contextmanager
from hashlib import sha256
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import signal
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import time

from jsonschema import Draft202012Validator


FIXTURE_CALL_ID_HEADER = "X-Phosphor-Fixture-Call-Id-Sha256"
CALL_ID_DIGEST = re.compile(r"[0-9a-f]{64}")
UNIX_SOCKET_PATH_BYTES = 108


def argument_digest(arguments):
    return sha256(json.dumps(arguments, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@contextmanager
def benchmark_portal(source, discovery_tool, latency_profile, token, record, *, require_call_ids=False):
    from replay_prism_duplex_v3 import PROFILE_DELAY_S, ToolMockBindings, load_upstream

    _, definitions, mocks = load_upstream(source)
    if discovery_tool.get("function", {}).get("name") != "tool_search":
        raise ValueError("expected the deployed Portal tool discovery schema")
    discovery_validator = Draft202012Validator(discovery_tool["function"]["parameters"])
    bindings = ToolMockBindings(definitions, mocks)
    delay = PROFILE_DELAY_S[latency_profile]
    catalog = [discovery_tool, *[
        {"type": "function", "function": {key: value for key, value in tool.items() if key != "type"}}
        for tool in definitions
    ]]
    paths = {f"/api/tools/{name}/call": name for name in bindings.validators}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, value):
            payload = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def authenticated(self):
            if compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()):
                return True
            self.reply(401, {"error": "authentication_required"})
            return False

        def do_GET(self):
            if not self.authenticated():
                return
            if self.path == "/api/tools":
                self.reply(200, {"tools": catalog})
            elif self.path == "/api/harness/speak-thinking":
                self.reply(200, {"enabled": False})
            else:
                self.reply(404, {"error": "outside_v3_fixture"})

        def do_POST(self):
            if not self.authenticated():
                return
            started = time.monotonic_ns()
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65_536:
                    raise ValueError("invalid request length")
                body = json.loads(self.rfile.read(length), parse_constant=reject_constant)
                if not isinstance(body, dict) or body.keys() != {"arguments"} or not isinstance(body["arguments"], dict):
                    raise ValueError("invalid request envelope")
            except (ValueError, UnicodeError):
                self.reply(400, {"error": "invalid_tool_request"})
                return
            arguments = body["arguments"]
            name = paths.get(self.path)
            header_values = self.headers.get_all(FIXTURE_CALL_ID_HEADER, [])
            if (len(header_values) > 1 or header_values and not CALL_ID_DIGEST.fullmatch(header_values[0])
                    or require_call_ids and name is not None and not header_values):
                self.reply(400, {"error": "invalid_native_fixture_call_id"})
                return
            if self.path == "/api/tools/tool_search/call":
                result = {"allowlisted_only": True, "available_tools": list(bindings.validators)
                          if arguments == {"family": "mcp"} else []}
                name, schema_valid = "tool_search", discovery_validator.is_valid(arguments)
            elif name is not None:
                schema_valid = bindings.validators[name].is_valid(arguments)
                time.sleep(delay)
                result = bindings.mock_output({"function": name, "args": arguments, "schema_valid": schema_valid})
            else:
                self.reply(404, {"error": "outside_v3_fixture"})
                return
            call_identity = {"native_call_id_sha256": header_values[0]} if header_values else {}
            record({"function": name, "args": arguments, "arguments_sha256": argument_digest(arguments),
                    "schema_valid": schema_valid, "mock_result": result,
                    "start_monotonic_ns": started, "result_monotonic_ns": time.monotonic_ns(), **call_identity})
            routed_result = {**result, "error": "v3_fixture_error"} if result.get("status") == "error" else result
            self.reply(200, {"result": routed_result})

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def reject_constant(value):
    raise ValueError(f"non-JSON value: {value}")


def link_native_results(events, portal_rows, benchmark_tools, start_ns, *, require_call_ids=False):
    """Link each accepted fixture receipt to a unique committed native decision and tool dispatch."""
    commits, proposals, dispatches, results, fences = {}, {}, {}, {}, {}
    duplicates = set()
    for event in events:
        kind = event["event"]
        generation = event.get("generation")
        stamp = 1_000 * event["monotonic_us"]
        if kind == "turn_committed":
            commits[generation] = stamp
        elif kind == "barge_in":
            fences.setdefault(generation, stamp)
        elif kind == "voice_native_decision" and event.get("committed") and event.get("tool_choice") == "auto":
            for call in event.get("calls", []):
                proposals[(generation, call["id_sha256"])] = stamp, call["name"]
        elif kind == "tool_call":
            for call in event.get("calls", []):
                key = generation, call["id_sha256"]
                if key in dispatches:
                    duplicates.add(key)
                dispatches[key] = stamp, call
        elif kind == "tool_result":
            key = generation, event["id_sha256"]
            if key in results:
                duplicates.add(key)
            results[key] = stamp, event

    scoreable = []
    used = set()
    unlinked = []
    for key, (dispatch_ns, call) in dispatches.items():
        generation, fingerprint = key
        if call["name"] not in benchmark_tools:
            continue
        decision_ns, proposed_name = proposals.get(key, (-1, None))
        end_ns, event = results.get(key, (-1, {}))
        if (key in duplicates or proposed_name != call["name"] or event.get("name") != call["name"]
                or not commits.get(generation, dispatch_ns) < decision_ns <= dispatch_ns < end_ns
                or generation in fences and fences[generation] <= end_ns):
            unlinked.append({"generation": generation, "id_sha256": fingerprint, "name": call["name"],
                             "reason": "incomplete_committed_native_chain"})
            continue
        compatible = [index for index, row in enumerate(portal_rows) if index not in used
                      and row["function"] == call["name"]
                      and row.get("native_call_id_sha256", None if require_call_ids else fingerprint) == fingerprint
                      and commits[generation] < row["start_monotonic_ns"] <= row["result_monotonic_ns"] <= end_ns
                      and ("arguments_sha256" not in call or row["arguments_sha256"] == call["arguments_sha256"])]
        if len(compatible) != 1 or event.get("status") not in {"ok", "error"}:
            unlinked.append({"generation": generation, "id_sha256": fingerprint, "name": call["name"],
                             "reason": "missing_or_ambiguous_fixture_receipt"})
            continue
        index, = compatible
        used.add(index)
        row = portal_rows[index]
        scoreable.append({
            "call_id": f"{generation}:{fingerprint}", "function": row["function"], "args": row["args"],
            "result": row["mock_result"], "schema_valid": row["schema_valid"], "status": "result_delivered",
            "observed_s": (row["start_monotonic_ns"] - start_ns) / 1e9,
            "result_sent_s": (row["result_monotonic_ns"] - start_ns) / 1e9,
            "native_call_log_received_s": (dispatch_ns - start_ns) / 1e9,
            "native_result_log_received_s": (end_ns - start_ns) / 1e9,
        })
    return {
        "calls": scoreable, "unlinked_native_calls": unlinked,
        "undispatched_native_proposals": [{"generation": key[0], "id_sha256": key[1], "name": name}
                                          for key, (_, name) in proposals.items()
                                          if key not in dispatches and name in benchmark_tools],
        "discovery_requests": sum(row["function"] == "tool_search" for row in portal_rows),
        "unlinked_fixture_receipts": [index for index, row in enumerate(portal_rows)
                                      if row["function"] in benchmark_tools and index not in used],
    }


@contextmanager
def isolated_client_command(argv, directory, ports):
    """Expose only the local Portal, the decoder and the original speech worker to the benchmark client."""
    if not ports or any(type(port) is not int or not 1024 <= port <= 65535 for port in ports):
        raise ValueError("benchmark endpoint ports must be explicit non-privileged ports")
    with ExitStack() as cleanup:
        temporary = cleanup.enter_context(TemporaryDirectory(prefix="ornith-v3-"))
        # Linux sockaddr_un reserves a byte for the terminator. The caller's
        # scratch directory can be much longer than the relay socket allows.
        if len(os.fsencode(Path(temporary) / str(max(ports)))) >= UNIX_SOCKET_PATH_BYTES:
            temporary = cleanup.enter_context(TemporaryDirectory(prefix="ornith-v3-", dir="/tmp"))
        pairs = []
        for port in sorted(set(ports)):
            endpoint = Path(temporary) / str(port)
            relay = subprocess.Popen([
                "socat", f"UNIX-LISTEN:{endpoint},fork,mode=0600", f"TCP4:127.0.0.1:{port}",
            ], start_new_session=True)
            cleanup.callback(stop_relay, relay)
            deadline = time.monotonic() + 5
            while not endpoint.is_socket() and relay.poll() is None and time.monotonic() < deadline:
                time.sleep(.02)
            if not endpoint.is_socket():
                raise RuntimeError("the local benchmark relay did not bind")
            pairs.extend((str(port), str(endpoint)))
        boot = '''
while [ "$1" != -- ]; do
    socat "TCP4-LISTEN:$1,bind=127.0.0.1,reuseaddr,fork" "UNIX-CONNECT:$2" &
    relay=$!
    for retry in {1..100}; do
        if [ -n "$(ss -Hln 'sport = '"$1")" ]; then break; fi
        kill -0 "$relay"
        sleep .02
    done
    test -n "$(ss -Hln 'sport = '"$1")"
    shift 2
done
shift
exec "$@"
'''
        yield [
            "bwrap", "--die-with-parent", "--unshare-net", "--unshare-pid", "--ro-bind", "/", "/",
            "--dev", "/dev", "--proc", "/proc", "--bind", temporary, temporary,
            "--bind", str(directory), str(directory), "--setenv", "TMPDIR", temporary,
            "--", "bash", "-eu", "-c", boot, "ornith-v3", *pairs, "--", *argv,
        ]


def stop_relay(relay):
    try:
        os.killpg(relay.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    relay.wait(timeout=5)
