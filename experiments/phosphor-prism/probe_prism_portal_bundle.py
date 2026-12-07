"""Exercise sealed Portal and Phosphor Harness sources on a private loopback route."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import secrets
from threading import Event, Thread


def probe(portal_root, harness_root, catalog, workspace):
    import httpx
    from flask import request
    from portal import app as portal_code
    from sophon_harness import tools as harness_code
    from training_suite.models.native_turn import NativeToolCall
    from training_suite.sophon_runtime import _tool_validators
    from werkzeug.serving import make_server

    if not Path(portal_code.__file__).is_relative_to(portal_root.resolve(strict=True)):
        raise ValueError("the actual Portal import must come from the sealed source")
    if not Path(harness_code.__file__).is_relative_to(harness_root.resolve(strict=True)):
        raise ValueError("the actual harness import must come from the sealed source")
    workspace.mkdir(mode=0o700)

    token = workspace / "portal.token"
    token.write_text(secrets.token_hex(32) + "\n")
    token.chmod(0o600)
    captured = Counter()
    denied_upstream = []

    def deny(request):
        denied_upstream.append(str(request.url))
        raise AssertionError("the native tool smoke tried to use an upstream network or inference endpoint")

    urls = {"adapter_url": "http://127.0.0.1:1/api/chat",
            **{key: "http://127.0.0.1:1/health" for key in
               ("adapter_health_url", "comprehension_health_url", "tts_health_url", "ollama_health_url")}}
    config = portal_code.PortalConfig(
        **urls, model="phosphor-prism", access_token=token.read_text().strip(), remote_camera_enabled=False,
        file_delivery_root=workspace / "deliveries", file_delivery_roots=(workspace,), tool_workspace_root=workspace,
        session_log_dir=workspace / "sessions",
    )
    transport = httpx.MockTransport(deny)
    with httpx.Client(transport=transport, trust_env=False) as blocked:
        app = portal_code.create_app(config, blocked, web_client=blocked)

        @app.before_request
        def observe_request():
            captured[request.method, request.path] += 1

        server = make_server("127.0.0.1", 0, app)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            origin = f"http://127.0.0.1:{server.server_port}"
            with httpx.Client(base_url=origin, trust_env=False) as reader:
                assert reader.get("/api/tools").status_code == 401
                reply = reader.get("/api/tools", headers={"Authorization": f"Bearer {config.access_token}"})
                reply.raise_for_status()
                observed = reply.json()
                if observed != json.loads(catalog.read_text()):
                    raise ValueError("the Portal catalog differs from the registered source")
            with harness_code.PortalTools(origin, token) as tools:
                validators = _tool_validators(tools.definitions)
                invalid = NativeToolCall("local-math-error", "safe_math_eval", {"expression": "sqrt(-1)"})
                failure = tools.dispatch(invalid, Event())
                assert failure.call == invalid and failure.status == "error"
                assert failure.data["retry_mode"] == "correct_arguments"
                call = NativeToolCall("local-math", "safe_math_eval", {"expression": "13 * 17"})
                validators[call.name].validate(call.arguments)
                result = tools.dispatch(call, Event())
                assert result.call == call and result.status == "ok" and result.data["result"] == 221
                now = datetime.now(timezone.utc)
                clock = tools.dispatch(NativeToolCall("local-clock", "get_current_time", {}), Event())
                assert clock.status == "ok" and isinstance(clock.data, dict) and clock.data
                observed_time = datetime.fromisoformat(clock.data["time"])
                assert now - timedelta(seconds=1) <= observed_time <= datetime.now(timezone.utc)
                stopped = Event()
                stopped.set()
                assert tools.dispatch(call, stopped).status == "cancelled"
        finally:
            server.shutdown()
            thread.join(timeout=5)
            server.server_close()
    assert not denied_upstream
    assert captured["POST", "/api/tools/safe_math_eval/call"] == 2
    assert captured["POST", "/api/tools/get_current_time/call"] == 1
    return {
        "scope": "Actual sealed Portal and native tool client over loopback, with explicit clock and arithmetic calls.",
        "portal_catalog_sha256": sha256(catalog.read_bytes()).hexdigest(),
        "portal_tools": len(observed["tools"]), "native_tools": len(validators),
        "refused_unauthenticated_discovery": True,
        "arithmetic": result.data["result"], "clock_receipt_fields": sorted(clock.data),
        "arithmetic_error_retry_mode": failure.data["retry_mode"],
        "cancelled_call_dispatched": False, "upstream_requests": len(denied_upstream),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("portal-root", "harness-root", "catalog", "workspace"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    print(json.dumps(probe(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
