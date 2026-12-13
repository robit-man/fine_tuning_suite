"""Inspect the selected PulseAudio or PipeWire route before physical voice qualification."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess


def run(*args):
    environment = os.environ.copy()
    if not environment.get("XDG_RUNTIME_DIR") and not environment.get("PULSE_SERVER"):
        runtime = Path("/run/user") / str(os.getuid())
        if (runtime / "pulse" / "native").is_socket() and runtime.stat().st_uid == os.getuid():
            environment["XDG_RUNTIME_DIR"] = str(runtime)
    return subprocess.run(args, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5,
                          env=environment).stdout.strip()


def read_pulse(objects):
    return json.loads(run("pactl", "--format=json", "list", objects))


def source_kind(node):
    props = node.get("properties") or {}
    if (node.get("monitor_of_sink") not in (None, 4294967295, "n/a") or node["name"].endswith(".monitor")
            or props.get("device.class") == "monitor"):
        return "monitor"
    if str(props.get("node.virtual")).lower() == "true" or props.get("media.class", "").endswith("/Virtual"):
        return "virtual"
    if (props.get("device.api") in ("alsa", "bluez5") or "alsa.card" in props or "api.alsa.path" in props
            or node.get("driver") in ("module-alsa-card.c", "module-bluez5-device.c")):
        return "hardware"
    return "unverified"


def endpoint(nodes, name):
    for node in nodes:
        if node["name"] != name:
            continue
        port = node.get("active_port")
        ports = {row["name"]: row.get("availability", "unknown") for row in (node.get("ports") or ())}
        return {"name": name, "index": node["index"], "state": node["state"], "kind": source_kind(node),
                "active_port": port, "active_port_availability": ports.get(port, "unknown"), "ports": ports}
    return None


def client_links(streams, pids, field):
    if not pids:
        return []
    return [{"client_pid": props.get("application.process.id"), "device_index": row.get(field),
             "stream_index": row["index"], "corked": row.get("corked")}
            for row in streams if (props := row.get("properties")) and props.get("application.process.id") in pids]


def classify(configured, links):
    if configured is None:
        return "missing"
    if configured["kind"] != "hardware":
        return configured["kind"]
    if configured["active_port_availability"] in ("not available", "no"):
        return "hardware_port_unavailable"
    if any(item["device_index"] != configured["index"] for item in links):
        return "client_uses_different_endpoint"
    if any(item["corked"] is False for item in links):
        return "client_connected"
    return "hardware_present"


def inspect(args):
    default_in = run("pactl", "get-default-source")
    default_out = run("pactl", "get-default-sink")
    sources, sinks = read_pulse("sources"), read_pulse("sinks")
    selected_in = endpoint(sources, args.source or default_in)
    selected_out = endpoint(sinks, args.sink or default_out)
    pids = {str(value) for value in args.client_pid}
    capture_links = client_links(read_pulse("source-outputs"), pids, "source")
    playout_links = client_links(read_pulse("sink-inputs"), pids, "sink")
    return {"default_source": default_in, "default_sink": default_out,
            "selected_source": selected_in, "selected_sink": selected_out,
            "capture_readiness": classify(selected_in, capture_links), "speaker_readiness": classify(selected_out, playout_links),
            "client_pids": args.client_pid, "capture_links": capture_links, "playout_links": playout_links,
            "hardware_sources": [endpoint(sources, node["name"]) for node in sources if source_kind(node) == "hardware"]}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", help="Configured native input name")
    cli.add_argument("--sink", help="Configured native output name")
    cli.add_argument("--client-pid", action="append", type=int, default=[], help="Expected native playback or capture process")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    result = {"scope": "Read-only physical route readiness", "sampled_utc": datetime.now(timezone.utc).isoformat()}
    try:
        result.update(inspect(args))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        result.update(status="audio_service_unavailable", error_class=type(exc).__name__)
    payload = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(payload)
    else:
        print(payload, end="")
