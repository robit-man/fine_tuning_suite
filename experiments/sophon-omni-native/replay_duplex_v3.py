"""Replay pinned v3 recordings against Sophon and its loopback mock-tool bridge."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
import uuid
import wave
from dataclasses import dataclass
from fcntl import LOCK_EX, LOCK_NB, flock
from inspect import signature
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from jsonschema import Draft202012Validator

from prepare_duplex_v3 import ARCHIVE_SHA256, SOURCE_HASHES, digest, load_upstream
from replay_duplex import replay


INSTRUCTIONS = (
    "You are a concise voice assistant in a benchmark. All tools are local simulations. "
    "Call the appropriate tools for the user's requests and base your spoken answers on their results. "
    "Respect corrections and avoid repeating a tool call for the same request."
)
PROFILE_DELAY_S = {"fast": 0.125, "normal": 0.5, "slow": 2.0}
CAPTION_EVENTS = {"response.output_audio_transcript.delta", "response.audio_transcript.delta"}
DISPATCH_PROFILE = "upstream-wrapper-defaults-v1"
NATIVE_DISPATCH_PROFILE = "native-mcp-upstream-wrapper-defaults-v1"
LEGACY_BRIDGE_REPLAY_SHA256 = "65cdb0ad5f84ee913510bd18e32e841d075de20555e9234cfee328a458e4f0a0"


@dataclass
class ResponseWindow:
    started: float
    spoken: bool = False
    ended: float | None = None
    completed: bool = False


class ToolMockBindings:
    """Call the exact upstream mocks using the original wrapper defaults."""

    def __init__(self, definitions: list[dict], mocks: dict) -> None:
        self.validators = {tool["name"]: Draft202012Validator(tool["parameters"]) for tool in definitions}
        self.mocks = mocks
        self.mock_signatures = {name: signature(mock) for name, mock in mocks.items()}
        self.wrapper_defaults = {
            tool["name"]: {
                name: field["default"] for name, field in tool["parameters"]["properties"].items()
                if "default" in field
            }
            for tool in definitions
        }

    def _mock_output(self, call: dict) -> dict:
        if call["schema_valid"]:
            name = call["function"]
            raw_args = call["args"]
            defaults = {key: value for key, value in self.wrapper_defaults[name].items() if key not in raw_args}
            dispatch_args = {**raw_args, **defaults}
            try:
                self.mock_signatures[name].bind(**dispatch_args)
            except TypeError:
                call["mock_signature_bound"] = False
            else:
                call["mock_signature_bound"] = True
                if defaults:
                    call["applied_defaults"] = defaults
                return self.mocks[name](**dispatch_args)
        return {"status": "error", "message": "Unknown tool or invalid arguments"}


class ReplayTools(ToolMockBindings):
    """Keep early announcements observable and gate mock results on completed speech turns."""

    instructions = INSTRUCTIONS

    def __init__(self, bridge: str, definitions: list[dict], mocks: dict, profile: str) -> None:
        super().__init__(definitions, mocks)
        key = uuid.uuid4().hex
        self.endpoint = bridge.rstrip("/") + "/bridge/" + key
        self.session_parameters = {"tools": definitions, "tool_mode": "client", "bridge_key": key}
        self.delay = PROFILE_DELAY_S[profile]
        self.connected = False
        self.user_speaking = False
        self.user_started = 0.0
        self.windows: list[ResponseWindow] = []
        self.calls: list[dict] = []
        self.captions: list[dict] = []
        self.call_ids: set[str] = set()

    def observe(self, event: dict, elapsed: float) -> None:
        kind = event["type"]
        wall = time.time()
        if kind == "input_audio_buffer.speech_started":
            self.user_speaking, self.user_started = True, wall
        elif kind == "input_audio_buffer.speech_stopped":
            self.user_speaking = False
        elif kind == "response.created":
            self.windows.append(ResponseWindow(wall))
        elif kind == "response.speak" and self.windows:
            self.windows[-1].spoken = True
        elif kind in {"response.done", "response.cancelled"} and self.windows:
            response = self.windows[-1]
            if response.ended is None:
                response.ended = wall
                response.completed = kind == "response.done" and event.get("response", {}).get("status", "completed") == "completed"
        elif kind in CAPTION_EVENTS:
            self.captions.append({"time_s": elapsed, "text": event["delta"]})

    def queue(self, events: list, clock: float) -> None:
        for event in events:
            if event.get("type") != "tool_call" or event["call_id"] in self.call_ids:
                continue
            call_id, name, args = event["call_id"], event["name"], event["arguments"]
            if len(self.calls) >= 32:
                raise RuntimeError("model exceeded the replay tool call budget")
            self.call_ids.add(call_id)
            schema = self.validators.get(name)
            self.calls.append({
                "call_id": call_id, "function": name, "args": args, "bridge_wall_s": event["t"],
                "observed_s": time.monotonic() - clock, "status": "pending",
                "schema_valid": schema is not None and schema.is_valid(args),
            })

    async def send_committed_results(self, client: httpx.AsyncClient, clock: float) -> None:
        if not self.windows or self.user_speaking:
            return
        window = self.windows[-1]
        if not window.spoken or not window.completed or window.ended is None or self.user_started > window.started:
            return
        queue = [call for call in self.calls if call["status"] == "pending" and window.started <= call["bridge_wall_s"] <= window.ended]
        if not queue or time.monotonic() - clock < max(call["observed_s"] for call in queue) + self.delay:
            return
        for index, call in enumerate(queue):
            if self.user_speaking or self.user_started > window.started or window is not self.windows[-1]:
                return
            output = self._mock_output(call)
            reply = await client.post(self.endpoint + "/result", json={
                "call_id": call["call_id"], "output": json.dumps(output), "speak": index == len(queue) - 1,
            })
            call["result"], call["result_sent_s"] = output, time.monotonic() - clock
            if reply.status_code == 404:
                call["status"] = "bridge_rejected"
                continue
            reply.raise_for_status()
            call["status"] = "result_delivered"

    async def poll(self, clock: float) -> None:
        async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
            while True:
                try:
                    reply = await client.get(self.endpoint + "/events", params={"wait": 0.1})
                except httpx.ConnectError:
                    if self.connected:
                        raise
                    await asyncio.sleep(0.15)
                    continue
                reply.raise_for_status()
                self.connected = True
                self.queue(reply.json()["events"], clock)
                await self.send_committed_results(client, clock)


def native_trace(events: list[dict], mock_bindings: ToolMockBindings) -> tuple[list[dict], list[dict]]:
    calls: dict[str, dict] = {}
    captions = []
    for event in events:
        if event["type"] == "response.tool.call":
            call_id, name, arguments = event["id"], event["name"], event["arguments"]
            if call_id in calls or len(calls) >= 32:
                raise ValueError("duplicate or excessive native v3 calls")
            schema = mock_bindings.validators.get(name)
            calls[call_id] = {
                "call_id": call_id, "function": name, "args": arguments, "observed_s": event["time_s"],
                "schema_valid": schema is not None and schema.is_valid(arguments), "status": "pending",
            }
        elif event["type"] == "tool.result":
            call = calls.get(event["id"])
            if call is None or call["function"] != event["name"] or call["status"] != "pending":
                raise ValueError("native v3 result does not match its original call")
            if event["status"] == "cancelled":
                call["status"] = "cancelled"
                continue
            data = event["data"]
            call.update(status="result_delivered", result_sent_s=event["time_s"],
                        result=data.get("structuredContent", data))
        elif event["type"] == "response.text.final":
            captions.append({"time_s": event["time_s"], "text": event["text"]})
    return list(calls.values()), captions


async def run_native_capture(args, source: Path, profile: str, mock_bindings: ToolMockBindings):
    from replay_native_duplex import replay_native

    settings = args.native_latency_config
    with tempfile.NamedTemporaryFile(dir=settings.parent, mode="w", encoding="utf-8", delete=False) as proposed:
        temporary = Path(proposed.name)
        try:
            proposed.write(json.dumps({"latency_profile": profile}) + "\n")
            proposed.flush()
            os.fsync(proposed.fileno())
            # The process sandbox binds this path for each new native session.
            temporary.replace(settings)
        finally:
            temporary.unlink(missing_ok=True)
    pcm, rate, events = await replay_native(args.realtime, source, args.trailing_seconds, args.native_vad_model)
    calls, captions = native_trace(events, mock_bindings)
    return pcm, rate, events, calls, captions


def run_batch(args, manifest: dict, rows: list[dict], mocks: dict, manifest_sha: str) -> None:
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    dispatch_profile = {"name": DISPATCH_PROFILE, "replay_sha256": digest(Path(__file__))}
    native = args.native_vad_model is not None
    if native:
        dispatch_profile.update(name=NATIVE_DISPATCH_PROFILE, vad_sha256=digest(args.native_vad_model))
    compatible_dispatch_profiles = [dispatch_profile]
    if not native:
        compatible_dispatch_profiles.append({"name": DISPATCH_PROFILE, "replay_sha256": LEGACY_BRIDGE_REPLAY_SHA256})
    bindings = ToolMockBindings(manifest["tool_definitions"], mocks)
    with (args.out / "replay.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        for row in rows:
            source = args.release / row["input"]
            if digest(source) != row["input_sha256"] or digest(source.with_name("metadata.json")) != row["metadata_sha256"]:
                raise ValueError("recording or metadata digest changed")
            identity = {
                "runtime_id": args.runtime_id, "manifest_sha256": manifest_sha, "recording_id": row["recording_id"],
                "input_sha256": row["input_sha256"], "trailing_seconds": args.trailing_seconds,
                "realtime": args.realtime, "bridge": NATIVE_DISPATCH_PROFILE if native else args.bridge,
                "instructions": INSTRUCTIONS,
            }
            folder = args.out / row["recording_id"]
            if folder.exists():
                previous = json.loads((folder / "replay.json").read_text())
                if previous["identity"] != identity or digest(folder / "output.wav") != previous["output_sha256"]:
                    raise ValueError("previous replay differs from frozen inputs or output digest")
                if previous.get("client_dispatch_profile", dispatch_profile) not in compatible_dispatch_profiles:
                    raise ValueError("previous replay uses a different client dispatch profile")
                continue
            try:
                if native:
                    pcm, rate, events, calls, captions = asyncio.run(run_native_capture(
                        args, source, row["latency_profile"], bindings,
                    ))
                    bridge_connected = True
                    delay = PROFILE_DELAY_S[row["latency_profile"]]
                else:
                    tools = ReplayTools(args.bridge, manifest["tool_definitions"], mocks, row["latency_profile"])
                    pcm, rate, events = asyncio.run(replay(args.realtime, source, args.trailing_seconds, tools=tools))
                    calls, captions, bridge_connected, delay = tools.calls, tools.captions, tools.connected, tools.delay
            except Exception as exc:
                with (args.out / "failures.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"identity": identity, "error_type": type(exc).__name__}) + "\n")
                raise
            with tempfile.TemporaryDirectory(prefix=".capture-", dir=args.out) as temporary:
                stage = Path(temporary) / "replay"
                stage.mkdir(mode=0o700)
                output = stage / "output.wav"
                with wave.open(str(output), "wb") as audio:
                    audio.setparams((1, 2, rate, 0, "NONE", ""))
                    audio.writeframes(pcm)
                summary = {
                    "identity": identity, "output_sha256": digest(output), "sample_rate": rate,
                    "client_dispatch_profile": dispatch_profile,
                    "tool_bridge_connected": bridge_connected, "calls": calls,
                    "captions": captions, "events": events, "simulated_tool_delay_s": delay,
                }
                (stage / "replay.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
                stage.rename(folder)
            print(json.dumps({
                "recording_id": row["recording_id"], "observed_calls": len(calls),
                "mock_results_delivered": sum(call["status"] == "result_delivered" for call in calls),
                "output_samples": len(pcm) // 2,
            }), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "release", "manifest", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("manifest-sha256", "runtime-id", "realtime"):
        parser.add_argument(f"--{name}", required=True)
    transport = parser.add_mutually_exclusive_group(required=True)
    transport.add_argument("--bridge")
    transport.add_argument("--native-vad-model", type=Path)
    parser.add_argument("--native-latency-config", type=Path)
    groups = parser.add_mutually_exclusive_group(required=True)
    groups.add_argument("--scenario", action="append")
    groups.add_argument("--all", action="store_true")
    parser.add_argument("--trailing-seconds", type=float, default=15)
    args = parser.parse_args()
    if bool(args.native_vad_model) != bool(args.native_latency_config):
        parser.error("native replay requires both a pinned VAD and a local MCP latency file")
    endpoints = [(args.realtime, "ws")]
    if args.bridge:
        endpoints.append((args.bridge, "http"))
    for value, scheme in endpoints:
        endpoint = urlsplit(value)
        if endpoint.scheme != scheme or endpoint.hostname not in {"127.0.0.1", "::1", "localhost"} or endpoint.username is not None:
            parser.error("benchmark transports must be local endpoints")
    if not 5 <= args.trailing_seconds <= 60 or digest(args.manifest) != args.manifest_sha256:
        parser.error("invalid capture window or manifest digest")
    manifest = json.loads(args.manifest.read_text())
    _, definitions, mocks = load_upstream(args.source.resolve(strict=True))
    if manifest["archive_sha256"] != ARCHIVE_SHA256 or manifest["source_sha256"] != SOURCE_HASHES or manifest["tool_definitions"] != definitions:
        parser.error("fixture sources or tool definitions differ from the pinned benchmark")
    rows = manifest["recordings"]
    if args.scenario:
        wanted = set(args.scenario)
        rows = [row for row in rows if row["scenario_id"] in wanted]
        if {row["scenario_id"] for row in rows} != wanted:
            parser.error("a requested scenario is missing from the frozen recording inventory")
    run_batch(args, manifest, rows, mocks, args.manifest_sha256)


if __name__ == "__main__":
    main()
