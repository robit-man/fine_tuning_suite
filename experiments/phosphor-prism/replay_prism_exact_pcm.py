"""Compare native decoder routes on identical acoustic frames before device playout."""

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import time
from urllib.parse import urlsplit
import wave

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosedError, WebSocketException

from score_tool_horizon import load_audio_inventory
from tool_horizon_portal import horizon_portal_listener
from tool_horizon_recording import file_sha, write_json
from training_suite.sophon_acoustic_protocol import (
    INPUT_FRAME_BYTES,
    INPUT_HEADER,
    OUTPUT_HEADER,
    OUTPUT_SAMPLE_RATE,
    PATH,
    PROTOCOL,
    read_acoustic_token,
)
from verify_tool_horizon_provider import materialize


@dataclass(frozen=True)
class FixedFixture:
    pcm: bytes
    receipt: dict


def fixed_fixture(inputs, utterance):
    pcm = (inputs.parent / f"{utterance['prompt_sha256']}.pcm").read_bytes()
    source_pin = sha256(pcm).hexdigest()
    if not pcm or len(pcm) % 2 or source_pin != utterance["pcm_sha256"]:
        raise ValueError("the registered caller must be the original PCM16 recording")
    padded = pcm + bytes(-len(pcm) % INPUT_FRAME_BYTES)
    return FixedFixture(padded, {"input_sha256": source_pin, "committed_pcm_sha256": sha256(padded).hexdigest(),
                                 "frames": len(padded) // INPUT_FRAME_BYTES})


async def stage_and_commit(socket, fixture):
    await socket.send('{"type":"input.speech_started"}')
    started = time.monotonic()
    for seq, offset in enumerate(range(0, len(fixture.pcm), INPUT_FRAME_BYTES)):
        await socket.send(INPUT_HEADER.pack(seq) + fixture.pcm[offset:offset + INPUT_FRAME_BYTES])
        await asyncio.sleep(max(0, started + (seq + 1) * .02 - time.monotonic()))
    through = fixture.receipt["frames"] - 1
    await socket.send(json.dumps({"type": "input.speech_stopped", "through_seq": through}))
    staged = json.loads(await socket.recv())
    if staged.get("type") != "input.staged" or staged.get("through_seq") != through:
        raise ValueError("the native transport rejected the fixed acoustic boundary")
    try:
        await asyncio.wait_for(socket.recv(), timeout=.2)
    except TimeoutError:
        pass
    else:
        raise ValueError("the native session emitted output before the fixed input committed")
    generation, committed = staged["generation"], time.monotonic()
    await socket.send(json.dumps({"type": "input.commit", "generation": generation}))
    return generation, committed


@asynccontextmanager
async def admitted_socket(url, token, result, wait_seconds):
    """Wait for an earlier session to drain before sending any trial input."""
    deadline = time.monotonic() + wait_seconds
    while True:
        admitted = False
        try:
            async with connect(url, additional_headers={"Authorization": f"Bearer {token}"},
                               proxy=None, max_size=65_536, close_timeout=2) as socket:
                remaining = max(.1, deadline - time.monotonic())
                ready = json.loads(await asyncio.wait_for(socket.recv(), remaining))
                admitted = True
                yield socket, ready
                return
        except ConnectionClosedError as error:
            if (admitted or error.rcvd is None or error.rcvd.code != 1013
                    or error.rcvd.reason != "acoustic session capacity"):
                raise
            result["precommit_capacity_refusals"] += 1
            if time.monotonic() >= deadline:
                raise
        await asyncio.sleep(.5)


async def capture(args, case, fixture, token, use_workspace):
    directory = args.out / case["id"]
    directory.mkdir(mode=0o700)
    workspace = directory / "workspace"
    workspace.mkdir(mode=0o700)
    materialize(workspace, case["initial_files"])
    providers, events = [], []
    result = {"case": case["id"], "fixture": fixture.receipt, "error": None, "precommit_capacity_refusals": 0}
    audio = bytearray()
    scope = None
    try:
        async with admitted_socket(args.url, token, result, args.capacity_timeout) as (socket, ready):
            async with asyncio.timeout(args.timeout + len(fixture.pcm) / 32000 + 5):
                if ready["type"] != "session.ready" or ready["protocol"] != PROTOCOL:
                    raise ValueError("the fixed input requires the registered native acoustic transport")
                result["trace_session"] = ready["turn_timing_trace_id"]
                if fixture.receipt["frames"] > ready["input"]["max_buffered_frames"]:
                    raise ValueError("the registered audio exceeds the native input buffer")
                with use_workspace(workspace, providers.append) as scope:
                    materialize(workspace, case["turns"][0].get("fixture_write_before", {}))
                    generation, committed = await stage_and_commit(socket, fixture)
                    result["generation"], result["commit_sent_monotonic_s"] = generation, committed
                    seq = 0
                    while True:
                        packet = await socket.recv()
                        elapsed = (time.monotonic() - committed) * 1000
                        if isinstance(packet, bytes):
                            if len(packet) <= OUTPUT_HEADER.size or OUTPUT_HEADER.unpack_from(packet) != (generation, seq):
                                raise ValueError("unexpected native output packet ordering")
                            frame = packet[OUTPUT_HEADER.size:]
                            if len(frame) % 2:
                                raise ValueError("the native stream returned an incomplete PCM16 sample")
                            if any(frame):
                                result.setdefault("commit_sent_to_first_nonzero_pcm_ms", elapsed)
                            audio.extend(frame)
                            seq += 1
                            continue
                        event = json.loads(packet)
                        if event.get("generation") != generation:
                            raise ValueError("unexpected generation in native response event")
                        events.append({"elapsed_since_commit_ms": elapsed, **event})
                        if event["type"] == "response.done":
                            result.update(terminal_status=event["status"], commit_sent_to_terminal_ms=elapsed)
                            break
    except TimeoutError:
        result["error"] = "The native transport did not complete within the fixed-input deadline"
    except (OSError, RuntimeError, ValueError, WebSocketException) as error:
        result["error"] = f"{type(error).__name__}: {error}"
    result["effects_sha256"] = scope.snapshot() if scope is not None else {}
    result["calls"] = [{"tool": event["name"], "arguments": event["arguments"]} for event in events
                       if event["type"] == "response.tool.call"]
    result["final_text"] = [event["text"] for event in events if event["type"] == "response.text.final"]
    result["events"], result["provider_receipts"] = events, providers
    if audio:
        path = directory / "output.wav"
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, OUTPUT_SAMPLE_RATE, 0, "NONE", "not compressed"))
            stream.writeframes(audio)
        result["output_sha256"] = file_sha(path)
    write_json(directory / "result.json", result)
    return result


async def replay(args):
    panel = json.loads(args.cases.read_bytes())
    cases = [case for case in panel if case["id"] in args.case]
    if len(cases) != len(args.case) or {case["id"] for case in cases} != set(args.case):
        raise ValueError("select a set of distinct registered cases")
    if any(len(case["turns"]) != 1 or re.fullmatch(r"[a-z0-9_-]+", case["id"]) is None
           or any(case["turns"][0].get(key) for key in ("hold_before_effect", "delay_required_receipt", "interrupt_pending"))
           for case in cases):
        raise ValueError("use only registered single-turn cases without a held provider effect")
    inventory = load_audio_inventory(panel, args.inputs)
    fixtures = {case["id"]: fixed_fixture(args.inputs, inventory[case["id"]]["utterances"][0]) for case in cases}
    token = read_acoustic_token(args.token_file)
    catalog = json.loads(args.catalog.read_bytes())
    args.out.mkdir(mode=0o700, parents=True)
    with horizon_portal_listener(catalog, token, port=args.portal_port) as (portal, use_workspace):
        write_json(args.gateway_ready, {"scoped_portal": portal, "catalog_sha256": file_sha(args.catalog)})
        async with asyncio.timeout(args.startup_timeout):
            while not (args.model_ready.is_file() and args.speech_ready.is_file()):
                await asyncio.sleep(.25)
            if json.loads(args.speech_ready.read_bytes()).get("ok") is not True:
                raise ValueError("the original Talker did not become ready")
        rows = []
        for case in cases:
            result = await capture(args, case, fixtures[case["id"]], token, use_workspace)
            rows.append({key: result[key] for key in ("case", "error", "fixture", "precommit_capacity_refusals")})
            print(json.dumps({"case": case["id"], "error": result["error"], "done": len(rows), "total": len(cases),
                              "precommit_capacity_refusals": result["precommit_capacity_refusals"]}), flush=True)
    write_json(args.out / "summary.json", {"scope": "Fixed native WebSocket input and generated PCM before device playout",
                                          "cases_sha256": file_sha(args.cases), "inputs_sha256": file_sha(args.inputs),
                                          "catalog_sha256": file_sha(args.catalog), "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "inputs", "catalog", "token-file", "out", "gateway-ready", "model-ready", "speech-ready"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--portal-port", type=int, required=True)
    parser.add_argument("--case", action="append", required=True)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--capacity-timeout", type=float, default=75)
    parser.add_argument("--startup-timeout", type=float, default=360)
    args = parser.parse_args()
    endpoint = urlsplit(args.url)
    if (endpoint.scheme != "ws" or endpoint.hostname != "127.0.0.1" or endpoint.port is None or endpoint.path != PATH
            or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment):
        parser.error("choose an explicit loopback native acoustic endpoint")
    asyncio.run(replay(args))
