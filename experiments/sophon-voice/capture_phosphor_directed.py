"""Capture directed audio through the local Phosphor lab's normal queued-text route."""

import argparse
import asyncio
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
from struct import Struct
from time import monotonic
from urllib.parse import urlsplit
import wave

from aiohttp import ClientError, ClientSession, ClientTimeout, CookieJar, WSMsgType

from audit_opening_breath import digest, read_pinned
from training_suite.observatory.client import report
from training_suite.training.sophon_voice.analysis_encoder import _json
from voice_parity_requests import OUTPUT_FORMAT, phosphor_requests


HEADER = Struct("!II")
SAMPLE_RATE = 24_000
MAX_PCM_BYTES = SAMPLE_RATE * 2 * 90


def available_slot(status, model):
    pool = status["parallel_pool"]
    queued = pool["queue"]["by_model"].get(model, 0)
    spare = sum(max(0, lane["parallel"] - lane["in_flight"]) for lane in pool["lanes"]
                if lane["model"] == model and lane["state"] == "ready")
    return queued, spare


async def wait_for_slot(model, workflow, scope, count, passed):
    while True:
        broker = await asyncio.create_subprocess_exec("docker", "gpu", "status",
                                                      stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            stdout, _ = await asyncio.wait_for(broker.communicate(), timeout=6)
            if broker.returncode:
                raise ValueError("broker status is unavailable")
            queued, spare = available_slot(json.loads(stdout), model)
            if not queued and spare:
                return
            reason = f"The shared model has {queued} queued requests and {spare} spare warm slots."
        except TimeoutError:
            broker.kill()
            await broker.wait()
            reason = "The broker status probe timed out."
        except (ValueError, KeyError, TypeError) as error:
            reason = f"The broker slot could not be verified: {error}"
        report(workflow, **scope, status="waiting", done=count, passed=passed, failed=count - passed, log=reason)
        await asyncio.sleep(15)


async def capture_line(session, endpoint, body, model, pcm, milestones, *, observations=None):
    headers = {"Origin": endpoint}
    generation, sent, requested, text, received, first = None, False, False, None, 0, None
    started = monotonic()
    async with asyncio.timeout(95), session.ws_connect(endpoint + "/api/conversation", headers=headers) as socket:
        async for message in socket:
            if message.type == WSMsgType.BINARY:
                if (generation is None or not requested or len(message.data) <= HEADER.size
                        or (len(message.data) - HEADER.size) % 2):
                    raise ValueError("The lab returned PCM without a complete committed input and frame header")
                frame_generation, sequence = HEADER.unpack_from(message.data)
                if frame_generation != generation or sequence != received:
                    raise ValueError("The lab changed the generation or skipped an audio frame")
                if first is None:
                    first = monotonic()
                    milestones.append("response.first_pcm")
                pcm.extend(message.data[HEADER.size:])
                received += 1
                if len(pcm) > MAX_PCM_BYTES:
                    raise ValueError("The lab reply exceeds the original-level capture limit")
                continue
            if message.type != WSMsgType.TEXT:
                raise ValueError("The conversation closed before completing directed speech")
            event = json.loads(message.data)
            kind = event.get("type")
            if kind == "session.ready":
                if event.get("model") != model or event.get("playback_rate_hz") != SAMPLE_RATE or sent:
                    raise ValueError("The lab session reported a different model or playback clock")
                await socket.send_json({"type": "queue.text", "text": body["prompt"]})
                sent = True
                milestones.append("session.ready")
            elif kind == "input.committed":
                if (not sent or generation is not None or event.get("source") != "queued_text"
                        or event.get("voice") != "stock" or type(event.get("generation")) is not int):
                    raise ValueError("The directed benchmark requires one queued text turn and the default clone")
                generation = event.get("generation")
                milestones.append("input.committed")
            elif kind in ("input.rejected", "response.error", "response.cancel"):
                raise ValueError(f"The committed request ended with {kind}: {event.get('reason', '')}")
            elif generation is not None and event.get("generation") == generation:
                if kind == "input.text":
                    if event.get("text") != body["prompt"]:
                        raise ValueError("The lab acknowledged different directed words")
                    requested = True
                    milestones.append("input.text")
                elif kind == "response.text":
                    text = event.get("text")
                    if observations is not None:
                        observations["reply_text"] = text
                    milestones.append("response.text")
                elif kind == "response.done":
                    if not (received and text and requested and event.get("frames") == received):
                        raise ValueError("The final reply text or declared audio frames are incomplete")
                    milestones.append("response.done")
                    return {"reply_text": text, "samples": len(pcm) // 2, "frames": received,
                            "request_to_first_pcm_ms": round(1000 * (first - started), 3),
                            "request_to_done_ms": round(1000 * (monotonic() - started), 3)}
    raise ValueError("The lab omitted the final response event")


def write_pcm(path, pcm):
    staging = path.with_suffix(".wav.tmp")
    with wave.open(str(staging), "wb") as handle:
        handle.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        handle.writeframes(pcm)
    staging.replace(path)


async def run(args, plan, panel_schema, *, stage="parity-qualification", title=None, capture=capture_line):
    index_path = args.out / "audio-index.json"
    workflow = args.workflow or f"phosphor-voice-directed-lab-{args.out.name}"
    qualified_panel = panel_schema == "phosphor-voice-parity-registration-v1"
    if title is None:
        title = "Capture directed replies through the local voice lab" if qualified_panel else "Check directed lab capture on fixture prompts"
    scope = {"curriculum": "phosphor-voice", "stage": stage, "kind": "eval",
             "title": title, "total": len(plan["requests"]),
             "unit": "attempts", "resources": [f"path:{args.out.resolve()}", *args.resource]}
    report(workflow, **scope, status="running", done=0, log="Checking the selected local lab model and default clone.")
    plan_path = args.out / "request-plan.json"
    _json(plan_path, plan)
    index = {"registration_sha256": plan["registration_sha256"], "request_plan_sha256": digest(plan_path),
             "comparison_route": plan["comparison_route"], "capture_scope": "registered-directed",
             "route": plan.get("capture_route", "local-lab-queued-text-to-original-talker"), "model_id": args.model,
             "voice_id": "stock", "output_format": OUTPUT_FORMAT, "panel_schema": panel_schema, "attempts": []}
    passed = 0
    async with ClientSession(cookie_jar=CookieJar(unsafe=True), timeout=ClientTimeout(total=120)) as session:
        try:
            async with session.get(args.endpoint + "/api/status", allow_redirects=False) as response:
                response.raise_for_status()
                ready = await response.json()
            if ready.get("model") != args.model or ready.get("sample_rate_hz") != SAMPLE_RATE:
                raise ValueError("The requested model or sample rate is not running in the lab")
        except (ClientError, OSError, ValueError, TimeoutError) as error:
            report(workflow, **scope, status="failed", done=0, log=f"Lab readiness failed: {type(error).__name__}: {error}")
            raise
        index["lab_status"] = ready
        for number, item in enumerate(plan["requests"], 1):
            key = item["case"]
            if args.wait_for_idle_slot:
                await wait_for_slot(args.model, workflow, scope, number - 1, passed)
            report(workflow, **scope, status="running", done=number - 1, passed=passed, failed=number - 1 - passed,
                   log=f"Submitting directed request {key} through the local voice lab.")
            take = {"case": key, "text": item["text"], "controls": {"registered_request": item["payload"]},
                    "captured_at": datetime.now(timezone.utc).isoformat(), "error": "capture unfinished",
                    "milestones": []}
            index["attempts"].append(take)
            _json(index_path, index)
            pcm = bytearray()
            try:
                take.update(await capture(session, args.endpoint, item["payload"], args.model, pcm,
                                          take["milestones"], observations=take))
            except (ClientError, OSError, ValueError, TimeoutError) as error:
                phase = take["milestones"][-1] if take["milestones"] else "connection"
                take["error"] = f"{type(error).__name__} after {phase}: {error}"
                if pcm:
                    partial = args.out / "audio" / f"{key}.partial.wav"
                    write_pcm(partial, pcm)
                    take.update(partial_file=f"audio/{partial.name}", partial_sha256=digest(partial))
            else:
                path = args.out / "audio" / f"{key}.wav"
                write_pcm(path, pcm)
                take.update(file=f"audio/{path.name}", sha256=digest(path))
                del take["error"]
                passed += 1
            _json(index_path, index)
            report(workflow, **scope, status="running", done=number, passed=passed, failed=number - passed,
                   log=f"Captured registered request {key}. Successful complete replies {passed}/{number}.")
    report(workflow, **scope, status="done", done=len(plan["requests"]), passed=passed,
           failed=len(plan["requests"]) - passed, log=f"All requested attempts are recorded for {index['route']}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--route", choices=("synthesis", "real_time_speech"), required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--wait-for-idle-slot", action="store_true",
                        help="Schedule optional captures when a warm model slot is spare and its queue is empty")
    parser.add_argument("--resource", action="append", default=[],
                        help="Active port, GPU or shared lease to show in the Observatory")
    parser.add_argument("--workflow", help="Use the scheduler's existing Observatory workflow ID")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    target = urlsplit(args.endpoint)
    if (target.scheme != "http" or target.hostname not in ("127.0.0.1", "localhost") or not target.port
            or target.username or target.password or target.path or target.query or target.fragment):
        parser.error("use the authenticated workstation's loopback lab origin including its port")
    panel = read_pinned(args.registration, args.registration_sha256)
    plan = phosphor_requests(panel, args.registration_sha256, args.route)
    if any(not item["case"] or Path(item["case"]).name != item["case"] or item["case"] in (".", "..")
           for item in plan["requests"]):
        parser.error("registered IDs must be distinct local filenames")
    args.out.mkdir(mode=0o700)
    with (args.out / ".capture.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (args.out / "audio").mkdir()
        asyncio.run(run(args, plan, panel.get("schema")))


if __name__ == "__main__":
    main()
