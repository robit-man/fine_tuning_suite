"""Prepare and capture the registered ElevenLabs listening references."""

import argparse
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import http.client
import json
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
import wave

from training_suite.observatory.client import report


ROUTES = {"synthesis": ("eleven_v4", ""), "real_time_speech": ("eleven_v4_turbo", "/stream")}
OUTPUT_FORMAT = "pcm_24000"


def prepare(path, expected, route):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("reference request registration digest mismatch")
    registration = json.loads(data)
    model, suffix = ROUTES[route]
    if (registration["schema"] != "phosphor-voice-parity-registration-v1"
            or registration["reference_models"][route] != model or len(registration["cases"]) < 120):
        raise ValueError("reference captures require the registered panel and model")
    requests = []
    for key, case in registration["cases"].items():
        if not re.fullmatch(r"[a-z0-9-]+", key):
            raise ValueError(f"invalid registered case name {key!r}")
        direction = case["direction"]
        if focus := case.get("focus"):
            if case["text"].count(focus) != 1:
                raise ValueError(f"ambiguous registered focus for {key}")
            direction += f' The marked words are "{focus}".'
        if pronunciation := case.get("target_pronunciation"):
            direction += f' Use the pronunciation "{pronunciation}".'
        requests.append({"case": key, "text": case["text"],
                         "payload": {"text": f"[{direction}] {case['text']}", "model_id": model,
                                     "language_code": registration["language"]}})
    return {"registration_sha256": expected, "route": route, "model_id": model,
            "output_format": OUTPUT_FORMAT, "endpoint_suffix": suffix, "requests": requests}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def capture_pcm(opener, voice, suffix, key, payload):
    request = Request(f"https://api.elevenlabs.io/v1/text-to-speech/{voice}{suffix}?output_format={OUTPUT_FORMAT}",
                      data=json.dumps(payload).encode(), method="POST",
                      headers={"xi-api-key": key, "Content-Type": "application/json"})
    started = time.monotonic()
    with opener.open(request, timeout=90) as response:
        content_type = response.headers.get_content_type()
        if content_type != "application/octet-stream" and not content_type.startswith("audio/"):
            raise ValueError(f"unexpected reference media type {content_type}")
        first = response.read1(4096)
        first_ms = round((time.monotonic() - started) * 1000) if first else None
        pcm = first + response.read()
        request_id = response.headers.get("request-id")
    if not pcm or len(pcm) % 2 or pcm.startswith((b"RIFF", b"ID3", b"OggS")):
        raise ValueError("reference API returned empty or incomplete PCM16")
    return pcm, first_ms, round((time.monotonic() - started) * 1000), request_id


def write_index(path, index):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n")
    staging.replace(path)


def capture(plan, voice, out, key, *, resume=False):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", voice):
        raise ValueError("reference capture requires an explicit ElevenLabs voice ID")
    if not resume:
        out.mkdir(mode=0o700)
    with (out / ".capture.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("reference capture is already running in this directory") from error
        return capture_locked(plan, voice, out, key, resume)


def capture_locked(plan, voice, out, key, resume):
    plan_path = out / "request-plan.json"
    path = out / "audio-index.json"
    if resume:
        if json.loads(plan_path.read_bytes()) != plan:
            raise ValueError("reference capture plan changed")
    else:
        (out / "audio").mkdir()
        write_index(plan_path, plan)
    total = len(plan["requests"])
    index = {field: plan[field] for field in ("registration_sha256", "route", "model_id", "output_format")}
    index.update(voice_id=voice, request_plan_sha256=sha256(plan_path.read_bytes()).hexdigest(),
                 expected_attempts=total)
    requests = {row["case"]: row for row in plan["requests"]}
    if resume:
        stored = json.loads(path.read_bytes())
        if any(stored.get(field) != value for field, value in index.items()):
            raise ValueError("reference capture index changed its plan, voice or model")
        attempts = stored["attempts"]
    else:
        attempts = []
    positions = {}
    for position, row in enumerate(attempts):
        case = row["case"]
        expected = requests.get(case)
        if (expected is None or case in positions or row["text"] != expected["text"]
                or row["controls"] != expected["payload"] or not row["captured_at"]):
            raise ValueError(f"reference capture index changed a registered request: {case}")
        positions[case] = position
        if "error" not in row:
            target = out / f"audio/{case}.wav"
            if row["file"] != f"audio/{case}.wav" or sha256(target.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"completed reference audio changed: {case}")
    index["attempts"] = attempts
    if not resume:
        write_index(path, index)
    workflow = f"phosphor-voice-reference-{plan['route']}-{out.name}"
    observatory = {"curriculum": "phosphor-voice", "stage": "parity-qualification", "kind": "eval",
                   "title": f"Capture {plan['model_id']} listening references", "total": total,
                   "unit": "attempts", "resources": [f"path:{out.resolve()}"]}
    opener = build_opener(NoRedirect())
    passed = sum("error" not in row for row in attempts)
    done = passed
    report(workflow, **observatory, status="running", done=done, passed=passed)
    try:
        for item in plan["requests"]:
            case = item["case"]
            position = positions.get(case)
            previous = attempts[position] if position is not None else None
            if previous is not None and "error" not in previous:
                continue
            relative = f"audio/{case}.wav"
            row = {"case": case, "text": item["text"], "controls": item["payload"],
                   "captured_at": datetime.now(timezone.utc).isoformat(), "error": "capture unfinished"}
            if previous is None:
                attempts.append(row)
            else:
                history = {field: value for field, value in previous.items() if field != "previous_attempts"}
                row["previous_attempts"] = [*previous.get("previous_attempts", ()), history]
                attempts[position] = row
            write_index(path, index)
            stop = False
            try:
                pcm, first_ms, total_ms, request_id = capture_pcm(opener, voice, plan["endpoint_suffix"],
                                                                 key, item["payload"])
            except HTTPError as error:
                row["error"] = f"reference API HTTP {error.code}"
                stop = error.code in (401, 402, 403, 404, 429)
                error.close()
            except (URLError, OSError, ValueError, http.client.HTTPException) as error:
                row["error"] = f"reference capture failed ({type(error).__name__})"
            else:
                audio_path = out / relative
                staging = audio_path.with_suffix(".wav.tmp")
                with wave.open(str(staging), "wb") as audio:
                    audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                    audio.writeframes(pcm)
                staging.replace(audio_path)
                row.update(file=relative, sha256=sha256(audio_path.read_bytes()).hexdigest(),
                           request_to_first_pcm_bytes_ms=first_ms, request_to_last_pcm_bytes_ms=total_ms,
                           provider_request_id=request_id)
                del row["error"]
                passed += 1
            write_index(path, index)
            done += 1
            report(workflow, **observatory, status="running", done=done, passed=passed, failed=done - passed,
                   log=f"{row['case']}: {row['error']}" if "error" in row else None)
            if stop:
                break
    finally:
        report(workflow, **observatory, status="done" if passed == total else "failed",
               done=done, passed=passed, failed=done - passed,
               log=f"Captured {passed}/{total} original PCM references. The attempt index preserves failures and client request timing.")
    return passed == total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("plan", "capture"))
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--route", choices=ROUTES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--voice-id", default=os.environ.get("ELEVENLABS_REFERENCE_VOICE_ID"))
    parser.add_argument("--resume", action="store_true", help="Retry failed and missing cases in the same capture")
    args = parser.parse_args()
    plan = prepare(args.registration, args.registration_sha256, args.route)
    if args.operation == "plan":
        if args.resume:
            parser.error("--resume requires capture")
        with args.out.open("x") as stream:
            stream.write(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
        return 0
    key = os.environ.get("ELEVENLABS_API_KEY") or os.environ.get("XI_API_KEY")
    if not key or not args.voice_id:
        parser.error("capture requires an ElevenLabs API key in the environment and an explicit reference voice ID")
    return 0 if capture(plan, args.voice_id, args.out, key, resume=args.resume) else 1


if __name__ == "__main__":
    raise SystemExit(main())
