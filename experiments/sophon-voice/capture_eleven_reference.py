"""Prepare and capture the registered ElevenLabs listening references."""

import argparse
from base64 import b64decode
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import http.client
from io import BytesIO
import json
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener
import wave

from training_suite.observatory.client import report
from voice_parity_requests import COMPACT_REFERENCE_INPUT, OUTPUT_FORMAT, REFERENCE_ROUTES as ROUTES, reference_requests


CAPTURE_TIMEOUT = 90
STOP_STATUSES = {401, 402, 403, 404, 429}


def prepare(path, expected, route, *, pronunciation_bindings=None):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("reference request registration digest mismatch")
    registration = json.loads(data)
    if registration["schema"] != "phosphor-voice-parity-registration-v1" or len(registration["cases"]) < 120:
        raise ValueError("reference captures require the registered panel and model")
    for key in registration["cases"]:
        if not re.fullmatch(r"[a-z0-9-]+", key):
            raise ValueError(f"invalid registered case name {key!r}")
    return reference_requests(registration, expected, route, pronunciation_bindings=pronunciation_bindings)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class ReferenceCaptureError(ValueError):
    def __init__(self, message, *, stop=False):
        super().__init__(message)
        self.stop = stop


def dialogue_error(frame):
    error = frame["error"]
    fields = error if isinstance(error, dict) else frame
    code = fields.get("code")
    status = fields.get("status")
    labels = []
    for value in (code, status):
        if type(value) is int or (isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]{2,47}", value)):
            labels.append(str(value))
    detail = f" ({', '.join(labels)})" if labels else ""
    stop = (any(value in STOP_STATUSES for value in (code, status) if type(value) is int)
            or status in ("quota_exceeded", "rate_limit_exceeded", "unauthorized", "insufficient_credits"))
    return ReferenceCaptureError(f"provider reported a dialogue error{detail}", stop=stop)


def capture_http(opener, endpoint, key, settings, inputs, started):
    request = Request(f"{endpoint}?{urlencode({'output_format': OUTPUT_FORMAT})}",
                      data=json.dumps({**settings, "inputs": inputs}).encode(), method="POST",
                      headers={"xi-api-key": key, "Content-Type": "application/json"})
    with opener.open(request, timeout=CAPTURE_TIMEOUT) as response:
        content_type = response.headers.get_content_type()
        if content_type != "application/octet-stream" and not content_type.startswith("audio/"):
            raise ReferenceCaptureError(f"unexpected reference media type {content_type}")
        first = response.read1(4096)
        first_ms = round((time.monotonic() - started) * 1000) if first else None
        pcm = first + response.read()
        last_ms = round((time.monotonic() - started) * 1000)
        return pcm, first_ms, last_ms, response.headers.get("request-id")


def capture_websocket(endpoint, voice, key, settings, inputs, started):
    from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException
    from websockets.sync.client import connect

    handshake = dict(settings)
    dictionaries = handshake.pop("pronunciation_dictionary_locators", None)
    url = f"{endpoint}?{urlencode({**handshake, 'output_format': OUTPUT_FORMAT})}"
    initialize = {"voices": [voice]}
    if dictionaries is not None:
        initialize["pronunciation_dictionary_locators"] = dictionaries
    pcm = bytearray()
    first_ms = last_ms = None
    try:
        with connect(url, additional_headers={"xi-api-key": key}, open_timeout=15, close_timeout=5) as connection:
            connection.send(json.dumps(initialize))
            connection.send(json.dumps({"inputs": inputs}))
            connection.send(json.dumps({"close_socket": True}))
            while (remaining := started + CAPTURE_TIMEOUT - time.monotonic()) > 0:
                frame = json.loads(connection.recv(timeout=remaining))
                if not isinstance(frame, dict):
                    raise ReferenceCaptureError("unexpected dialogue response frame")
                if frame.get("error"):
                    raise dialogue_error(frame)
                if audio := frame.get("audio"):
                    if not isinstance(audio, str):
                        raise ReferenceCaptureError("unexpected dialogue audio encoding")
                    pcm.extend(b64decode(audio, validate=True))
                    last_ms = round((time.monotonic() - started) * 1000)
                    if first_ms is None:
                        first_ms = last_ms
                if frame.get("is_final") is True:
                    return bytes(pcm), first_ms, last_ms, connection.response.headers.get("request-id")
            raise ReferenceCaptureError("dialogue socket timed out before its final frame")
    except InvalidStatus as error:
        status = error.response.status_code
        raise ReferenceCaptureError(f"reference WebSocket HTTP {status}", stop=status in STOP_STATUSES) from error
    except ConnectionClosed as error:
        code = error.rcvd.code if error.rcvd else None
        detail = f" (close code {code})" if code is not None else ""
        raise ReferenceCaptureError(f"dialogue socket ended before its final frame{detail}",
                                    stop=code in {1008, 4401, 4403, 4429}) from error
    except TimeoutError as error:
        raise ReferenceCaptureError("dialogue socket timed out before its final frame") from error
    except WebSocketException as error:
        raise ReferenceCaptureError(f"dialogue socket protocol failed ({type(error).__name__})") from error


def capture_pcm(opener, voice, plan, key, payload):
    settings = {"model_id": payload["model_id"], "language_code": payload["language_code"]}
    if "pronunciation_dictionary_locators" in payload:
        settings["pronunciation_dictionary_locators"] = payload["pronunciation_dictionary_locators"]
    inputs = [{"text": payload["text"], "voice_id": voice}]
    started = time.monotonic()
    if plan["transport"] == "websocket":
        result = capture_websocket(plan["endpoint"], voice, key, settings, inputs, started)
    else:
        result = capture_http(opener, plan["endpoint"], key, settings, inputs, started)
    pcm = result[0]
    if not pcm or len(pcm) % 2 or pcm.startswith((b"RIFF", b"ID3", b"OggS")):
        raise ReferenceCaptureError("reference API returned empty or incomplete PCM16")
    return result


def write_index(path, index):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n")
    staging.replace(path)


def read_subset(path, expected, plan):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("reference case subset digest mismatch")
    selection = json.loads(data)
    if selection["registration_sha256"] != plan["registration_sha256"]:
        raise ValueError("reference case subset belongs to a different registration")
    return selection["cases"]


def reuse_references(paths, out, index, requests):
    """Carry forward original PCM for exactly the same recorded request."""
    accepted = {}
    waveforms = {}
    for path in paths:
        raw = path.read_bytes()
        previous = json.loads(raw)
        fields = ("registration_sha256", "route", "model_id", "output_format", "transport", "endpoint", "voice_id")
        if any(previous.get(field) != index[field] for field in fields):
            raise ValueError(f"Reusable captures must match the reference route, panel and voice: {path}")
        recorded_plan = path.with_name("request-plan.json").read_bytes()
        if sha256(recorded_plan).hexdigest() != previous["request_plan_sha256"]:
            raise ValueError(f"Reusable capture request plan digest mismatch: {path}")
        archived = {row["case"]: row for row in json.loads(recorded_plan)["requests"]}
        for row in previous["attempts"]:
            case = row["case"]
            if case in accepted or "error" in row:
                continue
            source, target = archived.get(case), requests.get(case)
            if source is None or (row["text"], row["controls"]) != (source["text"], source["payload"]):
                raise ValueError(f"Reusable capture controls changed: {case}")
            if target is None or (row["text"], row["controls"]) != (target["text"], target["payload"]):
                continue
            name = f"audio/{case}.wav"
            if row["file"] != name or not row.get("captured_at"):
                raise ValueError(f"Reusable capture WAV provenance is incomplete: {case}")
            data = (path.parent / name).read_bytes()
            if sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Reusable capture PCM digest mismatch: {case}")
            with wave.open(BytesIO(data), "rb") as pcm:
                if (pcm.getframerate(), pcm.getnchannels(), pcm.getsampwidth()) != (24000, 1, 2):
                    raise ValueError(f"Reusable capture PCM format mismatch: {case}")
            waveforms[name] = data
            accepted[case] = {**row, "reused_index_sha256": sha256(raw).hexdigest()}
    for name, data in waveforms.items():
        (out / name).write_bytes(data)
    return [accepted[case] for case in requests if case in accepted]


def capture(plan, voice, out, key, *, resume=False, cases=None, reuse_from=()):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", voice):
        raise ValueError("reference capture requires an explicit ElevenLabs voice ID")
    registered = {item["case"] for item in plan["requests"]}
    if cases is not None and (not cases or len(set(cases)) != len(cases) or set(cases) - registered):
        raise ValueError("reference case subset must contain unique registered cases")
    selected = registered if cases is None else set(cases)
    blocked = [item["case"] for item in plan["requests"] if item["case"] in selected and item.get("blocked_reason")]
    if blocked:
        raise ValueError(f"Provider pronunciation controls are pending for {', '.join(blocked)}")
    if resume and reuse_from:
        raise ValueError("Import original captures when creating the new reference receipt")
    if not resume:
        out.mkdir(mode=0o700)
    with (out / ".capture.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("reference capture is already running in this directory") from error
        return capture_locked(plan, voice, out, key, resume, selected, reuse_from)


def capture_locked(plan, voice, out, key, resume, selected, reuse_from=()):
    plan_path = out / "request-plan.json"
    path = out / "audio-index.json"
    if resume:
        if json.loads(plan_path.read_bytes()) != plan:
            raise ValueError("reference capture plan changed")
    else:
        (out / "audio").mkdir()
        write_index(plan_path, plan)
    total = len(plan["requests"])
    index = {field: plan[field] for field in ("registration_sha256", "route", "model_id", "output_format", "transport", "endpoint")}
    index.update(voice_id=voice, request_plan_sha256=sha256(plan_path.read_bytes()).hexdigest(),
                 expected_attempts=total)
    requests = {row["case"]: row for row in plan["requests"]}
    if resume:
        stored = json.loads(path.read_bytes())
        if any(stored.get(field) != value for field, value in index.items()):
            raise ValueError("reference capture index changed its plan, voice or model")
        attempts = stored["attempts"]
    else:
        attempts = reuse_references(reuse_from, out, index, requests)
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
    stage = "parity-matched-provider-input-repair" if plan.get("reference_input") else "parity-matched-provider-reference-capture"
    observatory = {"curriculum": "phosphor-voice", "stage": stage, "kind": "eval",
                   "title": f"Capture {plan['model_id']} listening references", "total": total,
                   "unit": "attempts", "resources": [f"path:{out.resolve()}"]}
    opener = build_opener(NoRedirect())
    passed = sum("error" not in row for row in attempts)
    report(workflow, **observatory, status="running", done=len(attempts), passed=passed,
           failed=len(attempts) - passed, log=f"Scheduled {len(selected)} of {total} registered cases.")
    try:
        for item in plan["requests"]:
            case = item["case"]
            if case not in selected:
                continue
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
                pcm, first_ms, total_ms, request_id = capture_pcm(opener, voice, plan, key, item["payload"])
            except HTTPError as error:
                row["error"] = f"reference API HTTP {error.code}"
                stop = error.code in STOP_STATUSES
                error.close()
            except ReferenceCaptureError as error:
                row["error"] = str(error)
                stop = error.stop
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
            report(workflow, **observatory, status="running", done=len(attempts), passed=passed,
                   failed=len(attempts) - passed,
                   log=f"{row['case']}: {row['error']}" if "error" in row else None)
            if stop:
                break
    finally:
        captured = {row["case"] for row in attempts if "error" not in row}
        selected_passed = len(captured & selected)
        complete = selected_passed == len(selected)
        status = "failed"
        if complete:
            status = "done" if passed == total else "waiting"
        report(workflow, **observatory, status=status, done=len(attempts), passed=passed,
               failed=len(attempts) - passed,
               log=f"Captured {selected_passed}/{len(selected)} scheduled and {passed}/{total} registered original PCM references. "
                   "The attempt index preserves failures and client request timing.")
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("plan", "capture"))
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--route", choices=ROUTES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--voice-id", default=os.environ.get("ELEVENLABS_REFERENCE_VOICE_ID"))
    parser.add_argument("--api-key-file", type=Path, help="Read the API key from a local one-line file")
    parser.add_argument("--resume", action="store_true", help="Retry failed and missing cases in the same capture")
    parser.add_argument("--case-subset", type=Path, help="Limit this capture to a registered case selection JSON file")
    parser.add_argument("--case-subset-sha256", help="Expected SHA-256 of the case selection JSON")
    parser.add_argument("--pronunciation-bindings", type=Path, help="Reviewed versioned dictionary bindings JSON")
    parser.add_argument("--pronunciation-bindings-sha256")
    parser.add_argument("--reuse-from", type=Path, action="append", default=[],
                        help="Import matching original PCM from an existing reference audio index")
    args = parser.parse_args()
    if bool(args.case_subset) != bool(args.case_subset_sha256):
        parser.error("--case-subset and --case-subset-sha256 are required together")
    if bool(args.pronunciation_bindings) != bool(args.pronunciation_bindings_sha256):
        parser.error("--pronunciation-bindings and its SHA-256 are required together")
    bindings = None
    if args.pronunciation_bindings:
        source = args.pronunciation_bindings.read_bytes()
        if sha256(source).hexdigest() != args.pronunciation_bindings_sha256:
            parser.error("pronunciation bindings digest mismatch")
        bindings = json.loads(source)
    plan = prepare(args.registration, args.registration_sha256, args.route, pronunciation_bindings=bindings)
    if args.operation == "plan":
        if args.resume or args.case_subset or args.reuse_from:
            parser.error("--resume, --case-subset and --reuse-from require capture")
        with args.out.open("x") as stream:
            stream.write(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
        return 0
    if plan.get("reference_input") != COMPACT_REFERENCE_INPUT:
        parser.error("Prepare a compact provider registration with prepare_provider_cue_registration.py before capture")
    key = os.environ.get("ELEVENLABS_API_KEY") or os.environ.get("XI_API_KEY")
    if args.api_key_file:
        try:
            key = args.api_key_file.read_text().strip()
        except (OSError, UnicodeError):
            parser.error("could not read the ElevenLabs API key file")
        if not key or any(character.isspace() for character in key):
            parser.error("the ElevenLabs API key file must contain one key")
    if not key or not args.voice_id:
        parser.error("capture requires an ElevenLabs API key and an explicit reference voice ID")
    cases = read_subset(args.case_subset, args.case_subset_sha256, plan) if args.case_subset else None
    return 0 if capture(plan, args.voice_id, args.out, key, resume=args.resume, cases=cases,
                        reuse_from=args.reuse_from) else 1


if __name__ == "__main__":
    raise SystemExit(main())
