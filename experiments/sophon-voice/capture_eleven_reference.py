"""Prepare and capture the registered ElevenLabs listening references."""

import argparse
from datetime import datetime, timezone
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


def capture(plan, voice, out, key):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", voice):
        raise ValueError("reference capture requires an explicit ElevenLabs voice ID")
    out.mkdir(mode=0o700)
    (out / "audio").mkdir()
    plan_path = out / "request-plan.json"
    write_index(plan_path, plan)
    total = len(plan["requests"])
    index = {field: plan[field] for field in ("registration_sha256", "route", "model_id", "output_format")}
    index.update(voice_id=voice, request_plan_sha256=sha256(plan_path.read_bytes()).hexdigest(),
                 expected_attempts=total, attempts=[])
    path = out / "audio-index.json"
    workflow = f"phosphor-voice-reference-{plan['route']}-{out.name}"
    observatory = {"curriculum": "phosphor-voice", "stage": "parity-qualification", "kind": "eval",
                   "title": f"Capture {plan['model_id']} listening references", "total": total,
                   "unit": "attempts", "resources": [f"path:{out.resolve()}"]}
    opener = build_opener(NoRedirect())
    report(workflow, **observatory, status="running", done=0)
    passed = 0
    try:
        for item in plan["requests"]:
            relative = f"audio/{item['case']}.wav"
            row = {"case": item["case"], "text": item["text"], "controls": item["payload"],
                   "captured_at": datetime.now(timezone.utc).isoformat(), "error": "capture unfinished"}
            index["attempts"].append(row)
            write_index(path, index)
            stop = False
            try:
                pcm, first_ms, total_ms, request_id = capture_pcm(opener, voice, plan["endpoint_suffix"],
                                                                 key, item["payload"])
            except HTTPError as error:
                row["error"] = f"reference API HTTP {error.code}"
                stop = error.code in (401, 402, 403, 429)
                error.close()
            except (URLError, OSError, ValueError, http.client.HTTPException) as error:
                row["error"] = f"reference capture failed ({type(error).__name__})"
            else:
                with wave.open(str(out / relative), "wb") as audio:
                    audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                    audio.writeframes(pcm)
                row.update(file=relative, sha256=sha256((out / relative).read_bytes()).hexdigest(),
                           request_to_first_pcm_bytes_ms=first_ms, request_to_last_pcm_bytes_ms=total_ms,
                           provider_request_id=request_id)
                del row["error"]
                passed += 1
            write_index(path, index)
            done = len(index["attempts"])
            report(workflow, **observatory, status="running", done=done, passed=passed, failed=done - passed,
                   log=f"{row['case']}: {row['error']}" if "error" in row else None)
            if stop:
                break
    finally:
        done = len(index["attempts"])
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
    args = parser.parse_args()
    plan = prepare(args.registration, args.registration_sha256, args.route)
    if args.operation == "plan":
        with args.out.open("x") as stream:
            stream.write(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
        return 0
    key = os.environ.get("ELEVENLABS_API_KEY") or os.environ.get("XI_API_KEY")
    if not key or not args.voice_id:
        parser.error("capture requires an ElevenLabs API key in the environment and an explicit reference voice ID")
    return 0 if capture(plan, args.voice_id, args.out, key) else 1


if __name__ == "__main__":
    raise SystemExit(main())
