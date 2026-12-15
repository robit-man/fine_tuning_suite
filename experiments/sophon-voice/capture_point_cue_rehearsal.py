"""Render matched native point-cue and plain readings on contextual development texts."""

from argparse import ArgumentParser
from http.cookiejar import CookieJar
import json
from pathlib import Path
import re
from time import monotonic
from urllib.parse import urlsplit
from urllib.request import HTTPCookieProcessor, Request, build_opener

from audit_opening_breath import digest, read_pinned, words, write_json
from capture_phosphor_directed import write_pcm
from training_suite.observatory.client import report
from training_suite.sophon_speech import MARKUP, SAMPLE_RATE, validate_speech_text
from training_suite.training.sophon_voice.analysis_encoder import _json


POINT_CUES = {"sigh": "[sigh]", "laughter": "[laughter]"}
WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
MAX_PCM_BYTES = 60 * SAMPLE_RATE * 2


def insert_cue(text, word_index, cue):
    tokens = list(WORD.finditer(text))
    if not tokens or not 0 <= word_index <= len(tokens):
        raise ValueError("Cue position falls outside the registered text")
    position = tokens[word_index].start() if word_index < len(tokens) else len(text)
    marked = " ".join(value for value in (text[:position].rstrip(), POINT_CUES[cue], text[position:].lstrip()) if value)
    validate_speech_text(marked)
    if words(MARKUP.sub("", marked)) != words(text):
        raise ValueError("Adding the cue changed the spoken words")
    return marked


def register(args):
    source = read_pinned(args.source, args.source_sha256)
    cases = []
    for row in source["review"]:
        if row["fold"] != "development" or not row["cue_anchors"]:
            continue
        key, text = row["parent"], row["annotation"]
        if not re.fullmatch(r"[a-z0-9-]+", key):
            raise ValueError("Registered cue case requires an identifier")
        cases.append({"id": key, "text": text, "cue_anchors": row["cue_anchors"],
                      "original_audio_sha256": row["playback"]["sha256"], "source_actor": row["speaker"]})
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("The rehearsal requires distinct development texts")
    requests = []
    for case in cases:
        base = {"case": case["id"], "reference": case["text"]}
        requests.append({**base, "id": f"{case['id']}-plain", "arm": "plain", "text": case["text"]})
        for index, label in enumerate(case["cue_anchors"], 1):
            requests.append({**base, "id": f"{case['id']}-cue-{index}", "arm": "cue", **label,
                             "text": insert_cue(case["text"], label["word_index"], label["cue"])})
    write_json(args.out, {"scope": "Original Talker cue rehearsal on conversational development text",
                          "source_sha256": args.source_sha256, "cases": cases, "requests": requests})


def capture(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    url = urlsplit(args.endpoint)
    if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost") or not url.port or
            url.username or url.password or url.path or url.query or url.fragment):
        raise ValueError("Use the loopback origin of the evaluation lab")
    requests = plan["requests"]
    ids = {row["id"] for row in requests}
    if len(ids) != len(requests) or any(not re.fullmatch(r"[a-z0-9-]+", key) for key in ids):
        raise ValueError("Rehearsal IDs must be unique local filenames")
    args.out.mkdir(mode=0o700)
    (args.out / "audio").mkdir()
    source = args.out / "audio-index.json"
    workflow = args.workflow
    scope = dict(curriculum="phosphor-voice", stage=args.stage, kind="eval",
                 title="Capture matched native Talker point cues", total=len(requests), unit="waveforms",
                 resources=[f"path:{args.out}", f"port:{url.port}", *args.resource])
    client = build_opener(HTTPCookieProcessor(CookieJar()))
    with client.open(args.endpoint + "/api/status", timeout=8) as response:
        ready = json.load(response)
    if ready["sample_rate_hz"] != SAMPLE_RATE:
        raise ValueError("The lab does not report the original native sample rate")
    index = {"plan_sha256": args.plan_sha256, "route": "Direct lab synthesis with the original Talker and default clone",
             "lab_status": ready, "rows": []}
    for number, row in enumerate(requests, 1):
        report(workflow, **scope, status="running", done=number - 1, log=f"Rendering {row['id']} through the original Talker.")
        payload = json.dumps({"text": row["text"], "voice": "stock"}).encode()
        take = {**row, "status": "failed"}
        started = monotonic()
        try:
            request = Request(args.endpoint + "/api/speech", data=payload,
                              headers={"Content-Type": "application/json", "Origin": args.endpoint})
            with client.open(request, timeout=70) as response:
                if response.headers.get("X-Sample-Rate") != str(SAMPLE_RATE):
                    raise ValueError("The Talker capture returned a different sample rate")
                first = response.read(2)
                first_ms = round((monotonic() - started) * 1000, 2)
                pcm = first + response.read(MAX_PCM_BYTES)
                if not first or len(pcm) % 2 or len(pcm) > MAX_PCM_BYTES:
                    raise ValueError("The native capture returned incomplete PCM")
            path = args.out / "audio" / (row["id"] + ".wav")
            write_pcm(path, pcm)
            take.update(status="captured", path=str(path.relative_to(args.out)), sha256=digest(path),
                        samples=len(pcm) // 2, request_to_first_pcm_ms=first_ms)
        except (OSError, ValueError) as exc:
            take["error"] = f"{type(exc).__name__}: {exc}"
        index["rows"].append(take)
        _json(source, index)
    passed = sum(row["status"] == "captured" for row in index["rows"])
    report(workflow, **scope, status="done", done=len(requests), passed=passed, failed=len(requests)-passed,
           log=f"Recorded all {len(requests)} native cue and plain synthesis attempts with {passed} original waveforms.")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(required=True)
    plan = sub.add_parser("register")
    plan.add_argument("--source", type=Path, required=True)
    plan.add_argument("--source-sha256", required=True)
    plan.add_argument("--out", type=Path, required=True)
    plan.set_defaults(run=register)
    live = sub.add_parser("capture")
    live.add_argument("--plan", type=Path, required=True)
    live.add_argument("--plan-sha256", required=True)
    live.add_argument("--endpoint", required=True)
    live.add_argument("--out", type=Path, required=True)
    live.add_argument("--workflow", default="phosphor-voice-point-cue-rehearsal")
    live.add_argument("--stage", default="expression-native-cue-rehearsal")
    live.add_argument("--resource", action="append", default=[])
    live.set_defaults(run=capture)
    args = cli.parse_args()
    args.run(args)
