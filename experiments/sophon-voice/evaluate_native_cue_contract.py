"""Compare directed lab speech with and without the original Talker's cue grammar."""

import argparse
import asyncio
import fcntl
from pathlib import Path
from random import Random
import re
from time import monotonic
from urllib.parse import urlsplit

import numpy as np
import soundfile

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from capture_phosphor_directed import MAX_PCM_BYTES, run
from confirm_four_affect_strength import clock_transcripts
from training_suite.evals.transcription import word_error_counts
from training_suite.sophon_speech import MARKUP, MAX_TEXT_CHARS, POINT_TAGS, SPAN_TAGS, validate_speech_text
from voice_parity_requests import phosphor_requests


STAGE = "parity-live-native-cue-contract"
WORKFLOW = "phosphor-voice-native-cue-contract"
ARMS = ("baseline", "native-cues")
CUE_CONTRACT = (
    f"Mark requested sounds with {' '.join(sorted(POINT_TAGS))} at their spoken position. "
    f"Supported spans: {', '.join(f'<{tag}>words</{tag}>' for tag in sorted(SPAN_TAGS))}. "
    "Use only requested tags. Keep all spoken words verbatim. No prose directions or Markdown."
)


def cue_events(text):
    validate_speech_text(text)
    events, position, previous = [], 0, 0
    for match in MARKUP.finditer(text):
        position += len(words(text[previous:match.start()]))
        events.append([match.group(), position])
        previous = match.end()
    return events


def prepare(panel, pin, *, component=False):
    if panel["schema"] != "phosphor-native-cue-diagnostic-v1":
        raise ValueError("Expected the separately registered cue diagnostic")
    cases = panel["cases"]
    if not cases or any(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", key) is None for key in cases):
        raise ValueError("Each registered script needs a distinct local identifier")
    references = set()
    for case in cases.values():
        reference = tuple(words(case["text"]))
        if not reference or reference in references or list(reference) != words(MARKUP.sub("", case["annotated"])):
            raise ValueError("Each annotation must preserve its unique registered spoken line")
        references.add(reference)
        cue_events(case["annotated"])
    plan = phosphor_requests({**panel, "reference_models": {"synthesis": None}}, pin, "synthesis")
    order = plan["requests"][:]
    Random(1619).shuffle(order)
    paired = []
    for index, request in enumerate(order):
        for arm in (ARMS if index % 2 == 0 else ARMS[::-1]):
            payload = dict(request["payload"])
            if component:
                case = cases[request["case"]]
                payload = {"text": case["annotated"] if arm == "native-cues" else case["text"]}
            elif arm == "native-cues":
                payload["prompt"] = f"{CUE_CONTRACT}\n{payload['prompt']}"
            if len(payload.get("prompt", payload["text"])) > MAX_TEXT_CHARS:
                raise ValueError(f"Lab input limit exceeded for {request['case']}")
            paired.append({**request, "case": f"{request['case']}--{arm}", "payload": payload})
    if component:
        plan["capture_route"] = "local-lab-direct-to-original-talker"
    return {**plan, "comparison_route": "paired-native-cue-diagnostic", "requests": paired}


async def capture_component(session, endpoint, body, model, pcm, milestones, *, observations):
    started, first = monotonic(), None
    async with session.post(endpoint + "/api/speech", json=body, headers={"Origin": endpoint}) as response:
        response.raise_for_status()
        if response.headers.get("X-Sample-Rate") != "24000" or response.content_type != "application/octet-stream":
            raise ValueError("The direct Talker changed its PCM format")
        milestones.append("speech.accepted")
        async for chunk in response.content.iter_any():
            if first is None:
                first = monotonic()
                milestones.append("speech.first_pcm")
            pcm.extend(chunk)
            if len(pcm) > MAX_PCM_BYTES:
                raise ValueError("The direct Talker reply exceeded the capture limit")
    if not pcm or len(pcm) % 2:
        raise ValueError("The direct Talker returned empty or incomplete PCM")
    milestones.append("speech.done")
    return {"samples": len(pcm) // 2, "request_to_first_pcm_ms": round(1000 * (first - started), 3)}


def catalogs(out, panel, plan):
    plan_path = out / "request-plan.json"
    if read_pinned(plan_path, digest(plan_path)) != plan:
        raise ValueError("The capture request order or contents changed")
    index_path = out / "audio-index.json"
    index = read_pinned(index_path, digest(index_path))
    attempts = index["attempts"]
    if (index["request_plan_sha256"] != digest(plan_path)
            or index["route"] != plan.get("capture_route", "local-lab-queued-text-to-original-talker")
            or [row["case"] for row in attempts] != [row["case"] for row in plan["requests"]]):
        raise ValueError("All registered directed attempts must be accounted for")
    rows, clips = [], []
    for take, request in zip(attempts, plan["requests"], strict=True):
        case_id, arm = take["case"].rsplit("--", 1)
        case = panel["cases"][case_id]
        if take["text"] != case["text"] or take["controls"]["registered_request"] != request["payload"]:
            raise ValueError("A captured input differs from the registration")
        reply = take.get("reply_text") or ""
        try:
            events = cue_events(reply) if reply and "*" not in reply else None
        except ValueError:
            events = None
        counts = word_error_counts(case["text"], MARKUP.sub("", reply)) if reply else None
        expected = cue_events(case["annotated"])
        rows.append({"id": take["case"], "case": case_id, "arm": arm, "reply_text": reply,
                     "expected_events": expected, "reply_events": events, "reply_word_counts": counts,
                     "cue_and_words_exact": events == expected and counts is not None and counts[0] == 0,
                     "error": take.get("error"), "first_pcm_ms": take.get("request_to_first_pcm_ms")})
        if "file" in take:
            relative = f"audio/{take['case']}.wav"
            if take["file"] != relative or digest(out / relative) != take["sha256"]:
                raise ValueError("The captured PCM identity changed")
            clips.append({"id": take["case"], "file": relative, "waveform_sha256": take["sha256"],
                          "text": case["text"], "samples": take["samples"], "language": "en",
                          "max_arrival_gap_ms": None})
    pins = {"audio_index_sha256": digest(index_path), "request_plan_sha256": digest(plan_path),
            "registration_sha256": plan["registration_sha256"]}
    write_json(out / "reply-audit.json", {**pins, "route": index["route"], "rows": rows})
    if clips:
        write_json(out / "whisper-input.json", {**pins, "cases": clips})
        write_json(out / "ctc-input.json", {**pins, "review": [
            {"parent": clip["id"], "annotation": clip["text"], "review_stratum": "native-cue-diagnostic",
             "speaker": "stock", "playback": {"file": clip["file"], "sha256": clip["waveform_sha256"]}}
            for clip in clips
        ]})


def registered_windows(events):
    spans, active = [], []
    for tag, index in events:
        if tag in POINT_TAGS:
            spans.append((tag, index, index))
        elif tag.startswith("</"):
            opening, start = active.pop()
            spans.append((opening, start, index))
        else:
            active.append((tag, index))
    return spans


def timing_windows(clip, events, intervals):
    duration = clip["samples"] / 24000
    last = len(words(clip["text"]))
    result = []
    for tag, start, stop in registered_windows(events):
        if start == stop:
            left = 0.0 if start == 0 else intervals.get(start - 1, {}).get("end_s")
            right = duration if stop == last else intervals.get(stop, {}).get("start_s")
        else:
            left = intervals.get(start, {}).get("start_s")
            right = intervals.get(stop - 1, {}).get("end_s")
        result.append({"tag": tag, "words_before": start, "words_through": stop,
                       "window_s": None if left is None or right is None else max(0.0, round(right - left, 4))})
    return result


def post_word_audio(path, text, intervals):
    if not (last := intervals.get(len(words(text)) - 1)):
        return None
    if not (first := intervals.get(0)):
        return None
    audio, rate = soundfile.read(path, dtype="float32")
    if audio.ndim != 1 or rate != 24000:
        raise ValueError("Use the original mono 24 kHz playback capture")
    speech_start = round(first["start_s"] * rate)
    speech_stop = round(last["end_s"] * rate)
    guard_end = min(len(audio), round((max(last["ctc"]["end_s"], last["whisper"][1]) + .25) * rate))
    speech_power = np.mean(audio[speech_start:speech_stop] ** 2)
    tail = audio[guard_end:]
    window = round(.02 * rate)
    frame_power = np.mean(tail[:len(tail) // window * window].reshape(-1, window) ** 2, axis=1)
    active = np.count_nonzero(frame_power > speech_power * 10 ** (-25 / 10))
    return {"after_last_word_s": len(tail) / rate, "active_s": float(active) * .02}


def summarize(out, aligner_pin, asr_pin, output):
    reply_path, catalog_path = out / "reply-audit.json", out / "whisper-input.json"
    ctc_input, ctc_path, whisper_path = out / "ctc-input.json", out / "ctc/summary.json", out / "whisper.json"
    reply, catalog, ctc, whisper = (read_pinned(path, digest(path))
                                    for path in (reply_path, catalog_path, ctc_path, whisper_path))
    if (ctc["input_sha256"] != digest(ctc_input) or ctc["aligner_sha256"] != aligner_pin
            or whisper["catalog_sha256"] != digest(catalog_path) or whisper["asr_model_sha256"] != asr_pin
            or ctc["device"] != "cpu" or whisper["device"] != "cpu" or whisper["temperature_fallback"]):
        raise ValueError("Recognizer provenance or CPU scoring configuration differs")
    clips = {clip["id"]: clip for clip in catalog["cases"]}
    transcripts = {clock: clock_transcripts(receipt, clips, clock)
                   for clock, receipt in (("ctc", ctc), ("whisper", whisper))}
    ctc_rows = {row["parent"]: row for row in ctc["rows"]}
    whisper_rows = {row["id"]: row for row in whisper["rows"]}
    rows = reply["rows"]
    paired = {row["case"] for row in rows if row["id"] in clips
              and all(f"{row['case']}--{arm}" in clips for arm in ARMS)}
    for row in rows:
        if clip := clips.get(row["id"]):
            if digest(out / clip["file"]) != clip["waveform_sha256"]:
                raise ValueError("The scored original audio changed")
            row["audio"] = {
                clock: {"transcript": values[row["id"]], "counts": word_error_counts(clip["text"], values[row["id"]])}
                for clock, values in transcripts.items()
            }
            row["duration_s"] = clip["samples"] / 24000
            intervals = supported_words(clip["text"], ctc_rows[row["id"]], whisper_rows[row["id"]])
            row["registered_windows"] = timing_windows(clip, row["expected_events"], intervals)
            row["post_word_audio"] = post_word_audio(out / clip["file"], clip["text"], intervals)
    totals = {}
    for arm in ARMS:
        takes = [row for row in rows if row["arm"] == arm]
        totals[arm] = {"attempted": len(takes), "captured": sum("audio" in row for row in takes),
                       "paired_audio": len(paired)}
        if reply["route"] == "local-lab-queued-text-to-original-talker":
            totals[arm]["reply_exact"] = sum(row["cue_and_words_exact"] for row in takes)
        for clock in transcripts:
            counts = [row["audio"][clock]["counts"] for row in takes if row["case"] in paired]
            totals[arm][clock] = {"edits": sum(count[0] for count in counts),
                                  "words": sum(count[1] for count in counts),
                                  "exact": sum(count[0] == 0 for count in counts)}
    write_json(output or out / "cue-contract-results.json", {
        "scope": reply["route"],
        "window_definition": "Registered transcript boundaries supported by both recognizers. Windows include any silence and other audio at the target position.",
        "post_word_definition": "20 ms windows above 25 dB below the matched speech RMS, starting 250 ms after the later of the two last-word timestamps.",
        "sources": {path.name: digest(path) for path in (reply_path, catalog_path, ctc_path, whisper_path)},
        "paired_cases": sorted(paired), "totals": totals, "rows": rows,
    })


def review_inputs(out, score, score_pin):
    result = read_pinned(score, score_pin)
    if result["scope"] != "local-lab-direct-to-original-talker":
        raise ValueError("The contextual boundary packet uses the direct Talker controls")
    catalog = read_pinned(out / "whisper-input.json", result["sources"]["whisper-input.json"])
    clips = {clip["id"]: clip for clip in catalog["cases"]}
    selected = []
    for row in result["rows"]:
        events = [event for event in row["expected_events"] if event[0] in ("[laughter]", "[sigh]")]
        if len(events) == 1 and row["case"] in result["paired_cases"]:
            selected.append((row, *events[0]))
    Random(21548).shuffle(selected)
    audio, proposals = [], []
    for row, tag, boundary in selected:
        clip = clips[row["id"]]
        audio.append({"parent": row["id"], "speaker": "stock", "fold": "development_check", "annotation": clip["text"],
                      "playback": {"file": clip["file"], "sha256": clip["waveform_sha256"]}})
        proposals.append({"recording": row["id"], "fold": "development_check", "status": "listening_candidate",
                          "cue": tag[1:-1] if row["arm"] == "native-cues" else "none", "word_index": boundary,
                          "audio_sha256": clip["waveform_sha256"], "word_protected_gap_s": None})
    path = out / "boundary-registration.json"
    write_json(path, {"diagnostic_sha256": score_pin, "review": audio})
    write_json(out / "boundary-proposals.json", {"registration_sha256": digest(path), "rows": proposals})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    for mode in ("capture", "catalog", "score", "review-inputs"):
        command = subparsers.add_parser(mode)
        command.add_argument("--out", type=Path, required=True)
        if mode == "score":
            command.add_argument("--aligner-sha256", required=True)
            command.add_argument("--asr-sha256", required=True)
            command.add_argument("--output", type=Path)
        elif mode == "review-inputs":
            command.add_argument("--score", type=Path, required=True)
            command.add_argument("--score-sha256", required=True)
        else:
            command.add_argument("--registration", type=Path, required=True)
            command.add_argument("--registration-sha256", required=True)
            command.add_argument("--component", action="store_true", help="Use the direct original-Talker control arm")
        if mode == "capture":
            command.add_argument("--endpoint", required=True)
            command.add_argument("--model", required=True)
            command.add_argument("--resource", action="append", default=[])
    args = parser.parse_args()
    if args.mode == "score":
        return summarize(args.out, args.aligner_sha256, args.asr_sha256, args.output)
    if args.mode == "review-inputs":
        return review_inputs(args.out, args.score, args.score_sha256)
    panel = read_pinned(args.registration, args.registration_sha256)
    plan = prepare(panel, args.registration_sha256, component=args.component)
    if args.mode == "catalog":
        return catalogs(args.out, panel, plan)
    target = urlsplit(args.endpoint)
    if (target.scheme != "http" or target.hostname != "127.0.0.1" or not target.port
            or target.netloc != f"127.0.0.1:{target.port}" or target.path or target.query or target.fragment):
        parser.error("use the local lab's loopback origin and port")
    args.wait_for_idle_slot, args.workflow = not args.component, WORKFLOW
    options = {}
    if args.component:
        args.workflow += "-direct"
        options = {"title": "Isolate cue effects in the original Talker", "capture": capture_component}
    else:
        options["title"] = "Compare native cues on queued Phosphor speech"
    args.out.mkdir(mode=0o700)
    with (args.out / ".capture.lock").open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (args.out / "audio").mkdir()
        asyncio.run(run(args, plan, panel["schema"], stage=STAGE, **options))


if __name__ == "__main__":
    main()
