"""Exercise native response generation and opt-in Talker pacing on paired routes."""

from argparse import ArgumentParser
from datetime import date
from hashlib import sha256
import json
from os.path import relpath
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.signal import resample_poly

from audit_opening_breath import digest, read_pinned, words, write_json
from audit_segment_playout import SILENCE_RMS, drive, metric
from render_native_segment_pause import RATE, save_pcm
from report_segment_playout import verify_monitor
from run_prism_intent_replay import events, isolated_replay_sinks
from training_suite.sophon_speech import MARKUP, POINT_TAGS, SPAN_TAGS, SophonSpeech


def spoken_words(actual):
    def strip_known_cue(match):
        text = match.group()
        tag = text.removeprefix("<").removeprefix("/").removesuffix(">")
        if text in POINT_TAGS or (text.startswith("<") and tag in SPAN_TAGS):
            return ""
        return text

    return words(MARKUP.sub(strip_known_cue, actual))


def contains_words(actual, expected):
    sequence, target = spoken_words(actual), words(expected)
    return bool(target) and any(sequence[k:k+len(target)] == target for k in range(len(sequence) - len(target) + 1))


def prepare(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    requests = {case["id"]: case["request"] for case in plan["cases"]}
    requests["interrupt"] = plan["interrupt"]["request"]
    client = SophonSpeech(args.talker, timeout_s=30)
    args.out.mkdir(mode=0o700)
    audio = {}
    for key, text in requests.items():
        pcm = b"".join(client.frames(text, "en"))
        if not any(pcm):
            raise ValueError(f"Empty original Talker speech for {key}")
        path = args.out / f"{key}.wav"
        save_pcm(path, pcm)
        resampled = resample_poly(np.frombuffer(pcm, dtype="<i2").astype(np.float64), 2, 3)
        input_pcm = args.out / f"{key}.pcm"
        input_pcm.write_bytes(np.clip(np.rint(resampled), -32768, 32767).astype("<i2").tobytes())
        audio[key] = {"native_sha256": digest(path), "input_sha256": digest(input_pcm)}
    write_json(args.out / "manifest.json", {"plan_sha256": args.plan_sha256, "audio": audio})


def capture(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    inputs = read_pinned(args.inputs, args.inputs_sha256)
    if inputs["plan_sha256"] != args.plan_sha256:
        raise ValueError("The acoustic inputs belong to a different request panel")
    pcm = {}
    for key, info in inputs["audio"].items():
        path = args.inputs.parent / f"{key}.pcm"
        pcm[key] = path.read_bytes()
        if sha256(pcm[key]).hexdigest() != info["input_sha256"]:
            raise ValueError(f"The registered spoken input changed: {key}")
    args.worker_events.touch(exist_ok=True)
    args.out.mkdir(mode=0o700)
    attempts = []
    with isolated_replay_sinks() as (source, sink), (args.out / "attempts.jsonl").open("x") as log:
        for case in plan["cases"]:
            modes = ("ordinary", "interrupt") if case["id"] == plan["interrupt"]["case"] else ("ordinary",)
            for mode in modes:
                for arm in case["arm_order"]:
                    directory = args.out / f"{case['id']}-{mode}-{arm}"
                    directory.mkdir(mode=0o700)
                    config = SimpleNamespace(client_python=args.client_python, deployed_suite=args.deployed_suite,
                                             vad=args.vad, url=args.gateway if arm == "stock"
                                             else f"{args.gateway}/{case['variant']}", token=args.token,
                                             trace_final_text=True, first_output_timeout=args.response_timeout,
                                             playback_timeout=args.response_timeout)
                    with args.worker_events.open("rb") as worker:
                        worker.seek(0, 2)
                        rows, monitor, injected, error = drive(config, directory, pcm[case["id"]], pcm["interrupt"],
                                                               .25 if mode == "interrupt" else None, source, sink)
                        traces = [json.loads(line) for line in worker if line.strip()]
                    speaker = metric(rows, monitor, injected, [])
                    speaker.pop("generation_cancelled")
                    cancelled = any(row["type"] == "response.cancel"
                                    and row["generation"] == speaker["first_generation"] for row in rows)
                    public = {row["generation"]: row.get("text", "") for row in rows if row["type"] == "response.text.final"}
                    failed = [row["generation"] for row in rows
                              if row["type"] == "response.done" and row.get("status") == "error"]
                    target_generation = speaker["replacement_generation"] if mode == "interrupt" else speaker["first_generation"]
                    expected = plan["interrupt"]["expected"] if mode == "interrupt" else case["expected"]
                    observed = public.get(target_generation, "")
                    events_path = directory / "events.jsonl"
                    item = {"case": case["id"], "mode": mode, "arm": arm, "error": error,
                            "spoken_input_sha256": inputs["audio"][case["id"]]["input_sha256"],
                            "interruption_injected_ns": injected,
                            "client_events_sha256": digest(events_path) if events_path.is_file() else None,
                            "monitor_sha256": digest(directory / "monitor.wav"),
                            "public_replies": public, "expected_word_sequence_present": contains_words(observed, expected),
                            "server_cancel_observed": cancelled, "failed_generations": failed,
                            "worker_streams": traces, **speaker}
                    print(json.dumps(item), file=log, flush=True)
                    attempts.append(item)
                    print(f"progress {len(attempts)}/{2 * (1 + len(plan['cases']))} {case['id']} {mode} {arm}", flush=True)
    write_json(args.out / "summary.json", {"scope": "Native response model, deployed client, recorded input and Pulse monitor",
                                          "plan_sha256": args.plan_sha256, "inputs_sha256": args.inputs_sha256,
                                          "response_observation_timeout_s": args.response_timeout, "attempts": attempts})


def review(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    capture = read_pinned(args.capture, args.capture_sha256)
    if capture["plan_sha256"] != args.plan_sha256:
        raise ValueError("Review requires the same registration as the response capture")
    expected = {case["id"]: case["expected"] for case in plan["cases"]}
    args.out.mkdir(mode=0o700)
    tracks, unavailable = [], []
    for item in capture["attempts"]:
        key = f"{item['case']}-{item['mode']}-{item['arm']}"
        directory = args.capture.parent / key
        interrupted = item["mode"] == "interrupt"
        generation = item["replacement_generation"] if interrupted else item["first_generation"]
        if generation is None:
            unavailable.append(key)
            continue
        event_path = directory / "events.jsonl"
        if digest(event_path) != item["client_events_sha256"] or digest(directory / "monitor.wav") != item["monitor_sha256"]:
            raise ValueError(f"Native gateway capture changed: {key}")
        opened = next(row["monotonic_ns"] for row in events(event_path)
                      if row["type"] == "client.playback_opened" and row["generation"] == generation)
        pcm, clock = verify_monitor(directory)
        active = [block for block in clock if block["received_ns"] >= opened and block["rms"] >= SILENCE_RMS]
        if not active:
            unavailable.append(key)
            continue
        start = max(0, active[0]["sample"] - RATE // 5)
        end = min(len(pcm) // 2, active[-1]["sample"] + active[-1]["samples"] + RATE // 5)
        wav = args.out / f"{key}.wav"
        save_pcm(wav, pcm[start*2:end*2])
        tracks.append({"parent": key, "speaker": "original-talker-clone", "review_stratum": item["arm"],
                       "annotation": plan["interrupt"]["expected"] if interrupted else expected[item["case"]],
                       "seconds": (end - start) / RATE, "playback": {"file": wav.name, "sha256": digest(wav)}})
    write_json(args.out / "manifest.json", {"audio_origin": "native response speech at the Pulse monitor",
                                          "capture_sha256": args.capture_sha256, "review": tracks,
                                          "registered": len(capture["attempts"]), "unavailable": unavailable})


def recognize(args):
    review_data = read_pinned(args.inputs, args.inputs_sha256)
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    whisper = read_pinned(args.whisper, args.whisper_sha256)
    plan = read_pinned(args.whisper_plan, args.whisper_plan_sha256)
    if (ctc["input_sha256"] != args.inputs_sha256 or plan["manifest_sha256"] != args.inputs_sha256
            or plan["inputs"]["ctc"] != args.ctc_sha256 or whisper["ctc_sha256"] != args.ctc_sha256
            or whisper["plan_sha256"] != args.whisper_plan_sha256):
        raise ValueError("Recognition must bind the frozen monitor capture")
    first, second = ({row["parent"]: row for row in receipt["rows"]} for receipt in (ctc, whisper))
    expected = {entry["parent"] for entry in review_data["review"]}
    if any(index.keys() != expected or len(index) != len(receipt["rows"])
           for index, receipt in zip((first, second), (ctc, whisper), strict=True)):
        raise ValueError("Each recognizer must retain every registered playout recording")
    rows = []
    for entry in review_data["review"]:
        key, checksum = entry["parent"], entry["playback"]["sha256"]
        if first[key]["hash"] != checksum or second[key]["sha256"] != checksum:
            raise ValueError(f"Recognizers measured different playout for {key}")
        ctc_text, whisper_text = first[key].get("decoded") or "", second[key].get("transcript") or ""
        rows.append({"case": key, "reference": entry["annotation"], "ctc": ctc_text, "whisper": whisper_text,
                     "ctc_contains_reference": contains_words(ctc_text, entry["annotation"]),
                     "whisper_contains_reference": contains_words(whisper_text, entry["annotation"]),
                     "ctc_exact_reference": spoken_words(ctc_text) == words(entry["annotation"]),
                     "whisper_exact_reference": spoken_words(whisper_text) == words(entry["annotation"])})
    write_json(args.out, {"registered": review_data["registered"], "clock_receipts": {
        "ctc": args.ctc_sha256, "whisper": args.whisper_sha256}, "rows": rows,
        "capture_sha256": review_data["capture_sha256"], "unavailable": review_data["unavailable"]})


def presentation(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    captured = read_pinned(args.capture, args.capture_sha256)
    review_data = read_pinned(args.inputs, args.inputs_sha256)
    speech = read_pinned(args.recognition, args.recognition_sha256)
    if (captured["plan_sha256"] != args.plan_sha256 or review_data["capture_sha256"] != args.capture_sha256
            or speech["capture_sha256"] != args.capture_sha256):
        raise ValueError("Report evidence needs the same native gateway capture")
    attempts = {f"{row['case']}-{row['mode']}-{row['arm']}": row for row in captured["attempts"]}
    expected = {case["id"]: case["expected"] for case in plan["cases"]}
    for row in attempts.values():
        interrupted = row["mode"] == "interrupt"
        generation = row["replacement_generation"] if interrupted else row["first_generation"]
        observed = row["public_replies"].get(str(generation), "")
        target = plan["interrupt"]["expected"] if interrupted else expected[row["case"]]
        row["expected_word_sequence_present"] = contains_words(observed, target)
        row["exact_requested_words"] = spoken_words(observed) == words(target)
    transcripts = {row["case"]: row for row in speech["rows"]}
    examples = []
    for entry in review_data["review"]:
        key, playback = entry["parent"], entry["playback"]
        examples.append({"id": key, "reference": entry["annotation"],
                         "tracks": [{"label": f"{attempts[key]['arm'].title()} at the Pulse monitor",
                                     "path": playback["file"], "sha256": playback["sha256"],
                                     "transcript": transcripts[key]["whisper"], "transcript_source": "Whisper"}]})
    metrics = []
    for label, metric, exact in (
        ("Requested words in model's public reply", "expected_word_sequence_present", False),
        ("Requested words at the monitor · CTC", "ctc_contains_reference", False),
        ("Requested words at the monitor · Whisper", "whisper_contains_reference", False),
        ("Exact wording in model's public reply", "exact_requested_words", True),
        ("Exact wording at the monitor · CTC", "ctc_exact_reference", True),
        ("Exact wording at the monitor · Whisper", "whisper_exact_reference", True),
    ):
        detail = ("Full reply matches the registered words in order." if exact
                  else "The requested word sequence appears in the reply. Extra words are allowed in this diagnostic.")
        item = {"group": "Response and playout", "name": label,
                "detail": detail + " Supported speech cues are omitted."}
        for arm, column in (("stock", "baseline"), ("unit", "candidate")):
            keys = [key for key, row in attempts.items() if row["arm"] == arm]
            source = attempts if metric in {"expected_word_sequence_present", "exact_requested_words"} else transcripts
            item[column] = {"value": sum(source.get(key, {}).get(metric, False) for key in keys),
                            "denominator": len(plan["cases"]) + 1}
        metrics.append(item)
    write_json(args.out, {
        "schema": 1, "title": "Phosphor pacing through native response generation", "date": date.today().isoformat(),
        "scope": captured["scope"], "summary": "Paired spoken requests on one model with stock and unit-strength Talker routes.",
        "arms": {"baseline": "Stock", "candidate": "Unit strength"},
        "setup": [{"label": "Model", "value": "Pinned Phosphor native response checkpoint and adapter"},
                  {"label": "Voice", "value": "Original Talker with the pinned clone"},
                  {"label": "Audio path", "value": "Recorded input, current microphone client and Pulse monitor"}],
        "sources": {
            "gateway": {"label": "Native gateway capture", "path": relpath(args.capture, args.inputs.parent),
                        "sha256": args.capture_sha256},
            "recognition": {"label": "Independent monitor recognition", "path": relpath(args.recognition, args.inputs.parent),
                            "sha256": args.recognition_sha256},
        },
        "metrics": metrics,
        "method": ["Use the same spoken requests and response model for both arms.",
                   "Register an earlier run's timeouts before extending observation for diagnostic evidence.",
                   "Bind the monitor audio to independent recognizer outputs."],
        "qualifications": [{"name": "Physical conversation latency", "detail": "Requires the deployed microphone and speaker return."},
                           {"name": "Naturalness", "detail": "Requires independent blinded ratings."}],
        "audio": {"selection": "All captured target replies at the original monitor level.", "examples": examples},
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, handler, paths, pinned in (
        ("prepare", prepare, (), ("plan",)),
        ("capture", capture, ("worker-events", "client-python", "deployed-suite", "vad", "token"), ("plan", "inputs")),
        ("review", review, (), ("plan", "capture")),
        ("recognize", recognize, (), ("inputs", "ctc", "whisper", "whisper-plan")),
        ("presentation", presentation, (), ("plan", "capture", "inputs", "recognition")),
    ):
        command = commands.add_parser(name)
        for flag in (*paths, *pinned, "out"):
            command.add_argument(f"--{flag}", type=Path, required=True)
        for flag in pinned:
            command.add_argument(f"--{flag}-sha256", required=True)
        if name == "prepare":
            command.add_argument("--talker", required=True)
        elif name == "capture":
            command.add_argument("--gateway", required=True)
            command.add_argument("--response-timeout", type=float, default=85)
        command.set_defaults(handler=handler)
    args = parser.parse_args()
    args.handler(args)
