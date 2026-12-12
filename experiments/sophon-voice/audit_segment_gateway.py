"""Exercise native response generation and opt-in Talker pacing on paired routes."""

from argparse import ArgumentParser
from datetime import date
from hashlib import sha256
from io import BytesIO
import json
from math import gcd
from os.path import relpath
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import wave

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


def planned_interruptions(plan):
    if "interruptions" not in plan:
        original = plan["interrupt"]
        return {original["case"]: {**original, "input_id": "interrupt", "delay_seconds": .25}}
    interruptions = {}
    case_ids = {case["id"] for case in plan["cases"]}
    for trial in plan["interruptions"]:
        identifier = trial["case"]
        if identifier not in case_ids or identifier in interruptions or not 0 < trial["delay_seconds"] <= 10:
            raise ValueError("each interruption needs a distinct registered case and positive delay")
        interruptions[identifier] = {**trial, "input_id": f"interrupt-{identifier}"}
    return interruptions


def registered_requests(plan):
    entries = [(case["id"], case["request"]) for case in plan["cases"]]
    entries.extend((trial["input_id"], trial["request"]) for trial in planned_interruptions(plan).values())
    if len({identifier for identifier, _ in entries}) != len(entries):
        raise ValueError("duplicate spoken input identifier")
    if any(not re.fullmatch(r"[a-z0-9-]+", identifier) or not words(text) for identifier, text in entries):
        raise ValueError("spoken inputs require safe identifiers and nonempty requests")
    return dict(entries)


def gateway_pcm(pcm, sample_rate):
    if sample_rate == 16000:
        return pcm
    scale = gcd(sample_rate, 16000)
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    converted = resample_poly(samples, 16000 // scale, sample_rate // scale)
    return np.clip(np.rint(converted), -32768, 32767).astype("<i2").tobytes()


def prepare(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    requests = registered_requests(plan)
    client = SophonSpeech(args.talker, timeout_s=30, voice=args.caller_voice)
    args.out.mkdir(mode=0o700)
    audio = {}
    for count, (key, text) in enumerate(requests.items(), 1):
        pcm = b"".join(client.frames(text, "en"))
        if not any(pcm):
            raise ValueError(f"Empty original Talker speech for {key}")
        path = args.out / f"{key}.wav"
        save_pcm(path, pcm)
        input_pcm = args.out / f"{key}.pcm"
        input_pcm.write_bytes(gateway_pcm(pcm, RATE))
        audio[key] = {"native_sha256": digest(path), "input_sha256": digest(input_pcm)}
        print(f"progress {count}/{len(requests)} {key}", flush=True)
    write_json(args.out / "manifest.json", {"plan_sha256": args.plan_sha256, "caller_voice": args.caller_voice,
                                            "audio": audio})


def import_caller(args):
    """Stage pinned recorded requests for the existing lexical screen."""
    requests = registered_requests(read_pinned(args.plan, args.plan_sha256))
    source = read_pinned(args.recordings, args.recordings_sha256)
    if not isinstance(source, dict):
        raise ValueError("caller recordings must be a JSON object")
    caller = source.get("caller_voice")
    recordings = source.get("recordings")
    if not isinstance(caller, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", caller):
        raise ValueError("recordings require a stable caller identifier")
    if not isinstance(recordings, dict) or not recordings or not recordings.keys() <= requests.keys():
        raise ValueError("recordings must cover one or more registered caller requests")
    if args.out.exists():
        raise FileExistsError(args.out)

    with TemporaryDirectory(prefix=".caller-import-", dir=args.out.parent) as scratch:
        output = Path(scratch) / "caller"
        output.mkdir(mode=0o700)
        audio = {}
        for key, item in recordings.items():
            filename = item.get("file") if isinstance(item, dict) else None
            if not isinstance(filename, str) or not filename.endswith(".wav") or Path(filename).name != filename:
                raise ValueError(f"caller WAV must be adjacent to the source manifest for {key}")
            raw = (args.recordings.parent / filename).read_bytes()
            fingerprint = sha256(raw).hexdigest()
            if fingerprint != item.get("sha256"):
                raise ValueError(f"caller WAV digest changed for {key}")
            with wave.open(BytesIO(raw), "rb") as wav:
                rate, frames = wav.getframerate(), wav.getnframes()
                if not (16000 <= rate <= 48000 and 0 < frames <= 25 * rate
                        and wav.getnchannels() == 1 and wav.getsampwidth() == 2):
                    raise ValueError(f"Use mono PCM16 WAV at 16–48 kHz, up to 25 seconds, for {key}")
                pcm = wav.readframes(frames)
            if len(pcm) != frames * 2 or not any(pcm):
                raise ValueError(f"caller WAV is incomplete or silent for {key}")
            (output / f"{key}.wav").write_bytes(raw)
            converted = gateway_pcm(pcm, rate)
            (output / f"{key}.pcm").write_bytes(converted)
            audio[key] = {"native_sha256": fingerprint, "input_sha256": sha256(converted).hexdigest(),
                          "source_sample_rate_hz": rate}

        plan = output / "input-plan.json"
        write_json(plan, {"original_plan_sha256": args.plan_sha256, "interruptions": [],
                          "cases": [{"id": key, "request": requests[key]} for key in audio]})
        write_json(output / "manifest.json", {"plan_sha256": digest(plan), "original_plan_sha256": args.plan_sha256,
                                              "source_manifest_sha256": args.recordings_sha256,
                                              "route": "recorded caller WAV", "caller_voice": caller, "audio": audio})
        output.rename(args.out)


def read_inputs(args, requests):
    inputs = read_pinned(args.inputs, args.inputs_sha256)
    if inputs["plan_sha256"] != args.plan_sha256 or inputs["audio"].keys() != requests.keys():
        raise ValueError("the acoustic inputs belong to a different request panel")
    pcm = {}
    for key, info in inputs["audio"].items():
        pcm[key] = (args.inputs.parent / f"{key}.pcm").read_bytes()
        if sha256(pcm[key]).hexdigest() != info["input_sha256"]:
            raise ValueError(f"the registered spoken input changed: {key}")
    return inputs, pcm


def screen_inputs(args):
    from faster_whisper import WhisperModel, __version__

    from training_suite.evals.transcription import word_error_rate

    requests = registered_requests(read_pinned(args.plan, args.plan_sha256))
    inputs, pcm = read_inputs(args, requests)
    if digest(args.asr / "model.bin") != args.asr_sha256:
        raise ValueError("the input recognizer weights changed")
    recognizer = WhisperModel(str(args.asr), device="cpu", compute_type="int8", cpu_threads=3, local_files_only=True)
    rows = []
    for count, (key, request) in enumerate(requests.items(), 1):
        audio = np.frombuffer(pcm[key], dtype="<i2").astype(np.float32) / 32768
        segments, _ = recognizer.transcribe(audio, language="en", beam_size=3, condition_on_previous_text=False)
        transcription = " ".join(segment.text.strip() for segment in segments)
        expected, observed = words(request), words(transcription)
        error = word_error_rate(" ".join(expected), " ".join(observed))
        rows.append({"id": key, "source_pcm_sha256": inputs["audio"][key]["input_sha256"], "registered_words": request,
                     "heard_words": transcription, "exact": expected == observed,
                     "word_edits": round(error * len(expected)), "seconds": len(audio) / 16000})
        print(f"progress {count}/{len(requests)} {key}", flush=True)
    write_json(args.out, {"plan_sha256": args.plan_sha256, "input_manifest_sha256": args.inputs_sha256,
                          "scorer": {"version": __version__, "model_sha256": args.asr_sha256,
                                     "device": "CPU INT8", "beam_size": 3}, "rows": rows})


def require_caller_screen(args, inputs, requests):
    if not args.caller_screen or not args.caller_screen_sha256:
        raise ValueError("checkpoint comparison requires the pinned caller word screen")
    screen = read_pinned(args.caller_screen, args.caller_screen_sha256)
    if screen["plan_sha256"] != args.plan_sha256 or screen["input_manifest_sha256"] != args.inputs_sha256:
        raise ValueError("the caller screen belongs to different inputs")
    rows = screen["rows"]
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows) or by_id.keys() != requests.keys():
        raise ValueError("the caller screen must cover every registered input once")
    for key, request in requests.items():
        row = by_id[key]
        if (row["exact"] is not True or row["registered_words"] != request or words(row["heard_words"]) != words(request)
                or row["source_pcm_sha256"] != inputs["audio"][key]["input_sha256"]):
            raise ValueError(f"the caller word screen did not qualify {key}")


def verify_checkpoint_gateways(args):
    if not args.checkpoint_proof or not args.checkpoint_proof_sha256:
        raise ValueError("checkpoint comparison requires pinned profiles and gateway readiness")
    proof = read_pinned(args.checkpoint_proof, args.checkpoint_proof_sha256)

    def pinned(item):
        return read_pinned(args.checkpoint_proof.parent / item["file"], item["sha256"])

    selection = pinned(proof["selection"])
    fit = pinned(proof["fit_profile"])
    if selection["parent_profile_sha256"] != proof["fit_profile"]["sha256"]:
        raise ValueError("the selected checkpoint belongs to a different fit profile")
    if not selection.get("completed_fit") or selection["adapter_sha256"] != selection["completed_fit"]["adapter_sha256"]:
        raise ValueError("gateway qualification requires the adapter selected by the completed fit")
    arm_inputs = (("parent", args.gateway, fit["qwen4"]["adapter"]["sha256"]),
                  ("candidate", args.candidate_gateway, selection["adapter_sha256"]))
    profiles, runtimes, adapters = [], [], {}
    for arm, url, adapter in arm_inputs:
        profile, ready = (pinned(proof[arm][name]) for name in ("profile", "ready"))
        if (profile["qwen4"].pop("adapter")["sha256"] != adapter or ready.pop("native_attention_adapter_sha256") != adapter
                or ready.pop("url") != url or ready.get("status") != "ready"):
            raise ValueError(f"{arm} gateway did not load the registered response adapter")
        for field in ("model", "connector", "donor_config"):
            if profile[field] != fit[field]:
                raise ValueError(f"{arm} gateway changed the fit's {field}")
        profiles.append(profile)
        runtimes.append(ready)
        adapters[arm] = adapter
    if profiles[0] != profiles[1] or runtimes[0] != runtimes[1]:
        raise ValueError("parent and candidate gateways must use matched profiles and runtime settings")
    return {"proof_sha256": args.checkpoint_proof_sha256, "selection_sha256": proof["selection"]["sha256"],
            "fit_profile_sha256": proof["fit_profile"]["sha256"], "adapters": adapters}


def capture(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    checkpoint = plan.get("comparison") == "checkpoint"
    candidate_gateway = getattr(args, "candidate_gateway", None)
    if checkpoint != bool(candidate_gateway) or (checkpoint and args.gateway == candidate_gateway):
        raise ValueError("checkpoint comparison requires distinct parent and candidate gateways")
    identity = verify_checkpoint_gateways(args) if checkpoint else None
    requests = registered_requests(plan)
    inputs, pcm = read_inputs(args, requests)
    if checkpoint:
        require_caller_screen(args, inputs, requests)
    args.worker_events.touch(exist_ok=True)
    args.out.mkdir(mode=0o700)
    attempts = []
    interruptions = planned_interruptions(plan)
    total = 2 * (len(plan["cases"]) + len(interruptions))
    with isolated_replay_sinks() as (source, sink), (args.out / "attempts.jsonl").open("x") as log:
        for case in plan["cases"]:
            if sorted(case["arm_order"]) != ["stock", "unit"]:
                raise ValueError("gateway case must run once per comparison arm")
            modes = ("ordinary", "interrupt") if case["id"] in interruptions else ("ordinary",)
            for mode in modes:
                followup = interruptions[case["id"]] if mode == "interrupt" else None
                for arm in case["arm_order"]:
                    directory = args.out / f"{case['id']}-{mode}-{arm}"
                    directory.mkdir(mode=0o700)
                    url, token = args.gateway, args.token
                    if arm == "unit":
                        if checkpoint:
                            url, token = candidate_gateway, args.candidate_token or token
                        else:
                            url = f"{url}/{case['variant']}"
                    config = SimpleNamespace(client_python=args.client_python, deployed_suite=args.deployed_suite,
                                             vad=args.vad, url=url, token=token,
                                             trace_final_text=True, first_output_timeout=args.response_timeout,
                                             playback_timeout=args.response_timeout)
                    with args.worker_events.open("rb") as worker:
                        worker.seek(0, 2)
                        second = pcm[followup["input_id"]] if followup else None
                        delay = followup["delay_seconds"] if followup else None
                        rows, monitor, injected, error = drive(config, directory, pcm[case["id"]], second,
                                                               delay, source, sink)
                        traces = [json.loads(line) for line in worker if line.strip()]
                    speaker = metric(rows, monitor, injected, [])
                    speaker.pop("generation_cancelled")
                    cancelled = any(row["type"] == "response.cancel"
                                    and row["generation"] == speaker["first_generation"] for row in rows)
                    public = {row["generation"]: row.get("text", "") for row in rows if row["type"] == "response.text.final"}
                    failed = [row["generation"] for row in rows
                              if row["type"] == "response.done" and row.get("status") == "error"]
                    target_generation = speaker["replacement_generation"] if mode == "interrupt" else speaker["first_generation"]
                    expected = followup["expected"] if followup else case.get("expected")
                    observed = public.get(target_generation, "")
                    events_path = directory / "events.jsonl"
                    item = {"case": case["id"], "mode": mode, "arm": arm, "error": error,
                            "role": "replacement" if followup else case.get("role", "performance"),
                            "spoken_input_sha256": inputs["audio"][case["id"]]["input_sha256"],
                            "replacement_input_sha256": inputs["audio"][followup["input_id"]]["input_sha256"] if followup else None,
                            "interruption_injected_ns": injected,
                            "client_events_sha256": digest(events_path) if events_path.is_file() else None,
                            "monitor_sha256": digest(directory / "monitor.wav"),
                            "public_replies": public, "expected_word_sequence_present": contains_words(observed, expected) if expected else None,
                            "tool_proposals": sum(row["type"] == "response.tool.call" for row in rows),
                            "server_cancel_observed": cancelled, "failed_generations": failed,
                            "worker_streams": traces, **speaker}
                    print(json.dumps(item), file=log, flush=True)
                    attempts.append(item)
                    print(f"progress {len(attempts)}/{total} {case['id']} {mode} {arm}", flush=True)
    write_json(args.out / "summary.json", {"scope": "Native response model, deployed client, recorded input and Pulse monitor",
                                          "plan_sha256": args.plan_sha256, "inputs_sha256": args.inputs_sha256,
                                          "caller_screen_sha256": args.caller_screen_sha256 if checkpoint else None,
                                          "comparison": plan.get("comparison", "pacing"),
                                          "checkpoint_identity": identity,
                                          "response_observation_timeout_s": args.response_timeout, "attempts": attempts})


def review(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    capture = read_pinned(args.capture, args.capture_sha256)
    if capture["plan_sha256"] != args.plan_sha256:
        raise ValueError("Review requires the same registration as the response capture")
    cases = {case["id"]: case for case in plan["cases"]}
    interruptions = planned_interruptions(plan)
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
        case = cases[item["case"]]
        expected = interruptions[item["case"]]["expected"] if interrupted else case.get("expected")
        tracks.append({"parent": key, "speaker": "original-talker-clone", "review_stratum": item["arm"],
                       "annotation": expected or case["quote"], "expects_verbatim": bool(expected),
                       "feedback_focus": None if expected else case["feedback_focus"],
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
        verbatim = entry.get("expects_verbatim", True)
        rows.append({"case": key, "reference": entry["annotation"], "ctc": ctc_text, "whisper": whisper_text,
                     "ctc_contains_reference": contains_words(ctc_text, entry["annotation"]) if verbatim else None,
                     "whisper_contains_reference": contains_words(whisper_text, entry["annotation"]) if verbatim else None,
                     "ctc_exact_reference": spoken_words(ctc_text) == words(entry["annotation"]) if verbatim else None,
                     "whisper_exact_reference": spoken_words(whisper_text) == words(entry["annotation"]) if verbatim else None})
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
    cases = {case["id"]: case for case in plan["cases"]}
    interruptions = planned_interruptions(plan)
    checkpoint = plan.get("comparison") == "checkpoint"
    labels = {"stock": "Parent", "unit": "Selected checkpoint"} if checkpoint else {"stock": "Stock", "unit": "Unit strength"}
    for row in attempts.values():
        interrupted = row["mode"] == "interrupt"
        generation = row["replacement_generation"] if interrupted else row["first_generation"]
        observed = row["public_replies"].get(str(generation), "")
        target = interruptions[row["case"]]["expected"] if interrupted else cases[row["case"]].get("expected")
        row["expects_verbatim"] = bool(target)
        row["expected_word_sequence_present"] = contains_words(observed, target) if target else None
        row["exact_requested_words"] = spoken_words(observed) == words(target) if target else None
    transcripts = {row["case"]: row for row in speech["rows"]}
    examples = []
    for entry in review_data["review"]:
        key, playback = entry["parent"], entry["playback"]
        context = entry["annotation"]
        if focus := entry.get("feedback_focus"):
            context = f'Caller quoted "{context}". {focus}'
        examples.append({"id": key, "reference": context,
                         "tracks": [{"label": f"{labels[attempts[key]['arm']]} at the Pulse monitor",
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
            keys = [key for key, row in attempts.items() if row["arm"] == arm and row["expects_verbatim"]]
            source = attempts if metric in {"expected_word_sequence_present", "exact_requested_words"} else transcripts
            item[column] = {"value": sum(bool(source.get(key, {}).get(metric)) for key in keys),
                            "denominator": len(keys)}
        metrics.append(item)
    if checkpoint:
        gateway_metrics = [
            {"group": "Response and playout", "name": "Trials with unrequested tool proposals",
             "detail": "The deployed client records native tool proposals on each registered turn."},
            {"group": "Interruption", "name": "Exact replacement after observed cancellation",
             "detail": "Counts cancellation, replacement playback acknowledgement and exact replacement text together."},
        ]
        for arm, column in (("stock", "baseline"), ("unit", "candidate")):
            rows = [row for row in attempts.values() if row["arm"] == arm]
            interrupted = [row for row in rows if row["mode"] == "interrupt"]
            gateway_metrics[0][column] = {"value": sum(row["tool_proposals"] > 0 for row in rows), "denominator": len(rows)}
            gateway_metrics[1][column] = {
                "value": sum(bool(row["server_cancel_observed"] and row["replacement_playback_ack"]
                                  and row["exact_requested_words"]) for row in interrupted),
                "denominator": len(interrupted),
            }
        metrics.extend(gateway_metrics)
    write_json(args.out, {
        "schema": 1, "title": "Phosphor quoted roles through the native gateway" if checkpoint
        else "Phosphor pacing through native response generation", "date": date.today().isoformat(),
        "scope": captured["scope"], "summary": "Matched quoted performances, delivery feedback and interruption across two response adapters."
        if checkpoint else "Paired spoken requests on one model with stock and unit-strength Talker routes.",
        "arms": {"baseline": labels["stock"], "candidate": labels["unit"]},
        "setup": [{"label": "Model", "value": "Same Phosphor response model with the parent and selected attention adapters" if checkpoint
                   else "Pinned Phosphor native response checkpoint and adapter"},
                  {"label": "Voice", "value": "Original Talker with the pinned clone"},
                  {"label": "Audio path", "value": "Recorded input, current microphone client and Pulse monitor"}],
        "sources": {
            "gateway": {"label": "Native gateway capture", "path": relpath(args.capture, args.inputs.parent),
                        "sha256": args.capture_sha256},
            "recognition": {"label": "Independent monitor recognition", "path": relpath(args.recognition, args.inputs.parent),
                            "sha256": args.recognition_sha256},
        },
        "metrics": metrics,
        "method": ["Use matched spoken requests and decoding settings across the two adapters." if checkpoint
                   else "Use the same spoken requests and response model for both arms.",
                   "Score exact wording for performances and replacements. Review feedback against the registered direction." if checkpoint
                   else "Register an earlier run's timeouts before extending observation for diagnostic evidence.",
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
        ("import-caller", import_caller, (), ("plan", "recordings")),
        ("screen", screen_inputs, ("asr",), ("plan", "inputs")),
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
            command.add_argument("--caller-voice", help="Named, registered voice for the recorded caller inputs")
        elif name == "screen":
            command.add_argument("--asr-sha256", required=True)
        elif name == "capture":
            command.add_argument("--gateway", required=True)
            command.add_argument("--candidate-gateway")
            command.add_argument("--candidate-token", type=Path)
            command.add_argument("--checkpoint-proof", type=Path)
            command.add_argument("--checkpoint-proof-sha256")
            command.add_argument("--caller-screen", type=Path)
            command.add_argument("--caller-screen-sha256")
            command.add_argument("--response-timeout", type=float, default=85)
        command.set_defaults(handler=handler)
    args = parser.parse_args()
    args.handler(args)
