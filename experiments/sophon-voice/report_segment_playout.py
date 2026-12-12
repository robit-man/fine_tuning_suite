"""Verify captured Pulse monitor PCM and build the streaming playout report."""

from argparse import ArgumentParser
from datetime import date
import json
from pathlib import Path

import numpy as np

from audit_native_playout import compare_playout, read_wave
from audit_opening_breath import digest, read_pinned, write_json
from audit_segment_playout import DELAYS, SILENCE_RMS, metric
from render_native_segment_pause import save_pcm
from run_prism_intent_replay import events
from training_suite.sophon_speech import SAMPLE_RATE


def verify_monitor(directory):
    pcm = read_wave(directory / "monitor.wav")
    clock = json.loads((directory / "monitor-clock.json").read_text())
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    offset, previous = 0, 0
    for block in clock:
        end = offset + block["samples"]
        if (not offset < end <= len(samples) or block["sample"] != offset or block["received_ns"] < previous
                or not np.isclose(np.sqrt(np.mean(samples[offset:end] ** 2)), block["rms"], atol=1e-8, rtol=0)):
            raise ValueError(f"Monitor WAV differs from its sampled clock: {directory}")
        offset, previous = end, block["received_ns"]
    if offset != len(samples):
        raise ValueError(f"Monitor clock does not cover all output: {directory}")
    return pcm, clock


def analyze(args):
    captured = read_pinned(args.capture, args.capture_sha256)
    registered = {(condition, arm) for condition in DELAYS for arm in ("stock", "unit")}
    rows = {(row["condition"], row["arm"]): row for row in captured["cases"]}
    if rows.keys() != registered or len(rows) != len(captured["cases"]):
        raise ValueError("Playout receipt must contain every registered trial")
    args.out.mkdir(mode=0o700)
    examples, readings = [], []
    for (condition, arm), row in rows.items():
        directory = args.capture.parent / f"{condition}-{arm}"
        pcm, clock = verify_monitor(directory)
        verdict = metric(events(directory / "events.jsonl"), clock, row["injected_ns"], row["generated"])
        if any(verdict[key] != row[key] for key in verdict):
            raise ValueError(f"Playout metric changed: {directory}")
        completed = 1 if condition == "uninterrupted" and row["first_playback_ack"] else (
            2 if row["replacement_playback_ack"] else None
        )
        alignment = None
        for rendered in row["generated"]:
            file = directory / rendered["file"]
            if digest(file) != rendered["sha256"]:
                raise ValueError(f"Live Talker output differs from the capture receipt: {file}")
            if rendered["number"] == completed:
                alignment = compare_playout(read_wave(file), pcm)
        voiced = [block for block in clock if block["rms"] >= SILENCE_RMS]
        if voiced:
            start = max(0, voiced[0]["sample"] - SAMPLE_RATE // 5)
            end = voiced[-1]["sample"] + voiced[-1]["samples"] + SAMPLE_RATE // 5
            path = args.out / f"{condition}-{arm}.wav"
            save_pcm(path, pcm[2*start:2*end])
            examples.append({"id": f"{condition}-{arm}", "reference": f"{condition.capitalize()} · {arm} pacing",
                             "tracks": [{"label": "Pulse output monitor", "path": path.name, "sha256": digest(path)}]})
        readings.append({**row, "completed_playout_alignment": alignment,
                         "monitor_sha256": digest(directory / "monitor.wav"),
                         "monitor_clock_sha256": digest(directory / "monitor-clock.json"),
                         "events_sha256": digest(directory / "events.jsonl")})
    results = {"capture_sha256": args.capture_sha256, "cases": readings, "metrics": {}}
    metrics = []
    for arm in ("stock", "unit"):
        complete = [row for row in readings if row["arm"] == arm and row["error"] is None]
        cut = [row for row in complete if row["condition"] != "uninterrupted"]
        results["metrics"][arm] = {
            "followups": sum(row["replacement_playback_ack"] for row in cut),
            "cut": max((row["vad_to_abort_ms"] for row in cut if row["vad_to_abort_ms"] is not None), default=None),
            "tail": max((row["old_monitor_after_vad_ms"] for row in cut if row["old_monitor_after_vad_ms"] is not None),
                        default=None),
        }
    for name, field, unit, detail in (
        ("Replacement playback acknowledged", "followups", "", "Both registered interruptions are in the denominator."),
        ("Longest VAD to local player abort", "cut", "ms", "Measured on the deployed client event clock."),
        ("Latest old speech after detected interruption", "tail", "ms",
         "Time to the last active old-turn block observed on the Pulse monitor read clock."),
    ):
        item = {"group": "Interruption", "name": name, "unit": unit, "detail": detail}
        for arm, key in (("stock", "baseline"), ("unit", "candidate")):
            if results["metrics"][arm][field] is not None:
                item[key] = {"value": {"source": "verification", "pointer": f"/metrics/{arm}/{field}"}}
                if field == "followups":
                    item[key]["denominator"] = len(DELAYS) - 1
        metrics.append(item)
    output = args.out / "verification.json"
    write_json(output, results)
    write_json(args.out / "manifest.json", {
        "schema": 1, "title": "Phosphor pacing and conversation playout", "date": date.today().isoformat(),
        "scope": "Deployed microphone client, recorded input, live original Talker and isolated PipeWire/Pulse monitor.",
        "summary": "Listen to the output of the actual playback client during the original turn and an interruption.",
        "arms": {"baseline": "Stock", "candidate": "Unit strength"},
        "setup": [{"label": "Voice", "value": "Pinned original Talker baked clone"},
                  {"label": "Input", "value": "Frozen speech through the isolated Pulse capture route"}],
        "sources": {"verification": {"label": "Verified playout monitor and generation receipts",
                                     "path": output.name, "sha256": digest(output)}},
        "metrics": metrics, "audio": {"selection": "All available monitor recordings with outer silence trimmed.",
                                      "examples": examples},
        "method": ["Synthesize live output from the pinned Talker on both arms.",
                   "Inject the second speech fixture only after observing the original playback at the monitor.",
                   "Measure the generation fence and the last active old block, then verify the replacement PCM."],
        "qualifications": [{"name": "Physical conversation", "detail": "Requires an available physical mic, the deployed response model, and speaker return evidence."},
                           {"name": "Listener preference", "detail": "Requires independent blinded ratings."}],
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--capture-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    analyze(parser.parse_args())
