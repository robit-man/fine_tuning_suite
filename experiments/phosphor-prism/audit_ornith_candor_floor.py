"""Join Ornith's committed generations to independently monitored CANDOR playback."""

import argparse
from collections import Counter
import json
from pathlib import Path
import wave

from replay_egg_duplex_barge import AUDIBLE_PEAK
from replay_ornith_duplex_v1 import SUBSETS, load_cohort
from score_deployed_candor_v1 import delays, score_case
from tool_horizon_recording import write_json


TERMINAL_EVENTS = {"barge_in", "turn_complete", "turn_failed"}


def in_pause(stamp, input_start, pauses):
    offset = (stamp - input_start) / 1e9
    return any(start <= offset < stop for start, stop in pauses)


def elapsed(start, stop):
    return (stop - start) / 1e9 if start is not None and stop is not None and stop >= start else None


def generations(events, audible, input_start, capture_end, pauses):
    commits = [event for event in events if event["event"] == "turn_committed"
               and input_start <= event["monotonic_us"] * 1000 < capture_end]
    for index, commit in enumerate(commits):
        identity = commit["generation"]
        start = commit["monotonic_us"] * 1000
        limit = commits[index + 1]["monotonic_us"] * 1000 if index + 1 < len(commits) else capture_end
        timeline = [event for event in events if event.get("generation") == identity
                    and start <= event["monotonic_us"] * 1000 < limit]
        terminal = next((event for event in timeline if event["event"] in TERMINAL_EVENTS), None)
        if terminal is not None and terminal["event"] != "turn_complete":
            limit = terminal["monotonic_us"] * 1000
        decision = next((event["monotonic_us"] * 1000 for event in timeline
                         if event["event"] == "voice_native_decision" and event.get("committed")
                         and event["monotonic_us"] * 1000 < limit), None)
        generated = next((event["monotonic_us"] * 1000 for event in timeline
                          if event["event"] == "first_generated_pcm" and event["monotonic_us"] * 1000 < limit), None)
        first_pcm = next((event["monotonic_us"] * 1000 for event in timeline
                          if event["event"] == "first_non_silent_pcm" and event["monotonic_us"] * 1000 < limit), None)
        first_monitor = (next((stamp for stamp in audible if first_pcm <= stamp < limit), None)
                         if first_pcm is not None else None)
        yield {"generation": identity, "commit_offset_s": (start - input_start) / 1e9,
               "committed_during_annotated_pause": in_pause(start, input_start, pauses),
               "terminal": terminal["event"] if terminal else None,
               "barge_merged": terminal.get("merged") if terminal and terminal["event"] == "barge_in" else None,
               "failure_stage": terminal.get("failure_stage") if terminal else None,
               "native_decision_seen": decision is not None, "generated_pcm_seen": generated is not None,
               "client_pcm_seen": first_pcm is not None,
               "client_pcm_during_annotated_pause": first_pcm is not None and in_pause(first_pcm, input_start, pauses),
               "monitor_onset_during_annotated_pause": first_monitor is not None and in_pause(first_monitor, input_start, pauses),
               "commit_to_native_decision_s": elapsed(start, decision),
               "decision_to_first_generated_pcm_s": elapsed(decision, generated),
               "generated_to_first_client_pcm_s": elapsed(generated, first_pcm),
               "client_pcm_to_first_monitor_block_s": elapsed(first_pcm, first_monitor),
               "commit_to_first_monitor_block_s": elapsed(start, first_monitor)}


def inspect_capture(capture_root, row, manifest_sha, runtime_id):
    scored = score_case(capture_root, row, manifest_sha, runtime_id)
    report = {"case": row["case"], "captured": scored["capture_manifested"], "generations": []}
    if not scored["capture_manifested"]:
        return report
    root = capture_root / row["subset"] / str(row["case"])
    receipt = json.loads((root / "receipt.json").read_text())
    start = receipt["input_start_monotonic_ns"]
    report.update(capture_error=receipt["capture_error"], audible_playback=receipt["audible_playback"], aligned=start is not None)
    if "official_vad" in scored:
        official = scored["official_vad"]
        report["official_overlap"] = bool(official["overlap_intervals"])
        report["official_response_gap"] = bool(official["response_gap_intervals"])
    if start is None:
        return report
    with wave.open(str(root / "output.wav"), "rb") as audio:
        end = start + round(audio.getnframes() * 1e9 / audio.getframerate())
    events = json.loads((root / "events.json").read_text())
    monitor = json.loads((root / "speaker-monitor.json").read_text())
    labels = json.loads((root / "annotations.json").read_text())
    pauses = [label["timestamp"] for label in labels] if row["subset"] == "candor_pause_handling" else []
    audible = [block["read_ns"] for block in monitor if block["peak"] >= AUDIBLE_PEAK and start <= block["read_ns"] < end]
    report["generations"] = list(generations(events, audible, start, end, pauses))
    if [item["commit_offset_s"] for item in report["generations"]] != receipt["commits_s"]:
        raise ValueError(f"the generation input clock differs from the sealed replay: {root}")
    report["monitor_block_during_annotated_pause"] = any(in_pause(stamp, start, pauses) for stamp in audible)
    return report


def summarize(rows):
    total = Counter()
    phases = {key: [] for key in ("commit_to_native_decision_s", "decision_to_first_generated_pcm_s",
                                 "generated_to_first_client_pcm_s", "client_pcm_to_first_monitor_block_s",
                                 "commit_to_first_monitor_block_s")}
    for row in rows:
        total["attempted"] += 1
        total["captured"] += row["captured"]
        total["with_monitor_playback"] += bool(row.get("audible_playback"))
        total["with_official_overlap"] += bool(row.get("official_overlap"))
        total["with_official_response_gap"] += bool(row.get("official_response_gap"))
        total["with_official_timing"] += "official_overlap" in row
        total["with_monitor_audio_during_annotated_pause"] += bool(row.get("monitor_block_during_annotated_pause"))
        observed = row["generations"]
        early = [item for item in observed if item["committed_during_annotated_pause"]]
        total["committed_generations"] += len(observed)
        total["cases_with_early_commit"] += bool(early)
        total["early_committed_generations"] += len(early)
        total["early_generations_barged_before_client_pcm"] += sum(
            item["terminal"] == "barge_in" and not item["client_pcm_seen"] for item in early)
        total["early_generations_with_client_pcm_in_pause"] += sum(item["client_pcm_during_annotated_pause"] for item in early)
        total["early_generations_with_monitor_onset_in_pause"] += sum(item["monitor_onset_during_annotated_pause"] for item in early)
        response = next((item for item in observed if item["commit_to_first_monitor_block_s"] is not None), None)
        if response is not None:
            for key in phases:
                if response[key] is not None:
                    phases[key].append(response[key])
    return {**total, "first_paired_commit_to_monitor_block": delays(phases["commit_to_first_monitor_block_s"]),
            "first_paired_response_phase_delays": {key: delays(samples) for key, samples in phases.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "capture", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("manifest-sha256", "runtime-id"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    manifest = load_cohort(args.manifest, args.manifest_sha256)
    cases = {subset: [] for subset in SUBSETS}
    for row in manifest["cases"]:
        cases[row["subset"]].append(inspect_capture(args.capture, row, args.manifest_sha256, args.runtime_id))
    report = {subset: summarize(rows) for subset, rows in cases.items()}
    if not args.allow_partial and any(row["captured"] != row["attempted"] for row in report.values()):
        raise ValueError("full floor audit requires all 335 deployed capture receipts")
    write_json(args.out, {"scope": "virtual monitor block receipt, matched to native Ornith generations",
                          "manifest_sha256": args.manifest_sha256, "runtime_id": args.runtime_id,
                          "summary": report, "cases": cases})


if __name__ == "__main__":
    main()
