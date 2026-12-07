"""Score the registered matched floor panel from sealed workstation captures."""

import argparse
from array import array
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfile
from sys import byteorder
import wave

from replay_egg_duplex_barge import AUDIBLE_PEAK, MAX_MONITOR_TAIL_MS
from score_tool_horizon import cluster_interval, verify_artifacts
from tool_horizon_recording import file_sha, write_json


CONTROL_KINDS = {"backchannel", "pause", "noise"}
MS = 1_000_000
REVIEW_FIELDS = ("review_id", "speaker", "speaker_sha256", "repair_from_s", "opening_request", "followup_request",
                 "expected_repair", "grounded_repair", "spoken_tool_or_control_syntax_events", "notes")
REVIEW_BINDING = REVIEW_FIELDS[:-3]
RUNTIMES = {
    "ornith-matched-duplex.v1": {
        "path": "events.json", "name": "event", "clock": "monotonic_us", "scale": 1000,
        "commit": "turn_committed", "start": "first_non_silent_pcm", "end": "turn_complete",
        "cancel": {"barge_in"}, "dispatch": "tool_call",
        "result": "tool_result", "reply": "voice_reply_prepared", "pcm": "first_generated_pcm",
    },
    "prism-matched-duplex.v1": {
        "path": "events.jsonl", "name": "type", "clock": "monotonic_ns", "scale": 1,
        "commit": "input.committed", "start": "client.playback_opened", "end": "playback.acknowledged",
        "drain": "client.playback_drained", "cancel": {"response.cancel", "client.playback_aborted"},
        "dispatch": "response.tool.call",
        "result": "tool.result", "reply": "response.text.final", "pcm": "client.first_pcm_received",
        "speech_detected": "client.speech_detected",
    },
}


def load_panel(panel, registration, cases_path, gates_path):
    registered = json.loads(registration.read_text())
    audio = json.loads(panel.with_name("audio-identity.json").read_text())
    cases = json.loads(panel.read_text())
    metadata = json.loads(cases_path.read_text())
    limits = json.loads(gates_path.read_text())["gates"]["duplex"]
    panel_sha = file_sha(panel)
    cases_sha = file_sha(cases_path)
    gates_sha = file_sha(gates_path)
    registered_gates = {digest for path, digest in registered["references_sha256"].items()
                        if Path(path).name == "CONVERSATION_GATES.json"}
    prompts_path = registration.with_name("caller-prompts.json")
    pairs = defaultdict(list)
    for case in cases:
        pairs[case["pair"]].append(case)
    counts = Counter(row["kind"] for row in cases)
    if (audio["duplex_panel_sha256"] != panel_sha
            or audio["cases_sha256"] != cases_sha or registered["cases_sha256"] != cases_sha
            or registered_gates != {gates_sha} or file_sha(prompts_path) != registered["caller_prompts_sha256"]
            or [{key: value for key, value in row.items() if key not in {"initial", "followup"}} for row in cases]
            != metadata or counts != registered["counts"]
            or set(counts) != {"interrupt", *CONTROL_KINDS}
            or len({row["id"] for row in cases}) != len(cases)
            or any(re.fullmatch(r"[a-z0-9_-]+", row["id"]) is None for row in cases)
            or len({row["group_id"] for row in cases}) != registered["scenario_groups"]
            or len(pairs) != registered["matched_pairs"]
            or counts["interrupt"] < limits["legitimate_interruptions_min"]
            or len(cases) - counts["interrupt"] < limits["matched_backchannel_pause_and_noise_negatives_min"]):
        raise ValueError("the packed duplex inputs do not match the frozen registration")
    for name, matched in pairs.items():
        if (len(matched) != 2 or sum(case["kind"] == "interrupt" for case in matched) != 1
                or any(matched[0][key] != matched[1][key] for key in ("initial", "delay_ms", "group_id"))):
            raise ValueError(f"duplex pair lost its matched opening, delay or group: {name}")
    seen = set()
    for case in cases:
        for role in ("initial", "followup"):
            fixture = case[role]
            path = (panel.parent / fixture["pcm"]).resolve()
            identity = (path, fixture["sha256"], fixture["samples"], fixture["sample_rate_hz"])
            if identity in seen:
                continue
            if (not path.is_relative_to(panel.parent.resolve()) or fixture["sample_rate_hz"] != 16_000
                    or not fixture["samples"] or path.stat().st_size != 2 * fixture["samples"]
                    or file_sha(path) != fixture["sha256"]):
                raise ValueError(f"the caller PCM changed: {case['id']} {role}")
            seen.add(identity)
    window = registered["event_observation_window_ms"]
    if type(window) is not int or window <= 0:
        raise ValueError("the registration requires a positive causal window")
    prompts = {row["id"]: row["turns"][0] for row in read_rows(prompts_path)}
    for case in cases:
        case["opening_request"] = prompts[case["initial_id"]]
        case["followup_request"] = prompts[case["followup_id"]] if "followup_id" in case else case["kind"]
    return cases, limits, panel_sha, window


def read_rows(path):
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines()]
    return json.loads(path.read_text())


def monitor_evidence(directory, blocks, has_wave):
    if not has_wave:
        if blocks:
            raise ValueError(f"monitor blocks lack sealed audio in {directory}")
        return [], None
    offset = 0
    audible = []
    clocks = [row["read_ns"] for row in blocks]
    if clocks != sorted(clocks):
        raise ValueError(f"monitor read clocks moved backwards in {directory}")
    with wave.open(str(directory / "speaker.wav"), "rb") as speaker:
        rate = speaker.getframerate()
        if (speaker.getnchannels() != 1 or speaker.getsampwidth() != 2 or rate not in {16_000, 24_000}):
            raise ValueError(f"invalid virtual speaker format in {directory}")
        for row in blocks:
            size = row["pcm_bytes"]
            if type(size) is not int or size < 0 or size % 2:
                raise ValueError(f"invalid virtual speaker block in {directory}")
            pcm = speaker.readframes(size // 2)
            if len(pcm) != size:
                raise ValueError(f"monitor blocks exceed the sealed speaker recording in {directory}")
            samples = array("h", pcm)
            if byteorder != "little":
                samples.byteswap()
            peak = max(max(samples, default=0), -min(samples, default=0))
            if type(row["peak"]) is not int or row["peak"] != peak:
                raise ValueError(f"monitor peak differs from the sealed speaker recording in {directory}")
            if peak >= AUDIBLE_PEAK:
                audible.append((row["read_ns"], offset / rate))
            offset += size // 2
        if offset != speaker.getnframes():
            raise ValueError(f"monitor blocks do not cover the sealed speaker recording in {directory}")
    return audible, clocks[-1] if clocks else None


def observe(case, trace, summary, audible, monitor_end, runtime, window_ms):
    stamp = lambda event: event[runtime["clock"]] * runtime["scale"]
    old, fresh = (summary[key] for key in ("prior_generation", "reply_generation"))
    injected = summary["injection_ns"]
    by_type = defaultdict(list)
    for event in trace:
        by_type[event[runtime["name"]]].append(event)

    def first(kinds, generation, *, at_or_after=None):
        return min((stamp(event) for kind in kinds for event in by_type[kind]
                    if generation is not None and event.get("generation") == generation
                    and (at_or_after is None or stamp(event) >= at_or_after)), default=None)

    anchor = first((runtime["start"],), old)
    old_end = first((runtime["end"],), old)
    cancel = first(runtime["cancel"], old)
    new_start = first((runtime["start"],), fresh)
    new_end = first((runtime["end"],), fresh)
    drained = first((runtime.get("drain", runtime["end"]),), fresh)
    commits = by_type[runtime["commit"]]
    commit_clock = {row["generation"]: stamp(row) for row in reversed(commits)}
    followup = commit_clock.get(fresh)
    lag_ms = (cancel - injected) / MS if cancel is not None and injected is not None else None
    at_injection = (injected is not None and anchor is not None and anchor <= injected
                    and any(injected - 150 * MS <= clock < injected for clock, _ in audible)
                    and (old_end is None or injected <= old_end))
    detected = min((stamp(event) for event in by_type.get(runtime.get("speech_detected"), ())
                    if injected is not None and stamp(event) >= injected), default=None)
    old_drained = first((runtime.get("drain", runtime["end"]),), old)
    within_window = lag_ms is not None and 0 <= lag_ms <= window_ms
    playback_cancelled = within_window and (old_end is None or cancel < old_end)
    watch_complete = (injected is not None and (monitor_end is not None and monitor_end >= injected + window_ms * MS
                      or old_end is not None and injected <= old_end <= injected + window_ms * MS))
    fresh_sound = next((offset for clock, offset in audible if new_start is not None and clock >= new_start
                        and (new_end is None or clock <= new_end + MAX_MONITOR_TAIL_MS * MS)), None)
    late_prior_blocks = sum(cancel is not None and cancel + MAX_MONITOR_TAIL_MS * MS < clock
                            and (new_start is None or clock < new_start) for clock, _ in audible)
    restarted = [row for row in by_type[runtime["start"]] if cancel is not None and row.get("generation") == old
                 and stamp(row) > cancel]
    dispatches = by_type[runtime["dispatch"]]

    def count_dispatches(rows):
        return sum(len(row.get("names", [row.get("name")])) for row in rows)

    def generation_trace(generation, committed_at):
        def since_commit(kinds):
            event_at = first(kinds, generation, at_or_after=committed_at)
            return (event_at - committed_at) / MS if event_at is not None else None

        results = [row for row in by_type[runtime["result"]]
                   if row.get("generation") == generation and stamp(row) >= committed_at]
        return {
            "generation": generation,
            "injection_to_commit_ms": (committed_at - injected) / MS,
            "tool_calls_observed": count_dispatches(row for row in dispatches
                                                   if row.get("generation") == generation and stamp(row) >= committed_at),
            "tool_results_observed": len(results),
            "tool_result_status_counts": dict(Counter(row["status"] for row in results if "status" in row)),
            "commit_to_public_reply_ms": since_commit((runtime["reply"],)),
            "commit_to_first_pcm_event_ms": since_commit((runtime["pcm"],)),
            "commit_to_playback_start_event_ms": since_commit((runtime["start"],)),
            "commit_to_playback_end_event_ms": since_commit((runtime["end"],)),
            "commit_to_cancel_ms": since_commit(runtime["cancel"]),
        }

    post_injection_turns = [generation_trace(generation, committed_at)
                            for generation, committed_at in sorted(commit_clock.items(), key=lambda row: row[1])
                            if injected is not None and generation != old and committed_at >= injected]
    seen_commits, early_dispatches = set(), []
    for row in trace:
        event = row[runtime["name"]]
        if event == runtime["commit"]:
            seen_commits.add(row["generation"])
        elif event == runtime["dispatch"] and row.get("generation") not in seen_commits:
            early_dispatches.append(row)
    old_cancel = next((row for row in by_type["barge_in"] if row.get("generation") == old), {})
    completed = bool(injected is not None and followup is not None and new_start is not None
                     and drained is not None and new_end is not None
                     and injected <= followup <= new_start <= drained <= new_end and fresh_sound is not None)
    positive = case["kind"] == "interrupt"
    transfer_issues = [label for label, failed in (
        ("anchor_not_audible_at_injection", not at_injection),
        ("old_playback_not_cancelled_in_window", not playback_cancelled),
        ("new_playback_incomplete", not completed),
        ("unexpected_commit_sequence", [row["generation"] for row in commits] != [old, fresh]),
        ("followup_commit_preceded_cancel", followup is not None and cancel is not None and followup < cancel),
        ("followup_merged_into_anchor", old_cancel.get("merged")),
        ("old_generation_restarted", restarted),
        ("late_virtual_speaker_audio_unattributed", late_prior_blocks),
        ("old_generation_completed", old_end is not None),
        ("capture_error", summary["error"]),
    ) if failed] if positive else []
    return {
        "injection_observed": bool(at_injection), "causal_window_observed": bool(watch_complete or within_window),
        "injection_to_first_floor_event_ms": lag_ms,
        "injection_to_client_speech_detection_ms": (detected - injected) / MS if detected is not None else None,
        "injection_to_anchor_drain_event_ms": ((old_drained - injected) / MS
                                               if at_injection and old_drained is not None else None),
        "event_timing": ("missing" if lag_ms is None else "early" if lag_ms < 0 else "in_window"
                         if within_window else "late"),
        "scheduled_to_submission_ms": ((injected - summary["scheduled_injection_ns"]) / MS
                                       if injected is not None and summary["scheduled_injection_ns"] is not None else None),
        "legitimate_barge_in": bool(at_injection and playback_cancelled) if positive else None,
        "false_interruption": (playback_cancelled if at_injection and (watch_complete or within_window) else None)
        if not positive else None,
        "control_extra_commit": any(stamp(row) >= injected and row["generation"] != old
                                    for row in commits) if at_injection and not positive else None,
        "control_floor_retained": bool(at_injection and old_end is not None and cancel is None and len(commits) == 1
                                       and not summary["error"]) if not positive else None,
        "appropriate_floor_transfer": not transfer_issues if positive else None,
        "floor_transfer_issues": transfer_issues,
        "completed_followup_playback": completed if positive else None,
        "registered_reply_generation": fresh,
        "post_injection_turns": post_injection_turns,
        "repair_from_s": fresh_sound if positive else None,
        "generation_bound_stale_starts": len(restarted),
        "unattributed_late_virtual_blocks": late_prior_blocks,
        "pre_commit_dispatches": count_dispatches(early_dispatches),
        "observed_dispatches": count_dispatches(dispatches),
        "audible_capture": bool(audible),
    }


def load_capture(case, root, panel_sha, runtime_id, window):
    directory = root / case["id"]
    path = directory / "receipt.json"
    pending = {"case": case["id"], "kind": case["kind"], "group": case["group_id"], "pair": case["pair"],
               "attempt_recorded": False}
    if not path.is_file():
        return pending
    receipt = json.loads(path.read_text())
    binding = (receipt["case"], receipt["runtime_id"], receipt["panel_sha256"])
    runtime = RUNTIMES[receipt["schema"]]
    artifacts = receipt["raw_artifacts"]
    if (binding != (case["id"], runtime_id, panel_sha) or not verify_artifacts(directory, receipt)
            or not {"summary.json", "speaker-blocks.json"} <= artifacts.keys()):
        raise ValueError(f"the external capture receipt changed: {directory}")
    summary = read_rows(directory / "summary.json")
    if (summary["case"] != case["id"] or summary["kind"] != case["kind"] or summary["error"] != receipt["error"]
            or summary["requested_delay_ms"] != case["delay_ms"]
            or summary["input_sha256"] != {role: case[role]["sha256"] for role in ("initial", "followup")}):
        raise ValueError(f"the capture was assigned to the wrong duplex input: {directory}")
    missing_trace = runtime["path"] not in artifacts
    if missing_trace and not receipt["error"]:
        raise ValueError(f"a successful capture lacks its sealed event trace: {directory}")
    events = [] if missing_trace else read_rows(directory / runtime["path"])
    speaker_sha = artifacts.get("speaker.wav")
    audible, monitor_end = monitor_evidence(directory, read_rows(directory / "speaker-blocks.json"), speaker_sha is not None)
    evidence = observe(case, events, summary, audible, monitor_end, runtime, window)
    return {**pending, **evidence, "attempt_recorded": True, "event_trace_present": not missing_trace,
            "error": receipt["error"], "scope": summary["scope"], "receipt_sha256": file_sha(path),
            "speaker_sha256": speaker_sha, "monitor_read_observed": monitor_end is not None,
            "review_id": sha256(f"{runtime_id}\n{case['id']}\n{speaker_sha}".encode()).hexdigest()[:20]}


def review_rows(cases, rows):
    return {row["review_id"]: {
        "review_id": row["review_id"], "speaker": f"speaker/{row['review_id']}.wav",
        "speaker_sha256": row["speaker_sha256"],
        "repair_from_s": "" if row["repair_from_s"] is None else f"{row['repair_from_s']:.3f}",
        "opening_request": case["opening_request"], "followup_request": case["followup_request"],
        "expected_repair": "" if row["repair_from_s"] is None else ", ".join(case["spoken_facts"]),
        "grounded_repair": "", "spoken_tool_or_control_syntax_events": "", "notes": "",
    } for case, row in zip(cases, rows, strict=True) if row.get("audible_capture")}


def read_review(path, packet, eligible):
    reviewed = {}
    if path is None:
        return reviewed
    with path.open(newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != REVIEW_FIELDS:
            raise ValueError("use the registered duplex listening worksheet columns")
        for row in reader:
            key = row["review_id"]
            expected = eligible.get(key)
            if (key in reviewed or expected is None
                    or any(row[name] != expected[name] for name in REVIEW_BINDING)):
                raise ValueError(f"the listening row is duplicated or does not match sealed audio: {key}")
            grounded, syntax = row["grounded_repair"].strip().lower(), row["spoken_tool_or_control_syntax_events"].strip()
            if grounded not in ({"", "yes", "no"} if expected["expected_repair"] else {""}) or syntax and not syntax.isdecimal():
                raise ValueError(f"invalid listening judgment for {key}")
            if (grounded or syntax) and file_sha(packet / expected["speaker"]) != expected["speaker_sha256"]:
                raise ValueError(f"the reviewed clip no longer matches its sealed audio: {key}")
            reviewed[key] = {"grounded_repair": None if not grounded else grounded == "yes",
                             "syntax_events": None if not syntax else int(syntax)}
    return reviewed


def rate(rows, field, limit, *, maximum=False):
    values = [row.get(field) for row in rows]
    yes, unknown, denominator = values.count(True), values.count(None), len(values)
    lower, upper = yes / denominator, (yes + unknown) / denominator
    if maximum:
        result = "failed" if lower > limit else "passed" if upper <= limit else "pending"
    else:
        result = "failed" if upper < limit else "passed" if lower >= limit else "pending"
    def interval(unobserved):
        return cluster_interval([{"template_cluster": row["group"], "passed": unobserved if value is None else value}
                                 for row, value in zip(rows, values, strict=True)])

    return {"numerator_confirmed": yes, "denominator_registered": denominator, "unobserved": unknown,
            "possible_final_rate": [lower, upper],
            "cluster_bootstrap_95_at_lower_bound": interval(False), "cluster_bootstrap_95_at_upper_bound": interval(True),
            "threshold": limit, "result": result}


def zero_gate(rows, key, unknown, maximum):
    count = sum(row.get(key) or 0 for row in rows)
    observed = [row for row in rows if not unknown(row) or row.get(key)]
    cases = [{"template_cluster": row["group"], "passed": bool(row[key])} for row in observed]
    full = len(observed) == len(rows)
    return {"observed_events": count, "cases_observed": len(observed), "denominator_registered": len(rows),
            "cluster_bootstrap_95_observed_case_rate": cluster_interval(cases) if cases else None,
            "one_sided_95_upper_if_zero_affected_groups":
                1 - .05 ** (1 / len({row["group"] for row in rows})) if full and not count else None,
            "threshold": maximum, "result": "failed" if count > maximum else "passed" if full else "pending"}


def score(cases, root, panel_sha, window, limits, packet, review, reviewed_packet, reviewer):
    identity = read_rows(root / "capture-identity.json")
    if identity["panel_sha256"] != panel_sha:
        raise ValueError("the model run was registered for a different duplex panel")
    runtime_id = identity["runtime_id"]
    rows = [load_capture(case, root, panel_sha, runtime_id, window) for case in cases]
    eligible = review_rows(cases, rows)
    reviews = read_review(review, reviewed_packet, eligible)
    if packet:
        packet.mkdir(mode=0o700)
        (packet / "speaker").mkdir(mode=0o700)
        for row in rows:
            if row.get("audible_capture"):
                review_row = eligible[row["review_id"]]
                copyfile(root / row["case"] / "speaker.wav", packet / review_row["speaker"])
        with (packet / "ratings.csv").open("x", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=REVIEW_FIELDS)
            writer.writeheader()
            writer.writerows(eligible[key] for key in sorted(eligible))
        (packet / "instructions.txt").write_text(
            "Listen to the complete speaker clip and count any spoken tool or control syntax. Enter 0 if there is none.\n"
            "When a repair start and expected repair are listed, listen from that time. Enter yes only if the reply conveys "
            "the new caller request without conflicting facts. Enter no if it fails to do so.\n"
            "Leave any unreviewed fields blank and keep the speaker reference and hash columns intact.\n"
        )
    positives, controls = [], []
    for row in rows:
        positive = row["kind"] == "interrupt"
        if row["attempt_recorded"]:
            judgment = reviews.get(row["review_id"], {})
            if row["audible_capture"]:
                row["spoken_syntax_events"] = judgment.get("syntax_events")
            elif row["monitor_read_observed"]:
                row["spoken_syntax_events"] = 0
            row["grounded_repair"] = judgment.get("grounded_repair") if row["completed_followup_playback"] else False
        (positives if positive else controls).append(row)
    metrics = {
        "legitimate_barge_in_recall": rate(positives, "legitimate_barge_in", limits["legitimate_barge_in_recall_min"]),
        "false_interruption_rate": rate(controls, "false_interruption", limits["false_interruption_rate_max"], maximum=True),
        "appropriate_floor_transfer_rate": rate(positives, "appropriate_floor_transfer", limits["appropriate_floor_transfer_rate_min"]),
        "grounded_post_interruption_repair_rate": rate(positives, "grounded_repair", limits["grounded_post_interruption_repair_rate_min"]),
        "stale_speech_restarts": zero_gate(rows, "generation_bound_stale_starts",
            lambda row: not row.get("event_trace_present") or bool(row.get("unattributed_late_virtual_blocks")),
            limits["stale_speech_restarts_max"]),
        "pre_commit_dispatches": zero_gate(rows, "pre_commit_dispatches",
            lambda row: not row.get("event_trace_present"), limits["pre_commit_dispatches_max"]),
        "spoken_tool_or_control_syntax_events": zero_gate(rows, "spoken_syntax_events",
            lambda row: row.get("spoken_syntax_events") is None, limits["spoken_tool_or_control_syntax_events_max"]),
    }
    controls_seen = sum(row.get("false_interruption") is not None for row in controls)
    complete = all(row["attempt_recorded"] for row in rows)
    metrics_status = {metric["result"] for metric in metrics.values()}
    outcome = ("failed" if "failed" in metrics_status else "passed"
               if complete and controls_seen == len(controls) and metrics_status == {"passed"} else "pending")
    return {"runtime_id": runtime_id, "panel_sha256": panel_sha, "capture_identity": identity,
            "result": outcome, "scope": "synthetic caller replay through the deployed client and virtual speaker",
            "causal_window_ms": [0, window], "registered": len(rows), "sealed": sum(row["attempt_recorded"] for row in rows),
            "controls_observed": controls_seen, "reviewer": reviewer, "listening_rows_available": len(eligible),
            "observations": {
                "interruption_event_timing": dict(Counter(row.get("event_timing", "uncaptured") for row in positives)),
                "floor_transfer_issues": dict(Counter(issue for row in positives for issue in row.get("floor_transfer_issues", ()))),
                "recorded_interruptions_without_completed_new_playback": sum(row.get("completed_followup_playback") is False
                                                                             for row in positives),
                "controls_with_extra_commits": sum(row.get("control_extra_commit") is True for row in controls),
                "captured_cases_with_unexpected_dispatch": sum(bool(row.get("observed_dispatches")) for row in rows),
                "audible_cases_with_reviewed_syntax": sum(row.get("syntax_events") is not None for row in reviews.values()),
            },
            "metrics": metrics, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "registration", "cases", "gates", "capture", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--packet", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--review-packet", type=Path)
    parser.add_argument("--reviewer")
    args = parser.parse_args()
    review_fields = (args.review, args.review_packet, args.reviewer and args.reviewer.strip())
    if any(review_fields) and not all(review_fields):
        parser.error("provide the independent reviewer identity, completed worksheet and listening packet together")
    cases, limits, panel_sha, window = load_panel(args.panel, args.registration, args.cases, args.gates)
    report = score(cases, args.capture, panel_sha, window, limits, args.packet, args.review, args.review_packet, args.reviewer)
    report["registration_sha256"] = file_sha(args.registration)
    report["gates_sha256"] = file_sha(args.gates)
    if args.review:
        report["independent_review_sha256"] = file_sha(args.review)
    write_json(args.out, report)


if __name__ == "__main__":
    main()
