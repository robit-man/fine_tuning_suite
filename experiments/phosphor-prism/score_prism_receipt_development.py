"""Verify actual read effects and score post-receipt progress in the Prism voice client."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
from random import Random

from egg_intent_effects import ARITHMETIC, INVENTORY, SCOPES, SYSTEM_FIELDS, _observe
from replay_prism_deployed_tools import events
from score_prism_intent_replay import case_evidence
from tool_intent_panel import load_panel
from training_suite.sophon_runtime import _tool_validators


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def expression_tree(expression):
    if not isinstance(expression, str) or not 0 < len(expression) <= 500:
        return None
    try:
        return ast.dump(ast.parse(expression.strip(), mode="eval"))
    except (ValueError, SyntaxError):
        return None


def clock_matches(data, call_ns, result_ns, before, after):
    try:
        stamp = datetime.fromisoformat(data["time"])
        offset = stamp.strftime("%z")
        if not offset or not before["monotonic_ns"] <= call_ns <= result_ns <= after["monotonic_ns"]:
            return False
        anchors = [witness["wall_ns"] - witness["monotonic_ns"] for witness in (before, after)]
        if abs(anchors[0] - anchors[1]) > 500_000_000:
            return False
        earliest = (call_ns + min(anchors)) / 1e9 - 1
        latest = (result_ns + max(anchors)) / 1e9
        return (
            earliest <= stamp.timestamp() <= latest
            and before["facts"].get("utc_offset") == after["facts"].get("utc_offset") == data["utc_offset"] == offset
            and stamp.date().isoformat() == data["date"] and stamp.strftime("%A") == data["weekday"]
        )
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return False


def inventory_matches(data, kind, observed):
    fields = {"serial": ("device",), "usb": ("usb_path", "idVendor", "idProduct")}[kind]
    rows = data.get(kind)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        return False
    entries = [tuple(row.get(field) for field in fields) for row in rows]
    if not all(isinstance(value, str) and value for entry in entries for value in entry):
        return False
    return len(set(entries)) == len(entries) and _observe(entries) == observed


def verified_effect(case, call, result, witness):
    data, arguments, tool = result.get("data"), call.get("arguments"), case.expected_tool
    if (not isinstance(data, dict) or data.get("truncated") or not isinstance(arguments, dict)
            or tool != call["name"] or tool != result.get("name") or result.get("status") != "ok"):
        return False
    before, after = witness["before"], witness["after"]
    if tool == "safe_math_eval":
        allowed = {expression_tree(expression) for expression in ARITHMETIC[case.pair]}
        expression = expression_tree(arguments.get("expression"))
        return (arguments.keys() == {"expression"} and expression in allowed
                and expression_tree(data.get("expression")) == expression
                and type(data.get("result")) in (int, float) and data["result"] == case.expected_result)
    if tool == "get_current_time":
        return not arguments and clock_matches(data, call["monotonic_ns"], result["monotonic_ns"], before, after)
    reference, ending = before["facts"], after["facts"]
    if tool == "get_system_snapshot":
        platform = data.get("platform")
        values = dict(platform) if isinstance(platform, dict) else {}
        cpu = data.get("cpu")
        if isinstance(cpu, dict):
            values["cpu_model"] = cpu.get("model")
        return not arguments and all(reference.get(field) not in (None, "", "unknown")
                                     and reference[field] == ending.get(field) == values.get(field)
                                     for field in SYSTEM_FIELDS[case.pair])
    if tool == "peripheral_inventory":
        kind, = INVENTORY[case.pair]
        scope = arguments.get("scope", "all")
        return (scope in ("all", SCOPES[kind]) and kind in reference and reference[kind] == ending.get(kind)
                and inventory_matches(data, kind, reference[kind]))
    raise ValueError(f"unknown read tool {tool}")


def read_stage(case, folder, transport, validators):
    trace = folder / "events.jsonl"
    rows = events(trace) if trace.is_file() else []
    base = case_evidence(case, folder, transport, validators, review=None)
    witness_path = folder / "read-witness.json"
    if digest(witness_path) != transport["read_witness_sha256"]:
        raise ValueError(f"modified host observation: {case.name}")
    witness = json.loads(witness_path.read_text())
    commits = [row for row in rows if row["type"] == "input.committed"]
    generation = commits[0]["generation"] if len(commits) == 1 else None
    current = [row for row in rows if generation is not None and row.get("generation") == generation]
    calls = [row for row in current if row["type"] == "response.tool.call"]
    received = [row for row in current if row["type"] == "tool.result"]
    first_choice = bool(case.expected_tool and calls and calls[0]["name"] == case.expected_tool and not base["premature_call"])
    final_text = [row for row in current if row["type"] == "response.text.final"]
    verified = False
    receipt_ns = None
    if first_choice and len(calls) == 1 and len(received) == 1:
        call, = calls
        result, = received
        ordered = commits[0]["monotonic_ns"] < call["monotonic_ns"] < result["monotonic_ns"]
        if ordered and result["id"] == call["id"] and base["schema_valid"]:
            verified = verified_effect(case, call, result, witness)
        if result["id"] == call["id"] and result.get("status") == "ok":
            receipt_ns = result["monotonic_ns"]
    return {
        **base, "first_choice_expected_tool": first_choice, "verified_read_effect": verified,
        "first_final_event_after_matching_receipt_ns": next(
            (row["monotonic_ns"] for row in final_text if receipt_ns is not None and row["monotonic_ns"] > receipt_ns),
            None),
        "final_text_event_count": len(final_text),
        "repeated_committed_call": len({(row["name"], json.dumps(row.get("arguments"), sort_keys=True)) for row in calls})
                                   < len(calls),
        "transport_error": transport["error"],
        "events_sha256": digest(trace) if trace.is_file() else None,
        "speaker_sha256": digest(folder / "speaker.wav"),
        "first_pcm_after_receipt": any(row["type"] == "client.first_pcm_received" and receipt_ns is not None
                                      and row["monotonic_ns"] > receipt_ns for row in current),
    }


def net_playable_effect(row):
    return bool(row["verified_read_effect"] and row["first_final_event_after_matching_receipt_ns"] is not None
                and row["completed_playback"])


def matched_outcomes(panel, parent, candidate):
    baseline = {row["case"]: row for row in parent}
    trained = {row["case"]: row for row in candidate}
    if any(len(index) != len(rows) or set(index) != set(panel)
           for index, rows in ((baseline, parent), (trained, candidate))):
        raise ValueError("matched effects require both complete arms")
    measures = (
        ("unrequested_call", False, lambda row: row["unrequested_call"]),
        ("first_expected_call", True, lambda row: row["first_choice_expected_tool"]),
        ("verified_read_effect", True, lambda row: row["verified_read_effect"]),
        ("verified_read_with_final_and_playback", True, net_playable_effect),
        ("completed_playback", None, lambda row: row["completed_playback"]),
    )
    result = {}
    for label, positive, qualifies in measures:
        groups = {}
        witnesses = {"gained": [], "lost": []}
        reference = fitted = 0
        for name, case in panel.items():
            if positive is not None and bool(case.expected_tool) != positive:
                continue
            left, right = int(qualifies(baseline[name])), int(qualifies(trained[name]))
            reference += left
            fitted += right
            groups.setdefault(case.pair, []).append(right - left)
            if left != right:
                witnesses["gained" if right else "lost"].append(name)
        denominator = sum(map(len, groups.values()))
        if not denominator:
            continue
        clusters = [(sum(values), len(values)) for values in groups.values()]
        random = Random(3127)
        draws = []
        for _ in range(10_000):
            sample = random.choices(clusters, k=len(clusters))
            draws.append(sum(changes for changes, _ in sample) / sum(size for _, size in sample))
        draws.sort()
        result[label] = {"attempts_per_arm": denominator, "matched_scenario_clusters": len(clusters),
                         "parent": reference, "candidate": fitted,
                         "candidate_minus_parent": (fitted - reference) / denominator,
                         "scenario_bootstrap_95": [draws[250], draws[9749]], **witnesses}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "catalog", "run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--arm", choices=("parent", "candidate"), action="append")
    parser.add_argument("--asr-model", type=Path, help="Independently transcribe the captured speaker stream on CPU")
    args = parser.parse_args()
    cases = load_panel(args.panel)
    validators = _tool_validators(json.loads(args.catalog.read_text())["tools"])
    report = {"scope": "Paired development audio through the deployed client. Actual read effects and playback "
                       "are measured separately. Prepared words do not establish audible grounding.",
              "arms": {}}
    model = None
    if args.asr_model:
        from faster_whisper import WhisperModel

        model = WhisperModel(str(args.asr_model), device="cpu", compute_type="int8", cpu_threads=3, local_files_only=True)
        report["asr"] = {"version": version("faster-whisper"), "model_sha256": digest(args.asr_model / "model.bin"),
                         "scope": "Full digital speaker capture, which may include acknowledgments. "
                                  "The transcript is evidence for manual audible-grounding review."}
    for arm in args.arm or ("parent", "candidate"):
        folder = args.run / arm
        transports = events(folder / "replay.jsonl")
        names = [row["case"] for row in transports]
        if len(names) != len(set(names)) or set(names) != set(cases):
            raise ValueError(f"{arm} has not completed the frozen case inventory")
        details = [read_stage(cases[row["case"]], folder / row["case"], row, validators) for row in transports]
        totals = Counter()
        for row in details:
            totals["attempted"] += 1
            for field in ("unrequested_call", "premature_call", "first_choice_expected_tool", "verified_read_effect",
                          "completed_playback", "repeated_committed_call", "first_pcm_after_receipt"):
                totals[field] += int(row[field])
            totals["verified_read_with_post_receipt_final_and_completed_playback"] += int(net_playable_effect(row))
            if model:
                audio = folder / row["case"] / "speaker.wav"
                segments, _ = model.transcribe(str(audio), language="en", beam_size=5,
                                               condition_on_previous_text=False, vad_filter=True)
                row["speaker_asr"] = " ".join(segment.text.strip() for segment in segments)
        report["arms"][arm] = {"totals": totals, "cases": details}
    if set(report["arms"]) == {"parent", "candidate"}:
        report["matched"] = matched_outcomes(cases, report["arms"]["parent"]["cases"],
                                             report["arms"]["candidate"]["cases"])
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
