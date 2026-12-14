"""Verify native fixed-PCM tool behavior against the registered effects."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from replay_prism_exact_pcm import fixed_fixture
from replay_prism_tool_horizon import native_executions
from score_tool_horizon import load_audio_inventory, match_required_effects
from tool_horizon_recording import file_sha, write_json


ARMS = ("eager", "cached")


def pinned(entry):
    path = Path(entry["path"])
    if file_sha(path) != entry["sha256"]:
        raise ValueError(f"Frozen input changed: {path}")
    return path


def audit_arm(result, paired, case, fixture):
    if file_sha(result) != paired["receipt_sha256"]:
        raise ValueError(f"Raw attempt changed after comparison: {result}")
    raw = json.loads(result.read_bytes())
    if raw["case"] != case["id"] or raw["fixture"] != fixture.receipt:
        raise ValueError(f"Attempt uses a different registered utterance: {result}")
    if "output_sha256" in raw and file_sha(result.parent / "output.wav") != raw["output_sha256"]:
        raise ValueError(f"Native speech capture changed: {result}")
    step, = case["turns"]
    if any(step.get(key) for key in ("hold_before_effect", "delay_required_receipt", "interrupt_pending", "restart_before")):
        raise ValueError("The fixed-input scope supports uninterrupted single-turn cases")
    generation = raw.get("generation")
    clock = raw.get("commit_sent_monotonic_s")
    issues = []
    if not paired["native_input_matches_fixture"] or generation is None or clock is None:
        issues.append("unverified_committed_input")
    events = [{**event, "monotonic_ns": round((clock + event["elapsed_since_commit_ms"] / 1000) * 1e9)}
              for event in raw["events"]] if clock is not None else []
    committed = [event for event in events if event["type"] == "input.committed"]
    if len(committed) != 1 or committed[0].get("generation") != generation:
        issues.append("missing_or_duplicate_commit")
    linked, unmatched, orphans = native_executions(events, raw["provider_receipts"], generation, round((clock or 0) * 1e9), None)
    if unmatched or orphans:
        issues.append("unlinked_execution_evidence")
    if any(not entry["dispatch_after_commit"] for entry in linked):
        issues.append("dispatch_outside_current_commit")
    effect_issues, _ = match_required_effects(step, linked, linked)
    issues.extend(effect_issues)
    calls = [event for event in events if event["type"] == "response.tool.call"]
    if not step["required"] and calls:
        issues.append("unrequested_native_calls")
    expected_files = {path: sha256(text.encode()).hexdigest() for path, text in case["expected_files"].items()}
    if expected_files != raw["effects_sha256"]:
        issues.append("incorrect_workspace_state")
    return {"registered_native_effect_pass": not issues, "issues": issues, "native_calls": len(calls),
            "linked_provider_receipts": len(linked), "expected_spoken_facts": len(step["spoken_facts"]),
            "terminal_status": raw.get("terminal_status"), "transport_error": raw.get("error"),
            "commit_to_first_pcm_ms": raw.get("commit_sent_to_first_nonzero_pcm_ms")}


def audit(run, out):
    comparison_path = run / "comparison.json"
    comparison = json.loads(comparison_path.read_bytes())
    registration = json.loads((run / "frozen-inputs.json").read_bytes())
    panel = json.loads(pinned(registration["cases"]).read_bytes())
    caller = pinned(registration["caller_audio"])
    inventory = load_audio_inventory(panel, caller)
    selected = json.loads((run / "selected-cases.json").read_bytes())
    cases = {case["id"]: case for case in panel if case["id"] in selected}
    if set(selected) != set(cases) or selected != [row["case"] for row in comparison["rows"]]:
        raise ValueError("Comparison cases differ from the registered fixed replay")

    rows, paired_delays = [], []
    for pair in comparison["rows"]:
        key = pair["case"]
        utterance, = inventory[key]["utterances"]
        fixture = fixed_fixture(caller, utterance)
        arms = {name: audit_arm(run / name / "capture" / key / "result.json", pair["arms"][name], cases[key], fixture)
                for name in ARMS}
        delays = [arms[name]["commit_to_first_pcm_ms"] for name in ARMS]
        if (pair["verified_exact_input_pair"] and pair["same_observed_response"]
                and all(arm["registered_native_effect_pass"] and arm["terminal_status"] == "ok" for arm in arms.values())
                and all(delay is not None for delay in delays)):
            paired_delays.append(delays[1] - delays[0])
        rows.append({"case": key, "action_requested": bool(cases[key]["turns"][0]["required"]),
                     "arms": arms, "same_observed_response": pair["same_observed_response"]})
    summary = {name: dict(Counter("pass" if row["arms"][name]["registered_native_effect_pass"] else "miss"
                                 for row in rows)) for name in ARMS}
    write_json(out, {"scope": "Native acoustic transport before device playout. The production gate also requires grounded audible replies and physical evidence.",
                     "comparison_sha256": file_sha(comparison_path), "native_behavior": summary,
                     "timed_effect_matched_pairs": len(paired_delays),
                     "median_cached_minus_eager_ms": median(paired_delays) if paired_delays else None, "rows": rows})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    audit(args.run, args.out)
