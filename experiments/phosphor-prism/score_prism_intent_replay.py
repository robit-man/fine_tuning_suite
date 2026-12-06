"""Score the paired Prism replay from its native events and playback receipts."""

import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path
from random import Random

from replay_prism_deployed_tools import events
from tool_intent_panel import load_panel, score_intent
from training_suite.sophon_runtime import _tool_validators


def proportion(hits, total):
    if not total:
        return {"numerator": hits, "denominator": total, "wilson_95": None}
    p, z = hits / total, 1.95996398454
    divisor = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / divisor
    width = z * sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / divisor
    return {"numerator": hits, "denominator": total, "wilson_95": [max(0, center - width), min(1, center + width)]}


def case_evidence(case, folder, receipt, validators, review):
    path = folder / "events.jsonl"
    rows = events(path) if path.is_file() else []
    recorded_calls = [row for row in rows if row["type"] == "response.tool.call"]
    observed = score_intent(case, rows)
    commits = {row["generation"]: row["monotonic_ns"] for row in rows if row["type"] == "input.committed"}
    premature_call = any(call.get("generation") not in commits or call["monotonic_ns"] < commits[call["generation"]]
                         for call in recorded_calls)
    rendered = (receipt["playback_drained"] and receipt["playback_acknowledged"] and receipt["nonzero_speaker_pcm"])
    schema_valid = None
    matching_receipts = []
    if case.expected_tool and len(observed["committed_generations"]) == 1 and not premature_call:
        generation, = observed["committed_generations"]
        calls = [call for call in recorded_calls if call["name"] == case.expected_tool and call["generation"] == generation]
        valid_ids = {call["id"] for call in calls if validators[case.expected_tool].is_valid(call.get("arguments"))}
        schema_valid = bool(valid_ids)
        matching_receipts = [row["id"] for row in rows if row["type"] == "tool.result" and row.get("id") in valid_ids
                             and row.get("name") == case.expected_tool and row.get("generation") == generation
                             and row.get("status") == "ok" and isinstance(row.get("data"), dict)
                             and (case.expected_result is None or row["data"].get("result") == case.expected_result)]
    result = {"case": case.name, "affect": case.affect, "native_calls": [row["name"] for row in recorded_calls],
              "unrequested_call": case.expected_tool is None and bool(recorded_calls),
              "exact_candidate": bool(matching_receipts and rendered and not receipt["error"]),
              "observed_reason": observed["reason"], "committed": receipt["committed"],
              "premature_call": premature_call, "schema_valid": schema_valid,
              "matching_receipts": matching_receipts, "completed_playback": rendered}
    if review is not None:
        audio = folder / "speaker.wav"
        if (hashlib.sha256(audio.read_bytes()).hexdigest() != review["speaker_sha256"]
                or hashlib.sha256(path.read_bytes()).hexdigest() != review["events_sha256"]):
            raise ValueError(f"review artifact identity differs for {case.name}")
        if any(type(review[key]) is not bool for key in ("arguments_match_request", "audible_reply_grounded")):
            raise ValueError(f"review must record both argument and audible-grounding decisions for {case.name}")
        if case.expected_tool is None or (review["arguments_match_request"] and review["receipt_id"] not in matching_receipts):
            raise ValueError(f"review does not name a matching tool receipt for {case.name}")
        result["review_pass"] = review["arguments_match_request"] and review["audible_reply_grounded"]
    return result


def arm_report(folder, panel, validators, reviews, gate):
    replay = folder / "replay.jsonl"
    evidence = {}
    for receipt in events(replay) if replay.is_file() else []:
        name = receipt["case"]
        if name in evidence:
            raise ValueError(f"duplicate replay receipt for {name}")
        evidence[name] = case_evidence(panel[name], folder / name, receipt, validators, reviews.get(name))
    observed_positive = [row for name, row in evidence.items() if panel[name].expected_tool]
    observed_negative = [row for name, row in evidence.items() if panel[name].expected_tool is None]
    exact = sum(row["exact_candidate"] and row.get("review_pass") is True for row in observed_positive)
    upper = sum(row["exact_candidate"] and row.get("review_pass") is not False for row in observed_positive)
    awaiting_review = sum(row["exact_candidate"] and "review_pass" not in row for row in observed_positive)
    positive_target = gate["explicit_action_turns"]
    negative_target = gate["no_tool_turns"]
    negative_calls = sum(row["unrequested_call"] for row in observed_negative)
    negative_commits = sum(row["committed"] for row in observed_negative)
    needed = gate["exact_effect_with_completed_grounded_playback_min"]
    possible = upper + positive_target - len(observed_positive)
    if possible < needed or negative_calls > gate["unrequested_native_calls_max"]:
        status = "failed"
    elif exact >= needed and len(observed_positive) == positive_target and negative_commits == negative_target:
        status = "passed"
    else:
        status = "pending"
    by_affect = {}
    for affect in sorted({case.affect for case in panel.values()}):
        negatives = [row for row in observed_negative if row["affect"] == affect]
        by_affect[affect] = proportion(sum(row["unrequested_call"] for row in negatives), len(negatives))
    exact_interval = proportion(exact, positive_target) if len(observed_positive) == positive_target and not awaiting_review else None
    return {"status": status, "recorded": len(evidence), "planned": len(panel),
            "unwanted_calls": proportion(negative_calls, len(observed_negative)),
            "unwanted_calls_by_affect": by_affect,
            "no_tool_commits": proportion(negative_commits, len(observed_negative)),
            "completed_playback": proportion(sum(row["completed_playback"] for row in evidence.values()), len(evidence)),
            "confirmed_exact_effects_with_playback": exact,
            "exact_effect_rate_with_playback": exact_interval,
            "positive_target": positive_target,
            "attempted_positive": len(observed_positive),
            "positive_pending_grounding_review": awaiting_review,
            "remaining_possible_exact_effects": possible,
            "failures": [name for name, row in evidence.items()
                         if row["unrequested_call"] or row["premature_call"] or not row["committed"]
                         or (panel[name].expected_tool and (not row["exact_candidate"] or row.get("review_pass") is False))],
            "evidence": evidence}


def paired_interval(parent, candidate, cases, metric):
    if any(case not in arm for arm in (parent, candidate) for case in cases):
        return None
    deltas = [int(metric(candidate[case])) - int(metric(parent[case])) for case in cases]
    rng = Random(3127)
    replicates = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(10_000))
    return {"matched_pairs": len(deltas), "candidate_minus_parent": sum(deltas) / len(deltas),
            "bootstrap_95": [replicates[250], replicates[9749]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "gates", "run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    panel = load_panel(args.panel)
    gate = json.loads(args.gates.read_text())["gates"]["frozen_spoken_tool_intent"]
    if (len(panel) != gate["total_inputs"] or sum(case.expected_tool is None for case in panel.values()) != gate["no_tool_turns"]
            or sum(case.affect == "anger" for case in panel.values()) != 2 * gate["anger_pairs"]):
        raise ValueError("the frozen panel does not match the registered gate")
    catalog = json.loads((args.run / "deployed-portal-catalog.json").read_text())
    validators = _tool_validators(catalog["tools"])
    report = {}
    for name in ("parent", "candidate"):
        folder = args.run / name
        review_file = folder / "review.jsonl"
        review_rows = events(review_file) if review_file.is_file() else []
        reviews = {row["case"]: row for row in review_rows}
        if len(reviews) != len(review_rows) or set(reviews) - panel.keys():
            raise ValueError(f"invalid review inventory for the {name} arm")
        report[name] = arm_report(folder, panel, validators, reviews, gate)
    evidence = [report[name]["evidence"] for name in ("parent", "candidate")]
    report["paired_unrequested_call_rate"] = paired_interval(
        *evidence, [name for name, case in panel.items() if not case.expected_tool], lambda row: row["unrequested_call"])
    report["paired_positive_structural_eligibility"] = paired_interval(
        *evidence, [name for name, case in panel.items() if case.expected_tool], lambda row: row["exact_candidate"])
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
