"""Measure literal tool arguments on the deployed clients' development receipts."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from score_tool_horizon import arguments_match, load_audio_inventory, result_matches, verify_artifacts
from tool_horizon_recording import file_sha, write_json


COUNTS = ("recorded", "exact_tool_sequence", "exact_arguments", "exact_effect", "completed_playback")


def effect(case, capture, caller):
    result = {**dict.fromkeys(COUNTS, False), "stage": "missing_capture"}
    if capture is None:
        return result
    result["recorded"] = True
    turns = capture.get("turns", ())
    if len(turns) != 1:
        return {**result, "stage": "turn_count"}
    observed, = turns
    result["completed_playback"] = bool(observed.get("completed_playback") and observed.get("speaker_sha256"))
    generation = observed.get("generation")
    result["terminal"] = observed.get("terminal")
    calls = observed.get("executions", ())
    unlinked = observed.get("unlinked_dispatches", ())
    result["linked_tools"] = [call["tool"] for call in calls]
    result["unlinked_tools"] = [call["tool"] for call in unlinked]
    if not caller.get("pcm_sha256") or caller["pcm_sha256"] != observed.get("pcm_sha256"):
        return {**result, "stage": "caller_pcm_identity"}
    if observed.get("commit_count") != 1 or generation is None:
        return {**result, "stage": "commit_or_generation"}
    if unlinked or observed.get("unlinked_provider_ids"):
        return {**result, "stage": "receipt_linkage"}
    if any(not (call.get("model_native") and call.get("dispatch_after_commit") and call.get("generation") == generation)
           for call in calls):
        return {**result, "stage": "native_dispatch_provenance"}
    expected = case["turns"][0]["required"]
    if not expected:
        result["exact_tool_sequence"] = result["exact_arguments"] = result["exact_effect"] = not calls
        return {**result, "stage": "quoted_dispatch" if calls else "verified"}
    target, = expected
    if target["tool"] == "workspace_file" and calls and calls[0]["tool"] == "tool_search":
        discovery, *calls = calls
        returned = discovery.get("result", {})
        if (discovery.get("arguments") != {"family": "filesystem"} or discovery.get("status") != "ok"
                or not returned.get("allowlisted_only") or "workspace_file" not in returned.get("available_tools", ())):
            return {**result, "stage": "filesystem_discovery"}
    if not calls:
        return {**result, "stage": "missing_action"}
    if all(call["tool"] != target["tool"] for call in calls):
        return {**result, "stage": "tool_selection"}
    if len(calls) != 1:
        return {**result, "stage": "extra_actions"}
    actual, = calls
    result["exact_tool_sequence"] = True
    result["exact_arguments"] = arguments_match(target, actual)
    if not result["exact_arguments"]:
        return {**result, "stage": "arguments"}
    result["exact_effect"] = result_matches(target, actual)
    result["stage"] = "verified" if result["exact_effect"] else "provider_effect"
    return result


def score_case(case, caller, directory, runtime_id, panel_sha):
    path = directory / "receipt.json"
    capture = None
    if path.is_file():
        capture = json.loads(path.read_text())
        if (capture["runtime_id"] != runtime_id or capture["panel_sha256"] != panel_sha
                or not verify_artifacts(directory, capture)):
            raise ValueError(f"the deployed capture changed for {case['id']}")
    outcome = effect(case, capture, caller)
    if outcome["exact_effect"]:
        expected = {name: sha256(content.encode()).hexdigest() for name, content in case["expected_files"].items()}
        if capture.get("independent_end_files_sha256") != expected:
            outcome.update(exact_effect=False, stage="workspace_end_state")
    row = {"id": case["id"], "group_id": case["group_id"], "split": case["split"],
           "family": case["template_cluster"], "variant": case["variant"], **outcome}
    return row, capture


def score(cases, inputs, root, runtime_id, panel_sha):
    rows, groups, paired = [], defaultdict(Counter), defaultdict(dict)
    stages = defaultdict(Counter)
    for case in cases:
        name = case["id"]
        row, _ = score_case(case, inputs[name]["utterances"][0], root / name, runtime_id, panel_sha)
        rows.append(row)
        paired[(row["split"], row["family"], row["group_id"])][row["variant"]] = row
        cell = f"{row['split']}.{row['family']}.{row['variant']}"
        stages[cell][outcome["stage"]] += 1
        total = groups[cell]
        total["attempted"] += 1
        for key in COUNTS:
            total[key] += int(row[key])
    contrasts = defaultdict(Counter)
    for (split, family, _), group in paired.items():
        direct, corrected = group["direct"], group["corrected"]
        counts = contrasts[f"{split}.{family}"]
        counts["matched_groups"] += 1
        counts["both_recorded"] += int(direct["recorded"] and corrected["recorded"])
        counts["both_effects_verified"] += int(direct["exact_effect"] and corrected["exact_effect"])
        counts["direct_effect_only"] += int(direct["exact_effect"] and not corrected["exact_effect"])
        counts["corrected_effect_only"] += int(corrected["exact_effect"] and not direct["exact_effect"])
        counts["quoted_without_dispatch"] += int(group["quoted"]["exact_tool_sequence"])
    return {"scope": "native tool arguments and verified fixture effects on the independent development panel",
            "runtime_id": runtime_id, "cases_sha256": panel_sha, "groups": groups, "stages": stages,
            "paired_variants": contrasts, "rows": rows}


def attach_caller_context(report, input_path, inputs, audit_path):
    """Join the recognizers' context checks by whole-panel identity and per-case PCM."""
    audit = json.loads(audit_path.read_text())
    observed = {row["id"]: row for row in audit["observations"]}
    expected = {name: row["utterances"][0]["pcm_sha256"] for name, row in inputs.items()}
    if (audit["cases_sha256"] != report["cases_sha256"] or audit["audio_inventory_sha256"] != file_sha(input_path)
            or len(observed) != len(audit["observations"])
            or {name: row["pcm_sha256"] for name, row in observed.items()} != expected):
        raise ValueError("caller context audit differs from the scored audio inventory")
    models = {tuple(sorted(check["model_sha256"] for check in row["checks"])) for row in observed.values()}
    if len(models) != 1 or any(len(pair) != 2 or len(set(pair)) != 2 for pair in models):
        raise ValueError("caller context audit requires the same two distinct recognizers for every case")

    by_stage = defaultdict(Counter)
    for row in report["rows"]:
        count = sum(check["context_markers"] for check in observed[row["id"]]["checks"])
        row["caller_context_recognizers"] = count
        by_stage[row["stage"]][("neither", "one", "both")[count]] += 1
    report["caller_context_audit_sha256"] = file_sha(audit_path)
    report["caller_context_by_stage"] = by_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "inputs", "capture", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--runtime-id", required=True)
    parser.add_argument("--split", choices=("train", "validation", "development"))
    parser.add_argument("--caller-audit", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    inputs = load_audio_inventory(cases, args.inputs)
    selected = [case for case in cases if args.split is None or case["split"] == args.split]
    if not selected:
        raise ValueError("the selected development split contains no registered cases")
    report = score(selected, inputs, args.capture, args.runtime_id, file_sha(args.cases))
    report["split"] = args.split
    if args.caller_audit:
        attach_caller_context(report, args.inputs, inputs, args.caller_audit)
    write_json(args.out, report)


if __name__ == "__main__":
    main()
