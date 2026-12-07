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
    result = {name: False for name in COUNTS}
    if capture is None:
        return result
    result["recorded"] = True
    turns = capture.get("turns", ())
    if len(turns) != 1:
        return result
    observed, = turns
    result["completed_playback"] = bool(observed.get("completed_playback") and observed.get("speaker_sha256"))
    generation = observed.get("generation")
    if (not caller.get("pcm_sha256") or caller["pcm_sha256"] != observed.get("pcm_sha256")
            or observed.get("commit_count") != 1 or generation is None
            or observed.get("unlinked_dispatches") or observed.get("unlinked_provider_ids")):
        return result
    calls = observed.get("executions", ())
    if any(not (call.get("model_native") and call.get("dispatch_after_commit") and call.get("generation") == generation)
           for call in calls):
        return result
    expected = case["turns"][0]["required"]
    if not expected:
        result["exact_tool_sequence"] = result["exact_arguments"] = result["exact_effect"] = not calls
        return result
    target, = expected
    if target["tool"] == "workspace_file" and calls and calls[0]["tool"] == "tool_search":
        discovery, *calls = calls
        returned = discovery.get("result", {})
        if (discovery.get("arguments") != {"family": "filesystem"} or discovery.get("status") != "ok"
                or not returned.get("allowlisted_only") or "workspace_file" not in returned.get("available_tools", ())):
            return result
    if len(calls) != 1 or calls[0]["tool"] != target["tool"]:
        return result
    actual, = calls
    result["exact_tool_sequence"] = True
    result["exact_arguments"] = arguments_match(target, actual)
    result["exact_effect"] = result["exact_arguments"] and result_matches(target, actual)
    return result


def score(cases, inputs, root, runtime_id, panel_sha):
    rows, groups, paired = [], defaultdict(Counter), defaultdict(dict)
    for case in cases:
        name = case["id"]
        directory = root / name
        path = directory / "receipt.json"
        capture = None
        if path.is_file():
            capture = json.loads(path.read_text())
            if (capture["runtime_id"] != runtime_id or capture["panel_sha256"] != panel_sha
                    or not verify_artifacts(directory, capture)):
                raise ValueError(f"the deployed development capture changed for {name}")
        outcome = effect(case, capture, inputs[name]["utterances"][0])
        if outcome["exact_effect"]:
            expected = {name: sha256(content.encode()).hexdigest() for name, content in case["expected_files"].items()}
            outcome["exact_effect"] = capture.get("independent_end_files_sha256") == expected
        row = {"id": name, "group_id": case["group_id"], "split": case["split"], "family": case["template_cluster"],
               "variant": case["variant"], **outcome}
        rows.append(row)
        paired[(row["split"], row["family"], row["group_id"])][row["variant"]] = row
        total = groups[f"{row['split']}.{row['family']}.{row['variant']}"]
        total["attempted"] += 1
        for key in COUNTS:
            total[key] += int(outcome[key])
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
            "runtime_id": runtime_id, "cases_sha256": panel_sha, "groups": groups, "paired_variants": contrasts, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "inputs", "capture", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--runtime-id", required=True)
    parser.add_argument("--split", choices=("train", "validation", "development"))
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    inputs = load_audio_inventory(cases, args.inputs)
    selected = [case for case in cases if args.split is None or case["split"] == args.split]
    if not selected:
        raise ValueError("the selected development split contains no registered cases")
    report = score(selected, inputs, args.capture, args.runtime_id, file_sha(args.cases))
    report["split"] = args.split
    write_json(args.out, report)


if __name__ == "__main__":
    main()
