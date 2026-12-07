"""Compare exact typed preference outcomes within frozen Prism validation scenarios."""

import argparse
from collections import Counter, defaultdict
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from score_capability_retention import file_digest, interval


ARMS = ("sft", "dpo", "dpo-ln")
INTENTS = ("action", "non_action")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def margins(rows, losses):
    return {row["id"]: losses[row["id"] + "/rejected"] - losses[row["id"]] for row in rows}


def compare_slice(rows, parent, candidate):
    groups = defaultdict(list)
    changes = []
    for row in rows:
        name = row["id"]
        delta = int(candidate[name] > 0) - int(parent[name] > 0)
        groups[row["group"]].append(delta)
        changes.append(delta)
    bounds, method = interval(groups, .95)
    return {"pairs": len(rows), "paired_scenarios": len(groups),
            "parent_chosen_scored_higher": sum(parent[row["id"]] > 0 for row in rows),
            "candidate_chosen_scored_higher": sum(candidate[row["id"]] > 0 for row in rows),
            "gains": changes.count(1), "losses": changes.count(-1),
            "candidate_ties": sum(candidate[row["id"]] == 0 for row in rows),
            "paired_delta": mean(changes), "confidence_level": .95,
            "confidence_interval": bounds, "interval_method": method,
            "parent_mean_advantage_per_token": mean(parent[row["id"]] for row in rows),
            "candidate_mean_advantage_per_token": mean(candidate[row["id"]] for row in rows)}


def compare(fit, packed):
    recipe_path, targets_path = fit / "recipe.json", packed / "preference-targets.jsonl"
    recipe_sha, targets_sha = file_digest(recipe_path), file_digest(targets_path)
    recipe = read_json(recipe_path)
    reference_path = fit / "reference.json"
    reference = read_json(reference_path)
    if recipe["targets_sha256"] != targets_sha or reference["recipe_sha256"] != recipe_sha:
        raise ValueError("the reference or packed targets differ from the frozen recipe")

    source = [json.loads(line) for line in targets_path.read_text(encoding="utf-8").splitlines()]
    rows = [row for row in source if row["split"] == "validation"]
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row["preferred_intent"])
    expected = {row["id"] + suffix for row in rows for suffix in ("", "/rejected")}
    if (len(expected) != 2 * len(rows) or sorted(recipe["validation"]) != sorted(expected)
            or len(groups) < 2 or any(Counter(intents) != Counter(INTENTS) for intents in groups.values())
            or groups.keys() & {row["group"] for row in source if row["split"] == "train"}):
        raise ValueError("the validation set needs disjoint scenarios with both registered intents")

    parent_nll = {name: reference["nll"][name] for name in expected}
    parent = margins(rows, parent_nll)
    arms = {}
    for arm in ARMS:
        directory = fit / arm
        summary_path, adapter = directory / "summary.json", directory / "attention.safetensors"
        summary = read_json(summary_path)
        held_out = summary["validation_loss_after"]
        if (summary["arm"] != arm or summary["recipe_sha256"] != recipe_sha or summary["gpu"] != reference["gpu_uuid"]
                or summary["updates"] != len(recipe["updates"]) or summary["adapter_sha256"] != file_digest(adapter)
                or summary["validation_loss_before"] != parent_nll or held_out.keys() != expected
                or any(type(value) not in (int, float) or not isfinite(value) or value < 0
                       for value in (*parent_nll.values(), *held_out.values()))):
            raise ValueError(f"{arm} summary differs from the frozen validation set or artifact")
        candidate = margins(rows, held_out)
        arms[arm] = {"adapter_sha256": summary["adapter_sha256"], "summary_sha256": file_digest(summary_path),
                     "all": compare_slice(rows, parent, candidate),
                     "by_intent": {intent: compare_slice([row for row in rows if row["preferred_intent"] == intent],
                                                        parent, candidate) for intent in INTENTS},
                     "rows": [{"id": row["id"], "scenario": row["group"], "intent": row["preferred_intent"],
                               "parent_advantage_per_token": parent[row["id"]],
                               "candidate_advantage_per_token": candidate[row["id"]]} for row in rows]}
    return {"scope": "Typed held-out continuation ranks. Each scenario contributes an action and a non-action pair.",
            "recipe_sha256": recipe_sha, "targets_sha256": targets_sha, "reference_sha256": file_digest(reference_path),
            "arms": arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.fit, args.packed)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
