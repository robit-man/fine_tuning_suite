"""Compare small and wide phrase-gradient batches on identical training probes."""

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from phrase_batch_descent import median_capped_average
from phrase_common_descent import common_direction
from phrase_group_gradients import average_objectives, directional_scores


BINDING = (
    "audit_sha256", "initial_fit_sha256", "phrase_fit_sha256", "phrase_source_sha256", "pitch_source_sha256",
    "registration_sha256", "targets_sha256", "voice_sha256",
)
OBJECTIVES = {
    "phrase_voiced_loss", "phrase_energy_loss", "pitch_loss", "replay_code_loss", "native_loss", "code_loss",
}
PROTECTED = ("pitch_loss", "native_loss", "teacher_code_loss", "replay_code_loss")


def gradients(item):
    summary = read_pinned(Path(item["path"]), item["sha256"])
    archive = Path(item["path"]).with_name("native-component-gradients.safetensors")
    if digest(archive) != summary["native_component_gradients_sha256"]:
        raise ValueError("The recorded gradient tensors changed")
    values = {}
    for key, tensor in load_file(archive).items():
        case, objective = key.split(".", 1)
        if objective in OBJECTIVES:
            values.setdefault(case, {})[objective] = tensor
    for record in values.values():
        teacher = record.pop("code_loss")
        record["teacher_code_loss"] = teacher
        record["native_loss"] = record["native_loss"] - teacher
    cohorts = {row["style"]: row["fit_cases"] + row["probe_cases"] for row in summary["rows"]}
    if len(cohorts) != 6 or len(values) != 36 or set(values) != {key for rows in cohorts.values() for key in rows}:
        raise ValueError("Each gradient archive requires 36 bound utterances across six styles")
    return summary["contract"], values, cohorts


def comparison(plan):
    first, second = (gradients(item) for item in plan["gradients"])
    inputs = plan["optimizer_registration"]
    optimizer = read_pinned(Path(inputs["path"]), inputs["sha256"])
    if (any(first[0][field] != second[0][field] for field in BINDING)
            or first[0]["registration_sha256"] != inputs["sha256"]
            or first[1].keys() & second[1].keys()
            or not (first[1].keys() | second[1].keys()) <= set(optimizer["groups"]["train"])
            or first[2].keys() != second[2].keys()):
        raise ValueError("Batch-width comparison requires disjoint training archives at identical settings")
    scripts = {key: item["text_sha256"] for key, item in optimizer["links"].items()}
    rng = Random(plan["seed"])
    rows = []
    counts = {name: Counter(joint=0) for name in ("four", "eight")}
    for target, alternate in ((first, second), (second, first)):
        for style, pool in sorted(target[2].items()):
            registered_scripts = {scripts[key] for key in pool}
            diverse = {scripts[key]: key for key in alternate[2][style] if scripts[key] not in registered_scripts}
            if len(diverse) < 4:
                continue
            for fit in combinations(pool, 4):
                probe = tuple(key for key in pool if key not in fit)
                if {scripts[key] for key in fit} & {scripts[key] for key in probe}:
                    continue
                additions = rng.sample(list(diverse.values()), 4)
                reference = average_objectives([target[1][key] for key in probe])
                small = [target[1][key] for key in fit]
                scores = {}
                for arm, batches in (("four", small), ("eight", small + [alternate[1][key] for key in additions])):
                    direction, _ = common_direction(torch.stack(list(median_capped_average(batches).values())))
                    slopes = directional_scores(direction, reference) or {}
                    changed = {label for label, value in slopes.items() if value > 1e-5}
                    counts[arm].update(changed)
                    counts[arm]["joint"] += int(bool(slopes) and len(changed) == len(reference))
                    scores[arm] = slopes
                rows.append({"style": style, "fit_four": fit, "extra_four": additions, "probe": probe, "scores": scores})
    if not rows:
        raise ValueError("No paired partitions have disjoint training scripts")
    increases_joint = counts["eight"]["joint"] > counts["four"]["joint"]
    protects = all(counts["eight"][name] >= counts["four"][name] for name in PROTECTED)
    return {"partitions": len(rows), "counts": {name: dict(c) for name, c in counts.items()},
            "guards": {"joint_descent_gain": increases_joint, "protected_descent_retention": protects},
            "select_wider_batch": increases_joint and protects, "rows": rows}


def guarded_comparison(plan):
    first, second = (gradients(item) for item in plan["gradients"])
    fresh = gradients(plan["fresh_probes"])
    inputs = plan["optimizer_registration"]
    optimizer = read_pinned(Path(inputs["path"]), inputs["sha256"])
    archives = (first, second, fresh)
    scripts = {key: item["text_sha256"] for key, item in optimizer["links"].items()}
    if (any(data[0]["registration_sha256"] != inputs["sha256"] for data in archives)
            or any(data[0][field] != first[0][field] for data in archives for field in BINDING)
            or any(data[2].keys() != first[2].keys() for data in archives)
            or any(not data[1].keys() <= set(optimizer["groups"]["train"]) for data in archives)
            or {scripts[key] for key in fresh[1]} & {scripts[key] for data in (first, second) for key in data[1]}
            or first[1].keys() & second[1].keys()):
        raise ValueError("The guarded comparison needs disjoint training probes at the frozen warm start")
    rng = Random(plan["seed"])
    rows = []
    counts = {arm: Counter(joint=0) for arm in ("four", "eight", "pitch_guarded", "energy_pitch_guarded")}
    for main, alternate in ((first, second), (second, first)):
        for style, pool in sorted(main[2].items()):
            probes = fresh[2][style]
            reference = average_objectives([fresh[1][key] for key in probes])
            for keys in combinations(pool, 4):
                others = rng.sample(alternate[2][style], 4)
                small = median_capped_average([main[1][key] for key in keys])
                other_half = median_capped_average([alternate[1][key] for key in others])
                wide = median_capped_average([main[1][key] for key in keys] + [alternate[1][key] for key in others])
                pitch_guards = [half["pitch_loss"] for half in (small, other_half) if "pitch_loss" in half]
                energy_guards = [half["phrase_energy_loss"] for half in (small, other_half)]
                arms = {"four": list(small.values()), "eight": list(wide.values()),
                        "pitch_guarded": [*wide.values(), *pitch_guards],
                        "energy_pitch_guarded": [*wide.values(), *pitch_guards, *energy_guards]}
                slopes_by_arm = {}
                for arm, groups in arms.items():
                    direction, _ = common_direction(torch.stack(groups))
                    slopes = directional_scores(direction, reference) or {}
                    moved = {label for label, value in slopes.items() if value > 1e-5}
                    counts[arm].update(moved)
                    counts[arm]["joint"] += int(bool(slopes) and len(moved) == len(reference))
                    slopes_by_arm[arm] = slopes
                rows.append({"style": style, "first_four": keys, "second_four": others,
                             "probes": probes, "scores": slopes_by_arm})
    baseline, guarded = counts["four"], counts["pitch_guarded"]
    guards = {"joint_descent_gain": guarded["joint"] > baseline["joint"],
              "protected_descent_retention": all(guarded[name] >= baseline[name] for name in PROTECTED)}
    combined = counts["energy_pitch_guarded"]
    energy_guards = {
        "energy_descent_gain": combined["phrase_energy_loss"] > guarded["phrase_energy_loss"],
        "joint_descent_retention": combined["joint"] >= guarded["joint"],
        "protected_descent_retention": all(combined[name] >= guarded[name]
                                            for name in (*PROTECTED, "phrase_voiced_loss")),
    }
    return {"partitions": len(rows), "counts": {arm: dict(values) for arm, values in counts.items()},
            "guards": guards, "select_pitch_guard": all(guards.values()),
            "energy_pitch_guards": energy_guards, "select_energy_pitch_guard": all(energy_guards.values()), "rows": rows}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--registration", required=True, type=Path)
    cli.add_argument("--registration-sha256", required=True)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    plan = read_pinned(args.registration, args.registration_sha256)
    result = guarded_comparison(plan) if "fresh_probes" in plan else comparison(plan)
    write_json(args.out, {**result, "registration_sha256": args.registration_sha256})
