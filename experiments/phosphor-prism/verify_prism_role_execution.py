"""Verify a completed quotation fit against the registered roles and replay slots."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def verify(fit, coverage_path, replay_path):
    sources = {
        "coverage": coverage_path,
        "replay": replay_path,
        "recipe": fit / "recipe.json",
        "schedule": fit / "recording-schedule.json",
        "optimizer_journal": fit / "steps.jsonl",
        "summary": fit / "summary.json",
    }
    data = {name: path.read_bytes() for name, path in sources.items()}
    digests = {name: sha256(raw).hexdigest() for name, raw in data.items()}
    plan, replay, recipe, schedule, summary = (
        json.loads(data[name]) for name in ("coverage", "replay", "recipe", "schedule", "summary")
    )
    updates = plan["updates"]
    if (
        recipe["expression_case_schedule_sha256"] != digests["coverage"]
        or recipe["expression_replay_schedule_sha256"] != digests["replay"]
        or plan["replay_schedule_sha256"] != digests["replay"]
        or schedule["recipe_sha256"] != digests["recipe"]
        or summary["recipe_sha256"] != digests["recipe"]
        or any(row["updates"] != updates for row in (replay, recipe, schedule))
        or summary["completed_updates"] != updates
    ):
        raise ValueError("The completed fit and role registration do not bind the same optimizer schedule")

    raw_journal = data["optimizer_journal"]
    journal = [json.loads(line) for line in raw_journal.splitlines()]
    if not raw_journal.endswith(b"\n") or [row["step"] for row in journal] != list(range(1, updates + 1)):
        raise ValueError("The optimizer journal must contain every ordered update")
    if "validation_loss" not in journal[-1] or not journal[-1].get("validation_groups"):
        raise ValueError("The last optimizer step must have completed retained validation")

    recorded = schedule["expression_slots"]
    fixed = schedule["fixed_non_expression_slots"]
    slots = {row["step"]: row for row in recorded}
    all_steps = [row["step"] for row in recorded] + [step for step, _ in fixed]
    if fixed != replay["fixed_non_expression_slots"] or sorted(all_steps) != list(range(1, updates + 1)):
        raise ValueError("The applied expression and fixed replay slots differ from the registered partition")
    observed = {row["step"]: row for row in journal if "expression_case" in row}
    if observed.keys() != slots.keys():
        raise ValueError("The optimizer journal differs from the registered expression slots")
    for step, slot in slots.items():
        row = observed[step]
        if [row["expression_case"], row["expression_level"]] != slot["case"] or row["target_kind"] != slot["bucket"]:
            raise ValueError(f"The recorded expression at update {step} differs from its scheduled case and lane")

    scenes = plan["included_training_scenes"]
    if not scenes or len(set(scenes)) != len(scenes) or not plan["lanes"]:
        raise ValueError("Role coverage requires distinct registered scenes and at least one lane")
    expected = {(lane, f"{scene}-{role}") for lane in plan["lanes"] for scene in scenes
                for role in ("perform", "review")}
    actual = Counter()
    for row in plan["overrides"]:
        step = row["step"]
        slot = slots[step]
        lane = slot["bucket"].partition("/")[0]
        if row["case"] != slot["case"] or row["lane"] != lane or row["recording_sha256"] != slot["recording_sha256"]:
            raise ValueError(f"The registered role exposure differs from the applied slot at update {step}")
        actual[lane, slot["case"][0]] += 1
    if actual.keys() != expected or any(count != 1 for count in actual.values()):
        raise ValueError("The applied role exposures must cover each distinct registered pair in each lane once")

    return {
        "scope": "Completed optimizer journal joined to the digest-bound recording schedule",
        "completed_updates": updates,
        "expression_updates": len(observed),
        "fixed_replay_slots": len(fixed),
        "role_scenes": len(scenes),
        "role_exposures_by_lane": dict(Counter(lane for lane, _ in actual)),
        "inputs_sha256": digests,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit-output", "coverage-plan", "replay-plan", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.fit_output, args.coverage_plan, args.replay_plan)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
