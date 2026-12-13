"""Register complete role pairs from screened training scenes on both native input lanes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from math import ceil
from pathlib import Path
import random

from fit_prism_receipt_adapter import sha, write_json
from prism_expression_fit_data import load_examples


LANES = ("expression_tools", "expression_text")


def extend_replay(reference, cycle, reserved, role_count):
    """Extend a completed replay by full cycles while keeping earlier replay slots."""
    length = len(cycle)
    updates = reference["updates"]
    if not length or updates < length or updates % length:
        raise ValueError("replay extension needs a completed whole-cycle recording schedule")
    lanes = [kind.split("/", 1)[0] for kind in cycle]
    fixed = reference["fixed_non_expression_slots"]
    slots = reference["expression_slots"]
    if sorted([step for step, _ in fixed] + [row["step"] for row in slots]) != list(range(1, updates + 1)):
        raise ValueError("the sealed schedule does not partition the completed updates")
    if (any(lanes[(step - 1) % length].startswith("expression") for step, _ in fixed)
            or any(lanes[(row["step"] - 1) % length] != row["bucket"].split("/", 1)[0] for row in slots)):
        raise ValueError("the sealed replay does not follow the registered training cycle")
    per_cycle = Counter(lanes)
    if not all(per_cycle[lane] and reserved[lane] >= 0 for lane in LANES):
        raise ValueError("replay extension needs both role lanes and valid counts of expression slots to retain")
    total = length * max(updates // length, *(ceil((role_count + reserved[lane]) / per_cycle[lane]) for lane in LANES))
    offsets = range(0, total, updates)
    return {
        "updates": total,
        "fixed_non_expression_slots": [[step + offset, index] for offset in offsets for step, index in fixed
                                       if step + offset <= total],
        "expression_slots": [{**row, "step": row["step"] + offset} for offset in offsets for row in slots
                             if row["step"] + offset <= total],
    }


def plan(args):
    source_schedule = json.loads(args.replay.read_text())
    source_scenes = json.loads(args.scenes.read_text())["rows"]
    source_placements = {row["scene"]: row["position"] for row in source_scenes if row["split"] == "train"}
    examples = load_examples(args.renders, args.screen)["train"]
    members = defaultdict(dict)
    for example in examples:
        if example.role_contrast in source_placements and example.level == 0:
            members[example.role_contrast][example.name] = example
    if not members:
        raise ValueError("no registered training role pairs survived the lexical screen")

    scenes = sorted(members)
    random.Random(args.seed).shuffle(scenes)
    pairs = []
    for index, scene in enumerate(scenes):
        names = (f"{scene}-perform", f"{scene}-review")
        if set(names) != members[scene].keys():
            raise ValueError(f"the registered training role pair is incomplete: {scene}")
        pairs.extend(members[scene][name] for name in (names if index % 2 == 0 else reversed(names)))

    extension = None
    updates = args.updates
    if getattr(args, "extend_with", None):
        recipe_path, coverage_path = args.extend_with
        recipe = json.loads(recipe_path.read_text())
        coverage = json.loads(coverage_path.read_text())
        if (source_schedule["recipe_sha256"] != sha(recipe_path)
                or recipe["expression_case_schedule_sha256"] != sha(coverage_path)
                or recipe["updates"] != source_schedule["updates"] or coverage["updates"] != recipe["updates"]):
            raise ValueError("replay extension requires the recipe and role plan of the sealed recording schedule")
        reserved = {lane: coverage["lanes"][lane]["available"] - coverage["lanes"][lane]["overridden"] for lane in LANES}
        source_schedule = extend_replay(source_schedule, recipe["acoustic_cycle"], reserved, len(pairs))
        updates = source_schedule["updates"]
        extension = {"recipe_sha256": sha(recipe_path), "coverage_sha256": sha(coverage_path),
                     "minimum_other_expression_slots": reserved, "cycle_length": len(recipe["acoustic_cycle"])}
    if not 0 < updates <= source_schedule["updates"]:
        raise ValueError("the previous recording schedule does not cover the requested updates")

    replay = {"updates": updates, "source_schedule_sha256": sha(args.replay),
              "fixed_non_expression_slots": [row for row in source_schedule["fixed_non_expression_slots"]
                                             if row[0] <= updates]}
    slots = [row for row in source_schedule["expression_slots"] if row["step"] <= updates]
    replay_steps = [step for step, _ in replay["fixed_non_expression_slots"]]
    expression_steps = [row["step"] for row in slots]
    if sorted(replay_steps + expression_steps) != list(range(1, updates + 1)):
        raise ValueError("the previous recording schedule does not partition the requested updates")

    overrides = []
    lanes = {}
    for lane in LANES:
        available = [row for row in slots if row["bucket"].split("/", 1)[0] == lane]
        if len(available) < len(pairs):
            raise ValueError(f"{lane} has {len(available)} slots for {len(pairs)} screened roles")
        selected = sorted(available, key=lambda row: (row["bucket"] != f"{lane}/controls", row["step"]))[:len(pairs)]
        lanes[lane] = {"available": len(available), "overridden": len(selected),
                       "original_buckets": dict(Counter(row["bucket"] for row in selected))}
        for row, example in zip(sorted(selected, key=lambda slot: slot["step"]), pairs, strict=True):
            overrides.append({"step": row["step"], "lane": lane, "case": [example.name, example.level],
                              "recording_sha256": example.input_sha256})

    args.out.mkdir(mode=0o700)
    replay_file = args.out / "replay-prefix.json"
    write_json(replay_file, replay)
    overrides.sort(key=lambda row: row["step"])
    schedule = {
        "updates": updates, "replay_schedule_sha256": sha(replay_file), "render_sha256": sha(args.renders),
        "screen_sha256": sha(args.screen), "scene_sources_sha256": sha(args.scenes), "seed": args.seed,
        "registered_training_scenes": len(source_placements), "included_training_scenes": scenes,
        "placement_counts": dict(Counter(source_placements[scene] for scene in scenes)),
        "coverage_complete_after_update": overrides[-1]["step"], "lanes": lanes, "overrides": overrides,
    }
    if extension is not None:
        schedule["replay_extension"] = extension
    write_json(args.out / "expression-case-schedule.json", schedule)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("renders", "screen", "scenes", "replay", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--updates", type=int)
    budget.add_argument("--extend-with", type=Path, nargs=2, metavar=("RECIPE", "ROLE_PLAN"),
                        help="Use full cycles as needed while retaining the earlier allocation for other expressions")
    parser.add_argument("--seed", type=int, required=True)
    plan(parser.parse_args())
