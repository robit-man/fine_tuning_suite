"""Register complete role pairs from screened training scenes on both native input lanes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from fit_prism_receipt_adapter import sha, write_json
from prism_expression_fit_data import load_examples


LANES = ("expression_tools", "expression_text")


def plan(args):
    source_schedule = json.loads(args.replay.read_text())
    if not 0 < args.updates <= source_schedule["updates"]:
        raise ValueError("the previous recording schedule does not cover the requested updates")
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

    replay = {"updates": args.updates, "source_schedule_sha256": sha(args.replay),
              "fixed_non_expression_slots": [row for row in source_schedule["fixed_non_expression_slots"]
                                             if row[0] <= args.updates]}
    slots = [row for row in source_schedule["expression_slots"] if row["step"] <= args.updates]
    replay_steps = [step for step, _ in replay["fixed_non_expression_slots"]]
    expression_steps = [row["step"] for row in slots]
    if sorted(replay_steps + expression_steps) != list(range(1, args.updates + 1)):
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
    write_json(args.out / "expression-case-schedule.json", {
        "updates": args.updates, "replay_schedule_sha256": sha(replay_file), "render_sha256": sha(args.renders),
        "screen_sha256": sha(args.screen), "scene_sources_sha256": sha(args.scenes), "seed": args.seed,
        "registered_training_scenes": len(source_placements), "included_training_scenes": scenes,
        "placement_counts": dict(Counter(source_placements[scene] for scene in scenes)),
        "coverage_complete_after_update": overrides[-1]["step"], "lanes": lanes, "overrides": overrides,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("renders", "screen", "scenes", "replay", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    plan(parser.parse_args())
