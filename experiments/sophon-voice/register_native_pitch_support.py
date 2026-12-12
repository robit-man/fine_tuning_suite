"""Register native word frames available for local pitch correction."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from hift_reference_oracle import HOP, SAMPLE_RATE
from prepare_delivery_word_pitch import MATERIAL_SEMITONES


def word_frames(windows, count):
    return {position for position in range(count)
            if any(start <= (position + .5) * HOP / SAMPLE_RATE < stop for start, stop in windows)}


def register_support(plan):
    examples, outcomes = {}, defaultdict(Counter)
    for key, example in plan["examples"].items():
        samples = plan["trajectories"][example["trajectory"]]["samples"]
        if samples < HOP or samples % HOP:
            raise ValueError(f"native waveform does not have a full mel clock: {key}")
        frame_count = samples // HOP
        contexts = example["contexts"]
        material = {position for position, word in contexts.items()
                    if abs(word["target_st"] - word["native_st"]) >= MATERIAL_SEMITONES}
        protected = set().union(*(word_frames(word["windows_s"], frame_count) for position, word in contexts.items()
                                  if position not in material))
        labels = {}
        for position, word in contexts.items():
            focus = word_frames([word["windows_s"][1]], frame_count)
            if not focus:
                raise ValueError(f"registered pitch target has no center frames: {key}/{position}")
            available = focus - protected if position in material else set()
            if position not in material:
                status = "near_target"
            elif available == focus:
                status = "available"
            elif available:
                status = "partial_overlap"
            else:
                status = "protected_overlap"
            outcomes[example["cohort"]][status] += 1
            labels[position] = {"status": status, "focus_frames": sorted(focus), "eligible_frames": sorted(available)}
        examples[key] = {"cohort": example["cohort"], "trajectory": example["trajectory"], "style": example["style"],
                         "frame_count": frame_count, "protected_frames": sorted(protected), "contexts": labels}
    return examples, outcomes


def run(args):
    plan = read_pinned(args.trajectories, args.trajectories_sha256)
    examples, outcomes = register_support(plan)
    if {cohort: sum(values.values()) for cohort, values in outcomes.items()} != plan["contexts"]:
        raise ValueError("local support must retain every registered pitch context")
    write_json(args.out, {"scope": "Optimizer word-clock geometry on the original emitted native mel grid.",
                          "source_sha256": digest(Path(__file__)), "trajectories_sha256": args.trajectories_sha256,
                          "material_semitones": MATERIAL_SEMITONES, "hop_samples": HOP, "sample_rate_hz": SAMPLE_RATE,
                          "outcomes": outcomes, "examples": examples})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--trajectories", type=Path, required=True)
    cli.add_argument("--trajectories-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
