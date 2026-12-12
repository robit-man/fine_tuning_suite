"""Register native word frames available for local pitch correction."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from audit_opening_breath import digest, read_pinned, words, write_json
from hift_reference_oracle import HOP, SAMPLE_RATE
from prepare_delivery_word_pitch import MATERIAL_SEMITONES
from prepare_talker_word_alignment import anchors_on_reference
from score_delivery_word_pitch import spans_for


def word_frames(windows, count):
    return {position for position in range(count)
            if any(start <= (position + .5) * HOP / SAMPLE_RATE < stop for start, stop in windows)}


def register_support(plan, recognized=None):
    examples, outcomes = {}, defaultdict(Counter)
    for key, example in plan["examples"].items():
        samples = plan["trajectories"][example["trajectory"]]["samples"]
        if samples < HOP or samples % HOP:
            raise ValueError(f"native waveform does not have a full mel clock: {key}")
        frame_count = samples // HOP
        contexts = example["contexts"]
        clock = {} if recognized is None else recognized[key]
        material = {position for position, word in contexts.items()
                    if abs(word["target_st"] - word["native_st"]) >= MATERIAL_SEMITONES}
        protected = set().union(*(word_frames([*word["windows_s"], *(clock.get(position) or ())], frame_count)
                                  for position, word in contexts.items() if position not in material))
        labels = {}
        for position, word in contexts.items():
            intervals = word["windows_s"] if recognized is None else clock.get(position)
            focus = word_frames([intervals[1]], frame_count) if intervals else set()
            if not focus:
                if recognized is None:
                    raise ValueError(f"registered pitch target has no center frames: {key}/{position}")
            available = focus - protected if position in material else set()
            if position not in material:
                status = "near_target"
            elif not focus:
                status = "unmeasured_stock_clock"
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


def recognized_stock_plan(plan, renders, score):
    clocks, examples, totals = {}, {}, Counter()
    for key, case in renders["cases"].items():
        source = plan["examples"][key]
        original = plan["trajectories"][source["trajectory"]]
        capture, speech = case["arms"]["stock"], score["speech"][key]["stock"]
        if (source["cohort"] != "train" or not case["native_pcm_exact"] or original["samples"] != capture["samples"]
                or original["waveform_sha256"] != capture["waveform_sha256"]
                or capture["waveform_sha256"] != speech["waveform_sha256"]):
            raise ValueError(f"stock word recognition requires exact registered optimizer-training PCM: {key}")
        lexical = words(case["text"])
        observed = [dict(span, word=term, posterior_mean=1.) for span in speech["words"] for term in words(span["word"])]
        anchors = anchors_on_reference(lexical, {"word_spans": observed})
        coverage = {position: source["contexts"][position] for position in case["contexts"]}
        clocks[key] = {}
        for position in coverage:
            focus = int(position)
            if lexical[focus - 1:focus + 2] != coverage[position]["words"]:
                raise ValueError(f"changed stock word neighborhood: {key}/{position}")
            clocks[key][position] = spans_for(anchors, focus, original["samples"] / SAMPLE_RATE)
        examples[key] = {**source, "contexts": coverage}
        totals[source["cohort"]] += len(coverage)
    if sum(totals.values()) != score["registered_contexts"]:
        raise ValueError("the stock-clock registration must retain every scored optimizer-training context")
    return {**plan, "examples": examples, "contexts": dict(totals)}, clocks


def run(args):
    plan = read_pinned(args.trajectories, args.trajectories_sha256)
    recognized = None
    if args.renders:
        renders = read_pinned(args.renders, args.renders_sha256)
        score = read_pinned(args.score, args.score_sha256)
        if renders["trajectories_sha256"] != args.trajectories_sha256 or score["renders_sha256"] != args.renders_sha256:
            raise ValueError("stock recognition must describe the registered native trajectories")
        plan, recognized = recognized_stock_plan(plan, renders, score)
    examples, outcomes = register_support(plan, recognized)
    if {cohort: sum(values.values()) for cohort, values in outcomes.items()} != plan["contexts"]:
        raise ValueError("local support must retain every registered pitch context")
    write_json(args.out, {"scope": "Optimizer word-clock geometry on the original emitted native mel grid.",
                          "source_sha256": digest(Path(__file__)), "trajectories_sha256": args.trajectories_sha256,
                          "stock_recognition_sha256": args.score_sha256, "stock_render_sha256": args.renders_sha256,
                          "material_semitones": MATERIAL_SEMITONES, "hop_samples": HOP, "sample_rate_hz": SAMPLE_RATE,
                          "outcomes": outcomes, "examples": examples})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--trajectories", type=Path, required=True)
    cli.add_argument("--trajectories-sha256", required=True)
    for name in ("renders", "score"):
        cli.add_argument(f"--{name}", type=Path)
        cli.add_argument(f"--{name}-sha256")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    supplied = (args.renders, args.renders_sha256, args.score, args.score_sha256)
    if any(supplied) and not all(supplied):
        cli.error("stock recognition requires both pinned render and score receipts")
    run(args)
