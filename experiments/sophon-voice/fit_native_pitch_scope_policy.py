"""Select word scoping from training-only pitch, recognition, and window geometry."""

from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

from audit_opening_breath import digest, read_pinned, write_json


THRESHOLDS_MS = (80, 140, 200, 260, 320)
RECOGNIZERS = ("whisper", "ctc")
CLOCKS = ("recognized_absolute", "fixed_absolute")


def rows_for(cohort, comparison, unscoped, scoped):
    original = unscoped["cases"]["calibration"]
    bounded = scoped["cases"]["scoped"]
    measured = comparison["cohorts"][cohort]
    metrics = {clock: {(row["case"], row["arm"]): row for row in measured[clock]["pairs"]} for clock in CLOCKS}
    if original.keys() != bounded.keys():
        raise ValueError("scoping requires the same complete training and checked script cohorts")
    result = []
    for key, case in original.items():
        if case["cohort"] != cohort or case["focus"] is None:
            continue
        other = bounded[key]
        if (other["cohort"] != cohort or other["text"] != case["text"] or other["focus"] != case["focus"]
                or other["arms"].keys() != case["arms"].keys() or other["arms"]["stock"]["sha256"] != case["arms"]["stock"]["sha256"]):
            raise ValueError(f"scoping changed registered stock, focus, or script membership for {key}")
        focus = case["focus"]
        width = (focus["stop_frame"] - focus["start_frame"]) * 20
        for arm in case["arms"]:
            if arm == "stock":
                continue
            spoken = {}
            for label, source in (("unscoped", case), ("scoped", other)):
                spoken[label] = {name: source["arms"][arm]["normalized"][name]["word_edits"] for name in RECOGNIZERS}
            result.append({"case": key, "arm": arm, "direction": arm.split("-")[0], "focus_duration_ms": width,
                           "spoken": spoken, "acoustic": {clock: metrics[clock].get((key, arm)) for clock in CLOCKS}})
    if len(result) != measured["recognized_absolute"]["registered"]:
        raise ValueError("scoping policy requires every labeled scope request")
    return result


def score(rows, policy):
    recognized, fixed = [], []
    edits, selection = Counter(), []
    neighbor = []
    for row in rows:
        threshold = policy[row["direction"]]
        mode = "scoped" if threshold is not None and row["focus_duration_ms"] >= threshold else "unscoped"
        selection.append({"case": row["case"], "arm": row["arm"], "mode": mode})
        edits.update(row["spoken"][mode])
        if pitch := row["acoustic"]["recognized_absolute"]:
            recognized.append(pitch[mode]["absolute_error_st"])
            neighbor.append(pitch[mode]["maximum_neighbor_shift_st"])
        if pitch := row["acoustic"]["fixed_absolute"]:
            fixed.append(pitch[mode]["absolute_error_st"])
    return {"registered": len(rows), "recognized_pairs": len(recognized), "fixed_pairs": len(fixed), "edits": edits,
            "mean_recognized_pitch_error_st": mean(recognized), "mean_fixed_pitch_error_st": mean(fixed),
            "mean_recognized_neighbor_pitch_st": mean(neighbor),
            "scoped": sum(row["mode"] == "scoped" for row in selection), "selection": selection}


def preserves(candidate, baseline):
    return all(candidate["edits"][name] <= baseline["edits"][name] for name in RECOGNIZERS) and all(
        candidate[name] <= baseline[name] + 1e-9 for name in ("mean_recognized_pitch_error_st", "mean_fixed_pitch_error_st"))


def run(args):
    original = read_pinned(args.raw, args.raw_sha256)
    scoped = read_pinned(args.scoped, args.scoped_sha256)
    paired = read_pinned(args.comparison, args.comparison_sha256)
    training, reserved = (rows_for(cohort, paired, original, scoped) for cohort in ("train", "validation"))
    if {row["case"] for row in training} & {row["case"] for row in reserved}:
        raise ValueError("a reserved word overlaps training")
    baseline = {"down": None, "up": None}
    stock_training = score(training, baseline)
    policies = []
    for thresholds in product((None, *THRESHOLDS_MS), repeat=2):
        policy = dict(zip(("down", "up"), thresholds, strict=True))
        result = score(training, policy)
        result.pop("selection")
        policies.append({"thresholds_ms": policy, "training": result, "qualifies": preserves(result, stock_training)})
    selected = min((row for row in policies if row["qualifies"]), key=lambda row: (
        row["training"]["mean_recognized_neighbor_pitch_st"], row["training"]["scoped"]))
    review = score(reserved, selected["thresholds_ms"])
    raw = score(reserved, baseline)
    review["lexical_and_pitch_guard"] = preserves(review, raw)
    review["neighbor_improved"] = review["mean_recognized_neighbor_pitch_st"] < raw["mean_recognized_neighbor_pitch_st"]
    print("progress 1/1 selected training-only scope thresholds", flush=True)
    write_json(args.out, {"scope": "Training-only selection of a duration threshold per sign on measured waveform pairs.",
                          "source_sha256": digest(Path(__file__)), "raw_sha256": args.raw_sha256,
                          "scoped_sha256": args.scoped_sha256, "comparison_sha256": args.comparison_sha256,
                          "training_policies": policies, "selected": selected, "reserved": review, "reserved_raw": raw})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("raw", "scoped", "comparison", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("raw", "scoped", "comparison"):
        cli.add_argument(f"--{name}-sha256", required=True)
    run(cli.parse_args())
