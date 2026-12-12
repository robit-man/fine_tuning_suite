"""Compare native loss groupings using archived training gradients."""

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from phrase_common_descent import common_direction
from phrase_group_gradients import NATIVE_PARTS, average_objectives, directional_scores


TARGET = ("latent_loss", "code_loss", "cursor_error", "stop_loss")
REPLAY = ("replay_latent_loss", "replay_cursor_loss", "replay_stop_loss", "condition_regularization")
PARTITIONS = {
    "native_total": (("native_loss",),),
    "target_and_replay": (TARGET, REPLAY),
    "target_code_separate": (("code_loss",), ("latent_loss", "cursor_error", "stop_loss"), REPLAY),
    "acoustic_code_and_timing": (("latent_loss", "code_loss"), ("cursor_error", "stop_loss"), REPLAY),
    "all_native_terms": tuple((name,) for name in NATIVE_PARTS),
}


def all_descend(scores):
    return bool(scores) and min(scores.values()) > 1e-5


def measure_cases(cases, ids):
    fit = average_objectives([cases[key] for key in ids])
    probe = average_objectives([case for key, case in cases.items() if key not in ids])
    native_names = {"native_loss", *NATIVE_PARTS}
    controls = {name: value for name, value in fit.items() if name not in native_names}
    reference = {name: value for name, value in probe.items() if name not in NATIVE_PARTS}
    result = {}
    for key, partition in PARTITIONS.items():
        objectives = [sum(fit[name] for name in part) for part in partition]
        direction, decision = common_direction(torch.stack([*objectives, *controls.values()]))
        result[key] = {"fit_decision": decision["decision"], "probe_cosines": directional_scores(direction, reference)}
    return result


def tally(styles, scope):
    counts = {}
    for variant in PARTITIONS:
        selections = [trial[variant] for style in styles for trial in scope(style)]
        outputs = [row["probe_cosines"] for row in selections]
        counts[variant] = {
            "partitions": len(outputs),
            "fit_directions": sum(row["fit_decision"] == "apply" for row in selections),
            "all_probe_objectives_descend": sum(all_descend(scores) for scores in outputs),
            "native_probe_descent": sum(bool(scores) and scores.get("native_loss", 0) > 1e-5 for scores in outputs),
        }
    return counts


def run(args):
    diagnostic = read_pinned(args.diagnostic, args.diagnostic_sha256)
    if digest(args.vectors) != diagnostic["native_component_gradients_sha256"]:
        raise ValueError("Expected the archived gradients from the exact native decomposition")
    archive = load_file(args.vectors)
    by_case = {}
    for key, vector in archive.items():
        case, objective = key.split(".", 1)
        by_case.setdefault(case, {})[objective] = vector
    expected_ids = [case for row in diagnostic["rows"] for case in row["fit_cases"] + row["probe_cases"]]
    if len(set(expected_ids)) != 36 or set(expected_ids) != by_case.keys():
        raise ValueError("The component archive does not match the registered 36 training utterances")
    styles = []
    adverse_terms = Counter()
    for row in diagnostic["rows"]:
        ids = row["fit_cases"] + row["probe_cases"]
        cases = {case: by_case[case] for case in ids}
        splits = {fit: measure_cases(cases, fit) for fit in combinations(ids, 4)}
        slopes = row["grouped_probe_native_components"]["component_slopes"]
        worst = min(slopes, key=slopes.get)
        if row["grouped_probe_native_components"]["total_native_slope"] < 0:
            adverse_terms[worst] += 1
        styles.append({
            "style": row["style"], "worst_grouped_probe_native_component": worst,
            "registered_split": splits[tuple(row["fit_cases"])],
            "splits": [{"fit": list(fit), "evaluation": value} for fit, value in splits.items()],
        })
    write_json(args.out, {
        "scope": "Directional comparisons within the original training-only sample. The overlapping partitions are not independent trials.",
        "diagnostic_sha256": args.diagnostic_sha256, "vector_sha256": diagnostic["native_component_gradients_sha256"],
        "worst_components_in_adverse_registered_styles": dict(adverse_terms),
        "registered_split_counts": tally(styles, lambda style: [style["registered_split"]]),
        "all_four_two_split_counts": tally(styles, lambda style: [trial["evaluation"] for trial in style["splits"]]),
        "styles": styles,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for arg in ("diagnostic", "vectors", "out"):
        cli.add_argument(f"--{arg}", required=True, type=Path)
    cli.add_argument("--diagnostic-sha256", required=True)
    run(cli.parse_args())
