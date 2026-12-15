"""Verify fixed training decisions and explain extra selections with independent phone positions."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import fit_attack_selector as selector
import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from build_attack_targets import load


def reason(frame, labels, supported, positive, guard):
    if guard[frame]:
        return "protected"
    if positive[frame]:
        return "target"
    if positive[max(0, frame - 1) : frame + 2].any():
        return "neighbor"
    if labels["status"] != "aligned":
        return "unmapped"
    nearby = []
    for w in labels["words"]:
        entry = w["phones"][0]
        if abs(entry["sample_24k"] // 480 - frame) <= 1 and entry["posterior"] >= 0.5:
            nearby.append((w["index"], entry["category"]))
    if not nearby:
        return "no_supported_start"
    if len(nearby) > 1:
        return "multiple_starts"
    index, category = nearby[0]
    if not index:
        return "opening"
    if category != "vowel":
        return "consonant_nearby"
    return "other_paired_vowel" if index in supported else "unpaired_vowel"


def theoretical_limit(scores, mask):
    # A strict cutoff above the largest protected score within each test fold
    # gives the greatest attainable recall under three zero-hit conditions.
    guard = mask["frication"] | mask["uncertain"] | mask["consonant"]
    if any(mask[k].sum() >= 1000 for k in ("frication", "uncertain")):
        raise ValueError("This bound assumes zero exposures for these guards")
    output = np.zeros(len(scores), bool)
    for fold in np.unique(mask["fold"]):
        where = mask["fold"] == fold
        limit = scores[where & guard].max(initial=-np.inf)
        output[where] = scores[where] > limit
    return selector.report(output, mask)


def review(folder, fit, rows, items):
    path = folder / "predictions.npz"
    if digest(path) != fit["predictions_sha256"]:
        raise ValueError("Unverified decisions")
    with np.load(path, allow_pickle=False) as f:
        m = dict(f)
    total = sum(r["frames"] for r in rows)
    start = 0
    for t, row in enumerate(rows):
        section = slice(start, start + row["frames"])
        if not np.all(m["take"][section] == t) or not np.all(m["fold"][section] == fit["folds"][row["family"]]):
            raise ValueError("Different family")
        for key, positions in row["masks"].items():
            if np.flatnonzero(m[key][section]).tolist() != positions:
                raise ValueError("Different reference")
        start = section.stop
    if (
        len(m["take"]) != total
        or not np.array_equal(m["guard"], np.logical_or.reduce([m[k] for k in selector.GUARDS]))
        or not np.array_equal(m["near"], selector.adjacent(m["positive"], m["take"]))
    ):
        raise ValueError("Incomplete supervision")
    results = {}
    for name, model in fit["arms"].items():
        scores = m[name]
        thresholds = np.array([r["cutoff"] for r in model["folds"]])
        chosen = scores > thresholds[m["fold"]]
        if not np.array_equal(chosen, m[name + "_selected"]) or selector.report(chosen, m) != model["crossfit"]:
            raise ValueError("Changed detector score")
        records = []
        for i, row in enumerate(rows):
            group = m["take"] == i
            label, _ = items[row["sha256"]]
            positions = {v["index"] for v in row["events"]}
            for frame in np.flatnonzero(chosen[group]):
                category = reason(frame, label, positions, m["positive"][group], m["guard"][group])
                records.append(
                    {
                        "id": row["id"],
                        "frame": int(frame),
                        "category": category,
                        "score": float(scores[group][frame]),
                        "guards": [k for k in selector.GUARDS if m[k][group][frame]],
                    }
                )
        results[name] = {
            "selected": len(records),
            "categories": dict(Counter(r["category"] for r in records)),
            "upper_bound": theoretical_limit(scores, m),
            "records": records,
        }
    return results


def run(args):
    before = read_pinned(args.root / "fit/fit.json", args.first_sha256)
    after = read_pinned(args.root / "transfer/fit.json", args.second_sha256)
    transfer = read_pinned(args.root / "transfer-plan.json", after["plan_sha256"])
    if (
        transfer["prior"] != args.first_sha256
        or before["folds"] != after["folds"]
        or before["code_sha256"] != digest(Path(selector.__file__))
    ):
        raise ValueError("Different study arms")
    plan = read_pinned(args.root / "fit-plan.json", before["plan_sha256"])
    data = read_pinned(args.root / "targets.json", plan["targets"])
    spec = read_pinned(args.root / "target-plan.json", data["plan_sha256"])
    items, _, _ = load(args.root, spec)
    result = {k: review(args.root / k, f, data["rows"], items) for k, f in (("fit", before), ("transfer", after))}
    write_json(
        args.out,
        {
            "first_sha256": args.first_sha256,
            "second_sha256": args.second_sha256,
            "code_sha256": digest(Path(__file__)),
            "results": result,
            "scope": "Training diagnostic only. Categories are mutually exclusive with protected frames first. Unpaired does not prove a defect. Bounds use known test masks and cannot supply a deployable cutoff. Original verdicts unchanged.",
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--first-sha256", required=True)
    cli.add_argument("--second-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
