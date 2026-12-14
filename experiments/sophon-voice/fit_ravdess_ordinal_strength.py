"""Train a gain-independent affect readout on original listener distributions."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from fit_ravdess_listener_readout import crossfit, fit, load_features, measure, pairs
from probe_perceived_strength import FEATURE_NAMES


def stronger_probability(left, right):
    if not left or not right:
        raise ValueError("Both clips need observed intensity ratings")
    difference = np.asarray(right)[:, None] - np.asarray(left)[None, :]
    return float(np.mean(difference > 0) + .5 * np.mean(difference == 0))


def rating_rows(admission):
    for family in admission["assessment"]:
        for pair in family["contrasts"]:
            left, right = (admission["ratings"][pair[side]]["matched_intensity"] for side in ("left", "right"))
            if min(len(left), len(right)) < admission["minimum_correct"]:
                raise ValueError("The rating contrast lacks recognized takes")
            yield {**{key: family[key] for key in ("actor", "statement", "style")}, **pair,
                   "probability_right_stronger": stronger_probability(left, right)}


def held_coverage(rows, scored):
    actors = {row["actor"] for row in scored}
    scripts = {row["statement"] for row in scored}
    coverage = []
    for actor, script in product(sorted(actors), sorted(scripts)):
        if not any(row["actor"] == actor and row["statement"] == script for row in scored):
            continue
        trained = [row for row in rows if row["actor"] != actor and row["statement"] != script]
        coverage.append({"held_actor": actor, "held_statement": script, "training_styles": Counter(
            row["style"] for row in trained)})
    return coverage


def run(args):
    admission = read_pinned(args.admission, args.admission_sha256)
    reference = read_pinned(args.reference, args.reference_sha256)
    mead = read_pinned(args.mead, args.mead_sha256)
    if (digest(args.archive) != admission["audio_sha256"] or reference["admission_sha256"] != args.admission_sha256
            or reference["mead_sha256"] != args.mead_sha256):
        raise ValueError("Use the original audio archive and exact registered comparator inputs")
    rows = list(rating_rows(admission))
    scored = pairs(admission)
    keys = [(row["left"], row["right"]) for row in scored]
    if keys != [(row["left"], row["right"]) for row in reference["held_pairs"]]:
        raise ValueError("The frozen scoring contrasts differ from the verified prior fit")
    indices = {(row["left"], row["right"]): index for index, row in enumerate(rows)}
    eligible = [indices[key] for key in keys]
    names = sorted({row[side] for row in rows for side in ("left", "right")})
    with ZipFile(args.archive) as archive, ProcessPoolExecutor(max_workers=args.workers) as pool:
        items = ((name, archive.read(f"Actor_{admission['ratings'][name]['actor']:02d}/{name}")) for name in names)
        profiles = {}
        for name, values in pool.map(load_features, items, chunksize=2):
            profiles[name] = values
            print(f"{len(profiles)}/{len(names)} original listener profiles", flush=True)
        takes = {row[side]["id"]: row[side] for row in mead["pairs"] for side in ("neutral", "directed")}
        paths = {key: args.mead.parent / "recordings" / take["file"] for key, take in takes.items()}
        if any(digest(path) != takes[key]["sha256"] for key, path in paths.items()):
            raise ValueError("An independent waveform changed after registration")
        endpoints = dict(pool.map(load_features, ((key, path.read_bytes()) for key, path in paths.items())))
    input_values = np.stack([profiles[row["right"]] - profiles[row["left"]] for row in rows])
    acoustic = input_values[:, :-1]
    old = crossfit(scored, acoustic[eligible])
    level = input_values[eligible, -1]
    for name, decision in (("prosody", old), ("level", level)):
        np.testing.assert_allclose(decision, [row["scores"][name] for row in reference["held_pairs"]], rtol=0, atol=1e-10)
    probabilities = np.asarray([row["probability_right_stronger"] for row in rows])
    fresh = crossfit(rows, acoustic, probabilities)[eligible]
    metrics = {name: measure(scored, decision)
               for name, decision in (("recorded_level", level), ("hard_order", old), ("listener_distribution", fresh))}
    candidate = metrics["listener_distribution"]
    advances = (candidate["macro_accuracy"] > metrics["recorded_level"]["macro_accuracy"]
                and all(2 * row["correct"] >= row["pairs"] for row in candidate["styles"].values()))
    fitted = fit(rows, acoustic, probabilities)
    differences = np.stack([endpoints[row["directed"]["id"]] - endpoints[row["neutral"]["id"]] for row in mead["pairs"]])
    diagnostics = {
        "recorded_level": measure(mead["pairs"], differences[:, -1]),
        "hard_order": measure(mead["pairs"], differences[:, :-1] @ np.asarray(reference["coefficients"]["prosody"])),
        "listener_distribution": measure(mead["pairs"], differences[:, :-1] @ fitted),
    }
    write_json(args.out, {
        "scope": "Same-actor, same-statement, same-affect listener rating distributions. Each scored fold excludes its actor and statement.",
        "selection": reference["selection"],
        "inputs": {name: getattr(args, f"{name}_sha256") for name in ("admission", "reference", "mead")},
        "training_contrasts": Counter(row["style"] for row in rows), "source_recordings": len(profiles),
        "features": FEATURE_NAMES, "coefficients": fitted.tolist(),
        "advances": advances, "held_results": metrics, "endpoint_diagnostic": diagnostics, "endpoint_cases": len(mead["pairs"]),
        "folds": held_coverage(rows, scored),
        "held_pairs": [{**row, "recorded_level": float(a), "hard_order": float(b), "listener_distribution": float(c)}
                       for row, a, b, c in zip(scored, level, old, fresh, strict=True)],
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("admission", "reference", "mead", "archive", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("admission", "reference", "mead"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--workers", type=int, default=3)
    run(cli.parse_args())
