"""Fit a perceived-strength readout from partial orders of original recordings."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import digest, read_pinned, write_json
from probe_perceived_strength import FEATURE_NAMES, features


def load_features(item):
    key, raw = item
    signal, rate = soundfile.read(BytesIO(raw), dtype="float32")
    profile, level = features(signal, rate)
    return key, np.r_[profile, level]


def pairs(admission):
    rows = []
    for family in admission["assessment"]:
        for pair in family["contrasts"]:
            if pair["holm_p"] <= admission["family_alpha"] and pair["gap"] >= admission["minimum_rating_gap"]:
                rows.append({**{key: family[key] for key in ("actor", "statement", "style")}, **pair})
    return rows


def measure(rows, predictions):
    summary = {}
    for style in sorted({row["style"] for row in rows}):
        scores = [float(prediction) for row, prediction in zip(rows, predictions, strict=True) if row["style"] == style]
        summary[style] = {"correct": sum(value > 0 for value in scores), "pairs": len(scores)}
    return {"styles": summary, "macro_accuracy": float(np.mean([row["correct"] / row["pairs"] for row in summary.values()]))}


def fit(rows, values, probabilities=None):
    cells = Counter((row["style"], row["actor"]) for row in rows)
    actors = Counter(style for style, _ in cells)
    weights = np.asarray([1. / (cells[row["style"], row["actor"]] * actors[row["style"]]) for row in rows])
    weights = np.tile(weights / weights.mean(), 2)
    mirrored = np.vstack((values, -values))
    scaler = StandardScaler(with_mean=False).fit(mirrored, sample_weight=weights)
    model = LogisticRegression(C=.3, fit_intercept=False, max_iter=300)
    scaled = scaler.transform(mirrored)
    labels = np.repeat((1, 0), len(values))
    if probabilities is None:
        model.fit(scaled, labels, sample_weight=weights)
    else:
        keep = np.tile(probabilities, 2)
        model.fit(np.tile(scaled, (2, 1)), np.r_[labels, 1 - labels],
                  sample_weight=np.r_[weights * keep, weights * (1 - keep)])
    return model.coef_[0] / scaler.scale_


def crossfit(rows, values, probabilities=None):
    actors = np.asarray([row["actor"] for row in rows])
    scripts = np.asarray([row["statement"] for row in rows])
    estimates = np.full(len(values), np.nan)
    for actor, script in product(np.unique(actors), np.unique(scripts)):
        test = (actors == actor) & (scripts == script)
        if not test.any():
            continue
        learn = (actors != actor) & (scripts != script)
        training = [row for row, include in zip(rows, learn, strict=True) if include]
        target = None if probabilities is None else probabilities[learn]
        estimates[test] = values[test] @ fit(training, values[learn], target)
    if not np.isfinite(estimates).all():
        raise ValueError("The readout has unevaluated actor and statement combinations")
    return estimates


def run(args):
    evidence = read_pinned(args.admission, args.admission_sha256)
    mead = read_pinned(args.mead, args.mead_sha256)
    if digest(args.archive) != evidence["audio_sha256"]:
        raise ValueError("The original RAVDESS archive differs from the published ratings join")
    rows = pairs(evidence)
    if not rows or not mead["pairs"]:
        raise ValueError("The comparison requires both listener-rated pairs and independent strong endpoints")
    names = {row[side] for row in rows for side in ("left", "right")}
    profiles = {}
    with ZipFile(args.archive) as archive, ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = ((name, archive.read(f"Actor_{evidence['ratings'][name]['actor']:02d}/{name}")) for name in sorted(names))
        for key, profile in pool.map(load_features, tasks):
            profiles[key] = profile
            print(f"{len(profiles)}/{len(names)} original RAVDESS profiles", flush=True)
        references = {}
        for row in mead["pairs"]:
            for side in ("neutral", "directed"):
                take = row[side]
                path = args.mead.parent / "recordings" / take["file"]
                if digest(path) != take["sha256"]:
                    raise ValueError(f"Changed source waveform {take['id']}")
                references[take["id"]] = path
        for key, profile in pool.map(load_features, ((key, path.read_bytes()) for key, path in references.items())):
            profiles[key] = profile
    values = np.stack([profiles[row["right"]] - profiles[row["left"]] for row in rows])
    estimates = {"level": values[:, -1], "prosody": crossfit(rows, values[:, :-1]),
                 "prosody_and_level": crossfit(rows, values)}
    metrics = {name: measure(rows, predictions) for name, predictions in estimates.items()}
    fits = {"prosody": fit(rows, values[:, :-1]), "prosody_and_level": fit(rows, values)}
    external = np.stack([profiles[row["directed"]["id"]] - profiles[row["neutral"]["id"]] for row in mead["pairs"]])
    endpoints = {"level": external[:, -1], "prosody": external[:, :-1] @ fits["prosody"],
                 "prosody_and_level": external @ fits["prosody_and_level"]}
    prosody = metrics["prosody"]
    admitted = (prosody["macro_accuracy"] > metrics["level"]["macro_accuracy"]
                and all(2 * row["correct"] >= row["pairs"] for row in prosody["styles"].values()))
    write_json(args.out, {
        "scope": "Audio-only RAVDESS listener pair order, holding out both actor and statement. MEAD measures publisher-directed endpoints.",
        "admission_sha256": args.admission_sha256, "mead_sha256": args.mead_sha256,
        "features": (*FEATURE_NAMES, "absolute_active_rms_db"), "matched_listener_pairs": len(rows),
        "selection": "Advance the gain-independent readout only if macro accuracy improves over recorded level and every affect reaches 50%.",
        "advance_prosody_readout": admitted, "coefficients": {name: vector.tolist() for name, vector in fits.items()},
        "listener_pair_results": metrics,
        "endpoint_direction_results": {name: measure(mead["pairs"], predictions) for name, predictions in endpoints.items()},
        "held_pairs": [{**row, "scores": {name: float(estimates[name][index]) for name in estimates}}
                       for index, row in enumerate(rows)],
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("admission", "mead", "archive", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("admission", "mead"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--workers", type=int, default=3)
    run(cli.parse_args())
