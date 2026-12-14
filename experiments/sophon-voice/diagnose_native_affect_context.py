"""Test whether native text state predicts graded affect response on omitted readers."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import os
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import digest, read_pinned, write_json
from calibrate_four_affect_strength import ARMS, STANDARD, choose, fractions
from calibrate_native_delivery_strength import capture_index, ordered_steps
from score_native_delivery import measure


GAINS = ARMS[2:]
SCHEDULES = [("0", *grades) for grades in combinations(GAINS, 3)]
COMPONENTS = 6
RIDGE_ALPHA = 10.0


def text_state(take):
    path = take["waveform"].with_suffix(".safetensors")
    if digest(path) != take["latent_sha256"]:
        raise ValueError(f"Native text state digest changed: {path}")
    memory = load_file(path)["text_memory"]
    if memory.ndim != 2 or not memory.size or not np.isfinite(memory).all():
        raise ValueError(f"Invalid native text memory: {path}")
    return np.r_[memory.mean(axis=0), memory.std(axis=0)]


def schedule_from_predictions(prediction):
    def rank(schedule):
        increments = np.diff([prediction[gain] for gain in schedule])
        return (np.count_nonzero(increments > 0), min(increments),
                -sum(abs(int(gain) - int(reference)) for gain, reference in zip(schedule, STANDARD, strict=True)))

    return max(SCHEDULES, key=rank)


def gain_features(styles, style, embedding, arm):
    flags = np.zeros(len(styles) * len(GAINS))
    flags[styles.index(style) * len(GAINS) + GAINS.index(arm)] = 1
    strength = int(arm) / 100
    return np.r_[flags, strength * embedding, strength ** 2 * embedding]


def measure_all(rows):
    files = {}
    for row in rows:
        for name in ("neutral", "directed"):
            item = row[name]
            files[Path(item["path"])] = item["sha256"]
        files.update({take["waveform"]: take["waveform_sha256"] for take in row["arms"].values()})
    with ProcessPoolExecutor(max_workers=4) as pool:
        data = {}
        for index, (path, values) in enumerate(zip(files, pool.map(measure, files.items()), strict=True), 1):
            data[path] = values
            print(f"measure {index}/{len(files)} {path.name}", flush=True)
    return data


def fold(registration, rows, features, text, reader):
    styles = sorted(registration["panels"])
    training = [index for index, row in enumerate(rows) if row["fold"] != reader]
    held = [index for index, row in enumerate(rows) if row["fold"] == reader]
    if {rows[index]["script"] for index in training} & {rows[index]["script"] for index in held}:
        raise ValueError(f"A script crosses the held reader split for {reader}")
    scale = np.quantile(np.abs([value for actor, samples in registration["acoustic_scale_inputs_by_reader"].items()
                                if actor != reader for value in samples]), .75, axis=0)
    scale[-1] = 0
    labels = []
    for row in rows:
        human = [features[Path(row[key]["path"])] for key in ("neutral", "directed")]
        native = {arm: features[take["waveform"]] for arm, take in row["arms"].items()}
        labels.append({"arms": fractions(human, native, scale)})

    pca = PCA(n_components=COMPONENTS, svd_solver="full").fit(text[training])
    compressed = pca.transform(text)
    embedding = StandardScaler().fit(compressed[training]).transform(compressed)
    x, y = [], []
    for index in training:
        for arm in GAINS:
            target = labels[index]["arms"][arm]["target_fraction"]
            if target is not None:
                x.append(gain_features(styles, rows[index]["style"], embedding[index], arm))
                y.append(target)
    if len(y) != len(training) * len(GAINS):
        raise ValueError(f"Missing registered fitting gain targets for {reader}")
    model = Ridge(alpha=RIDGE_ALPHA, fit_intercept=False).fit(x, y)
    fixed = {style: choose([labels[index] for index in training if rows[index]["style"] == style], SCHEDULES)
             for style in styles}
    results = []
    for index in held:
        row = rows[index]
        style = row["style"]
        predicted = model.predict([gain_features(styles, style, embedding[index], arm) for arm in GAINS])
        schedule = schedule_from_predictions({"0": 0., **dict(zip(GAINS, predicted.tolist(), strict=True))})
        results.append({"style": style, "case": row["id"], "script": row["script"], "reader": reader,
                        "fixed_schedule": fixed[style], "predicted_schedule": schedule,
                        "fixed_ordered": ordered_steps(labels[index], fixed[style]),
                        "predicted_ordered": ordered_steps(labels[index], schedule),
                        "adjacent": len(STANDARD) - 1})
    return results


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("The native text-state experiment uses an explicit CPU scope")
    registration = read_pinned(args.root / "registration.json", args.registration_sha256)
    acoustic = read_pinned(args.root / "calibration.json", args.calibration_sha256)
    source = registration["sources"]["fit"]
    fit = read_pinned(Path(source["path"]), source["sha256"])
    rows, settings, captures = capture_index(registration, args.root / "render", registration["sources"], fit["voice_sha256"])
    if (acoustic["registration_sha256"] != args.registration_sha256 or settings != acoustic["native_settings"]
            or captures != acoustic["captures"]):
        raise ValueError("The original fitting-only native waveform inventory changed")
    text = np.stack([text_state(row["arms"]["stock"]) for row in rows])
    features = measure_all(rows)
    cases = [case for reader in sorted(registration["acoustic_scale_inputs_by_reader"])
             for case in fold(registration, rows, features, text, reader)]
    summary = {style: {metric: sum(case[metric] for case in cases if case["style"] == style)
                       for metric in ("fixed_ordered", "predicted_ordered", "adjacent")}
               for style in registration["panels"]}
    if any(item["fixed_ordered"] != acoustic["by_style"][style]["ordered"] for style, item in summary.items()):
        raise ValueError("The fixed per-direction comparator must reproduce its sealed held-reader result")
    threshold = registration["minimum_ordered_fraction"]
    passed = (all(item["predicted_ordered"] >= threshold * item["adjacent"] for item in summary.values())
              and sum(item["predicted_ordered"] for item in summary.values()) >
              sum(item["fixed_ordered"] for item in summary.values()))
    write_json(args.out, {"scope": "Fitting-only native text-state diagnostic with leave-one-reader-out evaluation",
                          "acoustic_sha256": args.calibration_sha256, "registration_sha256": args.registration_sha256,
                          "maximum_training_text_components": COMPONENTS, "ridge_alpha": RIDGE_ALPHA,
                          "minimum_ordered_fraction": threshold, "passed": passed, "by_style": summary, "rows": cases})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--calibration-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args())
