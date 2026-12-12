"""Fit word-duration and inter-word gap controls from matched human readings."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import isfinite, log, log1p
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from audit_opening_breath import digest, read_pinned, write_json


ROLES = ("human_neutral", "human_directed", "native")
MIN_POSTERIOR = .80
GAP_SCALE_S = .020


def collect(anchor_panel, training_scripts):
    observations = {"word": [], "gap": []}
    omissions = Counter()
    for pair in anchor_panel["qualified"]:
        if pair["split"] != "train":
            raise ValueError("Cadence training requires the training-only human recordings")
        if pair["text_sha256"] not in training_scripts:
            omissions["outside_optimizer_training"] += 1
            continue
        previous = None
        for anchor in pair["anchors"]:
            position = anchor["word_index"]
            spans = [anchor[role] for role in ROLES]
            onset = [span["start_s"] for span in spans]
            end = [span["end_s"] for span in spans]
            durations = [stop - start for start, stop in zip(onset, end, strict=True)]
            if (not all(isfinite(value) and value >= 0 for value in onset)
                    or not all(isfinite(value) and value > 0 for value in durations)
                    or not all(MIN_POSTERIOR <= span["posterior_mean"] <= 1 for span in spans)):
                omissions["word_alignment"] += 1
                previous = None
                continue
            style = pair["style"]
            identity = (pair["text_sha256"], style, pair["directed"], position)
            features = {"style": style, "word_characters": log1p(len(anchor["word"])),
                        "stock_word_duration": log(durations[2]), "initial_word": float(position == 0)}
            observations["word"].append((identity, features, log(durations[1] / durations[0])))
            if previous and position == previous[0] + 1:
                gaps = [start - stop for start, stop in zip(onset, previous[1], strict=True)]
                if min(gaps) >= 0:
                    transformed = [log1p(gap / GAP_SCALE_S) for gap in gaps]
                    features = {**features, "stock_gap": transformed[2]}
                    observations["gap"].append((identity, features, transformed[1] - transformed[0]))
                else:
                    omissions["overlapping_alignment"] += 1
            previous = position, end
    return observations, omissions


def fit_context(features, target, scripts):
    weights = Counter(scripts)
    vectorizer = DictVectorizer(sparse=False)
    vectors = vectorizer.fit_transform(features)
    model = Ridge(alpha=4.).fit(vectors, target, sample_weight=[1. / weights[script] for script in scripts])
    return vectorizer, model


def fit(observations):
    observations = sorted(observations, key=lambda row: row[0])
    scripts, styles, _, _ = map(np.asarray, zip(*(row[0] for row in observations), strict=True))
    features = [row[1] for row in observations]
    target = np.asarray([row[2] for row in observations])
    output = {name: np.zeros_like(target) for name in ("stock", "style", "context")}
    training_folds = GroupKFold(n_splits=4).split(features, groups=scripts)
    for train, held in training_folds:
        by_style = defaultdict(list)
        for index in train:
            by_style[styles[index]].append(target[index])
        for index in held:
            output["style"][index] = np.median(by_style.get(styles[index], target[train]))
        vectorizer, model = fit_context([features[index] for index in train], target[train], scripts[train])
        output["context"][held] = model.predict(vectorizer.transform([features[index] for index in held]))
    metrics = {}
    for name, prediction in output.items():
        absolute_error = abs(prediction - target)
        by_script = {key: float(absolute_error[scripts == key].mean()) for key in np.unique(scripts)}
        metrics[name] = {"script_mean_absolute_error": float(np.mean(list(by_script.values()))),
                         "error_by_style": {style: float(absolute_error[styles == style].mean())
                                            for style in np.unique(styles)}}
    rows = [{"script_sha256": key, "style": style, "directed": take, "word_index": word,
             "observed": label, "out_of_fold": {name: float(values[index]) for name, values in output.items()}}
            for index, ((key, style, take, word), _, label) in enumerate(observations)]
    selected = min(metrics, key=lambda name: metrics[name]["script_mean_absolute_error"])
    parameters = {}
    if selected == "style":
        parameters = {"medians": {style: float(np.median(target[styles == style])) for style in np.unique(styles)}}
    elif selected == "context":
        vectorizer, model = fit_context(features, target, scripts)
        parameters = {"features": vectorizer.get_feature_names_out().tolist(),
                      "coefficients": model.coef_.tolist(), "intercept": float(model.intercept_)}
    return {"scripts": len(set(scripts)), "rows": rows, "metrics": metrics,
            "selected": selected, "parameters": parameters}


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("anchors", "registration"):
        cli.add_argument(f"--{name}", type=Path, required=True)
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    registration = read_pinned(args.registration, args.registration_sha256)
    if registration["aligned_training_sha256"] != args.anchors_sha256:
        raise ValueError("Cadence fit requires the registered optimizer timing sources")
    groups = {name: {registration["links"][key]["text_sha256"] for key in registration["groups"][name]}
              for name in ("train", "validation")}
    if groups["train"] & groups["validation"] or not all(groups.values()):
        raise ValueError("Cadence selection requires script-disjoint optimizer cohorts")
    observations, omissions = collect(read_pinned(args.anchors, args.anchors_sha256), groups["train"])
    results = {}
    for step, (axis, examples) in enumerate(observations.items(), 1):
        results[axis] = fit(examples)
        print(f"progress {step}/2 {axis} {len(examples)}", flush=True)
    write_json(args.out, {"scope": "Script-held-out cadence target prediction on human training pairs.",
                          "source_sha256": digest(Path(__file__)), "anchors_sha256": args.anchors_sha256,
                          "registration_sha256": args.registration_sha256,
                          "reserved_optimizer_scripts": sorted(groups["validation"]),
                          "minimum_posterior": MIN_POSTERIOR, "gap_scale_s": GAP_SCALE_S,
                          "omissions": omissions, "axes": results})


if __name__ == "__main__":
    main()
