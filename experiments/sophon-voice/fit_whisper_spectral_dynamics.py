"""Fit native whisper residuals to paired spectral shape and within-word changes."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_whisper_spectrum import fit_residual
from fit_whisper_training_anchors import require_actor_coverage, training_examples


CHANGE_WEIGHTS = (0.0, 0.25, 1.0, 4.0)


def aligned_arrays(examples, *, changes=False):
    actor_counts = Counter(actor for _, actor, _ in examples)
    values, targets, weights = [], [], []
    for _, actor, matches in examples:
        word_weight = 1.0 / (len(actor_counts) * actor_counts[actor] * len(matches))
        for features, residual in matches:
            if changes:
                features, residual = np.diff(features, axis=0), np.diff(residual, axis=0)
            values.extend(features)
            targets.extend(residual)
            weights.extend([word_weight / len(features)] * len(features))
    return tuple(np.asarray(array) for array in (values, targets, weights))


def fit_dynamics(examples, alpha, change_weight):
    if not change_weight:
        return fit_residual(examples, alpha, balance_actors=True)[0]
    values, targets, weights = aligned_arrays(examples)
    changes, slopes, change_weights = aligned_arrays(examples, changes=True)
    scales = np.maximum(0.1, np.sqrt(np.average(values**2, weights=weights, axis=0)))
    value_mean = np.average(values, weights=weights, axis=0)
    target_mean = np.average(targets, weights=weights, axis=0)
    # First differences have zero intercept. Center only the pointwise observations.
    design = np.vstack(((values - value_mean) / scales, changes / scales))
    response = np.vstack((targets - target_mean, slopes))
    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(design, response, sample_weight=np.concatenate((weights, change_weight * change_weights)))
    coef = model.coef_ / scales
    return {"coef": coef, "bias": target_mean - value_mean @ coef.T}


def errors(weights, examples):
    values, targets, value_weights = aligned_arrays(examples)
    changes, slopes, change_weights = aligned_arrays(examples, changes=True)
    predicted = values @ weights["coef"].T + weights["bias"]
    predicted_changes = changes @ weights["coef"].T
    return {
        "frame_mae": float(np.average(np.abs(predicted - targets).mean(axis=1), weights=value_weights)),
        "change_mae": float(np.average(np.abs(predicted_changes - slopes).mean(axis=1), weights=change_weights)),
    }


def fit(args):
    registration = read_pinned(args.registration, args.registration_sha256)
    examples, admission, spectral, scripts = training_examples(registration)
    require_actor_coverage(admission)
    data = examples["native-input"]
    alpha = spectral["alpha"]
    folds = []
    groups = [scripts[identity] for identity, _, _ in data]
    for index, (learn, check) in enumerate(GroupKFold(n_splits=4).split(data, groups=groups), 1):
        training = [data[i] for i in learn]
        validation = [data[i] for i in check]
        baseline = errors(fit_dynamics(training, alpha, 0), validation)
        if set(groups[i] for i in learn) & set(groups[i] for i in check) or min(baseline.values()) <= 0:
            raise ValueError("Temporal screening requires separate scripts and measurable reference errors")
        scores = []
        for weight in CHANGE_WEIGHTS:
            candidate = errors(fit_dynamics(training, alpha, weight), validation) if weight else baseline
            score = float(np.mean([candidate[key] / baseline[key] for key in baseline]))
            scores.append({"change_weight": weight, "score": score, **candidate})
        folds.append({"held_ids": [row[0] for row in validation], "measurements": scores})
        print(f"fold {index}/4, {len(validation)} scored scripts", flush=True)
    means = {weight: float(np.mean([score["score"] for fold in folds for score in fold["measurements"]
                                    if score["change_weight"] == weight])) for weight in CHANGE_WEIGHTS}
    candidate = min(CHANGE_WEIGHTS[1:], key=means.__getitem__)
    weights = fit_dynamics(data, alpha, candidate)
    args.out.mkdir(mode=0o700)
    checkpoint = args.out / "spectral-residual.npz"
    np.savez(checkpoint, **weights)
    write_json(args.out / "fit.json", {
        "scope": "Script-grouped training comparison of frame and within-word spectral change loss",
        "inputs": "native-input",
        "plan_sha256": registration["sources"]["spectral"]["sha256"],
        "registration_sha256": args.registration_sha256,
        "weights_sha256": digest(checkpoint),
        "registered": len(admission),
        "admitted": len(data),
        "selected_positive_weight": candidate,
        "training_screen_improved": means[candidate] < means[0.0],
        "mean_normalized_errors": [{"change_weight": weight, "score": value} for weight, value in means.items()],
        "folds": folds,
        "refit": errors(weights, data),
    })
    print(f"Selected spectral-change weight {candidate:g}, pooled fold score {means[candidate]:.4f}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    fit(parser.parse_args())
