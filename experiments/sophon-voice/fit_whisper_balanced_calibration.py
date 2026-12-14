"""Fit alternative voicing classifiers under the registered operating rule."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import digest, read_pinned, write_json
from audit_whisper_voice_calibration import threshold_for_scores
from fit_whisper_fourth_voice import summary
from fit_whisper_voicing_continuity import Frames, counts


PROFILES = {"voice-label-balanced": 1., "voice-label-balanced-boundaries": 1.5}


def frame_weights(data, boundary_weight):
    _, cells = np.unique(np.column_stack((data.scripts, data.voices)), axis=0, return_inverse=True)
    base = 1. / np.bincount(cells)[cells]
    weights = base * np.where(data.steady, 1., boundary_weight)
    for voice in np.unique(data.voices):
        speaker = data.voices == voice
        mass = base[speaker].sum()
        for label in (True, False):
            matching = speaker & (data.truth == label)
            if not matching.any():
                raise ValueError("Each fitting voice must supply both phonation states")
            weights[matching] *= mass / (2. * weights[matching].sum())
    return weights


def learn(data, boundary_weight):
    weights = frame_weights(data, boundary_weight)
    scaler = StandardScaler().fit(data.features, sample_weight=weights)
    model = LogisticRegression(C=.5, max_iter=300)
    model.fit(scaler.transform(data.features), data.truth, sample_weight=weights / weights.mean())
    coefficients = model.coef_[0] / scaler.scale_
    return coefficients, float(model.intercept_[0] - scaler.mean_ @ coefficients)


def predict(data, parameters):
    coefficients, intercept = parameters
    return np.einsum("fi,i->f", data.features, coefficients, dtype=np.float64) + intercept


def calibrate(data, boundary_weight):
    out_of_fold = np.empty(len(data.truth), dtype=np.float64)
    for training, validation in GroupKFold(4).split(data.features, data.truth, groups=data.scripts):
        out_of_fold[validation] = predict(data.subset(validation), learn(data.subset(training), boundary_weight))
    thresholds = threshold_for_scores(out_of_fold, data.truth, data.voices)
    return thresholds, learn(data, boundary_weight)


def fit(args):
    audit = read_pinned(args.attribution, args.attribution_sha256)
    if digest(args.frames) != audit["feature_cache_sha256"]:
        raise ValueError("The training features do not match the original calibration attribution")
    with np.load(args.frames, allow_pickle=False) as saved:
        data = Frames(**{key: saved[key] for key in Frames.__dataclass_fields__})
    original = {name: row["earlier"] for name, row in audit["results"].items()}
    anchor = summary(original)
    results = {}
    for name, weight in PROFILES.items():
        omitted = {}
        for voice in np.unique(data.voices):
            testing = data.voices == voice
            held = data.subset(testing)
            thresholds, parameters = calibrate(data.subset(~testing), weight)
            omitted[str(voice)] = counts(held, predict(held, parameters) >= min(thresholds.values()))
            print(f"Completed {name} omitting {voice}", flush=True)
        results[name] = {**summary(omitted), "omitted": omitted}
    candidates = [name for name, result in results.items()
                  if result["worst_voiced_recall"] >= anchor["worst_voiced_recall"]
                  and result["worst_unvoiced_protection"] >= anchor["worst_unvoiced_protection"]
                  and result["stable_guard_change_rate"] < anchor["stable_guard_change_rate"]]
    selected = min(candidates, key=lambda name: (results[name]["stable_guard_change_rate"], name), default=None)
    if selected is None:
        guard = None
    else:
        thresholds, (coefficients, intercept) = calibrate(data, PROFILES[selected])
        guard = {"coef": coefficients.tolist(), "intercept": intercept, "threshold": min(thresholds.values())}
    write_json(args.out, {
        "scope": "Fitting-only voice and class balancing. The omitted voice remains outside weights and threshold calibration.",
        "selection": "Preserve both weakest-voice metrics and lower stable-span changes relative to the original three-bank guard.",
        "attribution_sha256": args.attribution_sha256, "frames_sha256": audit["feature_cache_sha256"],
        "profiles": PROFILES, "frames": len(data.truth), "control": anchor, "results": results,
        "selected": selected, "guard": guard,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--attribution", type=Path, required=True)
    parser.add_argument("--attribution-sha256", required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    fit(parser.parse_args())
