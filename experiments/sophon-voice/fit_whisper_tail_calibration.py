"""Reweight difficult voiced and unvoiced fitting frames before threshold calibration."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import digest, read_pinned, write_json
from audit_whisper_voice_calibration import threshold_for_scores
from fit_whisper_balanced_calibration import frame_weights, learn, predict
from fit_whisper_fourth_voice import summary
from fit_whisper_voicing_continuity import Frames, counts


VOICED_TAIL = .1
UNVOICED_TAIL = .25
TAIL_WEIGHT = 2.


def emphasize_tails(data, scores, base):
    weights = base.copy()
    for voice in np.unique(data.voices):
        member = data.voices == voice
        positive = member & data.truth
        negative = member & ~data.truth
        for label_rows, percentile, is_lower_tail in (
            (positive, VOICED_TAIL, True), (negative, 1. - UNVOICED_TAIL, False),
        ):
            subset = scores[label_rows]
            cutoff = np.quantile(subset, percentile)
            tail = subset <= cutoff if is_lower_tail else subset >= cutoff
            adjusted = base[label_rows] * np.where(tail, TAIL_WEIGHT, 1.)
            weights[label_rows] = adjusted * (base[label_rows].sum() / adjusted.sum())
    return weights


def train(data):
    scores = predict(data, learn(data, 1.))
    weights = emphasize_tails(data, scores, frame_weights(data, 1.))
    scaler = StandardScaler().fit(data.features, sample_weight=weights)
    model = LogisticRegression(C=.5, max_iter=300)
    model.fit(scaler.transform(data.features), data.truth, sample_weight=weights / weights.mean())
    coefficients = model.coef_[0] / scaler.scale_
    return coefficients, float(model.intercept_[0] - scaler.mean_ @ coefficients)


def calibrate(data):
    out_of_fold = np.empty(len(data.truth), dtype=np.float64)
    for training, validation in GroupKFold(4).split(data.features, data.truth, groups=data.scripts):
        out_of_fold[validation] = predict(data.subset(validation), train(data.subset(training)))
    return threshold_for_scores(out_of_fold, data.truth, data.voices), train(data)


def fit(args):
    audit = read_pinned(args.attribution, args.attribution_sha256)
    if digest(args.frames) != audit["feature_cache_sha256"]:
        raise ValueError("The training features do not match the original calibration attribution")
    with np.load(args.frames, allow_pickle=False) as saved:
        data = Frames(**{key: saved[key] for key in Frames.__dataclass_fields__})
    anchor = summary({name: row["earlier"] for name, row in audit["results"].items()})
    omitted = {}
    calibration = {}
    for voice in np.unique(data.voices):
        testing = data.voices == voice
        held = data.subset(testing)
        thresholds, parameters = calibrate(data.subset(~testing))
        omitted[str(voice)] = counts(held, predict(held, parameters) >= min(thresholds.values()))
        calibration[str(voice)] = thresholds
        print(f"Completed score-tail refit omitting {voice}", flush=True)
    result = summary(omitted)
    qualifies = (
        result["worst_voiced_recall"] >= anchor["worst_voiced_recall"]
        and result["worst_unvoiced_protection"] >= anchor["worst_unvoiced_protection"]
        and result["stable_guard_change_rate"] < anchor["stable_guard_change_rate"]
    )
    guard = None
    if qualifies:
        thresholds, (coefficients, intercept) = calibrate(data)
        guard = {"coef": coefficients.tolist(), "intercept": intercept, "threshold": min(thresholds.values())}
    write_json(args.out, {
        "scope": "Tail reweighting on four fitting voices. Every initial score, refit and calibration excludes the omitted voice.",
        "attribution_sha256": args.attribution_sha256, "frames_sha256": audit["feature_cache_sha256"],
        "frames": len(data.truth), "tail_weight": TAIL_WEIGHT, "voiced_tail_fraction": VOICED_TAIL,
        "unvoiced_tail_fraction": UNVOICED_TAIL, "control": anchor, "result": result, "omitted": omitted,
        "calibration_by_fold": calibration, "qualifies": qualifies, "guard": guard,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--attribution", type=Path, required=True)
    parser.add_argument("--attribution-sha256", required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    fit(parser.parse_args())
