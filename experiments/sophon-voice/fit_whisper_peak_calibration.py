"""Weight original voicing labels by independent local waveform-peak evidence."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import digest, read_pinned, write_json
from audit_whisper_periodicity import acoustic_evidence, waveform_evidence
from audit_whisper_pitch_range import local_pitch_peak
from audit_whisper_voice_calibration import threshold_for_scores
from fit_whisper_balanced_calibration import predict
from fit_whisper_fourth_voice import summary
from fit_whisper_voicing_continuity import Frames, counts


MINIMUM_WEIGHT = .5


def waveform_peak_and_level(pcm):
    peaks, _ = local_pitch_peak(pcm)
    _, level = waveform_evidence(pcm)
    return peaks, level


def agreement_weights(frames, peaks):
    _, cells = np.unique(np.column_stack((frames.scripts, frames.voices)), axis=0, return_inverse=True)
    strength = np.clip(peaks, 0., 1.)
    agreement = np.where(frames.truth, strength, 1. - strength)
    weight = MINIMUM_WEIGHT + (1. - MINIMUM_WEIGHT) * agreement
    return weight / np.bincount(cells, weights=weight)[cells]


def train(frames, peaks):
    weights = agreement_weights(frames, peaks)
    scale = StandardScaler().fit(frames.features, sample_weight=weights)
    model = LogisticRegression(C=.5, max_iter=300)
    model.fit(scale.transform(frames.features), frames.truth, sample_weight=weights / weights.mean())
    coefficients = model.coef_[0] / scale.scale_
    return coefficients, float(model.intercept_[0] - scale.mean_ @ coefficients)


def calibrate(frames, peaks):
    out_of_fold = np.empty(len(frames.truth), dtype=np.float64)
    for learn, assess in GroupKFold(4).split(frames.features, frames.truth, groups=frames.scripts):
        out_of_fold[assess] = predict(frames.subset(assess), train(frames.subset(learn), peaks[learn]))
    return threshold_for_scores(out_of_fold, frames.truth, frames.voices), train(frames, peaks)


def fit(args):
    prior = read_pinned(args.attribution, args.attribution_sha256)
    reference = read_pinned(args.pitch_audit, args.pitch_audit_sha256)
    registry = read_pinned(args.registration, prior["registration_sha256"])
    if (reference["registration_sha256"] != prior["registration_sha256"]
            or reference["feature_cache_sha256"] != prior["feature_cache_sha256"]
            or digest(args.frames) != prior["feature_cache_sha256"]):
        raise ValueError("The fit needs the same original speech and frame clock as the local peak audit")
    with np.load(args.frames, allow_pickle=False) as cache:
        frames = Frames(**{name: cache[name] for name in Frames.__dataclass_fields__})
    peaks, _, _ = acoustic_evidence(registry, frames, measure=waveform_peak_and_level)
    with args.peaks_cache.open("xb") as saved:
        np.save(saved, peaks, allow_pickle=False)
    control = summary({name: row["earlier"] for name, row in prior["results"].items()})
    omitted, calibration = {}, {}
    for name in np.unique(frames.voices):
        test = frames.voices == name
        held = frames.subset(test)
        thresholds, parameters = calibrate(frames.subset(~test), peaks[~test])
        omitted[str(name)] = counts(held, predict(held, parameters) >= min(thresholds.values()))
        calibration[str(name)] = thresholds
        print(f"Completed peak-weighted refit omitting {name}", flush=True)
    result = summary(omitted)
    qualifies = (result["worst_voiced_recall"] >= control["worst_voiced_recall"]
                 and result["worst_unvoiced_protection"] >= control["worst_unvoiced_protection"]
                 and result["stable_guard_change_rate"] < control["stable_guard_change_rate"])
    guard = None
    if qualifies:
        thresholds, (coefficients, intercept) = calibrate(frames, peaks)
        guard = {"coef": coefficients.tolist(), "intercept": intercept, "threshold": min(thresholds.values())}
    write_json(args.out, {
        "scope": "Local peak agreement changes optimizer weights only. The thresholds and gates use the original stock labels.",
        "attribution_sha256": args.attribution_sha256, "pitch_audit_sha256": args.pitch_audit_sha256,
        "feature_cache_sha256": prior["feature_cache_sha256"], "peak_cache_sha256": digest(args.peaks_cache),
        "frames": len(frames.truth), "minimum_weight": MINIMUM_WEIGHT, "control": control, "result": result,
        "omitted": omitted, "calibration_by_fold": calibration, "qualifies": qualifies, "guard": guard,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("attribution", "pitch-audit", "registration", "frames", "peaks-cache", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--attribution-sha256", required=True)
    parser.add_argument("--pitch-audit-sha256", required=True)
    fit(parser.parse_args())
