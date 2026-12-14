"""Compare causal activity references for the fitted Whisper spectral envelope."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from audit_whisper_voice_calibration import threshold_for_scores
from compare_whisper_guard_history import native_examples
from fit_whisper_balanced_calibration import predict
from fit_whisper_fourth_voice import summary
from fit_whisper_voicing_continuity import Frames, counts
from fit_whisper_voicing_guard import fit_voicing_logits
from whisper_guard_features import MEL_FRAME_MS, EnvelopeState, difference


PROFILES = {"releasing-peak": {"peak_release_per_second": 1.}, "absolute-floor": {"peak_release_per_second": 0.}}


def configurations(envelope):
    return {name: {
        "peak_release": values["peak_release_per_second"] * MEL_FRAME_MS / 1000.,
        "margin": np.inf if name == "absolute-floor" else envelope["inactive_log_mel_margin"],
    } for name, values in PROFILES.items()}


def prepared_banks(registry, envelope, frames):
    floor = envelope["activity_floor_log_mel"]
    original_margin = envelope["inactive_log_mel_margin"]
    decay = np.exp(-MEL_FRAME_MS / envelope["selected_time_ms"])
    settings = configurations(envelope)
    banks = {name: frames.features.copy() for name in settings}
    mapped = np.zeros(len(frames.truth), dtype=bool)
    for voice, script, context, levels, truth, eligible in native_examples(registry):
        rows = (frames.voices == voice) & (frames.scripts == script)
        shapes = context[:, :80]
        original = difference(shapes, levels, decay, floor, original_margin, EnvelopeState())[eligible]
        if (mapped[rows].any() or not np.array_equal(truth[eligible], frames.truth[rows])
                or not np.array_equal(original, frames.features[rows, -80:])):
            raise ValueError(f"The original envelope frame sequence drifted for {voice}/{script}")
        for name, setting in settings.items():
            change = difference(shapes, levels, decay, floor, setting["margin"], EnvelopeState(),
                                peak_release=setting["peak_release"])
            banks[name][rows, -80:] = change[eligible]
        mapped[rows] = True
    if not mapped.all():
        raise ValueError("The envelope experiment must cover every sealed fitting frame")
    return {name: Frames(**{**vars(frames), "features": values}) for name, values in banks.items()}


def compare(args):
    previous = read_pinned(args.attribution, args.attribution_sha256)
    registry = read_pinned(args.registration, previous["registration_sha256"])
    envelope = read_pinned(args.envelope, previous["envelope_sha256"])
    if digest(args.frames) != previous["feature_cache_sha256"]:
        raise ValueError("The activity comparison requires the exact expanded fit cache")
    with np.load(args.frames, allow_pickle=False) as saved:
        frames = Frames(**{key: saved[key] for key in Frames.__dataclass_fields__})
    banks = prepared_banks(registry, envelope, frames)
    omitted = {name: {} for name in banks}
    calibration = {name: {} for name in banks}
    changed_frames = {
        name: {str(voice): int(np.count_nonzero((frames.voices == voice) & np.any(
            bank.features[:, -80:] != frames.features[:, -80:], axis=1))) for voice in np.unique(frames.voices)}
        for name, bank in banks.items()
    }
    for voice in np.unique(frames.voices):
        testing = frames.voices == voice
        for name, data in banks.items():
            train, held = data.subset(~testing), data.subset(testing)
            scores, weights, intercept = fit_voicing_logits(train.features, train.truth, train.scripts, train.voices)
            thresholds = threshold_for_scores(scores, train.truth, train.voices)
            omitted[name][str(voice)] = counts(held, predict(held, (weights, intercept)) >= min(thresholds.values()))
            calibration[name][str(voice)] = thresholds
            print(f"Completed {name} envelope fit omitting {voice}", flush=True)
    reference = summary({name: row["earlier"] for name, row in previous["results"].items()})
    results = {name: summary(voices) for name, voices in omitted.items()}
    eligible = [name for name, result in results.items()
                if result["worst_voiced_recall"] >= reference["worst_voiced_recall"]
                and result["worst_unvoiced_protection"] >= reference["worst_unvoiced_protection"]
                and result["stable_guard_change_rate"] < reference["stable_guard_change_rate"]]
    selected = min(eligible, key=lambda name: (results[name]["stable_guard_change_rate"], name), default=None)
    guard = None
    if selected is not None:
        data = banks[selected]
        scores, weights, intercept = fit_voicing_logits(data.features, data.truth, data.scripts, data.voices)
        thresholds = threshold_for_scores(scores, data.truth, data.voices)
        guard = {"coef": weights.tolist(), "intercept": intercept, "threshold": min(thresholds.values()),
                 "envelope_activity_profile": selected, **PROFILES[selected]}
    write_json(args.out, {
        "scope": "The envelope update activity changes. The stock labels, gate calibration and eligibility stay fixed.",
        "attribution_sha256": args.attribution_sha256, "frames": len(frames.truth), "profiles": PROFILES,
        "changed_envelope_frames": changed_frames, "control": reference, "results": results,
        "omitted": omitted, "calibration_by_fold": calibration, "selected": selected, "guard": guard,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("attribution", "registration", "envelope", "frames", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--attribution-sha256", required=True)
    compare(parser.parse_args())
