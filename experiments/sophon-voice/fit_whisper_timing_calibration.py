"""Calibrate separate guard thresholds on causal onset and established mel frames."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from audit_whisper_voice_calibration import threshold_for_scores
from compare_whisper_guard_history import native_examples
from fit_whisper_fourth_voice import summary
from fit_whisper_voicing_continuity import Frames, counts
from fit_whisper_voicing_guard import fit_voicing_logits
from whisper_guard_features import MEL_FRAME_MS


PROFILE_MS = {"utterance-onset": 200, "span-onset": 60}


def timing_masks(active):
    frame = np.arange(len(active))
    first = np.argmax(active) if active.any() else len(active)
    last_inactive = np.maximum.accumulate(np.where(active, -1, frame))
    utterance_age = (frame - first) * MEL_FRAME_MS
    span_age = (frame - last_inactive - 1) * MEL_FRAME_MS
    return {
        "utterance-onset": utterance_age < PROFILE_MS["utterance-onset"],
        "span-onset": span_age < PROFILE_MS["span-onset"],
    }


def registered_timing(registry, envelope, cache):
    floor = envelope["activity_floor_log_mel"]
    margin = envelope["inactive_log_mel_margin"]
    timing = {name: np.zeros(len(cache.truth), dtype=bool) for name in PROFILE_MS}
    mapped = np.zeros(len(cache.truth), dtype=bool)
    for voice, script, _, levels, truth, eligible in native_examples(registry):
        active = levels >= np.maximum(floor, np.maximum.accumulate(levels) - margin)
        rows = (cache.voices == voice) & (cache.scripts == script)
        if (mapped[rows].any() or not np.array_equal(truth[eligible], cache.truth[rows])
                or not np.array_equal(active[eligible], cache.active[rows])):
            raise ValueError(f"The original labels or mel activity drifted for {voice}/{script}")
        for name, mask in timing_masks(active).items():
            timing[name][rows] = mask[eligible]
        mapped[rows] = True
    if not mapped.all():
        raise ValueError("Timing must cover every sealed fitting frame")
    return timing


def calibrate(scores, labels, voices, early):
    phases = {"onset": early, "established": ~early}
    thresholds = {
        name: threshold_for_scores(scores[mask], labels[mask], voices[mask])
        for name, mask in phases.items()
    }
    speakers = set(voices)
    if any(values.keys() != speakers for values in thresholds.values()):
        raise ValueError("Every calibration voice must supply both timing phases")
    return thresholds


def classify(scores, early, thresholds):
    return scores >= np.where(early, min(thresholds["onset"].values()), min(thresholds["established"].values()))


def fit(args):
    previous = read_pinned(args.attribution, args.attribution_sha256)
    registry = read_pinned(args.registration, previous["registration_sha256"])
    envelope = read_pinned(args.envelope, previous["envelope_sha256"])
    if digest(args.frames) != previous["feature_cache_sha256"]:
        raise ValueError("Use the exact frame cache from the expanded guard attribution")
    with np.load(args.frames, allow_pickle=False) as saved:
        frames = Frames(**{name: saved[name] for name in Frames.__dataclass_fields__})
    timing = registered_timing(registry, envelope, frames)
    omitted = {name: {} for name in PROFILE_MS}
    calibrated = {name: {} for name in PROFILE_MS}
    for voice, reference in previous["results"].items():
        test = frames.voices == voice
        train, held = frames.subset(~test), frames.subset(test)
        oof, weights, intercept = fit_voicing_logits(train.features, train.truth, train.scripts, train.voices)
        scores = np.einsum("fi,i->f", held.features, weights, dtype=np.float64) + intercept
        plain = min(threshold_for_scores(oof, train.truth, train.voices).values())
        if counts(held, scores >= plain) != reference["expanded"]:
            raise ValueError(f"The original four-bank fit did not reproduce for {voice}")
        for name, early in timing.items():
            thresholds = calibrate(oof, train.truth, train.voices, early[~test])
            decision = classify(scores, early[test], thresholds)
            omitted[name][voice] = counts(held, decision)
            calibrated[name][voice] = thresholds
        print(f"Completed timing calibration omitting {voice}", flush=True)
    control = summary({name: row["earlier"] for name, row in previous["results"].items()})
    candidates = {name: summary(voices) for name, voices in omitted.items()}
    eligible = [name for name, result in candidates.items()
                if result["worst_voiced_recall"] >= control["worst_voiced_recall"]
                and result["worst_unvoiced_protection"] >= control["worst_unvoiced_protection"]
                and result["stable_guard_change_rate"] < control["stable_guard_change_rate"]]
    selected = min(eligible, key=lambda name: (candidates[name]["stable_guard_change_rate"], name), default=None)
    guard = None
    if selected is not None:
        oof, weights, intercept = fit_voicing_logits(frames.features, frames.truth, frames.scripts, frames.voices)
        thresholds = calibrate(oof, frames.truth, frames.voices, timing[selected])
        guard = {
            "coef": weights.tolist(), "intercept": intercept, "timing_profile": selected,
            "onset_ms": PROFILE_MS[selected],
            "thresholds": {name: min(per_voice.values()) for name, per_voice in thresholds.items()},
        }
    write_json(args.out, {
        "scope": "Causal timing calibration at the original 95% recall rule in each timing phase and fitting voice.",
        "attribution_sha256": args.attribution_sha256, "frames": len(frames.truth), "profiles_ms": PROFILE_MS,
        "control": control, "results": candidates, "omitted": omitted, "calibration_by_fold": calibrated,
        "onset_frames_by_voice": {name: {str(voice): int(np.sum(mask & (frames.voices == voice)))
                                         for voice in np.unique(frames.voices)} for name, mask in timing.items()},
        "selected": selected, "guard": guard,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("attribution", "registration", "envelope", "frames", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--attribution-sha256", required=True)
    fit(parser.parse_args())
