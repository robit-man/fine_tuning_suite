"""Calibrate causal hysteresis on the nonlinear guard's original Talker frames."""

from argparse import ArgumentParser
from collections import deque
from pathlib import Path

import numpy as np
from numba import njit
from sklearn.model_selection import GroupKFold

from audit_opening_breath import digest, read_pinned, write_json
from audit_whisper_voice_calibration import threshold_for_scores
from fit_whisper_nonlinear_guard import portable_logits, train
from fit_whisper_voicing_continuity import counts, samples
from fit_whisper_voicing_guard import MIN_VOICED_RECALL
from fit_whisper_fourth_voice import summary


MARGINS = {"mild": (.1, .35), "strong": (.2, .65)}
TRENDS = ("rising", "signed")
HISTORY = {"rising-40ms": 2, "rising-60ms": 3}
ONSET_WEIGHTS = {"onset-0.15": .15, "onset-0.4": .4}
TREND_GAIN = .5
TREND_LIMIT = 2.


def trend_scores(scores, active, start, mode, previous=None):
    """Use only the preceding active scores in the current span."""
    if mode is None or not len(scores):
        return scores, previous
    if mode in HISTORY:
        history = deque(() if previous is None else previous, maxlen=HISTORY[mode])
        adjusted = scores.copy()
        for index, value in enumerate(scores):
            if start[index] or not active[index]:
                history.clear()
            if active[index]:
                if history:
                    rise = float(value) - sum(history) / len(history)
                    adjusted[index] += TREND_GAIN * max(0., min(TREND_LIMIT, rise))
                history.append(float(value))
        return adjusted, tuple(history) if history else None
    history = np.r_[scores[0] if previous is None else previous, scores[:-1]]
    change = np.where(active & ~start, scores - history, 0.)
    lower = 0. if mode == "rising" else -TREND_LIMIT
    adjusted = scores + TREND_GAIN * np.clip(change, lower, TREND_LIMIT)
    return adjusted, float(scores[-1]) if active[-1] else None


@njit
def hysteresis(scores, active, start, cutoff, enter, keep, latch=False):
    decision = np.empty(len(scores), dtype=np.bool_)
    for index, score in enumerate(scores):
        if active[index]:
            continuation = latch and not start[index]
            decision[index] = score >= (cutoff - keep if continuation else cutoff + enter)
            latch = decision[index]
        else:
            decision[index] = score >= cutoff
            latch = False
    return decision, latch


def thresholds_for_hysteresis(frames, scores, margins, *, recall_floor=MIN_VOICED_RECALL):
    thresholds = {}
    for voice in np.unique(frames.voices):
        selected = frames.voices == voice
        bank = frames.subset(selected)
        predictions = scores[selected]
        target = bank.eligible & bank.truth
        required = int(np.ceil(target.sum() * recall_floor))
        if not required:
            raise ValueError(f"No voiced calibration frames for {voice}")
        low = float(predictions.min()) - max(margins) - 1.
        high = float(predictions.max()) + max(margins) + 1.
        for _ in range(28):
            middle = (low + high) * .5
            guarded, _ = hysteresis(predictions, bank.active, bank.start, middle, *margins)
            if np.count_nonzero(guarded & target) >= required:
                low = middle
            else:
                high = middle
        thresholds[str(voice)] = low
    return thresholds


def voiced_onset_classes(frames):
    """Classify the first three 20 ms frames of each stock-voiced run."""
    voiced = frames.eligible & frames.truth
    previous = np.r_[False, voiced[:-1]] & ~frames.start
    frame = np.arange(len(voiced))
    first = np.maximum.accumulate(np.where(voiced & ~previous, frame, -1))
    return np.where(voiced, np.where(frame - first < 3, 1, 2), 0)


def calibrate(frames, width, alignment, onset_weight=0.):
    eligible = frames.subset(frames.eligible)
    targets = voiced_onset_classes(frames)[frames.eligible] if onset_weight else None
    scores = np.empty(len(frames.truth), dtype=np.float64)
    for fit, hold in GroupKFold(4).split(eligible.features, eligible.truth, groups=eligible.scripts):
        full = np.isin(frames.scripts, eligible.scripts[hold])
        model = train(eligible.subset(fit), width, alignment, onset_weight=onset_weight,
                      onset_targets=None if targets is None else targets[fit])
        scores[full] = portable_logits(frames.features[full], model)
    return scores, train(eligible, width, alignment, onset_weight=onset_weight, onset_targets=targets)


def fit(args):
    attribution = read_pinned(args.attribution, args.attribution_sha256)
    previous = read_pinned(args.aligned, args.aligned_sha256)
    registry = read_pinned(args.registration, attribution["registration_sha256"])
    envelope = read_pinned(args.envelope, attribution["envelope_sha256"])
    if (previous["attribution_sha256"] != args.attribution_sha256
            or digest(args.frames) != attribution["feature_cache_sha256"]):
        raise ValueError("Use the exact tail-aligned model evidence and registered frame cache")
    frames = samples(registry, envelope)
    eligible = frames.subset(frames.eligible)
    with np.load(args.frames, allow_pickle=False) as cache:
        if any(not np.array_equal(getattr(eligible, name), cache[name]) for name in vars(eligible)):
            raise ValueError("The original fitting-frame cache did not reproduce on the full mel clock")
    profile = previous["profiles"][args.profile]
    control = summary({name: row["earlier"] for name, row in attribution["results"].items()})
    trends = HISTORY if args.trend == "history" else TRENDS
    modes = dict.fromkeys(MARGINS) if not args.trend else {name: name for name in trends}
    margins_by_profile = MARGINS if not args.trend else dict.fromkeys(trends, MARGINS["mild"])
    onset_weights = ONSET_WEIGHTS if args.onset_supervision else dict.fromkeys(modes, 0.)
    combine_history = args.onset_supervision and args.trend == "history"
    if combine_history:
        onset_weights = dict.fromkeys(HISTORY, ONSET_WEIGHTS["onset-0.15"])
    elif args.onset_supervision:
        modes = dict.fromkeys(ONSET_WEIGHTS, "rising")
        margins_by_profile = dict.fromkeys(ONSET_WEIGHTS, MARGINS["mild"])
    omitted = {name: {} for name in modes}
    calibration = {name: {} for name in modes}
    audit = read_pinned(args.recall_audit, args.recall_audit_sha256) if args.trend else None
    if audit is not None and (audit["attribution_sha256"] != args.attribution_sha256 or audit["profile"] != "mild"):
        raise ValueError("Use the mild hysteresis recall audit on the same fitting frames")
    onset_reference = read_pinned(args.onset_reference, args.onset_reference_sha256) if combine_history else None
    if onset_reference is not None and (onset_reference["attribution_sha256"] != args.attribution_sha256
                                        or onset_reference["aligned_sha256"] != args.aligned_sha256
                                        or onset_reference["recall_audit_sha256"] != args.recall_audit_sha256):
        raise ValueError("Use the original onset-supervised adjacent-frame results")
    for voice in np.unique(frames.voices):
        test = frames.voices == voice
        learning, held = frames.subset(~test), frames.subset(test)
        oof, model = calibrate(learning, profile["width"], profile["tail_alignment"])
        actual = portable_logits(held.features, model)
        keep = learning.eligible
        baseline = threshold_for_scores(oof[keep], learning.truth[keep], learning.voices[keep])
        if counts(held, actual >= min(baseline.values())) != previous["omitted"][args.profile][str(voice)]:
            raise ValueError(f"The aligned framewise control drifted for {voice}")
        if audit is not None:
            mild = min(thresholds_for_hysteresis(learning, oof, MARGINS["mild"]).values())
            preserved = audit["voices"][str(voice)]
            if abs(mild - preserved["registered_cutoff"]) > 1e-10:
                raise ValueError(f"The original mild hysteresis threshold drifted for {voice}")
        auxiliary_scores = {}
        for name, margins in margins_by_profile.items():
            compared, held_scores = oof, actual
            weight = onset_weights[name]
            if weight:
                if weight not in auxiliary_scores:
                    compared, candidate = calibrate(learning, profile["width"], profile["tail_alignment"], weight)
                    held_scores = portable_logits(held.features, candidate)
                    auxiliary_scores[weight] = compared, held_scores
                    if onset_reference is not None:
                        adjacent, _ = trend_scores(compared, learning.active, learning.start, "rising")
                        threshold = min(thresholds_for_hysteresis(learning, adjacent, margins).values())
                        adjacent_held, _ = trend_scores(held_scores, held.active, held.start, "rising")
                        baseline, _ = hysteresis(adjacent_held, held.active, held.start, threshold, *margins)
                        if counts(held, baseline) != onset_reference["omitted"]["onset-0.15"][str(voice)]:
                            raise ValueError(f"The onset-supervised adjacent guard drifted for {voice}")
                compared, held_scores = auxiliary_scores[weight]
            learning_scores, _ = trend_scores(compared, learning.active, learning.start, modes[name])
            test_scores, _ = trend_scores(held_scores, held.active, held.start, modes[name])
            points = thresholds_for_hysteresis(learning, learning_scores, margins)
            prediction, _ = hysteresis(test_scores, held.active, held.start, min(points.values()), *margins)
            omitted[name][str(voice)] = counts(held, prediction)
            calibration[name][str(voice)] = points
            print(f"Completed {name} nonlinear hysteresis omitting {voice}", flush=True)
    results = {name: summary(voices) for name, voices in omitted.items()}
    candidates = [name for name, result in results.items()
                  if result["worst_voiced_recall"] >= control["worst_voiced_recall"]
                  and result["worst_unvoiced_protection"] >= control["worst_unvoiced_protection"]
                  and result["stable_guard_change_rate"] < control["stable_guard_change_rate"]]
    selected = min(candidates, key=lambda key: (results[key]["stable_guard_change_rate"], key), default=None)
    guard = None
    if selected is not None:
        scores, model = calibrate(frames, profile["width"], profile["tail_alignment"], onset_weights[selected])
        margins = margins_by_profile[selected]
        scores, _ = trend_scores(scores, frames.active, frames.start, modes[selected])
        threshold = min(thresholds_for_hysteresis(frames, scores, margins).values())
        guard = {**model, "threshold": threshold, "hysteresis_margins": margins}
        if modes[selected] is not None:
            guard["score_trend"] = {"mode": modes[selected], "gain": TREND_GAIN, "limit": TREND_LIMIT}
            if selected in HISTORY:
                guard["score_trend"]["history_frames"] = HISTORY[selected]
    write_json(args.out, {
        "scope": "Causal hysteresis calibrated at 95% voiced recall on training-script predictions. Omitted voices remain excluded.",
        "attribution_sha256": args.attribution_sha256, "aligned_sha256": args.aligned_sha256,
        "frames": len(eligible.truth), "full_mel_frames": len(frames.truth), "aligned_profile": profile,
        "aligned_reference": previous["results"][args.profile], "profiles": margins_by_profile, "control": control,
        "results": results, "omitted": omitted, "calibration_by_fold": calibration,
        "selected": selected, "guard": guard, "trend_modes": modes, "onset_loss_weights": onset_weights,
        "recall_audit_sha256": args.recall_audit_sha256, "onset_reference_sha256": args.onset_reference_sha256,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("attribution", "aligned", "registration", "envelope", "frames", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--attribution-sha256", required=True)
    parser.add_argument("--aligned-sha256", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--trend", nargs="?", const="adjacent", choices=("adjacent", "history"))
    parser.add_argument("--recall-audit", type=Path)
    parser.add_argument("--recall-audit-sha256")
    parser.add_argument("--onset-supervision", action="store_true")
    parser.add_argument("--onset-reference", type=Path)
    parser.add_argument("--onset-reference-sha256")
    options = parser.parse_args()
    if options.onset_supervision and not options.trend:
        parser.error("--onset-supervision requires a registered score trend")
    if options.onset_supervision and options.trend == "history" and (
            options.onset_reference is None or options.onset_reference_sha256 is None):
        parser.error("Onset-supervised history requires the pinned adjacent-frame result")
    if options.trend and (options.recall_audit is None or options.recall_audit_sha256 is None):
        parser.error("--trend requires the pinned --recall-audit and --recall-audit-sha256")
    fit(options)
