"""Measure classifier and operating-threshold changes on registered fitting voices."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from audit_opening_breath import digest, read_pinned, write_json
from fit_whisper_voicing_continuity import counts, samples
from fit_whisper_voicing_guard import MIN_VOICED_RECALL, fit_voicing_logits


def threshold_for_scores(scores, labels, voices):
    thresholds = {}
    for voice in np.unique(voices):
        voiced = np.sort(scores[(voice == voices) & labels])
        if not len(voiced):
            raise ValueError(f"No voiced calibration data for {voice}")
        retained = int(np.ceil(MIN_VOICED_RECALL * len(voiced)))
        thresholds[str(voice)] = float(voiced[-retained])
    return thresholds


def logits_on(training, held):
    scores, weights, intercept = fit_voicing_logits(training.features, training.truth, training.scripts, training.voices)
    thresholds = threshold_for_scores(scores, training.truth, training.voices)
    held_scores = np.einsum("fi,i->f", held.features, weights, dtype=np.float64) + intercept
    return held_scores, thresholds


def protection_at_reference_recall(data, scores, voiced_retained):
    voiced = np.sort(scores[data.truth])
    threshold = voiced[-voiced_retained] if voiced_retained else np.inf
    return counts(data, scores >= threshold)


def audit(args):
    registry = read_pinned(args.registration, args.registration_sha256)
    envelope = read_pinned(args.envelope, args.envelope_sha256)
    earlier = read_pinned(args.comparison, args.comparison_sha256)
    if (earlier["expanded_registration_sha256"] != args.registration_sha256
            or earlier["input_pins"]["envelope"] != args.envelope_sha256):
        raise ValueError("The attribution audit requires the sealed fit and original four fitting banks")
    source = samples(registry, envelope)
    data = source.subset(source.eligible)
    if len(data.truth) != earlier["total_frames"]:
        raise ValueError("The comparison must preserve the exact active fitting-frame denominator")
    args.cache.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with args.cache.open("xb") as stream:
        np.savez(stream, **vars(data))
    old_banks = data.voices != args.new_voice
    if int(old_banks.sum()) != earlier["prior_frames"]:
        raise ValueError("The fourth voice differs from the registered comparison")
    results = {}
    for voice in np.unique(data.voices):
        omitted = data.voices == voice
        held = data.subset(omitted)
        previous, old_thresholds = logits_on(data.subset(~omitted & old_banks), held)
        expanded, new_thresholds = logits_on(data.subset(~omitted), held)
        earlier_choice = counts(held, previous >= min(old_thresholds.values()))
        expanded_choice = counts(held, expanded >= min(new_thresholds.values()))
        if (earlier_choice != earlier["control"]["omitted"][voice]
                or expanded_choice != earlier["expanded"]["omitted"][voice]):
            raise ValueError(f"Frozen acoustic classifier counts did not reproduce for {voice}")
        shared_threshold = min(new_thresholds[name] for name in old_thresholds)
        results[str(voice)] = {
            "earlier_thresholds_by_voice": old_thresholds,
            "expanded_thresholds_by_voice": new_thresholds,
            "legacy_calibration_threshold_for_expanded_fit": shared_threshold,
            "expanded_limiting_voice": min(new_thresholds, key=new_thresholds.get),
            "earlier": earlier_choice,
            "expanded": expanded_choice,
            "expanded_using_only_legacy_calibration_voices": counts(held, expanded >= shared_threshold),
            "expanded_at_observed_earlier_recall": protection_at_reference_recall(
                held, expanded, earlier_choice["voiced_retained"]),
            "area_under_roc": {"earlier": float(roc_auc_score(held.truth, previous)),
                               "expanded": float(roc_auc_score(held.truth, expanded))},
        }
        print(f"Reproduced threshold attribution omitting {voice}", flush=True)
    write_json(args.out, {
        "scope": "Fitting-only attribution. Legacy-only thresholds and matched observed recall are diagnostic.",
        "registration_sha256": args.registration_sha256, "envelope_sha256": args.envelope_sha256,
        "comparison_sha256": args.comparison_sha256, "feature_cache_sha256": digest(args.cache),
        "results": results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "envelope", "comparison"):
        parser.add_argument(f"--{name}", required=True, type=Path)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--new-voice", required=True)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    audit(parser.parse_args())
