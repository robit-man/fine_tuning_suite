"""Attribute the remaining held-voice recall misses to span position and score cutoff."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from fit_whisper_fourth_voice import summary
from fit_whisper_nonlinear_guard import portable_logits
from fit_whisper_nonlinear_hysteresis import calibrate, hysteresis, thresholds_for_hysteresis
from fit_whisper_voicing_continuity import counts, samples


def voiced_locations(frames):
    voiced = frames.eligible & frames.truth
    previous = np.r_[False, voiced[:-1]] & ~frames.start
    following = np.r_[voiced[1:] & ~frames.start[1:], False]
    indices = np.arange(len(voiced))
    head = np.maximum.accumulate(np.where(voiced & ~previous, indices, -1))
    tail = np.minimum.accumulate(np.where(voiced & ~following, indices, len(voiced))[::-1])[::-1]
    short = tail - head < 6
    onset = indices - head < 3
    offset = tail - indices < 3
    return {"short_run": voiced & short, "onset": voiced & ~short & onset,
            "offset": voiced & ~short & offset, "interior": voiced & ~short & ~onset & ~offset}


def location_counts(frames, opened):
    return {name: {"frames": int(mask.sum()), "missed": int(np.count_nonzero(mask & ~opened))}
            for name, mask in voiced_locations(frames).items()}


def audit(args):
    attribution = read_pinned(args.attribution, args.attribution_sha256)
    prior = read_pinned(args.hysteresis, args.hysteresis_sha256)
    registry = read_pinned(args.registration, attribution["registration_sha256"])
    envelope = read_pinned(args.envelope, attribution["envelope_sha256"])
    if (prior["attribution_sha256"] != args.attribution_sha256
            or digest(args.frames) != attribution["feature_cache_sha256"]):
        raise ValueError("Use the sealed hysteresis fit and original expanded fitting-frame cache")
    frames = samples(registry, envelope)
    eligible = frames.subset(frames.eligible)
    with np.load(args.frames, allow_pickle=False) as cache:
        if any(not np.array_equal(getattr(eligible, name), cache[name]) for name in vars(eligible)):
            raise ValueError("The full original mel clock did not reproduce the acoustic fitting rows")
    name = args.profile
    original = prior["control"]
    margins = prior["profiles"][name]
    architecture = prior["aligned_profile"]
    result = {}
    replays = {}
    for voice, baseline in prior["omitted"][name].items():
        is_test = frames.voices == voice
        held = frames.subset(is_test)
        oof, model = calibrate(frames.subset(~is_test), architecture["width"], architecture["tail_alignment"])
        thresholds = thresholds_for_hysteresis(frames.subset(~is_test), oof, margins)
        cutoff = min(thresholds.values())
        logits = portable_logits(held.features, model)
        opened, _ = hysteresis(logits, held.active, held.start, cutoff, *margins)
        if counts(held, opened) != baseline:
            raise ValueError(f"The registered stateful decisions drifted for {voice}")
        oracle = thresholds_for_hysteresis(held, logits, margins,
                                           recall_floor=original["worst_voiced_recall"])[voice]
        oracle_open, _ = hysteresis(logits, held.active, held.start, oracle, *margins)
        recovery = opened | ~oracle_open
        replays[voice] = held, logits, cutoff, oracle
        result[voice] = {"misses_by_location": location_counts(held, opened),
                         "recoverable_at_common_recall_by_location": location_counts(held, recovery),
                         "registered_cutoff": cutoff, "oracle_cutoff": oracle,
                         "oracle_recall_counts": counts(held, oracle_open)}
        print(f"Reproduced recall locations for {voice}", flush=True)
    shift = min(oracle - cutoff for _, _, cutoff, oracle in replays.values())
    shared = {}
    for voice, (held, logits, cutoff, _) in replays.items():
        changed, _ = hysteresis(logits, held.active, held.start, cutoff + shift, *margins)
        shared[voice] = counts(held, changed)
    write_json(args.out, {
        "scope": "Fitting-only diagnostics from omitted-voice predictions. Oracle cutoffs use observed labels and supply no model parameters.",
        "attribution_sha256": args.attribution_sha256, "hysteresis_sha256": args.hysteresis_sha256,
        "profile": name, "control": original, "registered": prior["results"][name],
        "frames": len(eligible.truth), "full_mel_frames": len(frames.truth), "voices": result,
        "shared_oracle_shift": shift, "shared_oracle_counts": shared, "shared_oracle_result": summary(shared),
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("attribution", "hysteresis", "registration", "envelope", "frames", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--attribution-sha256", required=True)
    parser.add_argument("--hysteresis-sha256", required=True)
    parser.add_argument("--profile", required=True)
    audit(parser.parse_args())
