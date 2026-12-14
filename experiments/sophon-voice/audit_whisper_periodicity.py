"""Compare Whisper classification changes with periodicity on the original fitting PCM."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from audit_whisper_voice_calibration import logits_on
from compare_whisper_guard_history import load_bank
from fit_whisper_voicing_continuity import Frames, counts
from fit_whisper_voicing_guard import ANALYSIS_WINDOW, MEL_HOP, stock_labels
from probe_native_whisper_excitation import RATE, read_audio


def waveform_evidence(pcm):
    """Measure local periodicity on the same half-hop centers as the stock labels."""
    window = ANALYSIS_WINDOW
    padded = np.pad(pcm, window // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, window)[MEL_HOP // 2::MEL_HOP]
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    level = 20. * np.log10(np.maximum(rms, 1e-10) / max(float(np.quantile(rms, .9)), 1e-10))
    centered = (frames - frames.mean(axis=1, keepdims=True)) * np.hanning(window)
    power = np.abs(np.fft.rfft(centered, n=2 * window, axis=1)) ** 2
    autocorrelation = np.fft.irfft(power, axis=1)
    start_lag, end_lag = int(np.ceil(RATE / 475)), int(RATE / 65)
    periodicity = autocorrelation[:, start_lag:end_lag + 1].max(axis=1)
    periodicity /= np.maximum(autocorrelation[:, 0], 1e-10)
    return periodicity, level


def near_boundary(truth, eligible):
    change = (truth[1:] != truth[:-1]) | (eligible[1:] != eligible[:-1])
    boundary = np.r_[change, False] | np.r_[False, change]
    return boundary | np.r_[False, boundary[:-1]] | np.r_[boundary[1:], False]


def acoustic_evidence(registry, frames, *, measure=waveform_evidence):
    periodicity = np.full(len(frames.truth), np.nan)
    level = np.full(len(frames.truth), np.nan)
    boundary = np.zeros(len(frames.truth), dtype=bool)
    reference = None
    for bank in registry["conditioning_banks"]:
        name = bank["name"]
        in_bank = frames.voices == name
        reference, stock, _, takes = load_bank(bank, registry, reference)
        for group, (take, mel) in enumerate(takes):
            path = stock.parent / f"{take['id']}.wav"
            pcm = read_audio(path, take["waveform_sha256"])
            if (mel["id"] != take["id"] or mel["waveform_sha256"] != take["waveform_sha256"]
                    or len(pcm) != mel["mel_frames"] * MEL_HOP):
                raise ValueError(f"Original PCM and mel clock disagree on {name}/{take['id']}")
            truth, eligible = stock_labels(pcm, mel["mel_frames"])
            selection = in_bank & (frames.scripts == group)
            if not np.array_equal(truth[eligible], frames.truth[selection]):
                raise ValueError(f"The stock label sequence drifted on {name}/{take['id']}")
            wave_periodicity, wave_level = measure(pcm)
            periodicity[selection] = wave_periodicity[eligible]
            level[selection] = wave_level[eligible]
            boundary[selection] = near_boundary(truth, eligible)[eligible]
            print(f"Measured {group + 1}/{len(reference)} original waveforms for {name}", flush=True)
    if not (np.isfinite(periodicity).all() and np.isfinite(level).all()):
        raise ValueError("Acoustic evidence must cover every frame in the sealed fitting receipt")
    return periodicity, level, boundary


def describe(periodicity, level, boundary, selected):
    count = int(np.sum(selected))
    if not count:
        return {"frames": 0}
    quantiles = [.1, .5, .9]
    return {
        "frames": count, "near_boundary": int(boundary[selected].sum()),
        "periodicity_p10_p50_p90": np.quantile(periodicity[selected], quantiles).tolist(),
        "relative_level_db_p10_p50_p90": np.quantile(level[selected], quantiles).tolist(),
    }


def audit(args):
    attribution = read_pinned(args.attribution, args.attribution_sha256)
    registry = read_pinned(args.registration, attribution["registration_sha256"])
    if digest(args.frames) != attribution["feature_cache_sha256"]:
        raise ValueError("Use the exact acoustic calibration feature cache")
    with np.load(args.frames, allow_pickle=False) as archive:
        frames = Frames(**{key: archive[key] for key in Frames.__dataclass_fields__})
    periodicity, level, boundary = acoustic_evidence(registry, frames)
    results = {}
    for voice, anchor in attribution["results"].items():
        testing = frames.voices == voice
        held = frames.subset(testing)
        old_banks = frames.voices != args.new_voice
        prior, prior_thresholds = logits_on(frames.subset(~testing & old_banks), held)
        expanded, expanded_thresholds = logits_on(frames.subset(~testing), held)
        earlier = prior >= min(prior_thresholds.values())
        new = expanded >= min(expanded_thresholds.values())
        if counts(held, earlier) != anchor["earlier"] or counts(held, new) != anchor["expanded"]:
            raise ValueError(f"The frozen decisions did not reproduce for {voice}")
        results[voice] = {
            label: {
                name: describe(periodicity[testing], level[testing], boundary[testing], label_mask & decisions)
                for name, decisions in {
                    "both_guard_open": earlier & new, "only_earlier_open": earlier & ~new,
                    "only_expanded_open": ~earlier & new, "both_guard_closed": ~earlier & ~new,
                }.items()
            }
            for label, label_mask in (("stock_voiced", held.truth), ("stock_unvoiced", ~held.truth))
        }
        print(f"Reproduced and characterized both original decisions for {voice}", flush=True)
    write_json(args.out, {
        "scope": "Fitting-only acoustic evidence. Local waveform correlation does not relabel or qualify the frozen panel.",
        "attribution_sha256": args.attribution_sha256, "registration_sha256": attribution["registration_sha256"],
        "feature_cache_sha256": attribution["feature_cache_sha256"], "frames": len(frames.truth),
        "window_samples": ANALYSIS_WINDOW, "hop_samples": MEL_HOP, "sample_rate": RATE,
        "results": results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("attribution", "registration", "frames", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--attribution-sha256", required=True)
    parser.add_argument("--new-voice", required=True)
    audit(parser.parse_args())
