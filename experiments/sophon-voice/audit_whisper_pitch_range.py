"""Check whether the stock pitch ceiling accounts for periodic but unvoiced PCM."""

from argparse import ArgumentParser
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import detrend

from audit_opening_breath import digest, read_pinned, write_json
from audit_whisper_periodicity import near_boundary, waveform_evidence
from compare_whisper_guard_history import load_bank
from fit_whisper_voicing_guard import ANALYSIS_WINDOW, MEL_HOP, stock_labels
from probe_native_whisper_excitation import RATE, read_audio


STOCK_PITCH_FLOOR = 65.
STOCK_PITCH_CEILING = 475.


def expanded_clock(pcm, minimum, maximum):
    pitch, voiced, _ = librosa.pyin(
        pcm, sr=RATE, fmin=minimum, fmax=maximum, frame_length=ANALYSIS_WINDOW, hop_length=MEL_HOP // 2,
    )
    pitch = pitch[1::2]
    return voiced[1::2] & np.isfinite(pitch), pitch


def local_pitch_peak(pcm):
    """Require an interior autocorrelation peak after removing the linear trend."""
    window = ANALYSIS_WINDOW
    padded = np.pad(pcm, window // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, window)[MEL_HOP // 2::MEL_HOP]
    tapered = detrend(frames, axis=1) * np.hanning(window)
    spectrum = np.abs(np.fft.rfft(tapered, n=2 * window, axis=1)) ** 2
    correlation = np.fft.irfft(spectrum, axis=1)
    lo, hi = int(np.ceil(RATE / 800)), int(RATE / 45)
    center = correlation[:, lo:hi + 1]
    peak = (center > correlation[:, lo - 1:hi]) & (center >= correlation[:, lo + 1:hi + 2]) & (center > 0.)
    candidates = np.where(peak, center, 0.)
    best = np.argmax(candidates, axis=1)
    strength = candidates[np.arange(len(best)), best] / np.maximum(correlation[:, 0], 1e-10)
    frequency = np.where(strength > 0., RATE / (lo + best), np.nan)
    return strength, frequency


def summarize(stock, expanded, pitch, periodicity, boundary, peak_strength, peak_frequency):
    detail = {}
    for name, subset in (("interior", ~boundary), ("near_boundary", boundary)):
        row = {}
        for decision, flags in {
            "voiced_both": stock & expanded, "unvoiced_both": ~stock & ~expanded,
            "recovered_voicing": ~stock & expanded, "lost_voicing": stock & ~expanded,
        }.items():
            keep = flags & subset
            row[decision] = {
                "frames": int(np.count_nonzero(keep)),
                "above_stock_ceiling": int(np.count_nonzero(keep & (pitch > STOCK_PITCH_CEILING))),
                "below_stock_floor": int(np.count_nonzero(keep & (pitch < STOCK_PITCH_FLOOR))),
                "periodicity_median": float(np.median(periodicity[keep])) if keep.any() else None,
                "local_peak_median": float(np.median(peak_strength[keep])) if keep.any() else None,
                "strong_peaks_below_stock_floor": int(np.count_nonzero(
                    keep & (peak_strength >= .6) & (peak_frequency < STOCK_PITCH_FLOOR)
                )),
            }
        detail[name] = row
    return detail


def audit(args):
    prior = read_pinned(args.periodicity, args.periodicity_sha256)
    registry = read_pinned(args.registration, prior["registration_sha256"])
    if digest(args.frames) != prior["feature_cache_sha256"]:
        raise ValueError("Pitch comparison requires the exact stock label cache from the waveform audit")
    with np.load(args.frames, allow_pickle=False) as cache:
        stock_cache, voices, scripts = (cache[name] for name in ("truth", "voices", "scripts"))
    if len(stock_cache) != prior["frames"]:
        raise ValueError("The waveform audit and stock cache have different denominators")
    results = {}
    reference = None
    requested = set(args.voice)
    for bank in registry["conditioning_banks"]:
        name = bank["name"]
        if name not in requested:
            continue
        reference, stock, _, takes = load_bank(bank, registry, reference)
        in_bank = voices == name
        columns = []
        for group, (take, mel) in enumerate(takes):
            pcm = read_audio(stock.parent / f"{take['id']}.wav", take["waveform_sha256"])
            if (mel["id"] != take["id"] or mel["waveform_sha256"] != take["waveform_sha256"]
                    or len(pcm) != mel["mel_frames"] * MEL_HOP):
                raise ValueError(f"Original PCM and mel clock disagree on {name}/{take['id']}")
            labels, active = stock_labels(pcm, mel["mel_frames"])
            if not np.array_equal(labels[active], stock_cache[in_bank & (scripts == group)]):
                raise ValueError(f"The original stock pitch decisions changed for {name}/{take['id']}")
            expanded, pitch = expanded_clock(pcm, args.minimum_hz, args.maximum_hz)
            periodicity, _ = waveform_evidence(pcm)
            boundary = near_boundary(labels, active)
            peak_strength, peak_frequency = local_pitch_peak(pcm)
            evidence = (labels, expanded, pitch, periodicity, boundary, peak_strength, peak_frequency)
            columns.append(tuple(array[active] for array in evidence))
            print(f"Compared {group + 1}/{len(reference)} pitch clocks for {name}", flush=True)
        results[name] = {
            "recordings": len(columns), "frames": int(in_bank.sum()),
            "decisions": summarize(*(np.concatenate(values) for values in zip(*columns, strict=True))),
        }
    if requested != results.keys():
        raise ValueError("Each requested fitting voice must appear in the pinned inventory")
    write_json(args.out, {
        "scope": "Fitting-only pYIN pitch range ablation on the same original PCM, windows and mel centers.",
        "periodicity_sha256": args.periodicity_sha256, "registration_sha256": prior["registration_sha256"],
        "feature_cache_sha256": prior["feature_cache_sha256"],
        "stock_range_hz": [STOCK_PITCH_FLOOR, STOCK_PITCH_CEILING],
        "comparison_range_hz": [args.minimum_hz, args.maximum_hz], "results": results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("periodicity", "registration", "frames", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--periodicity-sha256", required=True)
    parser.add_argument("--voice", required=True, action="append")
    parser.add_argument("--minimum-hz", type=float, default=STOCK_PITCH_FLOOR)
    parser.add_argument("--maximum-hz", type=float, default=800.)
    audit(parser.parse_args())
