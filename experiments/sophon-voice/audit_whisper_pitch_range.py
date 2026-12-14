"""Check whether the stock pitch ceiling accounts for periodic but unvoiced PCM."""

from argparse import ArgumentParser
from pathlib import Path

import librosa
import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from audit_whisper_periodicity import near_boundary, waveform_evidence
from compare_whisper_guard_history import load_bank
from fit_whisper_voicing_guard import ANALYSIS_WINDOW, MEL_HOP, stock_labels
from probe_native_whisper_excitation import RATE, read_audio


STOCK_PITCH_CEILING = 475.
EXPANDED_PITCH_CEILING = 800.


def expanded_clock(pcm):
    pitch, voiced, _ = librosa.pyin(
        pcm, sr=RATE, fmin=65, fmax=EXPANDED_PITCH_CEILING, frame_length=ANALYSIS_WINDOW, hop_length=MEL_HOP // 2,
    )
    pitch = pitch[1::2]
    return voiced[1::2] & np.isfinite(pitch), pitch


def summarize(stock, expanded, pitch, periodicity, boundary):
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
                "periodicity_median": float(np.median(periodicity[keep])) if keep.any() else None,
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
            expanded, pitch = expanded_clock(pcm)
            periodicity, _ = waveform_evidence(pcm)
            boundary = near_boundary(labels, active)
            columns.append(tuple(array[active] for array in (labels, expanded, pitch, periodicity, boundary)))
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
        "feature_cache_sha256": prior["feature_cache_sha256"], "stock_ceiling_hz": STOCK_PITCH_CEILING,
        "expanded_ceiling_hz": EXPANDED_PITCH_CEILING, "results": results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("periodicity", "registration", "frames", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--periodicity-sha256", required=True)
    parser.add_argument("--voice", required=True, action="append")
    audit(parser.parse_args())
