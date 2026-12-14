"""Evaluate a causal, utterance-relative spectral envelope on fitting voices."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from compare_whisper_guard_history import measure, native_examples
from whisper_guard_features import ENVELOPE_TIMES_MS, MEL_FRAME_MS, EnvelopeState, band_texture, difference, with_history


def compare(args):
    registry = read_pinned(args.registration, args.registration_sha256)
    anchor = read_pinned(args.history, args.history_sha256)
    spectral = read_pinned(args.spectral, args.spectral_sha256)
    history = anchor["candidate_history_frames"]
    if anchor["registration_sha256"] != args.registration_sha256 or history is None or anchor["mel_frame_ms"] != MEL_FRAME_MS:
        raise ValueError("Use the sealed native 20 ms history and matching training records")
    floor = spectral["activity_floor_log_mel"]
    margin = spectral["inactive_log_mel_margin"]
    decays = {duration: np.exp(-MEL_FRAME_MS / duration) for duration in ENVELOPE_TIMES_MS}
    banks = {duration: [] for duration in (0, *ENVELOPE_TIMES_MS)}
    labels, groups, voices, stable = [], [], [], []
    for name, group, context, levels, truth, active in native_examples(registry):
        base, _ = with_history(band_texture(context), history)
        banks[0].append(base[active])
        for duration, decay in decays.items():
            relative = difference(context[:, :80], levels, decay, floor, margin, EnvelopeState())
            banks[duration].append(np.column_stack((base[active], relative[active])))
        adjacent = np.r_[False, active[1:] & active[:-1] & (truth[1:] == truth[:-1])]
        stable.append(adjacent[active])
        labels.append(truth[active])
        groups.append(np.full(int(active.sum()), group))
        voices.append(np.full(int(active.sum()), name))
    shared = tuple(np.concatenate(arrays) for arrays in (labels, groups, voices, stable))
    if len(shared[0]) != anchor["analysis_frames"]:
        raise ValueError("The comparison must retain the pinned active-frame denominator")
    results = {}
    for duration, frames in banks.items():
        results[duration] = measure(np.concatenate(frames), *shared)
        print(f"Completed relative-envelope fit {duration} ms", flush=True)
    base = results[0]
    if base != anchor["results"][str(history)]:
        raise ValueError("The fitted history control failed exact reproduction")
    eligible = [duration for duration in ENVELOPE_TIMES_MS
                if results[duration]["worst_voiced_recall"] >= base["worst_voiced_recall"]
                and results[duration]["worst_unvoiced_protection"] >= base["worst_unvoiced_protection"]
                and results[duration]["stable_guard_change_rate"] < base["stable_guard_change_rate"]]
    selected = min(eligible, key=lambda duration: (results[duration]["stable_guard_change_rate"], duration), default=None)
    write_json(args.out, {
        "scope": "Fitting records only. The relative envelope uses past active original mels from the current utterance.",
        "selection": "Preserve worst omitted-voice recall and unvoiced protection while reducing stable-span guard changes.",
        "registration_sha256": args.registration_sha256, "history_sha256": args.history_sha256,
        "spectral_sha256": args.spectral_sha256, "source_sha256": digest(Path(__file__)),
        "selected_time_ms": selected, "history_frames": history, "frames": len(shared[0]),
        "activity_floor_log_mel": floor, "inactive_log_mel_margin": margin, "results": results,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("registration", "history", "spectral", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration", "history", "spectral"):
        cli.add_argument(f"--{name}-sha256", required=True)
    compare(cli.parse_args())
