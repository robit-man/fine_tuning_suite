"""Compare human PCM with original native renders of the same recording."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from audit_opening_breath import read_pinned, write_json
from audit_voiced_grain import inventory


MEL_ARMS = ("source_24k_mels", "prompt_frontend_mels")


def nearest(times, values, clock, missing):
    right = np.searchsorted(times, clock).clip(1, len(times) - 1)
    left = right - 1
    indices = np.where(clock - times[left] <= times[right] - clock, left, right)
    return np.where(np.abs(times[indices] - clock) <= .005001, values[indices], missing)


def semitones(pitch):
    return 12 * np.log2(np.maximum(pitch, 1.))


def compare(source, rendered):
    clock = source["pitch_times"]
    original = source["pitch"]
    reconstructed = nearest(rendered["pitch_times"], rendered["pitch"], clock, 0.)
    original_hnr = nearest(source["times"], source["hnr"], clock, -200.)
    rendered_hnr = nearest(rendered["times"], rendered["hnr"], clock, -200.)
    voiced = original >= 75.
    shared = voiced & (reconstructed >= 75.)
    hnr_shared = shared & (original_hnr > -100.) & (rendered_hnr > -100.)
    before, after = semitones(original), semitones(reconstructed)
    source_adjacent = voiced[1:] & voiced[:-1]
    aligned_adjacent = shared[1:] & shared[:-1]
    original_motion = np.abs(np.diff(before))
    rendered_motion = np.abs(np.diff(after))
    # Only use stable interior frames to attribute a new jump to the reconstruction.
    stable = source_adjacent & (original_motion <= 1.5)
    interior = stable[2:-2] & stable[1:-3] & stable[3:-1] & stable[:-4] & stable[4:]
    opportunities = interior & aligned_adjacent[2:-2]
    return {"source_voiced_frames": int(voiced.sum()), "shared_voiced_frames": int(shared.sum()),
            "source_voiced_adjacencies": int(source_adjacent.sum()),
            "source_pitch_jumps": int(np.count_nonzero(source_adjacent & (original_motion > 3.))),
            "shared_stable_adjacencies": int(opportunities.sum()),
            "reconstruction_pitch_jumps_on_stable_source": int(np.count_nonzero(opportunities & (rendered_motion[2:-2] > 3.))),
            "paired_pitch_absolute_median_st": float(np.median(abs(after - before)[shared])) if shared.any() else None,
            "paired_harmonicity_frames": int(hnr_shared.sum()),
            "paired_harmonicity_delta_median_db": float(np.median((rendered_hnr - original_hnr)[hnr_shared])) if hnr_shared.any() else None}


def summarize(rows):
    counts = ("source_voiced_frames", "shared_voiced_frames", "source_voiced_adjacencies", "source_pitch_jumps",
              "shared_stable_adjacencies", "reconstruction_pitch_jumps_on_stable_source", "paired_harmonicity_frames")
    medians = ("paired_pitch_absolute_median_st", "paired_harmonicity_delta_median_db")
    values = {name: [row[name] for row in rows if row[name] is not None] for name in medians}
    return {"takes": len(rows), **{name: sum(row[name] for row in rows) for name in counts},
            **{f"median_take_{name}": median(values[name]) if values[name] else None for name in medians}}


def main(args):
    sealed = read_pinned(args.panel, args.panel_sha256)
    arms = args.arm or MEL_ARMS
    if not sealed or len(sealed) != len({row["id"] for row in sealed}):
        raise ValueError("Every recorded utterance must appear once")
    if len(arms) != len(set(arms)) or any(not set(arms) <= row["arms"].keys() for row in sealed):
        raise ValueError("Use distinct render arms available on every utterance")
    rows = []
    by_speaker = defaultdict(list)
    for row in sealed:
        source = inventory(Path(row["source"]), row["source_sha256"])
        if round(source["duration_s"] * 24000) != row["source_samples"]:
            raise ValueError("Human recording clock mismatch")
        results = {}
        for arm in arms:
            item = row["arms"][arm]
            path = args.renders / item["file"]
            if path.name != item["file"] or abs(item["samples"] - row["source_samples"]) >= 480:
                raise ValueError("Comparison must use the recorded mel clock")
            rendered = inventory(path, item["sha256"])
            if round(rendered["duration_s"] * 24000) != item["samples"]:
                raise ValueError("Native reconstruction clock mismatch")
            results[arm] = compare(source, rendered)
        case = {"id": row["id"], "speaker": row["speaker"], "audio_sha256": row["source_sha256"], "arms": results}
        rows.append(case)
        by_speaker[row["speaker"]].append(case)
        print(f"{len(rows)}/{len(sealed)} {row['id']}", flush=True)
    write_json(args.out, {"scope": "Same human utterance and mel clock. Tracker comparisons use stable voiced interiors and keep missing pitch separate.",
                          "panel_sha256": args.panel_sha256, "speakers": len(by_speaker), "rows": rows,
                          "totals": {arm: summarize([row["arms"][arm] for row in rows]) for arm in arms},
                          "by_speaker": {name: {arm: summarize([row["arms"][arm] for row in takes]) for arm in arms}
                                         for name, takes in by_speaker.items()}})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("panel", "renders", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--panel-sha256", required=True)
    cli.add_argument("--arm", action="append", help="Evaluate a named reconstruction arm available for every take")
    main(cli.parse_args())
