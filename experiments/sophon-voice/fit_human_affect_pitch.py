"""Fit separate pitch-register and pitch-range targets from matched human affects."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
from statistics import mean, median

import numpy as np

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_fixed_effort_decoder import word_spans
from fit_waveform_vocal_effort import decode, RATE


HOP = 240
AXES = ("pitch_center_delta_st", "pitch_range_log_ratio")


def track(item):
    import librosa
    import torch

    ident, take, clock, reference = item
    raw = Path(take["file"]).read_bytes()
    if sha256(raw).hexdigest() != take["sha256"] or clock["hash"] != take["sha256"]:
        raise ValueError(f"Original word timing and waveform identity differ for {ident}")
    torch.set_num_threads(1)
    pcm = decode(raw).numpy()
    pitch, voiced, _ = librosa.pyin(pcm, fmin=65, fmax=475, sr=RATE, frame_length=1536, hop_length=HOP)
    valid = voiced & np.isfinite(pitch)
    times = np.arange(len(pitch)) * HOP / RATE
    measures = {}
    for index, span in word_spans(reference, clock).items():
        selected = valid & (times >= span["start_s"]) & (times < span["end_s"])
        if np.count_nonzero(selected) >= 3:
            measures[index] = 12. * np.log2(pitch[selected])
    return ident, measures


def contrasts(neutral, directed):
    common = sorted(neutral.keys() & directed.keys())
    if not common:
        return {"matched_voiced_words": 0, "neutral_frames": 0, "directed_frames": 0, **dict.fromkeys(AXES)}
    center, spread, frames = [], [], []
    for arm in (neutral, directed):
        # Give each voiced word the same weight when estimating the register.
        center.append(median(float(np.median(arm[index])) for index in common))
        population = np.concatenate([arm[index] for index in common])
        lo, hi = np.quantile(population, (.10, .90))
        spread.append(float(hi - lo))
        frames.append(len(population))
    measurable_range = len(common) >= 2 and min(spread) >= .5
    return {"matched_voiced_words": len(common), "neutral_frames": frames[0], "directed_frames": frames[1],
            "pitch_center_delta_st": center[1] - center[0],
            "pitch_range_log_ratio": float(np.log(spread[1] / spread[0])) if measurable_range else None}


def estimate(rows, axis):
    readers = defaultdict(list)
    for row in rows:
        if row[axis] is not None:
            readers[row["actor"]].append(row[axis])
    return median(median(values) for values in readers.values()) if readers else None


def omitted_readers(rows, readers, axis):
    folds = {}
    for reader in sorted(readers):
        omitted = [row for row in rows if row["actor"] == reader]
        scripts = {row["script_sha256"] for row in omitted}
        train = [row for row in rows if row["actor"] != reader and row["script_sha256"] not in scripts]
        check = [row[axis] for row in omitted if row[axis] is not None]
        amount = estimate(train, axis)
        valid = bool(check) and amount is not None
        baseline = mean(abs(value) for value in check) if valid else None
        error = mean(abs(amount - value) for value in check) if valid else None
        folds[reader] = {"fit_pairs": sum(row[axis] is not None for row in train), "measured_pairs": len(check),
                         "registered_pairs": len(omitted), "fit_target": amount, "unchanged_mae": baseline,
                         "fit_mae": error, "passed": valid and error < baseline}
    passed = all(row["passed"] for row in folds.values())
    return {"passed": passed, "target": estimate(rows, axis) if passed else None, "folds": folds}


def fit(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not 1 <= args.workers <= 4:
        raise ValueError("Use an explicit bounded CPU scope for original speech measurement")
    registered = read_pinned(args.registration, args.registration_sha256)
    catalog = read_pinned(args.registration.parent / "ctc-input.json", registered["ctc_input_sha256"])["review"]
    evidence = read_pinned(args.ctc, args.ctc_sha256)
    if (evidence["input_sha256"] != registered["ctc_input_sha256"] or evidence["aligner_sha256"] != args.aligner_sha256
            or evidence["device"] != "cpu"):
        raise ValueError("Pitch supervision must use the registered CTC clock on the same original recordings")
    clocks = {row["parent"]: row for row in evidence["rows"]}
    if clocks.keys() != {row["parent"] for row in catalog} or len(clocks) != len(evidence["rows"]):
        raise ValueError("Use one verified alignment per source waveform")
    takes = {pair[side] for pair in registered["pairs"] for side in ("neutral", "directed")}
    captures = ((row["parent"], row["playback"], clocks[row["parent"]], words(row["annotation"]))
                for row in catalog if row["parent"] in takes)
    tracks = {}
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for ident, value in workers.map(track, captures):
            if ident in tracks:
                raise ValueError("A source pitch track was captured twice")
            tracks[ident] = value
            print(f"Affect pitch recordings {len(tracks)}/{len(takes)} {ident}", flush=True)
    if tracks.keys() != takes:
        raise ValueError("Independent pitch was not measured for every original human take")
    rows = [{**pair, **contrasts(tracks[pair["neutral"]], tracks[pair["directed"]])} for pair in registered["pairs"]]
    groups = {style: [row for row in rows if row["style"] == style] for style in registered["styles"]}
    styles = {style: {axis: omitted_readers(group, registered["voices"], axis) for axis in AXES}
              for style, group in groups.items()}
    write_json(args.out, {"scope": "Same-word original human paired phonation using pYIN voiced F0",
                          "registration_sha256": args.registration_sha256, "ctc_sha256": args.ctc_sha256,
                          "source_code_sha256": digest(Path(__file__)), "recordings": len(tracks), "pairs": len(rows),
                          "styles": styles, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "ctc", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("registration", "ctc", "aligner"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--workers", type=int, default=3)
    fit(parser.parse_args())
