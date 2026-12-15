"""Measure original voice pitch and voicing drift on the exact output cadence clock."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from statistics import median

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from audit_native_cadence_mask_clock import ARMS
from fit_native_cadence_mask import classify


RATE = 24_000
MEL_HOP = 480
PITCH_HOP = 240


def measure(path, track):
    import librosa
    import soundfile

    raw = path.read_bytes()
    if sha256(raw).hexdigest() != track["sha256"]:
        raise ValueError(f"Cadence PCM changed for {path.name}")
    pcm, rate = soundfile.read(BytesIO(raw), dtype="float32")
    if pcm.shape != (track["samples"],) or rate != RATE:
        raise ValueError(f"Cadence audio clock changed for {path.name}")
    pitch, voiced, _ = librosa.pyin(pcm, fmin=65, fmax=475, sr=RATE, frame_length=1536, hop_length=PITCH_HOP)
    return pitch, voiced & np.isfinite(pitch)


def compare_pitch(stock, observed, edges):
    source_pitch, source_voiced = stock
    pitch, voiced = observed
    # Pitch observations use centered 10 ms windows. Map the original centers onto the replay clock.
    step = PITCH_HOP / MEL_HOP
    stock_times = np.arange(len(source_pitch)) * step
    observed_times = np.interp(stock_times, np.arange(len(edges)), edges)
    indices = np.rint(observed_times / step).astype(int)
    valid = indices < len(pitch)
    tracked, output = source_voiced[valid], voiced[indices[valid]]
    overlap, union = tracked & output, tracked | output
    semitones = 12 * np.log2(pitch[indices[valid][overlap]] / source_pitch[valid][overlap])
    return {"stock_frames": len(source_pitch), "paired_frames": int(valid.sum()), "paired_voiced_frames": int(overlap.sum()),
            "voiced_union_frames": int(union.sum()), "voiced_iou": float(overlap.sum() / union.sum()) if union.any() else None,
            "median_pitch_drift_st": float(np.median(semitones)) if overlap.any() else None,
            "median_absolute_pitch_drift_st": float(np.median(np.abs(semitones))) if overlap.any() else None}


def audit_case(task):
    directory, mel_directory, case, anchor, profile, ratios = task
    mel_path = mel_directory / anchor["mel"]
    if digest(mel_path) != anchor["mel_sha256"] or anchor["waveform_sha256"] != case["arms"]["stock"]["sha256"]:
        raise ValueError("Cadence pitch analysis needs the original neutral mel and matching audio")
    weights = classify(np.load(mel_path, allow_pickle=False).astype(np.float64), profile)
    original = case["arms"]["stock"]
    if original["samples"] != len(weights) * MEL_HOP:
        raise ValueError("The original decoder frame count differs from the stock PCM length")
    stock = measure(directory / original["file"], original)
    arms = {}
    for arm in ARMS:
        track = case["arms"][arm]
        if arm == "matched-uniform":
            edges = np.arange(len(weights) + 1) * (track["samples"] / original["samples"])
        else:
            edges = np.r_[0., np.cumsum(1. + (ratios[arm] - 1.) * weights)]
        if round(edges[-1]) * MEL_HOP != track["samples"]:
            raise ValueError(f"Retimed pitch clock cannot reproduce {case['id']}/{arm}")
        arms[arm] = compare_pitch(stock, measure(directory / track["file"], track), edges)
    return {"id": case["id"], "arms": arms}


def audit(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not 1 <= args.workers <= 4:
        raise ValueError("The offline pitch diagnostic needs an explicit bounded CPU scope")
    replay = read_pinned(args.render, args.render_sha256)
    mask = read_pinned(args.mask, replay["mask_fit_sha256"])
    timing = read_pinned(args.timing, replay["timing_fit_sha256"])
    anchors = read_pinned(args.anchors / "mels/summary.json", mask["mel_sha256"])
    original = {row["id"]: row for row in anchors["rows"]}
    if len(replay["rows"]) != replay["cases"] or len({row["id"] for row in replay["rows"]}) != replay["cases"]:
        raise ValueError("Cadence pitch analysis needs every original registered comparison once")
    tasks = ((args.render.parent, args.anchors / "mels", row, original[row["anchor"]], mask["profile"],
              timing["styles"][row["style"]]["graded_duration_ratios"]) for row in replay["rows"])
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for task in workers.map(audit_case, tasks):
            rows.append(task)
            print(f"Cadence pitch {len(rows)}/{replay['cases']} {task['id']}", flush=True)
    fields = ("voiced_iou", "median_pitch_drift_st", "median_absolute_pitch_drift_st")
    summary = {}
    for arm in ARMS:
        values = [[row["arms"][arm][field] for row in rows if row["arms"][arm][field] is not None] for field in fields]
        summary[arm] = {field: {"median": median(result) if result else None, "measured_cases": len(result)}
                        for field, result in zip(fields, values, strict=True)}
    write_json(args.out, {"scope": "Independent PCM pitch mapped via the exact native decoder clock",
                          "render_sha256": args.render_sha256, "cases": len(rows), "by_arm": summary, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("render", "mask", "timing", "anchors", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--render-sha256", required=True)
    parser.add_argument("--workers", type=int, default=3)
    audit(parser.parse_args())
