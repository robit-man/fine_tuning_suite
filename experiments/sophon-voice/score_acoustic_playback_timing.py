"""Compare fresh playback clock estimates against recorded acoustic landmarks."""

import json
from argparse import ArgumentParser
from itertools import pairwise
from pathlib import Path

import numpy as np
from audit_opening_breath import digest, write_json
from scipy.signal import butter, correlate, resample_poly, sosfiltfilt

NANOSECONDS = 1_000_000_000
CAPTURE_RATE = 16_000
PLAYBACK_RATE = 24_000
LANDMARKS_MS = (175, 275, 350)


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def playback_bracket(queries, usec):
    """Interpolate between fresh timing replies in a continuous playback period."""
    candidates = []
    for earlier, later in pairwise(queries):
        left, right = earlier["playback_usec"], later["playback_usec"]
        if (
            not earlier["playing"]
            or not later["playing"]
            or earlier["underflows"]
            or later["underflows"]
            or not left <= usec <= right
            or right == left
            or not earlier["request_ns"]
            <= earlier["observed_ns"]
            <= later["request_ns"]
            <= later["observed_ns"]
        ):
            continue
        fraction = (usec - left) / (right - left)
        first = earlier["request_ns"]
        last = later["observed_ns"]
        a = (first + earlier["observed_ns"]) / 2
        b = (later["request_ns"] + last) / 2
        candidates.append(
            {
                "estimate_ns": round(a + fraction * (b - a)),
                "query_bracket_ns": [first, last],
                "query_width_ms": (last - first) / 1e6,
            }
        )
    return min(candidates, key=lambda value: value["query_width_ms"], default=None)


def normalized_correlation(observed, template):
    observed = np.asarray(observed, dtype=np.float64)
    template = np.asarray(template, dtype=np.float64)
    width = len(template)
    if not 0 < width <= len(observed):
        raise ValueError("The reference window must fit inside the observed audio")
    energy = np.r_[0.0, np.cumsum(observed**2)]
    window_energy = energy[width:] - energy[:-width]
    template_energy = np.dot(template, template)
    # The cumulative sum cannot distinguish a silent window from roundoff near its precision limit.
    resolution = 32 * np.finfo(np.float64).eps * energy[-1]
    measurable = (window_energy > resolution) & (template_energy > 0)
    norm = np.sqrt(np.maximum(window_energy, 0)) * np.sqrt(template_energy)
    product = correlate(observed, template, mode="valid", method="fft")
    scores = np.divide(product, norm, out=np.zeros_like(product), where=measurable)
    return np.clip(scores, -1, 1)


def best_match(observed, expected, first, last, absolute):
    start, stop = max(0, first), min(len(observed) - len(expected) + 1, last)
    if start >= stop:
        raise ValueError("The registered reference falls outside the captured waveform")
    scores = normalized_correlation(
        observed[start : stop + len(expected) - 1], expected
    )
    if absolute:
        scores = np.abs(scores)
    peak = int(np.argmax(scores))
    return start + peak, float(scores[peak])


def trial_result(path, reference, bandpass, expected_frames):
    anchors_path, audio_path, playback_path = (
        path / name for name in ("anchors.jsonl", "capture.pcm", "playback.jsonl")
    )
    start, *anchors, end = records(anchors_path)
    playback = records(playback_path)
    frames = np.fromfile(audio_path, dtype="<i2").reshape(-1, 6)
    writes = [row for row in playback if row["event"] == "write"]
    queries = [row for row in playback if row["event"] == "timing"]
    if (
        start["event"] != "start"
        or end["event"] != "complete"
        or start["rate"] != CAPTURE_RATE
        or start["channels"] != 6
        or len(frames) != start["target_frames"]
        or len(frames) != end["frames_written"]
        or playback[-1]["event"] != "complete"
        or playback[-1]["frames_written"] != expected_frames
        or not writes
        or not anchors
    ):
        raise ValueError(f"The audio and clock journals are incomplete for {path.name}")
    cursor = 0
    for row in writes:
        if (
            row["frame"] != cursor
            or row["samples"] <= 0
            or row["submit_after_ns"] < row["submit_before_ns"]
        ):
            raise ValueError(
                "The original PCM write sequence has an invalid gap or order"
            )
        cursor += row["samples"]
    if cursor != expected_frames or len(queries) != playback[-1]["timing_queries"]:
        raise ValueError("A playback write or timing query is missing")
    positions = np.array([row["frame"] for row in anchors], dtype=np.int64)
    ticks = np.array([row["driver_timestamp_ns"] for row in anchors], dtype=np.int64)
    if np.any(np.diff(positions) <= 0) or np.any(np.diff(ticks) <= 0):
        raise ValueError("The ALSA hardware clock did not advance continuously")
    offsets = ticks - positions * NANOSECONDS // CAPTURE_RATE
    zero = int(np.median(offsets))
    residual = int(np.abs(offsets - zero).max())

    raw = sosfiltfilt(bandpass, frames[:, 1].astype(float))
    digital = sosfiltfilt(bandpass, frames[:, 5].astype(float))
    first = max(
        0,
        (writes[0]["submit_before_ns"] - zero) * CAPTURE_RATE // NANOSECONDS
        - CAPTURE_RATE // 20,
    )
    last = first + CAPTURE_RATE // 2
    mic_start, mic_score = best_match(raw, reference, first, last, absolute=True)
    digital_start, digital_score = best_match(
        digital, reference, first, last, absolute=False
    )
    matches = []
    for target in LANDMARKS_MS:
        center = target * CAPTURE_RATE // 1000
        half = CAPTURE_RATE // 40
        radius = CAPTURE_RATE // 100
        template = reference[center - half : center + half]
        mic, local_raw = best_match(
            raw,
            template,
            mic_start + center - half - radius,
            mic_start + center - half + radius,
            absolute=True,
        )
        ref, local_digital = best_match(
            digital,
            template,
            digital_start + center - half - radius,
            digital_start + center - half + radius,
            absolute=False,
        )
        mark = {
            "reference_ms": target,
            "raw_peak": local_raw,
            "digital_peak": local_digital,
        }
        if (
            mic_score < 0.30
            or digital_score < 0.95
            or local_raw < 0.30
            or local_digital < 0.90
            or mic == ref
        ):
            matches.append({**mark, "status": "acoustic_landmark_uncertain"})
            continue
        raw_ns = zero + (mic + half) * NANOSECONDS // CAPTURE_RATE
        digital_ns = zero + (ref + half) * NANOSECONDS // CAPTURE_RATE
        mark.update(
            raw_capture_frame=mic + half,
            digital_reference_frame=ref + half,
            raw_minus_digital_ms=(raw_ns - digital_ns) / 1e6,
        )
        estimate = playback_bracket(queries, target * 1000)
        if estimate is None:
            matches.append({**mark, "status": "playback_clock_unbracketed"})
            continue
        lower, upper = estimate["query_bracket_ns"]
        matches.append(
            {
                **mark,
                **estimate,
                "status": "compared",
                "digital_in_query_bracket": lower <= digital_ns <= upper,
                "raw_in_query_bracket": lower <= raw_ns <= upper,
                "digital_minus_reported_ms": (digital_ns - estimate["estimate_ns"])
                / 1e6,
                "raw_minus_reported_ms": (raw_ns - estimate["estimate_ns"]) / 1e6,
            }
        )
    return {
        "id": path.name,
        "clock_anchor_residual_ms": residual / 1e6,
        "driver_anchors": len(anchors),
        "peak_raw_match": mic_score,
        "peak_digital_match": digital_score,
        "underflows": playback[-1]["underflows"],
        "sha256": {
            file.name: digest(file)
            for file in (anchors_path, audio_path, playback_path)
        },
        "landmarks": matches,
    }


def score(reference_path, trials_root, out):
    signal = np.fromfile(reference_path, dtype="<i2").astype(float)
    if len(signal) < PLAYBACK_RATE * 0.4:
        raise ValueError("The reference must cover every registered landmark window")
    bandpass = butter(3, [240, 3400], btype="bandpass", fs=CAPTURE_RATE, output="sos")
    reference = sosfiltfilt(bandpass, resample_poly(signal, 2, 3))
    trials = [
        trial_result(trials_root / f"trial-{number}", reference, bandpass, len(signal))
        for number in (1, 2, 3)
    ]
    compared = [
        row
        for trial in trials
        for row in trial["landmarks"]
        if row["status"] == "compared"
    ]
    summary = {
        field: {
            "min": min(values),
            "median": float(np.median(values)),
            "max": max(values),
        }
        for field in (
            "query_width_ms",
            "digital_minus_reported_ms",
            "raw_minus_reported_ms",
            "raw_minus_digital_ms",
        )
        if (values := [row[field] for row in compared])
    }
    write_json(
        out,
        {
            "scope": "Playback clock diagnostic against a raw acoustic microphone and an independent digital reference",
            "reference_pcm_sha256": digest(reference_path),
            "compared": len(compared),
            "registered": len(LANDMARKS_MS) * len(trials),
            "digital_in_query_bracket": sum(
                row["digital_in_query_bracket"] for row in compared
            ),
            "raw_in_query_bracket": sum(
                row["raw_in_query_bracket"] for row in compared
            ),
            "summary": summary,
            "trials": trials,
        },
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    score(args.reference, args.trials, args.out)
