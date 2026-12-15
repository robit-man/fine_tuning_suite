"""Audit the whole waveform and the E2 clock on identical held speech."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from audit_chunk_seams import pcm16
from audit_opening_breath import read_pinned, write_json
from audit_word_onset_texture import local_band_power
from scipy.signal import find_peaks
from score_e2_block_pulse import windows


def narrow_peaks(times, high):
    """Supplement the original clock screen with a phase-independent count."""
    peaks = []
    for index in find_peaks(high, height=-38.0, distance=5)[0]:
        if index < 21 or index + 21 >= len(high):
            continue
        baseline = np.median(np.r_[high[index - 20 : index - 5], high[index + 6 : index + 21]])
        width = np.count_nonzero(high[index - 5 : index + 6] >= high[index] - 6.0)
        if high[index] - baseline >= 12.0 and width <= 4:
            peaks.append({"time_s": float(times[index]), "peak_db": float(high[index]), "width_ms": int(2 * width)})
    return peaks


def relative_phase_counts(peaks, width, frames):
    """Count narrow events on each side of internal cuts, excluding the utterance edges."""
    before = after = 0
    for peak in peaks:
        position_ms = round(peak["time_s"] * 1000)
        boundary = round(position_ms / (20 * width)) * width
        if 0 < boundary < frames:
            phase = position_ms - 20 * boundary
            before += -24 <= phase < 0
            after += 0 <= phase < 24
    return {"before": before, "after": after, "all": len(peaks)}


def measure(samples, width, reference_db=None):
    frames = len(samples) // 480
    if width < 2 or frames < width + 1 or frames * 480 != len(samples):
        raise ValueError("Expected at least one complete internal E2 boundary")
    times, high, _ = local_band_power(samples)
    narrow = narrow_peaks(times, high)
    # Preserve one denominator over all phases, omitting incomplete cycles.
    phase = np.arange(-width * 5, width * 5)
    cycles = [
        high[10 * frame - 2 + phase]
        for frame in range(width, frames, width)
        if 10 * frame - 2 + phase[-1] < len(high)
    ]
    rms = np.sqrt(np.mean(samples**2))
    if rms <= 0:
        raise ValueError("Silent renders cannot qualify")
    level = float(20 * np.log10(rms))
    adjusted = narrow if reference_db is None else narrow_peaks(times, high + (reference_db - level))
    return {
        "rms_dbfs": level,
        "matched_narrow": relative_phase_counts(adjusted, width, frames),
        "windows": windows(samples, range(width - 1, frames - 1, width)),
        "narrow": narrow,
        "cycles": len(cycles),
        "sum_db": np.sum(cycles, axis=0).tolist() if cycles else [0.0] * len(phase),
    }


def summarize(rows, name):
    pairs = [
        (stock, alt)
        for row in rows
        for stock, alt in zip(row["arms"]["stock"]["windows"], row["arms"][name]["windows"], strict=True)
    ]
    changes = [alt["peak_db"] - stock["peak_db"] for stock, alt in pairs if stock["strong"]]
    profile = {}
    for width in sorted({row["width"] for row in rows}):
        arms = [row["arms"][name] for row in rows if row["width"] == width]
        cycles = sum(a["cycles"] for a in arms)
        if not cycles:
            raise ValueError("No complete phase cycles")
        mean_db = np.sum([a["sum_db"] for a in arms], axis=0) / cycles
        profile[width] = {
            "cycles": cycles,
            "peak_phase_ms": int(2 * (np.argmax(mean_db) - 5 * width)),
            "peak_over_median_db": float(mean_db.max() - np.median(mean_db)),
        }
    # Equal-RMS sensitivity analysis only. The saved and played PCM is untouched.
    levels = [r["arms"]["stock"]["rms_dbfs"] - r["arms"][name]["rms_dbfs"] for r in rows]
    adjusted = [
        (old, new, offset)
        for r, offset in zip(rows, levels, strict=True)
        for old, new in zip(r["arms"]["stock"]["windows"], r["arms"][name]["windows"], strict=True)
    ]

    def alert(new, offset):
        return new["peak_db"] + offset >= -38.0 and new["excess_db"] >= 12.0

    return {
        "median_rms_change_db": float(-np.median(levels)),
        "equal_rms_strong": sum(alert(new, offset) for old, new, offset in adjusted),
        "equal_rms_new": sum(alert(new, offset) and not old["strong"] for old, new, offset in adjusted),
        "windows": len(pairs),
        "strong": sum(alt["strong"] for _, alt in pairs),
        "new_strong": sum(alt["strong"] and not stock["strong"] for stock, alt in pairs),
        "median_change_db": float(np.median(changes)) if changes else None,
        "narrow_all_phases": sum(len(r["arms"][name]["narrow"]) for r in rows),
        "matched_narrow": {
            side: sum(r["arms"][name]["matched_narrow"][side] for r in rows) for side in ("before", "after", "all")
        },
        "phase": profile,
    }


def run(source, pin, out):
    receipt = read_pinned(source, pin)
    rows = []
    expected = set(receipt["arms"])
    seen = set()
    if len(expected) < 2 or "stock" not in expected or len(expected) != len(receipt["arms"]):
        raise ValueError("Require a stock baseline and distinct comparison arms")
    for row in receipt["rows"]:
        key = row["id"], row["width"]
        if key in seen or set(row["arms"]) != expected or row["arms"]["stock"]["sha256"] != row["stock_sha256"]:
            raise ValueError("Duplicate case, incomplete arms or changed stock control")
        seen.add(key)
        arms = {}
        for name in ["stock", *sorted(expected - {"stock"})]:
            item = row["arms"][name]
            samples = pcm16(source.parent / item["file"], item["sha256"])
            if len(samples) != row["samples"]:
                raise ValueError("The original waveform length must be preserved")
            arms[name] = measure(samples, row["width"], arms.get("stock", {}).get("rms_dbfs"))
        rows.append({"id": key[0], "width": key[1], "arms": arms})
    if not rows:
        raise ValueError("Empty waveform panel")
    write_json(
        out,
        {
            "source_sha256": pin,
            "scope": "Objective acoustic alerts, including genuine releases. "
            "Counts are paired by script and width. Repeated clocks are not independent utterances.",
            "summary": {name: summarize(rows, name) for name in receipt["arms"]},
            "rows": rows,
        },
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.source_sha256, args.out)
