"""Score sharp high-band events on equal-length, paired E2 waveform replays."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_chunk_seams import pcm16
from audit_opening_breath import read_pinned, write_json
from audit_word_onset_texture import local_band_power


def windows(pcm, frames):
    times, high, _ = local_band_power(pcm)
    rows = []
    for frame in frames:
        center = (frame + 1) * .020 - .014
        distance = abs(times - center)
        near = distance <= .00401
        flank = (distance >= .012) & (distance < .042)
        if not near.any() or not flank.any():
            continue
        peak = float(high[near].max())
        excess = peak - float(np.median(high[flank]))
        rows.append({"frame": frame, "time_s": center, "peak_db": peak, "excess_db": excess,
                     "strong": peak >= -38. and excess >= 12.})
    return rows


def run(path, pin, out):
    receipt = read_pinned(path, pin)
    rows = []
    for row in receipt["rows"]:
        arms = {}
        for name in ("stock", "interpolation", "learned"):
            ref = row["arms"][name]
            audio = path.parent / ref["file"]
            if audio.name != ref["file"]:
                raise ValueError("Expected waveform beside the paired receipt")
            samples = pcm16(audio, ref["sha256"])
            if len(samples) != row["arms"]["stock"]["samples"]:
                raise ValueError("Paired block correction changed sample count")
            arms[name] = windows(samples, row["frames"])
        rows.append({"id": row["id"], "width": row["width"], "stock_archive_bit_exact": row["stock_archive_bit_exact"],
                     "arms": arms})
    summary = {}
    for name in ("stock", "interpolation", "learned"):
        pairs = [(stock, matched) for row in rows for stock, matched in zip(row["arms"]["stock"], row["arms"][name], strict=True)]
        strong_before = [(stock, matched) for stock, matched in pairs if stock["strong"]]
        peak_change = [matched["peak_db"] - stock["peak_db"] for stock, matched in strong_before]
        summary[name] = {"windows": len(pairs), "strong": sum(matched["strong"] for _, matched in pairs),
                         "new_strong": sum(not stock["strong"] and matched["strong"] for stock, matched in pairs),
                         "median_peak_change_on_stock_events_db": float(np.median(peak_change)) if peak_change else None}
    write_json(out, {"scope": "PCM high-band pulse screen at known E2 frame boundaries. Naturalness and word scores are separate.",
                     "renders_sha256": pin, "summary": summary, "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--renders", type=Path, required=True)
    cli.add_argument("--renders-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.renders, args.renders_sha256, args.out)
