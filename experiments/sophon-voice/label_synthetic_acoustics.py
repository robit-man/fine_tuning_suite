"""Add measured speech contours and targeted high-band attacks to synthetic take labels."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from audit_chunk_seams import pcm16
from audit_opening_breath import read_pinned, words, write_json
from audit_word_onset_texture import local_band_power, measure


def contour(pcm, data):
    frequency = data["pitch"]
    voiced = frequency > 0.0
    f0 = frequency[voiced]
    harmonicity = data["hnr"][data["hnr"] > -100.0]
    frames = pcm[: len(pcm) // 240 * 240].reshape(-1, 240)
    rms = 10 * np.log10(np.maximum(1.0e-12, np.mean(frames**2, axis=1)))
    if len(frames) < 1 or np.max(abs(pcm)) == 0.0:
        raise ValueError("Require non-silent speech")
    return {
        "duration_s": len(pcm) / 24000,
        "peak": float(np.max(abs(pcm))),
        "rms_dbfs": float(10 * np.log10(np.mean(pcm**2))),
        "rms_10ms_dbfs": rms.round(3).tolist(),
        "rms_tail_samples": len(pcm) % 240,
        "pitch_time_s": data["pitch_times"].round(6).tolist(),
        "pitch_hz": [round(float(f), 2) if f > 0 else None for f in frequency],
        "pitch_voiced_fraction": float(voiced.mean()) if len(frequency) else None,
        "median_f0_hz": float(np.median(f0)) if len(f0) else None,
        "f0_p10_to_p90_semitones": float(12 * np.log2(np.quantile(f0, 0.9) / np.quantile(f0, 0.1)))
        if len(f0)
        else None,
        "median_harmonicity_db": float(np.median(harmonicity)) if len(harmonicity) else None,
    }


def annotate(root, row):
    from audit_voiced_grain import inventory

    path = (root / row["file"]).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not row["synthetic"] or row["split"] != "train":
        raise ValueError("Expected a registered synthetic training take")
    pcm = pcm16(path, row["sha256"])
    if len(pcm) != row["samples"]:
        raise ValueError("Unexpected PCM length")
    data = contour(pcm, inventory(path, row["sha256"]))
    data["prompt_words_per_second"] = len(words(row["text"])) / data["duration_s"]
    times, high, low = local_band_power(pcm)
    observations = []
    for item in row["onset_labels"]:
        acoustic = None
        if item["aligned_by_both"]:
            start = item["ctc_start_s"]
            end = min(item["whisper_span_s"][1], len(pcm) / 24000)
            if end > start:
                acoustic = measure(pcm, start, end, times, high, low)
        observations.append({**item, "acoustic": acoustic})
    return {**row, "acoustics": data, "onset_labels": observations}


def run(source, pin, out):
    data = read_pinned(source, pin)
    rows = []
    for idx, row in enumerate(data["rows"], 1):
        rows.append(annotate(source.parent, row))
        print(f"{idx}/{len(data['rows'])} {row['id']}", flush=True)
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Empty or duplicate training takes")
    summary = {
        **data["summary"],
        "speakers": len({r["speaker"] for r in rows}),
        "families": len({r["script_family"] for r in rows}),
        "requested_styles": len({r["requested_style"] for r in rows}),
        "seconds": sum(r["samples"] for r in rows) / 24000,
        "measured_onsets": sum(o["acoustic"] is not None for r in rows for o in r["onset_labels"]),
    }
    write_json(
        out,
        {
            "scope": data["scope"],
            "labels_sha256": pin,
            "summary": summary,
            "method": "Praat autocorrelation pitch 75–500 Hz, 10 ms steps. Null pitch is unvoiced. "
            "RMS uses complete 10 ms frames. Prompt pace includes pauses. "
            "The 4–10 kHz high-band observations use approximate CTC starts and Whisper end bounds. "
            "Spectral peaks include normal consonants. Perceived emotion remains a separate label.",
            "rows": rows,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--source-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.source, args.source_sha256, args.out)
