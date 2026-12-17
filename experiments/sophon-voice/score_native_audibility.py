"""Score absolute native speech intelligibility and original-level PCM integrity.

The two independent word clocks measure transcription and timing. Waveform
measurements support artifact diagnosis; naturalness remains a separate gate.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import numpy as np
from scipy.signal import resample_poly

from audit_chunk_seams import envelope, pcm16
from audit_opening_breath import digest, words, write_json
from compare_native_expression import read_clocks, verified_word_clocks, word_catalog
from score_e2_packet_lookahead import packet_modulation

RATE = 24000


def level_db(audio):
    if not len(audio):
        return None
    return float(20.0 * np.log10(max(np.sqrt(np.mean(np.square(audio))), 1e-8)))


def measures(audio, anchors, reference):
    """Use the measured word clock, including unavailable terminal anchors."""
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Audibility measurement requires a nonempty finite native waveform")
    true_peak = float(np.abs(resample_poly(audio, 4, 1)).max())
    word_levels = {}
    for index, anchor in anchors.items():
        left = max(0, round(anchor["start_s"] * RATE))
        right = min(len(audio), round(anchor["end_s"] * RATE))
        if right > left:
            word_levels[index] = level_db(audio[left:right])
    last = len(reference) - 1
    final_level = word_levels.get(last)
    preceding = [level for index, level in word_levels.items() if index < last]
    final_anchor = anchors.get(last)
    return {
        "samples": len(audio),
        "peak_dbfs": float(20.0 * np.log10(max(float(np.abs(audio).max()), 1e-8))),
        "oversampled_peak_dbfs": float(20.0 * np.log10(max(true_peak, 1e-8))),
        "full_scale_samples": int(np.sum((audio >= 32767.0 / 32768.) | (audio <= -1.))),
        "rms_dbfs": level_db(audio),
        "packet_modulation_db": packet_modulation(envelope(audio, (25, 110))[240::480], 0., len(audio) / RATE),
        "final_word_supported": final_anchor is not None,
        "final_word_level_dbfs": final_level,
        "final_word_relative_db": final_level - median(preceding) if final_level is not None and preceding else None,
        "after_final_word_s": len(audio) / RATE - final_anchor["end_s"] if final_anchor else None,
    }


def evaluate(root):
    catalog = word_catalog(root)
    ctc, whisper = read_clocks(root, catalog)
    evidence = verified_word_clocks(root, catalog)
    result = []
    for name, take in catalog.items():
        reference = words(take["text"])
        if not reference:
            raise ValueError(f"Missing spoken reference for {name}")
        edits, anchors, _ = evidence[name]
        audio = pcm16(root / take["file"], take["waveform_sha256"])
        if len(audio) != take["samples"]:
            raise ValueError(f"PCM duration changed for {name}")
        result.append({
            "id": name,
            "sha256": take["waveform_sha256"],
            "text": take["text"],
            "ctc": ctc[name]["decoded"],
            "whisper": whisper[name]["transcript"],
            "word_edits": list(edits),
            "both_transcripts_exact": not any(edits),
            "expected_word_count": len(reference),
            "timed_words": len(anchors),
            "final_expected_word": reference[-1],
            **measures(audio, anchors, reference),
        })
    return {
        "scope": "Independent absolute CTC and Whisper transcription, word overlap, original-level PCM peak and packet diagnostics. No inference of human naturalness or physical speaker intelligibility.",
        "clock_evidence_sha256": digest(root / "clock-evidence.sha256"),
        "rows": result,
        "summary": {
            "recordings": len(result),
            "both_transcripts_exact": sum(row["both_transcripts_exact"] for row in result),
            "final_word_supported": sum(row["final_word_supported"] for row in result),
            "total_ctc_edits": sum(row["word_edits"][0] for row in result),
            "total_whisper_edits": sum(row["word_edits"][1] for row in result),
            "full_scale_recordings": sum(row["full_scale_samples"] > 0 for row in result),
            "oversampled_peak_above_full_scale": sum(row["oversampled_peak_dbfs"] > 0 for row in result),
        },
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--clock", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, evaluate(args.clock))
