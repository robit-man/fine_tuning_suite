"""Verify source audio copied outside the voiced ranges, and keep duration shortfalls visible."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from fit_emitted_pause_boundary import RATE, read_pcm
from render_cadence_voiced_interiors import GRADED


def verify_copy(source, output, edits):
    original_end = output_end = altered = 0
    for edit in edits:
        left, right = edit["source"]
        begin, end = edit["output"]
        if (not original_end <= left < right <= len(source) or not output_end <= begin < end <= len(output)
                or end - begin <= right - left or not np.array_equal(source[original_end:left], output[output_end:begin])):
            raise ValueError("Original PCM changed outside an admitted voiced region, or the edit geometry changed")
        altered += right - left
        original_end, output_end = right, end
    if not np.array_equal(source[original_end:], output[output_end:]):
        raise ValueError("Original trailing samples changed")
    return len(source) - altered


def audit(args):
    replay = read_pinned(args.replay, args.replay_sha256)
    parent = read_pinned(args.parent, replay["reference_render_sha256"])
    source = {row["id"]: row for row in parent["rows"]}
    if (len(source) != parent["cases"] or len(replay["rows"]) != replay["cases"]
            or {row["id"] for row in replay["rows"]} != source.keys() or len(source) != replay["cases"]
            or parent["voice_sha256"] != replay["voice_sha256"]):
        raise ValueError("The retiming replay must use every registered case in the original voice")
    rows = []
    for case in replay["rows"]:
        previous = source[case["id"]]
        stock = case["arms"]["stock"]
        if any(case[field] != previous[field] for field in ("actor", "script_sha256", "text", "language")):
            raise ValueError("A retiming comparison changed its original case metadata")
        filename = args.replay.parent / stock["file"]
        if (digest(filename) != previous["arms"]["stock"]["sha256"] or digest(filename) != stock["sha256"]
                or digest(args.replay.parent / case["arms"]["zero"]["file"]) != stock["sha256"]):
            raise ValueError("Zero strength must reproduce the original PCM")
        pcm = read_pcm(filename)
        comparison = {}
        for strength in GRADED:
            take = case["arms"][strength]
            filename = args.replay.parent / take["file"]
            if digest(filename) != take["sha256"]:
                raise ValueError("The trial waveform changed after rendering")
            altered = read_pcm(filename)
            requested = previous["arms"][strength]["samples"] - len(pcm)
            shortfall = previous["arms"][strength]["samples"] - len(altered)
            if (take["samples"] != len(altered) or take["requested_extra_samples"] != requested
                    or take["missing_extra_samples"] != shortfall or not 0 <= shortfall <= requested):
                raise ValueError("Keep the original graded duration and every missed sample in the receipt")
            comparison[strength] = {"preserved_source_samples": verify_copy(pcm, altered, take["edit_map"]),
                                    "source_samples": len(pcm), "requested_samples": requested,
                                    "shortfall_samples": shortfall, "voiced_edits": len(take["edit_map"])}
        rows.append({"id": case["id"], "strengths": comparison})
    summary = {}
    for strength in GRADED:
        group = [row["strengths"][strength] for row in rows]
        summary[strength] = {"cases": len(group), "exact_duration_cases": sum(not row["shortfall_samples"] for row in group),
                             "no_edit_cases": sum(not row["voiced_edits"] for row in group),
                             "requested_extra_seconds": sum(row["requested_samples"] for row in group) / RATE,
                             "shortfall_seconds": sum(row["shortfall_samples"] for row in group) / RATE,
                             "preserved_source_fraction": sum(row["preserved_source_samples"] for row in group)
                             / sum(row["source_samples"] for row in group)}
    write_json(args.out, {"replay_sha256": args.replay_sha256, "reference_sha256": replay["reference_render_sha256"],
                          "exact_outside_edit_map": True, "summary": summary, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("replay", "parent", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--replay-sha256", required=True)
    audit(parser.parse_args())
