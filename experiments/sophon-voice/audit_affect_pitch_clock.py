"""Measure matched pitch on shared sample positions in the fixed-clock Talker replay."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from math import log
import os
from pathlib import Path
from statistics import mean, median

import numpy as np

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, write_json
from score_affect_composed_pitch import panel
from score_affect_pitch_range import BASELINE, CANDIDATE, PITCH_HOP, RATE, track


def compare_pitch(guard, candidate, words):
    reference, reference_voiced = guard
    output, output_voiced = candidate
    if reference.shape != output.shape:
        raise ValueError("Use the identical sample clock when comparing pitch")
    times = np.arange(len(reference)) * PITCH_HOP / RATE
    spoken = np.zeros(len(times), dtype=bool)
    for start, end in words:
        spoken |= (times >= start) & (times < end)
    shared = spoken & reference_voiced & output_voiced
    # Exclude locally unstable F0 observations only in the separate sustained-voicing comparison.
    changes = (np.abs(np.diff(reference)) <= 1.) & (np.abs(np.diff(output)) <= 1.)
    steady = shared & np.r_[False, shared[:-1]] & np.r_[shared[1:], False] & np.r_[False, changes] & np.r_[changes, False]

    def result(mask):
        values = mask.sum()
        before, after = np.column_stack((reference[mask], output[mask])).T
        summary = {"frames": int(values), "log_range_ratio": None, "range_slope": None, "median_shift_st": None}
        if values < 6:
            return summary
        lower_band, upper_band = np.quantile(np.stack((before, after)), (.10, .90), axis=-1)
        original_range, new_range = upper_band - lower_band
        delta = after - before
        lower, upper = np.quantile(before, (.2, .8))
        if original_range >= .5 and new_range >= .5:
            summary["log_range_ratio"] = log(new_range / original_range)
        if upper - lower >= .5:
            low, high = before <= lower, before >= upper
            input_separation = np.median(before[high]) - np.median(before[low])
            summary["range_slope"] = float((np.median(delta[high]) - np.median(delta[low])) / input_separation)
        summary["median_shift_st"] = float(np.median(delta))
        return summary

    return {"word_frames": int(spoken.sum()), "reference_voiced_frames": int((spoken & reference_voiced).sum()),
            "candidate_voiced_frames": int((spoken & output_voiced).sum()), "shared": result(shared), "steady": result(steady)}


def audit(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not 1 <= args.workers <= 4:
        raise ValueError("Use bounded CPU scope for the independent pitch diagnostic")
    plan, _ = panel(args)
    catalog_path = args.root / "whisper-catalog.json"
    catalog_pin = digest(catalog_path)
    catalog = read_pinned(catalog_path, catalog_pin)
    ctc_catalog = args.root / "ctc-input.json"
    ctc_catalog_pin = digest(ctc_catalog)
    read_pinned(ctc_catalog, ctc_catalog_pin)
    ctc = read_pinned(args.root / "ctc/summary.json", args.ctc_sha256)
    whisper = read_pinned(args.root / "whisper.json", args.whisper_sha256)
    decision = read_pinned(args.root / "pitch-range-decision.json", args.decision_sha256)
    if (catalog["search_sha256"] != args.search_sha256 or catalog["render_sha256"] != args.render_sha256
            or decision["search_sha256"] != args.search_sha256 or decision["render_sha256"] != args.render_sha256
            or whisper["catalog_sha256"] != catalog_pin or ctc["input_sha256"] != ctc_catalog_pin
            or whisper["device"] != "cpu" or ctc["device"] != "cpu" or whisper["temperature_fallback"]):
        raise ValueError("Use the sealed fixed-clock comparison and its original two word receipts")
    clips = {row["id"]: row for row in catalog["cases"]}
    alignment = {row["parent"]: row for row in ctc["rows"]}
    recognition = {row["id"]: row for row in whisper["rows"]}
    if (alignment.keys() != clips.keys() or recognition.keys() != clips.keys()
            or len(alignment) != len(ctc["rows"]) or len(recognition) != len(whisper["rows"])
            or any(alignment[key]["hash"] != clip["waveform_sha256"] or recognition[key]["input_sha256"] != clip["waveform_sha256"]
                   for key, clip in clips.items())):
        raise ValueError("Each recognition row must refer to the exact replay waveform")
    required = sorted(key for key, clip in clips.items() if clip["arm"] in {BASELINE, CANDIDATE})
    anchors = {key: supported_words(clips[key]["text"], alignment[key], recognition[key]) for key in required}
    tracks = {}
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for count, (key, pitch, voiced) in enumerate(workers.map(track, ((args.root, clips[key]) for key in required)), 1):
            tracks[key] = pitch, voiced
            print(f"Shared-clock pitch tracks {count}/{len(required)} {key}", flush=True)
    strengths = [str(grade) for grade in plan["strengths"]]
    rows = []
    for case in plan["cases"]:
        results = {}
        for grade in strengths:
            first, second = (case["arms"][arm][grade] for arm in (BASELINE, CANDIDATE))
            common = anchors[first].keys() & anchors[second].keys()
            windows = [(max(anchors[key][i]["start_s"] for key in (first, second)),
                        min(anchors[key][i]["end_s"] for key in (first, second))) for i in sorted(common)]
            windows = [(start, end) for start, end in windows if end > start]
            results[grade] = {"matched_words": len(windows), **compare_pitch(tracks[first], tracks[second], windows)}
        rows.append({"id": case["id"], "style": case["style"], "grades": results})

    summary = {}
    for style, target in plan["pitch_targets"].items():
        cases = [row for row in rows if row["style"] == style]
        summaries = {}
        for support in ("shared", "steady"):
            complete = [row for row in cases if all(row["grades"][grade][support]["log_range_ratio"] is not None for grade in strengths)]
            changes = [[0., *(case["grades"][grade][support]["log_range_ratio"] for grade in strengths)] for case in complete]
            unit = strengths.index("100") + 1
            grades = {}
            for grade in strengths:
                observations = [row["grades"][grade][support] for row in cases]
                center = {}
                for key in ("log_range_ratio", "median_shift_st", "range_slope"):
                    samples = [row[key] for row in observations if row[key] is not None]
                    center[key] = {"median": median(samples) if samples else None, "measured_cases": len(samples)}
                grades[grade] = {"frames": sum(row["frames"] for row in observations), **center}
            summaries[support] = {"complete_cases": len(complete), "cases": len(cases), "by_grade": grades,
                                  "ordered_steps": sum((right - left) * target > 0 for row in changes
                                                       for left, right in zip(row, row[1:])),
                                  "planned_steps": len(cases) * len(strengths),
                                  "unit_target_error": mean(abs(row[unit] - target) for row in changes) if changes else None}
        summary[style] = {"reference_target": target, **summaries}
    write_json(args.out, {"scope": "Diagnostic comparison on the original shared sample clock",
                          "source_score_sha256": args.decision_sha256, "render_sha256": args.render_sha256,
                          "word_clock_sha256": {"ctc": args.ctc_sha256, "whisper": args.whisper_sha256},
                          "summary": summary, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    for name in ("search", "render", "ctc", "whisper", "decision"):
        parser.add_argument(f"--{name}-sha256", required=True)
    audit(parser.parse_args())
