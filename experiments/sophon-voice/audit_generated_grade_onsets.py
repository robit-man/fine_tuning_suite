"""Measure transfer of word-start protection on the original fitting transcripts."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from admit_whisper_word_pairs import supported_words
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_word_onset_texture import local_band_power, measure
from classify_grade_training_replay import CLOCK_FIELDS, timeline_delta
from compare_native_expression import read_clocks
from score_native_grade_response import blocks, registration
from training_suite.evals.transcription import word_error_counts


MEASUREMENTS = ("pcm_step", "step_to_local_p99", "high_band_delta_db")
SOURCE_FIELDS = ("audit_sha256", "voice_sha256", "upstream_commit", "weight_storage", "seed",
                 "waveform_seed", "independent_render_phase", "punctuation_fit_sha256", "punctuation_strength",
                 "reference_conditions_sha256")


def load_run(root, parent, want):
    plan_pin = (root / "plan.sha256").read_text().strip()
    plan, cases, arms = registration(SimpleNamespace(root=root, parent=parent, split="train", plan_sha256=plan_pin))
    audio = root / "capture-train"
    source = read_pinned(audio / "source.json", digest(audio / "source.json"))
    native = read_pinned(audio / "summary.json", digest(audio / "summary.json"))
    takes = {row["id"]: row for row in native["rows"]}
    expected = {f"{case['id']}-{arm}" for case in cases for arm in arms}
    if (source["response_plan_sha256"] != plan_pin or source["response_split"] != "train"
            or not set(want).issubset(arms) or takes.keys() != expected
            or not native["planned"] == native["completed"] == native["replay_exact"] == len(expected)
            or len(takes) != len(native["rows"])):
        raise ValueError("Expected a sealed, exact training-only waveform inventory")
    observed = {}
    for index, group in enumerate(blocks(cases)):
        ids = (f"{case['id']}-{arm}" for case in group for arm in arms)
        ctc, whisper = read_clocks(root / f"clock-train/block-{index:02d}", {key: takes[key] for key in ids})
        for case in group:
            for arm in want:
                key = f"{case['id']}-{arm}"
                observed[case["id"], arm] = take_measures(case["text"], audio, takes[key], ctc[key], whisper[key])
    return plan, cases, source, observed


def take_measures(text, directory, native, ctc, whisper):
    pin = native["waveform_sha256"]
    if (native["tagged_text"] != text or not native["native_replay_exact"]
            or pin != native["replay_sha256"] or not pin == ctc["hash"] == whisper["input_sha256"]):
        raise ValueError("Both word clocks and the replay must name the original waveform")
    audio = pcm16(directory / f"{native['id']}.wav", pin)
    if len(audio) != native["replay_samples"]:
        raise ValueError("Native waveform length changed")
    bands = local_band_power(audio)
    onsets = {}
    for index, span in supported_words(text, ctc, whisper).items():
        start, end = span["ctc"]["start_s"], span["ctc"]["end_s"]
        metrics = measure(audio, start, end, *bands) if min(start + .075, end) - max(0., start - .03) >= .010 else None
        if metrics is not None:
            onsets[index] = {**metrics, "whisper_onset_s": span["whisper"][0]}
    edits = [word_error_counts(text, transcript)[0] for transcript in (ctc["decoded"], whisper["transcript"])]
    return {"native": native, "onsets": onsets, "edits": edits}


def stock_bound_excess(peak, stock):
    return max(0., peak - max(1.15 * stock, .015)) / max(stock, .03)


def compare_take(case, stock, guard, updated):
    old, new = guard["native"], updated["native"]
    timeline = timeline_delta(new, old)
    clock_changes = [field for field in CLOCK_FIELDS if new[field] != old[field]]
    lexical = words(case["text"])
    shared = sorted(stock["onsets"].keys() & guard["onsets"].keys() & updated["onsets"].keys())
    windows = []
    for index in shared:
        a, b, c = (take["onsets"][index] for take in (stock, guard, updated))
        windows.append({"word_index": index, "word": lexical[index], "stock": a, "guard": b, "candidate": c,
                        "guard_bound_excess": stock_bound_excess(b["pcm_step"], a["pcm_step"]),
                        "candidate_bound_excess": stock_bound_excess(c["pcm_step"], a["pcm_step"])})
    return {"id": case["id"], "style": case["style"], "registered_words": len(lexical), "clock_changes": clock_changes,
            "native_timeline": timeline, "stock_word_edits": stock["edits"], "guard_word_edits": guard["edits"],
            "candidate_word_edits": updated["edits"], "guard_waveform_sha256": old["waveform_sha256"],
            "candidate_waveform_sha256": new["waveform_sha256"],
            "separately_supported_words": [len(take["onsets"]) for take in (stock, guard, updated)], "windows": windows}


def summarize(rows):
    windows = [word for row in rows for word in row["windows"]]
    peaks = {}
    for field in MEASUREMENTS:
        matched = [(word["guard"][field], word["candidate"][field]) for word in windows
                   if word["guard"][field] is not None and word["candidate"][field] is not None]
        if matched:
            values = np.asarray(matched)
            peaks[field] = {"paired": len(matched), "p95": np.quantile(values, .95, axis=0).tolist(),
                            "median_paired_change": float(np.median(values[:, 1] - values[:, 0]))}
    timing = {}
    if windows:
        for field in ("onset_s", "whisper_onset_s"):
            moves = [abs(word["candidate"][field] - word["guard"][field]) * 1000 for word in windows]
            timing[field] = {"median_ms": float(np.median(moves)), "p95_ms": float(np.quantile(moves, .95))}
    checks = [(guard, new) for row in rows for guard, new in
              zip(row["guard_word_edits"], row["candidate_word_edits"], strict=True)]
    edits = {arm: [sum(row[f"{arm}_word_edits"][clock] for row in rows) for clock in range(2)]
             for arm in ("guard", "candidate")}
    return {"scripts": len(rows), "registered_words": sum(row["registered_words"] for row in rows),
            "shared_words": len(windows), "word_edits_by_ctc_and_whisper": edits,
            "improved_word_checks": sum(new < guard for guard, new in checks),
            "worsened_word_checks": sum(new > guard for guard, new in checks), "peaks": peaks, "word_start_movement": timing,
            "absolute_step_above_stock_bound": [sum(word[field] > 0 for word in windows) for field in
                                                ("guard_bound_excess", "candidate_bound_excess")]}


def run(root, previous, parent, output):
    guard_plan, old_cases, old_source, guard = load_run(previous, parent, ("stock", "reference-high"))
    candidate_plan, cases, source, updated = load_run(root, parent, ("current-high",))
    if (cases != old_cases or candidate_plan["reference"] != guard_plan["reference"]
            or any(source[field] != old_source[field] for field in SOURCE_FIELDS)):
        raise ValueError("The generated comparison requires the exact guarded source and matching synthesis settings")
    rows = [compare_take(case, guard[case["id"], "stock"], guard[case["id"], "reference-high"],
                         updated[case["id"], "current-high"]) for case in cases]
    write_json(output, {
        "scope": "Fitting scripts only. Pre-speaker PCM transients measure acoustic peaks and require listening for artifact labels.",
        "source_sha256": digest(Path(__file__)),
        "guard_capture_sha256": digest(previous / "capture-train/summary.json"),
        "candidate_capture_sha256": digest(root / "capture-train/summary.json"),
        "guard_clock_sha256": digest(previous / "clock-evidence.sha256"),
        "candidate_clock_sha256": digest(root / "clock-evidence.sha256"),
        "all": summarize(rows), "same_native_schedule": summarize([row for row in rows if not row["clock_changes"]]),
        "changed_native_schedule": summarize([row for row in rows if row["clock_changes"]]),
        "by_style": {style: summarize([row for row in rows if row["style"] == style])
                     for style in sorted({row["style"] for row in rows})}, "rows": rows,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("root", "previous", "parent", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.previous, args.parent, args.out)
