"""Collect native opening-cue replay files and compare independently decoded words."""

import argparse
import json
from pathlib import Path
from statistics import median

from audit_opening_breath import digest, read_pinned, words, write_json


ARMS = ("stock", "breath-lead")


def captures(root, cases, arms=ARMS):
    ids = {case["id"] for case in cases}
    if not ids or len(ids) != len(cases):
        raise ValueError("native comparison cases require unique identifiers")
    result = {}
    for arm in arms:
        raw = [json.loads(line) for line in (root / f"{arm}.jsonl").read_text().splitlines()]
        if len(raw) != len(ids) or {row["case"] for row in raw} != ids or any(row["arm"] != arm for row in raw):
            raise ValueError(f"{arm} did not render every registered case")
        result[arm] = {row["case"]: row for row in raw}
    return result


def catalog(root, cases, raw):
    entries = []
    for case in cases:
        if case.get("cancel"):
            continue
        for arm in raw:
            case_id = case["id"]
            stem = f"{case_id}-{arm}"
            waveform = root / f"{stem}.wav"
            receipt = raw[arm][case_id]
            arrival = [packet["seconds"] for packet in receipt["rx"]]
            entries.append({"id": stem, "file": waveform.name, "text": case["reference"],
                            "waveform_sha256": digest(waveform), "samples": receipt["samples"],
                            "max_arrival_gap_ms": 1000 * max((b - a for a, b in zip(arrival, arrival[1:])), default=0)})
    return {"cases": entries}


def comparison(cases, raw, frozen, recognition):
    decoded = {row["id"]: row for row in recognition["rows"]}
    if len(decoded) != len(frozen["cases"]) or any(
        decoded[row["id"]]["input_sha256"] != row["waveform_sha256"] for row in frozen["cases"]
    ):
        raise ValueError("independent recognition differs from the frozen PCM")
    rows = []
    for case in cases:
        case_id, role = case["id"], case["role"]
        target = words(case["reference"])
        row = {"id": case_id, "role": role, "reference": case["reference"], "arms": {}}
        for arm in raw:
            trace = raw[arm][case_id]
            score = {"pcm_samples": trace["samples"], "first_pcm_s": trace["first_pcm"]}
            if case.get("cancel"):
                score.update(cancel_sent=trace["cancel_sent"], samples_after_cancel=trace["samples_after_cancel"])
            else:
                lex = decoded[f"{case_id}-{arm}"]
                hypothesis = words(lex["transcript"])
                score.update(transcript=lex["transcript"], waveform_sha256=lex["input_sha256"],
                             exact_words=hypothesis == target, first_word_exact=hypothesis[:1] == target[:1],
                             word_error_rate=lex["word_error_rate"])
            row["arms"][arm] = score
        rows.append(row)
    by_role = {}
    for role in sorted({case["role"] for case in cases} - {"cancel"}):
        cohort = [row for row in rows if row["role"] == role]
        by_role[role] = {arm: {"cases": len(cohort),
                               "exact_words": sum(row["arms"][arm]["exact_words"] for row in cohort),
                               "first_words_exact": sum(row["arms"][arm]["first_word_exact"] for row in cohort),
                               "median_first_pcm_s": median(row["arms"][arm]["first_pcm_s"] for row in cohort)}
                         for arm in raw}
    return {"scope": "Matched original Talker WebSocket runs with independent word recognition. Timings end at client PCM.",
            "cohorts": by_role, "cancel_pass": all(arm["cancel_sent"] is not None and arm["samples_after_cancel"] == 0
                                                for row in rows if row["role"] == "cancel" for arm in row["arms"].values()),
            "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--panel-sha256", required=True)
    parser.add_argument("--candidate-arm", choices=("breath-lead", "breath-local"), default="breath-lead")
    parser.add_argument("--recognition", type=Path)
    parser.add_argument("--recognition-sha256")
    args = parser.parse_args()
    cases = read_pinned(args.capture / "panel.json", args.panel_sha256)["cases"]
    raw = captures(args.capture, cases, ("stock", args.candidate_arm))
    frozen = catalog(args.capture, cases, raw)
    path = args.capture / "recognition-catalog.json"
    if args.recognition:
        recognition = read_pinned(args.recognition, args.recognition_sha256)
        if json.loads(path.read_bytes()) != frozen or recognition["catalog_sha256"] != digest(path):
            raise ValueError("native WAVs changed after recognition input was sealed")
        write_json(args.capture / "comparison.json", {"panel_sha256": args.panel_sha256,
                                                       "recognition_sha256": args.recognition_sha256,
                                                       **comparison(cases, raw, frozen, recognition)})
    else:
        write_json(path, frozen)
