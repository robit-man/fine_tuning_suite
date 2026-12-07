"""Measure paired opening words and lexical retention in independent Talker transcripts."""

import argparse
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import median

import numpy as np

from audit_opening_breath import read_pinned, words, write_json


def score_cohort(rows, labels, cluster):
    reference_words = sum(row["reference_words"] for row in rows)
    results = {label: {"word_edits": 0, "first_word_matches": 0, "exact_transcripts": 0, "seconds_after_last_word": []}
               for label in labels}
    receipt = []
    for row in rows:
        reference = words(row["reference"])
        if not reference:
            raise ValueError(f"empty lexical reference: {row['id']}")
        case = {"id": row["id"], "first_word": reference[0], "cluster": cluster[row["id"]], "arms": {}}
        for label in labels:
            source = row["arms"][label]
            hypothesis = words(source["transcript"])
            first_word = hypothesis[0] if hypothesis else None
            cut = source.get("words", [])
            tail = None
            if source["word_edits"] == 0 and cut and 0 < cut[-1]["end_s"] <= source["audio_seconds"]:
                tail = source["audio_seconds"] - cut[-1]["end_s"]
                results[label]["seconds_after_last_word"].append(tail)
            case["arms"][label] = {"first_word": first_word, "first_word_matches": first_word == reference[0],
                                   "word_edits": source["word_edits"], "seconds_after_last_word": tail,
                                   "waveform_sha256": source["waveform_sha256"]}
            arm = results[label]
            arm["word_edits"] += source["word_edits"]
            arm["first_word_matches"] += first_word == reference[0]
            arm["exact_transcripts"] += source["word_edits"] == 0
        receipt.append(case)
    for arm in results.values():
        tail = arm.pop("seconds_after_last_word")
        arm.update(utterances=len(rows), reference_words=reference_words,
                   median_seconds_after_last_word=median(tail) if tail else None, timed_exact_cases=len(tail))
    return results, receipt


def paired_intervals(rows, labels, cluster, samples):
    groups = defaultdict(list)
    for row in rows:
        groups[cluster[row["id"]]].append(row)
    order = sorted(groups)
    if len(order) < 2:
        return {label: None for label in labels[1:]}
    estimates = {label: [] for label in labels[1:]}
    rng = Random(20261208)
    for _ in range(samples):
        selection = [row for name in rng.choices(order, k=len(order)) for row in groups[name]]
        word_count = sum(row["reference_words"] for row in selection)
        for label in labels[1:]:
            edits = sum(row["arms"][label]["word_edits"] - row["arms"][labels[0]]["word_edits"] for row in selection)
            estimates[label].append(100 * edits / word_count)
    return {label: np.quantile(values, [.025, .975]).tolist() for label, values in estimates.items()}


def run(args):
    source = read_pinned(args.score, args.score_sha256)
    cohorts = read_pinned(args.cohorts, args.cohorts_sha256)
    if cohorts["panel_sha256"] != source["panel_sha256"]:
        raise ValueError("scored waveforms and lexical cohorts come from different panels")
    labels = cohorts["arms"]
    rows = {row["id"]: row for row in source["rows"]}
    names = ("development_lexical_ids", "fixed_word_playback_ids")
    if (not labels or labels[0] != "stock" or len(set(labels)) != len(labels)
            or len(rows) != len(source["rows"]) or any(set(row["arms"]) != set(labels) for row in rows.values())
            or set(rows) != {case for name in names for case in cohorts[name]}
            or sum(len(cohorts[name]) for name in names) != len(rows)):
        raise ValueError("every registered waveform must have an independent score in all arms")
    cluster = {identifier: item["speaker"] for identifier, item in cohorts["speaker_sources"].items()}
    cluster.update({entry["id"]: family for family, entries in cohorts["delivery_controls"].items() for entry in entries})
    if set(cluster) != set(rows):
        raise ValueError("confidence intervals require a source speaker or fixed-word family for every case")
    scored = {}
    groups = {name: [rows[case] for case in cohorts[name]] for name in names}
    groups["one_word_replies"] = [row for row in rows.values() if len(words(row["reference"])) == 1]
    for name, group in groups.items():
        arms, receipt = score_cohort(group, labels, cluster)
        intervals = paired_intervals(group, labels, cluster, args.bootstrap)
        scored[name] = {"arms": arms, "word_error_delta_vs_stock_pp_interval_95": intervals, "rows": receipt}
        peers = ("duration-anchored", "word-anchored")
        if set(peers) <= set(labels):
            scored[name]["word_error_delta_vs_duration_pp_interval_95"] = paired_intervals(
                group, peers, cluster, args.bootstrap)["word-anchored"]
    write_json(args.out, {"scope": "Independent ASR estimates on free native Talker output; cue and naturalness judgments stay blinded",
                          "score_sha256": args.score_sha256, "cohorts_sha256": args.cohorts_sha256,
                          "bootstrap_trials": args.bootstrap, "cohorts": scored})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("score", "cohorts"):
        parser.add_argument(f"--{name}", required=True, type=Path)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bootstrap", default=2000, type=int)
    args = parser.parse_args()
    if not 1 <= args.bootstrap <= 10000:
        parser.error("expected between 1 and 10,000 paired bootstrap trials")
    run(args)
