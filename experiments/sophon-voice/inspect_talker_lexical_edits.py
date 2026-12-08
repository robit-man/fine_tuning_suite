"""Locate the word edits already counted by a pinned native Talker score."""

import argparse
from collections import Counter
from pathlib import Path
import re

from audit_opening_breath import read_pinned, write_json


def min_edits(reference, hypothesis):
    """Return a minimum-cost edit path with stable preference for matching words."""
    table = [list(range(len(hypothesis) + 1))]
    for i, expected in enumerate(reference, 1):
        row = [i]
        for j, spoken in enumerate(hypothesis, 1):
            row.append(min(row[-1] + 1, table[-1][j] + 1, table[-1][j - 1] + (expected != spoken)))
        table.append(row)

    changes = []
    i, j = len(reference), len(hypothesis)
    while i or j:
        if i and j and reference[i - 1] == hypothesis[j - 1]:
            i, j = i - 1, j - 1
            continue
        cost = table[i][j] - 1
        if j and table[i][j - 1] == cost:
            kind, position, expected, spoken = "insert", i, None, hypothesis[j - 1]
            j -= 1
        elif i and table[i - 1][j] == cost:
            kind, position, expected, spoken = "delete", i - 1, reference[i - 1], None
            i -= 1
        else:
            kind, position, expected, spoken = "substitute", i - 1, reference[i - 1], hypothesis[j - 1]
            i, j = i - 1, j - 1
        region = "tail" if position == len(reference) else "opening" if position == 0 else "body"
        changes.append({"region": region, "edit": kind, "reference_index": position,
                        "reference": expected, "transcript": spoken})
    return list(reversed(changes))


def diagnose(score, cohorts):
    if cohorts["panel_sha256"] != score["panel_sha256"]:
        raise ValueError("paired lexical score and cohorts use different waveform panels")
    labels = cohorts["arms"]
    by_id = {row["id"]: row for row in score["rows"]}
    if len(by_id) != len(score["rows"]):
        raise ValueError("duplicate waveform scores")
    report = {}
    for name in ("development_lexical_ids", "fixed_word_playback_ids"):
        totals = {arm: Counter() for arm in labels}
        rows = []
        for case in cohorts[name]:
            row = by_id[case]
            reference = re.findall(r"\w+", row["reference"].casefold())
            if not reference or len(reference) != row["reference_words"]:
                raise ValueError(f"reference word count differs from the registered score for {case}")
            views = {}
            for arm in labels:
                observation = row["arms"][arm]
                spoken = re.findall(r"\w+", observation["transcript"].casefold())
                changes = min_edits(reference, spoken)
                if len(changes) != observation["word_edits"]:
                    raise ValueError(f"edit attribution does not reproduce the original score for {case}/{arm}")
                totals[arm].update(change["region"] + "_" + change["edit"] for change in changes)
                views[arm] = {"words": observation["transcript"], "changes": changes}
            rows.append({"id": case, "reference": row["reference"], "arms": views})
        report[name] = {"cases": len(rows), "word_edits": totals, "rows": rows}
    if sum(group["cases"] for group in report.values()) != len(by_id):
        raise ValueError("missing scored waveform family")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("score", "cohorts"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    waves = read_pinned(args.score, args.score_sha256)
    cohorts = read_pinned(args.cohorts, args.cohorts_sha256)
    write_json(args.out, {"scope": "Diagnostic alignment of recognized words. Counts reproduce the unmodified WER score.",
                          "score_sha256": args.score_sha256, "cohorts_sha256": args.cohorts_sha256,
                          "cohorts": diagnose(waves, cohorts)})
