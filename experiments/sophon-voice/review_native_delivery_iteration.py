"""Attribute fixed-panel word edits and compare native delivery development results."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re

from audit_opening_breath import read_pinned, write_json
from inspect_talker_lexical_edits import min_edits


def by_case(report):
    rows = {(row["style"], row["case"]): row for row in report["rows"]}
    if len(rows) != len(report["rows"]) or len(rows) != report["overall"]["cases"]:
        raise ValueError("development report has duplicate or missing paired cases")
    return rows


def explain(row):
    reference = re.findall(r"\w+", row["reference"].casefold())
    spoken = re.findall(r"\w+", row["transcript"].casefold())
    details = min_edits(reference, spoken)
    if len(details) != row["word_edits"] or len(reference) != row["reference_words"]:
        raise ValueError("edit attribution does not reproduce the frozen recognition score")
    return Counter(f"{item['region']}_{item['edit']}" for item in details)


def compare(old, new):
    if any(new[key] != old[key] for key in ("registration_sha256", "stock_score_sha256", "feature_names")):
        raise ValueError("the reports must share the same registered panel, original Talker score and feature definition")
    prior, replay = by_case(old), by_case(new)
    if set(prior) != set(replay):
        raise ValueError("candidate comparisons omitted or added registered cases")
    summary, details = {}, []
    for case, row in replay.items():
        earlier = prior[case]
        baseline, before, after = earlier["lexical"]["stock"], earlier["lexical"]["100"], row["lexical"]["100"]
        if baseline != row["lexical"]["stock"] or any(candidate["reference"] != baseline["reference"]
                                                        for candidate in (before, after)):
            raise ValueError("candidate words need a common pinned reference and stock waveform")
        group = summary.setdefault(case[0], {"stock": Counter(), "prior": Counter(), "new": Counter()})
        edits = {key: explain(value) for key, value in (("stock", baseline), ("prior", before), ("new", after))}
        for key, counts in edits.items():
            group[key].update(counts)
        details.append({"style": case[0], "case": case[1], "edits": edits})
    overall = {arm: sum((style[arm] for style in summary.values()), Counter()) for arm in ("stock", "prior", "new")}
    current = new["overall"]
    return {"scope": "Fixed-panel development comparison of word edits and acoustic strength ordering",
            "registration_sha256": new["registration_sha256"], "stock_score_sha256": new["stock_score_sha256"],
            "edit_attribution": {"overall": overall, "by_style": summary, "rows": details},
            "word_error_difference_upper_pp": current["word_error_delta_ci95_pp"][1],
            "within_word_error_allowance": current["word_error_delta_ci95_pp"][1] <= 1.0,
            "acoustic_ordered_steps": current["adjacent_levels_ordered"], "acoustic_steps": current["adjacent_levels_total"],
            "acoustic_ordering_at_least_75_percent": (current["adjacent_levels_total"] > 0
                and current["adjacent_levels_ordered"] * 4 >= current["adjacent_levels_total"] * 3)}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("old", "new"):
        cli.add_argument(f"--{name}", required=True, type=Path)
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    original = read_pinned(args.old, args.old_sha256)
    candidate = read_pinned(args.new, args.new_sha256)
    write_json(args.out, {**compare(original, candidate), "old_sha256": args.old_sha256, "new_sha256": args.new_sha256})
