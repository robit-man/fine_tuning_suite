"""Replay a selection decision that can only see user-provided examples."""

import argparse
from collections import Counter
import json
import multiprocessing
from pathlib import Path

from evalplus.data import get_human_eval_plus, get_mbpp_plus
from evalplus.sanitize import sanitize

from feedback_bench import observe


def prefer_revision(original, changed):
    """Keep the draft unless a replacement fixes a demonstrated failure."""
    return (len(original) == len(changed)
            and any(not before and after for before, after in zip(original, changed))
            and all(not before or after for before, after in zip(original, changed)))


def choose(entry, observations, candidate):
    if not observations or candidate["error"] or not candidate["content"]:
        return False
    if all(row["passes"] for row in observations):
        return False
    expressions = [row["expression"] for row in observations]
    revised = observe(sanitize(candidate["content"], entrypoint=entry), expressions)
    return prefer_revision([row["passes"] for row in observations], [row["passes"] for row in revised])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    multiprocessing.set_start_method("fork")
    with args.source.open() as source:
        manifest = json.loads(source.readline())["manifest"]
        rows = [json.loads(line) for line in source]
    if [row["id"] for row in rows] != manifest["tasks"]:
        raise ValueError("visible selection requires the complete matched cohort")
    datasets = {"humaneval": get_human_eval_plus(), "mbpp": get_mbpp_plus()}
    choices = [
        {arm: choose(datasets[row["suite"]][row["id"]]["entry_point"], row["visible"],
                     row["scores"][arm])
         for arm in ("revision", "observed")}
        for row in rows
    ]

    # The simulated selector has committed before the benchmark reads hidden scores.
    selections = []
    counts = Counter()
    for row, decisions in zip(rows, choices):
        result = {"id": row["id"], "visible_n": len(row["visible"])}
        for arm, accepted in decisions.items():
            scores = row["scores"]
            selected = arm if accepted else "first"
            result[arm] = {"selected": selected, "passes": scores[selected]["passes"]}
            counts[f"{arm}_pass"] += scores[selected]["passes"]
            counts[f"{arm}_selected"] += accepted
            counts[f"{arm}_improved"] += scores[selected]["passes"] and not scores["first"]["passes"]
            counts[f"{arm}_regressed"] += scores["first"]["passes"] and not scores[selected]["passes"]
        selections.append(result)
    print(json.dumps({"n": len(rows), "counts": dict(counts), "cases": selections}, indent=2))


if __name__ == "__main__":
    main()
