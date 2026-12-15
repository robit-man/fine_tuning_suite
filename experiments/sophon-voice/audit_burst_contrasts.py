"""Check vowel versus consonant differences within recordings on both training sources."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from audit_human_burst_levels import METRICS
from audit_opening_breath import digest, read_pinned, write_json
from label_transition_context import CLASSES


def compare(rows, reference, metrics=METRICS):
    if reference not in ("human", "provider"):
        raise ValueError("Unknown training reference")
    takes, cases = defaultdict(list), set()
    counts = Counter()
    for row in rows:
        key = row["pair"], row["index"]
        if key in cases:
            raise ValueError("Repeated position in one take")
        cases.add(key)
        if row["index"] == 0:
            counts["opening"] += 1
            continue
        takes[row["pair"]].append(row)
    missing, pairs, grouped = [], [], defaultdict(list)
    for name, items in takes.items():
        family = items[0]["family"]
        if any(r["family"] != family for r in items):
            raise ValueError("A single recording must have a single family")
        labels = defaultdict(list)
        for r in items:
            initial = r["initial"]
            if initial not in CLASSES:
                if initial != "unknown":
                    raise ValueError("Unexpected sound class")
                counts["unknown"] += 1
                continue
            category = "vowel" if initial == "vowel" else "consonant"
            counts[category] += 1
            labels[category].append([r["native"][k] - r[reference][k] for k in metrics])
        if not labels["vowel"] or not labels["consonant"]:
            missing.append(
                {"pair": name, "family": family, "absent": [k for k in ("vowel", "consonant") if not labels[k]]}
            )
            continue
        delta = np.median(labels["vowel"], axis=0) - np.median(labels["consonant"], axis=0)
        pairs.append(
            {
                "pair": name,
                "family": family,
                "delta": delta.tolist(),
                "vowels": len(labels["vowel"]),
                "consonants": len(labels["consonant"]),
            }
        )
        grouped[family].append(delta)
    if not grouped:
        raise ValueError("No mixed recordings")
    medians = {name: np.median(v, axis=0).tolist() for name, v in grouped.items()}
    both = sum(min(v) > 0 for v in medians.values())
    return {
        "counts": dict(counts),
        "internal_pairs": len(takes),
        "usable": len(pairs),
        "families": len(medians),
        "vowel_positions_in_pairs": sum(p["vowels"] for p in pairs),
        "consonant_positions_in_pairs": sum(p["consonants"] for p in pairs),
        "medians": dict(zip(metrics, np.median(list(medians.values()), axis=0).tolist(), strict=True)),
        "both_higher": both,
        "majority": 2 * both > len(medians),
        "by_family": medians,
        "missing": missing,
        "pairs": pairs,
    }


def run(args):
    groups = {}
    for source in ("provider", "human"):
        data = read_pinned(getattr(args, source), getattr(args, source + "_sha256"))
        groups[source] = compare(data["observations"], source)
    write_json(
        args.out,
        {
            "scope": "Internal training positions only. Median of native minus reference by sound category in each take, then vowel minus consonant. Take medians within family. Require a majority of families positive on both measures per source.",
            "metrics": METRICS,
            "provider_sha256": args.provider_sha256,
            "human_sha256": args.human_sha256,
            "code_sha256": digest(Path(__file__)),
            "groups": groups,
            "supports_followup": all(g["majority"] for g in groups.values()),
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("provider", "human", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    for k in ("provider", "human"):
        cli.add_argument("--" + k + "-sha256", required=True)
    run(cli.parse_args())
