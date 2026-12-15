"""Test a shorter, more isolated high-band peak hypothesis using paired training speech."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import audit_phone_context as context
import numpy as np
import package_phone_shape as shape
from audit_opening_breath import digest, read_pinned, write_json
from capture_attack_phones import waveform

METRICS = ("width_ms", "fraction_5ms", "isolation_db")


def statistics(rows, metrics):
    pairs, families = defaultdict(list), defaultdict(list)
    for r in rows:
        pairs[r["family"], r["pair"]].append(
            [r["native"][k] - r["reference"][k] for k in metrics]
        )
    for (family, _), values in pairs.items():
        families[family].append(np.median(values, axis=0))
    delta = {f: np.median(entries, axis=0).tolist() for f, entries in families.items()}
    return {
        "positions": len(rows),
        "pairs": len(pairs),
        "families": len(families),
        "by_family": delta,
        "metrics": metrics,
        "median": np.median(list(delta.values()), axis=0).tolist() if delta else None,
    }


def compare(rows, minimum):
    full = [r for r in rows if r["native"] and r["reference"]]
    eligible = [r for r in full if not r["issues"]]
    measures = statistics(eligible, METRICS)
    hits = sum(
        w <= -1 and f >= 0.05 and d >= 2 for w, f, d in measures["by_family"].values()
    )
    return {
        "total": len(rows),
        "complete": measures,
        "including_censored": statistics(full, METRICS[1:]),
        "exclusions": dict(Counter(k for r in rows for k in r["issues"])),
        "shorter": hits,
        "passes": measures["families"] >= minimum and hits * 2 > measures["families"],
    }


def analyze(rows, lookup, minimum):
    @lru_cache(maxsize=32)
    def spectrum(pin):
        return shape.bursts.high_power(waveform(lookup[pin][1]))

    subsets = defaultdict(list)
    results = []
    for row in rows:
        if row["excluded"]:
            continue
        result = {
            k: row[k]
            for k in (
                "family",
                "pair",
                "index",
                "phone",
                "symbol",
                "category",
                "native_sha256",
                "reference_sha256",
            )
        }
        result["issues"] = []
        for side in ("native", "reference"):
            pin = row[side + "_sha256"]
            aligned, info = lookup[pin]
            word = aligned["words"][row["index"]]
            phone = word["phones"][row["phone"]]
            if (
                word["word"] != row["word"]
                or info["family"] != row["family"]
                or phone["symbol"] != row["symbol"]
                or phone["posterior"] < 0.5
                or (side == "native" and phone["sample_24k"] // 480 != row["frame"])
            ):
                raise ValueError("Changed phone evidence")
            result[side], issue = shape.peak(spectrum(pin), phone["sample_24k"])
            if issue:
                result["issues"].append(side + "_" + issue)
        results.append(result)
        category = (
            "consonants"
            if row["category"] != "vowel"
            else ("later" if row["phone"] else "first")
        )
        subsets[category].append(result)
    counts = {k: compare(subsets[k], minimum) for k in ("first", "later", "consonants")}
    print(
        f"{len(results)} phone positions, {counts['first']['total']} initial vowels",
        flush=True,
    )
    return {"rows": results, "comparisons": counts, "passes": counts["first"]["passes"]}


def run(args):
    plan = shape.registration(args.plan, args.plan_sha256)
    result = read_pinned(args.plan.parent / "context.json", plan["context"])
    previous = read_pinned(args.plan.parent / "plan.json", result["plan_sha256"])
    if result["code_sha256"] != digest(Path(context.__file__)):
        raise ValueError("Changed context script")
    audit = read_pinned(args.root / "audit.json", previous["audit"])
    _, items = context.clocks.inventory(args.root, audit["aligned_sha256"])
    lookup = {}
    for aligned, info in items.values():
        other, spec = lookup.setdefault(info["sha256"], (aligned, info))
        if aligned["words"] != other["words"] or spec["family"] != info["family"]:
            raise ValueError("Conflicting repeated waveform")
    groups = {}
    for name in ("provider", "human"):
        before = audit["groups"][name]["summary"]["0"]["families"]
        groups[name] = analyze(
            result["groups"][name]["rows"], lookup, (before + 1) // 2
        )
    write_json(
        args.out,
        {
            "plan_sha256": args.plan_sha256,
            "code_sha256": digest(Path(__file__)),
            "measurement_sha256": digest(Path(shape.__file__)),
            "scope": plan["scope"],
            "groups": groups,
            "passes": all(g["passes"] for g in groups.values()),
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("plan", "root", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    run(cli.parse_args())
