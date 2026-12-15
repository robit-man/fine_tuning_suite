"""Compare word-initial and later phones against the same training recordings."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import audit_attack_phones as clocks
import build_attack_targets as targets
import numpy as np
from audit_burst_clock import MEASURES
from audit_opening_breath import digest, read_pinned, write_json
from capture_attack_phones import waveform
from fit_pause_window import first_access


def schedules(root, data):
    mapping = {}
    for row in data["rows"]:
        key = row["sha256"]
        path = root / "native" / (key + ".npz")
        if key in mapping or digest(path) != row["mel_sha256"]:
            raise ValueError("Unverified native mel schedule")
        n = row["frames"]
        with np.load(path, allow_pickle=False) as f:
            ends = first_access(n, f["windows"][:, 1])
            if not np.array_equal(ends, f["ends"]):
                raise ValueError("Changed first access index")
        mapping[key] = ends - np.arange(n)
    return mapping


def events(source, group, lookup, distance):
    @lru_cache(maxsize=32)
    def signal(key):
        return waveform(lookup[key][1])

    rows, seen, skipped = [], set(), Counter()
    for word in group["observations"]:
        pair, i = word["pair"], word["index"]
        if (pair, i) in seen:
            raise ValueError("Repeated word")
        seen.add((pair, i))
        if not i:
            skipped["opening"] += 1
            continue
        if word[source]["issues"] or word["native"]["issues"]:
            skipped["unsupported"] += 1
            continue
        keys = [
            (source, word[source]["key"]),
            ("native_" + source, word["native"]["key"]),
        ]
        parts = []
        for key, side in zip(keys, (source, "native"), strict=True):
            aligned, info = lookup[key]
            part = aligned["words"][i]
            if (
                info["family"],
                info["sha256"],
                part["word"],
                part["index"],
                part["phones"][0],
            ) != (
                word["family"],
                word[side]["sha256"],
                word["word"],
                i,
                word[side]["first"],
            ):
                raise ValueError("Changed alignment")
            parts.append(part["phones"])
        for j, (ref, native) in enumerate(zip(*parts, strict=True)):
            if (ref["symbol"], ref["category"]) != (
                native["symbol"],
                native["category"],
            ):
                raise ValueError("Different pronunciation")
            observations, issues = [], []
            for key, side, phone in zip(
                keys, (source, "native"), (ref, native), strict=True
            ):
                values = clocks.measure(signal(key), phone["sample_24k"])
                if phone["posterior"] < 0.5:
                    issues.append(side + "_low_probability")
                if not values or not values[0]:
                    issues.append(side + "_context")
                if j == 0 and (issues or values[0] != word[side]["measurements"]["0"]):
                    raise ValueError("Inconsistent first phone metrics")
                observations.append(values)
            pin = word["native"]["sha256"]
            frame = native["sample_24k"] // 480
            delta = {}
            if not issues:
                for ms in clocks.OFFSETS:
                    a, b = (obs[ms] for obs in observations)
                    if a and b:
                        delta[ms] = [b[k] - a[k] for k in MEASURES]
            rows.append(
                {
                    "family": word["family"],
                    "pair": pair,
                    "word": word["word"],
                    "index": i,
                    "phone": j,
                    "symbol": ref["symbol"],
                    "category": ref["category"],
                    "last": j == len(parts[0]) - 1,
                    "native_sha256": pin,
                    "reference_sha256": word[source]["sha256"],
                    "frame": frame,
                    "future": int(distance[pin][frame]),
                    "delta": delta,
                    "excluded": issues,
                }
            )
    return rows, dict(skipped)


def aggregate(values, minimum):
    pairs, families = defaultdict(list), defaultdict(list)
    for r, value in values:
        pairs[r["family"], r["pair"]].append(value)
    for (family, _), entries in pairs.items():
        families[family].append(np.median(entries, axis=0))
    results = {
        f: np.median(entries, axis=0).tolist() for f, entries in families.items()
    }
    n = len(results)
    hits = sum(min(x) >= 3 for x in results.values())
    return {
        "positions": len(values),
        "pairs": len(pairs),
        "families": n,
        "both_at_least_3db": hits,
        "median": np.median(list(results.values()), axis=0).tolist() if n else None,
        "by_family": results,
        "passes": n >= minimum and 2 * hits > n,
    }


def compare(rows, minimum):
    admitted = [r for r in rows if not r["excluded"]]
    vowels = [r for r in admitted if r["category"] == "vowel"]
    first = [r for r in vowels if not r["phone"]]
    later = [r for r in vowels if r["phone"]]
    consonants = [r for r in admitted if r["category"] != "vowel"]
    levels = {}
    for name, subset in (("first", first), ("later", later), ("consonant", consonants)):
        levels[name] = {
            ms: aggregate([(r, r["delta"][ms]) for r in subset if ms in r["delta"]], 4)
            for ms in clocks.OFFSETS
        }

    def matched(candidates, predicate):
        pool = defaultdict(list)
        for item in candidates:
            pool[item["family"], item["pair"]].append(item)
        comparisons = []
        for r in first:
            controls = [
                s["delta"][0] for s in pool[r["family"], r["pair"]] if predicate(r, s)
            ]
            if controls:
                comparisons.append((r, r["delta"][0] - np.median(controls, axis=0)))
        return aggregate(comparisons, minimum)

    contrasts = {
        "later": matched(later, lambda r, s: True),
        "same_future": matched(later, lambda r, s: r["future"] == s["future"]),
        "same_symbol": matched(later, lambda r, s: r["symbol"] == s["symbol"]),
        "same_symbol_future": matched(
            later, lambda r, s: (r["symbol"], r["future"]) == (s["symbol"], s["future"])
        ),
        "adjacent_consonant": matched(
            consonants,
            lambda r, s: (
                (s["index"] == r["index"] - 1 and s["last"])
                or (s["index"] == r["index"] and s["phone"] == 1)
                or (r["last"] and s["index"] == r["index"] + 1 and s["phone"] == 0)
            ),
        ),
    }
    return {
        "levels": levels,
        "contrasts": contrasts,
        "admitted": len(admitted),
        "exclusions": dict(Counter(k for r in rows for k in r["excluded"])),
        "later_excess": levels["later"][0]["passes"],
        "specific": all(contrasts[k]["passes"] for k in ("later", "same_future")),
    }


def run(args):
    root = args.root
    plan = read_pinned(args.plan, args.plan_sha256)
    data = read_pinned(root / "targets.json", plan["targets"])
    audit = read_pinned(root / "audit.json", plan["audit"])
    if (
        plan["kind"] != "matched_phone_context_v1"
        or data["code_sha256"] != digest(Path(targets.__file__))
        or audit["code_sha256"] != digest(Path(clocks.__file__))
        or not audit["supports_followup"]
    ):
        raise ValueError("Unverified phone evidence")
    parent = read_pinned(root / "target-plan.json", data["plan_sha256"])
    native = read_pinned(root / "native/summary.json", parent["native"])
    if (
        read_pinned(root / "native-plan.json", native["plan_sha256"])["phone_audit"]
        != plan["audit"]
    ):
        raise ValueError("Wrong native source")
    _, lookup = clocks.inventory(root, audit["aligned_sha256"])
    distance = schedules(root, data)
    groups = {}
    for source in ("provider", "human"):
        group = audit["groups"][source]
        rows, omitted = events(source, group, lookup, distance)
        previous = group["summary"]["0"]["families"]
        result = compare(rows, (previous + 1) // 2)
        groups[source] = {
            **result,
            "skipped_words": omitted,
            "word_count": len(group["observations"]),
            "rows": rows,
        }
        print(
            source,
            len(group["observations"]),
            "words",
            len(rows),
            "phones",
            result["admitted"],
            "usable",
            flush=True,
        )
    write_json(
        args.out,
        {
            "scope": plan["scope"],
            "plan_sha256": args.plan_sha256,
            "code_sha256": digest(Path(__file__)),
            "metrics": MEASURES,
            "groups": groups,
            "later_excess": all(r["later_excess"] for r in groups.values()),
            "specific": all(r["specific"] for r in groups.values()),
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
