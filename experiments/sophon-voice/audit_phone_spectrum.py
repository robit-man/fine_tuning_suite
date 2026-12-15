"""Compare the frequency distribution of high-band power on the paired phone clock."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import audit_phone_context as context
import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from capture_attack_phones import waveform

BANDS = ((4000, 6000), (6000, 8000), (8000, 10000))
COLUMNS = ("lower_quartile", "upper_decile", "total", "quartile_minus_decile")


def profile(audio, center):
    if center < 240 or center + 240 > len(audio):
        raise ValueError("Missing full 20 ms window")
    window = np.hanning(480)
    power = np.abs(np.fft.rfft(audio[center - 240 : center + 240] * window)) ** 2
    denominator = power[5:80].sum()
    if not np.isfinite(power).all() or denominator <= 0:
        raise ValueError("Invalid speech power")
    features = []
    for lo, hi in BANDS:
        relative = power[lo // 50 : hi // 50] / denominator
        q, d = np.quantile(relative, [0.25, 0.9])
        a, b, total = 10 * np.log10(np.maximum([q, d, relative.sum()], 1e-15))
        features.append([a, b, total, a - b])
    return np.asarray(features)


def summary(entries, minimum):
    pairs, families = defaultdict(list), defaultdict(list)
    for r, value in entries:
        pairs[r["family"], r["pair"]].append(value)
    for (family, _), values in pairs.items():
        families[family].append(np.median(values, axis=0))
    medians = {f: np.median(v, axis=0) for f, v in families.items()}
    hits = sum(bool(np.all(value[:2, [0, 2]] >= 3)) for value in medians.values())
    n = len(medians)
    return {
        "positions": len(entries),
        "pairs": len(pairs),
        "families": n,
        "higher": hits,
        "passes": n >= minimum and hits * 2 > n,
        "median": np.median(list(medians.values()), axis=0).tolist() if n else None,
        "by_family": {f: x.tolist() for f, x in medians.items()},
    }


def comparisons(rows, minimum):
    sets = defaultdict(list)
    controls = defaultdict(list)
    for row in rows:
        name = (
            "consonant"
            if row["category"] != "vowel"
            else "later"
            if row["phone"]
            else "first"
        )
        delta = np.asarray(row["native"]) - row["reference"]
        sets[name].append((row, delta))
        if name == "later":
            controls[row["family"], row["pair"]].append(delta)
    for row, value in sets["first"]:
        control = controls[row["family"], row["pair"]]
        if control:
            sets["matched"].append((row, value - np.median(control, axis=0)))
    return {
        k: summary(sets[k], minimum) for k in ("first", "matched", "later", "consonant")
    }


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    data = read_pinned(args.plan.parent / "context.json", plan["context"])
    if plan["kind"] != "phone_spectrum_v1" or data["code_sha256"] != digest(
        Path(context.__file__)
    ):
        raise ValueError("Invalid analysis plan")
    original = read_pinned(args.plan.parent / "plan.json", data["plan_sha256"])
    audit = read_pinned(args.root / "audit.json", original["audit"])
    _, items = context.clocks.inventory(args.root, audit["aligned_sha256"])
    lookup = {}
    for aligned, info in items.values():
        old, spec = lookup.setdefault(info["sha256"], (aligned, info))
        if old["words"] != aligned["words"] or spec["family"] != info["family"]:
            raise ValueError("Inconsistent alignment")

    @lru_cache(maxsize=32)
    def read(pin):
        return waveform(lookup[pin][1])

    groups = {}
    for source, minimum in (("provider", 2), ("human", 6)):
        rows = []
        for item in data["groups"][source]["rows"]:
            if item["excluded"]:
                continue
            result = {
                k: item[k]
                for k in (
                    "pair",
                    "family",
                    "index",
                    "phone",
                    "symbol",
                    "category",
                    "native_sha256",
                    "reference_sha256",
                )
            }
            for side in ("native", "reference"):
                pin = item[side + "_sha256"]
                aligned, spec = lookup[pin]
                word = aligned["words"][item["index"]]
                phone = word["phones"][item["phone"]]
                if (spec["family"], word["word"], phone["symbol"]) != (
                    item["family"],
                    item["word"],
                    item["symbol"],
                ):
                    raise ValueError("Changed phone label")
                result[side] = profile(read(pin), phone["sample_24k"]).tolist()
            rows.append(result)
        result = comparisons(rows, minimum)
        groups[source] = {
            "rows": rows,
            "summary": result,
            "passes": all(result[k]["passes"] for k in ("first", "matched")),
        }
        print(source, len(rows), "phones", flush=True)
    write_json(
        args.out,
        {
            "scope": plan["scope"],
            "code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
            "bands_hz_half_open": BANDS,
            "columns_db": COLUMNS,
            "groups": groups,
            "passes": all(x["passes"] for x in groups.values()),
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("plan", "root", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    run(cli.parse_args())
