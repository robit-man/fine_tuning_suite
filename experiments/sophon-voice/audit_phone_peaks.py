"""Check recurrence of the strongest frequency across distinct training waveforms."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import audit_phone_spectrum as spectrum
import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from capture_attack_phones import waveform


def summarize(items, low, high):
    grid = np.arange(low, high, 50)
    families = defaultdict(list)
    for family, spec in items:
        section = spec[low // 50 : high // 50]
        if (
            section.shape != grid.shape
            or not np.isfinite(section).all()
            or section.sum() <= 0
        ):
            raise ValueError("Missing spectrum")
        families[family].append(section)
    if not families:
        raise ValueError("No supported peaks")
    density, power = [], []
    for rows in families.values():
        peaks = np.argmax(rows, axis=1)
        density.append(np.bincount(peaks, minlength=len(grid)) / len(rows))
        power.append(np.median(rows, axis=0))
    distribution = np.mean(density, axis=0)
    return {
        "positions": len(items),
        "families": len(families),
        "peak_fraction_50": dict(
            zip(map(str, grid), distribution.tolist(), strict=True)
        ),
        "peak_fraction_200": dict(
            zip(
                map(str, grid[::4]),
                distribution.reshape(-1, 4).sum(1).tolist(),
                strict=True,
            )
        ),
        "median_relative_db": dict(
            zip(
                map(str, grid),
                (10 * np.log10(np.maximum(np.median(power, axis=0), 1e-15))).tolist(),
                strict=True,
            )
        ),
    }


def candidates(group):
    ref = group["reference"]["peak_fraction_200"]
    return {
        k
        for k, v in group["native"]["peak_fraction_200"].items()
        if v >= 0.5 and v - ref[k] >= 0.25
    }


def analyze(rows, lookup):
    @lru_cache(maxsize=32)
    def signal(pin):
        return waveform(lookup[pin][1])

    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        label = (
            "consonant"
            if row["category"] != "vowel"
            else "later"
            if row["phone"]
            else "first"
        )
        for side in ("native", "reference"):
            pin = row[side + "_sha256"]
            key = (pin, row["index"], row["phone"])
            seen = groups[label][side]
            if key in seen:
                continue
            aligned, info = lookup[pin]
            phone = aligned["words"][row["index"]]["phones"][row["phone"]]
            center = phone["sample_24k"]
            raw = signal(pin)
            if (
                phone["symbol"] != row["symbol"]
                or info["family"] != row["family"]
                or not np.array_equal(spectrum.profile(raw, center), row[side])
            ):
                raise ValueError("Changed phone or power")
            power = (
                abs(np.fft.rfft(np.hanning(480) * raw[center - 240 : center + 240]))
                ** 2
            )
            seen[key] = (info["family"], power / power[5:80].sum())
    return {
        str(low): {
            label: {
                k: summarize(list(values.values()), low, high)
                for k, values in subset.items()
            }
            for label, subset in groups.items()
        }
        for low, high in ((4000, 6000), (3000, 7000))
    }


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    path = args.plan.parent
    data = read_pinned(path / "spectrum.json", plan["spectrum"])
    if plan["kind"] != "phone_peaks_v1" or data["code_sha256"] != digest(
        Path(spectrum.__file__)
    ):
        raise ValueError("Unverified analysis")
    parent = read_pinned(path / "spectrum-plan.json", data["plan_sha256"])
    context = read_pinned(path / "context.json", parent["context"])
    origin = read_pinned(path / "plan.json", context["plan_sha256"])
    audit = read_pinned(args.root / "audit.json", origin["audit"])
    _, items = spectrum.context.clocks.inventory(args.root, audit["aligned_sha256"])
    lookup = {info["sha256"]: (aligned, info) for aligned, info in items.values()}
    groups = {
        name: analyze(data["groups"][name]["rows"], lookup)
        for name in ("provider", "human")
    }
    supported = {
        k: sorted(
            set.intersection(*(candidates(g[k]["first"]) for g in groups.values()))
        )
        for k in ("4000", "3000")
    }
    write_json(
        args.out,
        {
            "scope": plan["scope"],
            "code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
            "groups": groups,
            "supported_hz": supported,
            "stable_hz": sorted(set(supported["4000"]) & set(supported["3000"])),
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("plan", "root", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    run(cli.parse_args())
