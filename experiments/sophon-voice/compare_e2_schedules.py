"""Paired comparisons on cached acoustic schedules, resampling entire script families."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from audit_opening_breath import read_pinned, write_json


def load(scan, pin):
    score = read_pinned(scan, pin)
    manifest = read_pinned(scan.parent / "renders.json", score["source_sha256"])
    cases = {}
    for row, observed in zip(manifest["rows"], score["rows"], strict=True):
        key = row["id"]
        if (
            key in cases
            or key != observed["id"]
            or row["width"] != observed["width"]
            or row["stock_sha256"] != row["arms"]["stock"]["sha256"]
        ):
            raise ValueError("Require aligned unique scheduled cases with exact stock controls")
        arms = observed["arms"]
        fields = {k: row[k] for k in ("language", "width", "text", "stock_sha256", "samples")}
        cases[key] = (fields, arms)
    if not cases:
        raise ValueError("No scheduled cases")
    return cases


def counts(arms, name):
    stock, arm = arms["stock"], arms[name]
    shift = stock["rms_dbfs"] - arm["rms_dbfs"]
    times = []
    for ref, alt in zip(stock["windows"], arm["windows"], strict=True):
        if ref["frame"] != alt["frame"]:
            raise ValueError("Unpaired windows")
        if alt["peak_db"] + shift >= -38 and alt["excess_db"] >= 12:
            times.append(alt["frame"])
    return set(times)


def paired_summary(records):
    groups = {}
    for r in records:
        block = groups.setdefault(r["family"], np.zeros(3, dtype=np.int64))
        block += np.array([r["windows"], r["baseline"], r["candidate"]])
    grouped = np.stack(list(groups.values()))
    if np.any(grouped[:, 0] <= 0):
        raise ValueError("Expected an acoustic cut in every group")
    random = np.random.default_rng(20261215)
    sampled = grouped[random.integers(len(groups), size=(10000, len(groups)))].sum(1)
    change = 100 * (sampled[:, 2] - sampled[:, 1]) / sampled[:, 0]
    n, baseline, candidate = grouped.sum(0).tolist()
    return {
        "families": len(groups),
        "takes": len(records),
        "windows": n,
        "baseline": baseline,
        "candidate": candidate,
        "additional": sum(len(r["new_frames"]) for r in records),
        "change_pp": 100 * (candidate - baseline) / n,
        "cluster_interval_pp": np.quantile(change, [0.025, 0.975]).tolist(),
        "improved_takes": sum(r["baseline"] > r["candidate"] for r in records),
        "worse_takes": sum(r["baseline"] < r["candidate"] for r in records),
    }


def compare(first, second, baseline):
    if first.keys() != second.keys():
        raise ValueError("Panel membership changed")
    rows = []
    for key, (fields, arms) in first.items():
        candidate, other = second[key]
        if fields != candidate or arms["stock"] != other["stock"]:
            raise ValueError("Changed controls, schedule or language")
        old = counts(arms, baseline)
        new = counts(other, "waveform")
        rows.append(
            {
                "id": key,
                "family": key.split("-variant-")[0],
                "language": fields["language"],
                "windows": len(arms["stock"]["windows"]),
                "baseline": len(old),
                "candidate": len(new),
                "new_frames": sorted(new - old),
                "cleared_frames": sorted(old - new),
            }
        )
    langs = sorted({r["language"] for r in rows})
    return {
        "scope": "Equal-RMS clock alerts. Paired difference in percentage points, 10000 bootstrap resamples by script family. Diagnostic panel only.",
        "baseline": baseline,
        "all": paired_summary(rows),
        "languages": {k: paired_summary([r for r in rows if r["language"] == k]) for k in langs},
        "rows": rows,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("first", "second"):
        parser.add_argument("--" + key, required=True, type=Path)
        parser.add_argument("--" + key + "-sha256", required=True)
    parser.add_argument("--baseline", choices=["stock", "waveform"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(load(args.first, args.first_sha256), load(args.second, args.second_sha256), args.baseline)
    write_json(args.out, {"first_sha256": args.first_sha256, "second_sha256": args.second_sha256, **result})
