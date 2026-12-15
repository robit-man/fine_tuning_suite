"""Measure local changes by articulation and timing, separately for features and native PCM."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import fit_paired_mel as fit
import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from label_transition_context import PHONE_CLASS


def stats(records):
    changes = np.array([r[2] for r in records])
    if not len(changes) or not np.isfinite(changes).all():
        raise ValueError("Invalid measurements")
    return {
        "positions": len(records),
        "scripts": len({r[0] for r in records}),
        "reduced": int((changes >= 0.5).sum()),
        "increased": int((changes <= -0.5).sum()),
        "fraction": float(np.mean(np.abs(changes) >= 0.5)),
        "median_absolute_db": float(np.median(abs(changes))),
        "p90_absolute_db": float(np.quantile(abs(changes), 0.9)),
    }


def summarize(items):
    vowels = defaultdict(list)
    groups = defaultdict(list)
    seen = set()
    for key, frame, symbol, change in items:
        if (key, frame) in seen:
            raise ValueError("Duplicate phone position")
        seen.add((key, frame))
        if PHONE_CLASS[symbol] == "vowel":
            vowels[key].append(frame)
    for key, frame, symbol, change in items:
        category = PHONE_CLASS[symbol]
        if category == "vowel":
            continue
        observation = (key, frame, change)
        distance = min([abs(f - frame) for f in vowels[key]], default=float("inf"))
        proximity = "near" if distance <= 2 else "far"
        for label in ("consonant", category, proximity, category + "_" + proximity):
            groups[label].append(observation)
    return {k: stats(v) for k, v in groups.items()}


def predictions(folder, plan):
    profile = read_pinned(folder / "profile/summary.json", plan["profile"])
    results = read_pinned(folder / "reserve/fit.json", plan["fit"])
    origin = read_pinned(folder / "reserve-plan.json", results["plan_sha256"])
    path = folder / "reserve/predictions.npz"
    if (
        origin["profile"] != plan["profile"]
        or results["code_sha256"] != digest(Path(fit.__file__))
        or digest(path) != results["predictions_sha256"]
    ):
        raise ValueError("Unverified predictions")
    source = read_pinned(folder / "profile-plan.json", profile["plan_sha256"])
    records = read_pinned(Path(source["previous"]) / "targets.json", origin["targets"])
    with np.load(path, allow_pickle=False) as f:
        centers = np.asarray(results["centers"])
        change = np.zeros((len(f["take"]), 80))
        change[:, fit.geometry(centers)] = f["omitted"] / fit.LEVEL
        delta = fit.audit.contrast(change, centers)
        drops = {
            r["sha256"]: delta[f["take"] == i] for i, r in enumerate(records["rows"])
        }
    by_index = {}
    for r in profile["rows"]:
        pos = (r["native_sha256"], r["frame"])
        if by_index.setdefault(pos, r["symbol"]) != r["symbol"]:
            raise ValueError("Changed training phone")
    return [(key, t, symbol, drops[key][t]) for (key, t), symbol in by_index.items()]


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    folder = args.plan.parent
    groups = {"training_features": summarize(predictions(folder, plan))}
    for split, pin in plan["groups"].items():
        record = read_pinned(folder / (split + "-acoustic.json"), pin)
        if record["split"] != split:
            raise ValueError("Changed split")
        groups[split] = {}
        for arm in ("half", "full"):
            group = summarize(
                [
                    (r["id"], p["frame"], p["symbol"], p["stock"] - p[arm])
                    for r in record["rows"]
                    for p in r["phones"]
                ]
            )
            before = record["arms"][arm]["consonant"]
            if (
                group["consonant"]["positions"],
                group["consonant"]["reduced"],
                group["consonant"]["increased"],
            ) != (
                before["positions"],
                before["above_half"],
                before["below_minus_half"],
            ):
                raise ValueError("Changed acoustic inventory")
            groups[split][arm] = group
    write_json(
        args.out,
        {
            "groups": groups,
            "scope": plan["scope"],
            "code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
