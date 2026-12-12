"""Fit style-level cadence strengths on waveform responses from training scripts."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
from sklearn.model_selection import GroupKFold

from audit_opening_breath import digest, read_pinned, write_json


ARMS = ("stock", "gap_only", "half", "local", "strong")
WORD_MARGIN_PP = 1.
CLONE_MARGIN = -.01


def report(rows, arms):
    timing, retention = {}, {}
    for recognizer in ("whisper", "ctc"):
        edits, errors = defaultdict(lambda: np.zeros(2)), defaultdict(list)
        for row, arm in zip(rows, arms, strict=True):
            measurement = row[recognizer]
            observed, stock = (measurement["speech"][name] for name in (arm, "stock"))
            if recognizer == "whisper":
                observed, stock = observed["normalized"], stock["normalized"]
            if observed["reference"] != stock["reference"]:
                raise ValueError("Cadence calibration requires paired spoken references")
            edits[row["script"]] += (observed["word_edits"] - stock["word_edits"], stock["reference_words"])
            for axis, item in measurement["timing"]:
                errors[axis].append([item["error"][name] for name in (arm, "stock")])
        clusters = np.stack(list(edits.values()))
        sampler = np.random.default_rng(20261211)
        draws = clusters[sampler.integers(0, len(clusters), size=(4000, len(clusters)))].sum(axis=1)
        retention[recognizer] = {
            "word_edits_delta": int(clusters[:, 0].sum()),
            "reference_words": int(clusters[:, 1].sum()),
            "word_delta_upper_pp": float(100 * np.quantile(draws[:, 0] / draws[:, 1], .975)),
        }
        timing[recognizer] = {
            axis: {"common": len(errors[axis]),
                   "candidate": mean(candidate for candidate, _ in errors[axis]) if errors[axis] else None,
                   "stock": mean(stock for _, stock in errors[axis]) if errors[axis] else None}
            for axis in ("word", "gap")
        }
    values = [axis for recognizer in timing.values() for axis in recognizer.values()]
    comparable = all(axis["common"] and axis["stock"] > 0 for axis in values)
    clone = median(row["whisper"]["speech"][arm]["baked_voice_cosine"]
                   - row["whisper"]["speech"]["stock"]["baked_voice_cosine"]
                   for row, arm in zip(rows, arms, strict=True))
    eligible = (comparable and all(axis["candidate"] <= axis["stock"] for axis in values)
                and clone >= CLONE_MARGIN
                and all(item["word_delta_upper_pp"] <= WORD_MARGIN_PP for item in retention.values()))
    return {"pairs": len(rows), "scripts": len(clusters), "timing": timing, "retention": retention,
            "median_clone_delta": clone, "eligible": eligible,
            "relative_timing_error": mean(axis["candidate"] / axis["stock"] for axis in values) if comparable else None}


def select(rows, arms=ARMS):
    evidence = {arm: report(rows, [arm] * len(rows)) for arm in arms}
    qualifying = [arm for arm, summary in evidence.items() if summary["eligible"]]
    selected = min(qualifying, key=lambda arm: evidence[arm]["relative_timing_error"]) if qualifying else "stock"
    return selected, evidence


def fit(args):
    registration = read_pinned(args.registration, args.registration_sha256)
    renders = read_pinned(args.renders, args.renders_sha256)
    whisper = read_pinned(args.whisper, args.whisper_sha256)
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    names = set(registration["groups"]["train"])
    if (renders["cohort"] != "train" or set(renders["cases"]) != names
            or any(set(source["rows"]) != names or source["renders_sha256" if name == "whisper" else "render_sha256"]
                   != args.renders_sha256 for name, source in (("whisper", whisper), ("ctc", ctc)))):
        raise ValueError("Cadence response fitting requires the complete registered training-only waveforms")
    arms = ("stock", "half", "local", "strong") if renders.get("word_interiors_only") else ARMS
    validation_scripts = {registration["links"][key]["text_sha256"] for key in registration["groups"]["validation"]}
    by_style = defaultdict(list)
    for key in registration["groups"]["train"]:
        case, link = renders["cases"][key], registration["links"][key]
        script, style = case["script"], case["style"]
        scorers = {name: source["rows"][key] for name, source in (("whisper", whisper), ("ctc", ctc))}
        if (script in validation_scripts or (script, style) != (link["text_sha256"], link["style"])
                or any(row["style"] != style for row in scorers.values()) or not set(arms) <= case["arms"].keys()):
            raise ValueError(f"Cadence response case changed its registered identity: {key}")
        by_style[style].append({"id": key, "script": script, **scorers})
    results = {}
    for style, rows in sorted(by_style.items()):
        decisions = ["stock"] * len(rows)
        folds = GroupKFold(n_splits=4).split(rows, groups=[row["script"] for row in rows])
        fold_receipts = []
        for train, held in folds:
            arm, _ = select([rows[index] for index in train], arms)
            for index in held:
                decisions[index] = arm
            fold_receipts.append({"selected": arm, "check_cases": [rows[index]["id"] for index in held]})
        selected, candidates = select(rows, arms)
        results[style] = {"selected": selected, "candidates": candidates,
                          "script_fold_evidence": report(rows, decisions), "folds": fold_receipts}
        print(f"progress {len(results)}/{len(by_style)} {style} selected={selected}", flush=True)
    write_json(args.out, {"scope": "Learn cadence strength for a fixed training-only timing target from emitted PCM responses.",
                          "source_sha256": digest(Path(__file__)), "registration_sha256": args.registration_sha256,
                          "renders_sha256": args.renders_sha256, "whisper_sha256": args.whisper_sha256,
                          "ctc_sha256": args.ctc_sha256, "word_margin_pp": WORD_MARGIN_PP, "minimum_clone_delta": CLONE_MARGIN,
                          "timing_fit_sha256": renders["fit_sha256"], "arms": arms, "styles": results})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("registration", "renders", "whisper", "ctc"):
        cli.add_argument(f"--{name}", type=Path, required=True)
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    fit(cli.parse_args())
