"""Fit earlier causal floor decisions on the frozen ICSI feature inventory."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from fit_icsi_dense_floor import LOOKBACK_MS, TIMELY_MS, evaluate
from score_capability_retention import interval
from tool_horizon_recording import file_sha, write_json


def lead_without_other_indexed_acts(rows, annotations):
    channels = defaultdict(list)
    by_id = {}
    for act in annotations:
        channels[act["meeting"], act["channel"]].append(act)
        by_id[act["act_id"]] = act
    result = []
    for row in rows:
        act = by_id[row["id"]]
        prior_start = act["start_s"] - LOOKBACK_MS / 1000
        overlap = any(
            other["act_id"] != act["act_id"] and other["start_s"] < act["start_s"]
            and other["end_s"] > prior_start
            for other in channels[act["meeting"], act["channel"]]
        )
        result.append(not overlap)
    return np.asarray(result)


def training_examples(rows, owners, times, clear_lead, *, train_lead):
    split = np.asarray([row["split"] for row in rows])
    truth = np.asarray([row["target"] for row in rows])
    ends = np.asarray([row["annotation_end_ms"] for row in rows])
    train = split[owners] == "train"
    inside_act = train & (times >= 0) & (times <= ends[owners])
    strata = [
        ("timely_grab", inside_act & truth[owners] & (times <= TIMELY_MS), True, 0.5),
        ("backchannel", inside_act & ~truth[owners], False, 0.25 if train_lead else 0.5),
    ]
    if train_lead:
        # The guard leaves a margin for annotation alignment near the onset.
        strata.append(("before_act", train & clear_lead[owners] & (times <= -40), False, 0.25))
    index, weights, labels, exposure = [], [], [], {}
    for name, mask, label, mass in strata:
        selected = np.flatnonzero(mask)
        events, inverse, counts = np.unique(owners[selected], return_inverse=True, return_counts=True)
        if not len(events):
            raise ValueError(f"No training samples for {name}")
        index.extend(selected)
        weights.extend(mass / (len(events) * counts[inverse]))
        labels.extend([label] * len(selected))
        exposure[name] = {"events": len(events), "windows": len(selected), "weight_share": mass}
    return np.asarray(index), np.asarray(labels), np.asarray(weights) * len(index), exposure


def trial_metrics(rows, reference, candidate, split):
    results = {}
    for metric, target, passes in (
        ("timely_floor_grab", True, lambda time: 0 <= time <= TIMELY_MS),
        ("pre_onset_crossing", True, lambda time: time < 0),
        ("backchannel_cut", False, np.isfinite),
    ):
        paired = defaultdict(list)
        root = fitted = 0
        for row, old, new in zip(rows, reference, candidate, strict=True):
            if row["split"] != split or row["target"] != target:
                continue
            before, after = int(passes(old)), int(passes(new))
            root += before
            fitted += after
            paired[row["meeting"]].append(after - before)
        bounds, method = interval(paired, 0.95)
        results[metric] = {
            "archived_count": root, "candidate_count": fitted,
            "denominator": sum(len(group) for group in paired.values()),
            "paired_interval_95": bounds, "interval_method": method,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "features", "checkpoint", "annotations", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    if file_sha(args.annotations) != reference["inputs"]["index"]:
        raise ValueError("Floor annotation input differs from the frozen reference")
    rows = reference["rows"]
    leads = lead_without_other_indexed_acts(rows, json.loads(args.annotations.read_text())["rows"])
    with np.load(args.features, allow_pickle=False) as archive:
        features = np.column_stack((archive["base"], archive["extra"]))
        owners, times = archive["owners"], archive["times"]
    sample = features, owners, times
    archived_checkpoint = joblib.load(args.checkpoint)
    archived_cutoff, archived, _ = evaluate(rows, sample, archived_checkpoint["classifier"])
    reported_times = np.array([
        time if (time := row["decision_ms"]["every_frame"]) is not None else np.inf for row in rows
    ])
    if archived_cutoff != reference["calibration_cutoff"] or not np.array_equal(archived, reported_times):
        raise ValueError("The archived classifier and calibration decisions do not reproduce")
    args.out.mkdir(mode=0o700)
    trials = {}
    for label, train_lead in (("deadline_supervision", False), ("deadline_and_pre_onset_supervision", True)):
        selected, targets, weights, exposure = training_examples(rows, owners, times, leads, train_lead=train_lead)
        model = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, min_samples_leaf=20,
                                               l2_regularization=2, random_state=505)
        model.fit(features[selected], targets, sample_weight=weights)
        cutoff, outcomes, _ = evaluate(rows, sample, model)
        checkpoint = args.out / f"{label}.joblib"
        joblib.dump({**archived_checkpoint, "classifier": model, "cutoff": cutoff}, checkpoint)
        trials[label] = {
            "exposure": exposure, "calibration_cutoff": cutoff, "checkpoint_sha256": file_sha(checkpoint),
            **{split: trial_metrics(rows, archived, outcomes, split) for split in ("calibration", "test")},
        }
    write_json(args.out / "result.json", {
        "scope": "Offline ICSI development with the reused speaker-disjoint split and frozen causal features",
        "timely_after_onset_ms": TIMELY_MS, "calibration_false_cut_budget": 0.05,
        "inputs": {name: file_sha(getattr(args, name)) for name in ("reference", "features", "checkpoint", "annotations")},
        "trials": trials,
    })


if __name__ == "__main__":
    main()
