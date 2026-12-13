"""Measure whether native speech frames locate sparse contextual pronunciation edits."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from safetensors.torch import load_file
from score_contextual_shared_eval import pinned
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

VIEWS = ("frame", "text", "combined")
TEMPORAL_VIEWS = ("history", "history_hard_negatives")


@dataclass
class Reading:
    key: str
    family: str
    features: dict
    needs_edit: np.ndarray


def unit_rows(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)


def code_features(tensors, anchor, planned, temporal=False):
    frames = tensors["frames"].float().numpy()
    memory = tensors["text_memory"].float().numpy()
    clock = anchor["text_alignment"]
    offset = clock["text_context_length"]
    cursors = np.asarray(clock["pre_step_cursors"])
    count, trailing = divmod(anchor["replay_samples"], 960)
    slots = np.arange(4 * len(frames))
    slots = slots[slots % 26 != 25][:count]
    edits = [index for target in planned["edits"] for index in target["native_codes"]]
    if (trailing or len(slots) != count or frames.shape != tuple(anchor["latent_shape"])
            or memory.ndim != 2 or len(memory) != offset + len(clock["token_ids"])
            or cursors.shape != (len(frames),) or (cursors < 0).any() or (cursors >= len(clock["token_ids"])).any()
            or not np.isfinite(frames).all() or not np.isfinite(memory).all()
            or sorted(set(edits)) != edits or any(not 0 <= index < count for index in edits)):
        raise ValueError(f"The native frame, text or code clock changed for {planned['id']}")
    indices, phase = slots // 4, np.eye(4, dtype=np.float32)[slots % 4]
    audio = unit_rows(frames[indices])
    text = unit_rows(memory[offset + cursors[indices]])
    labels = np.zeros(count, dtype=bool)
    labels[edits] = True
    features = {"frame": np.column_stack((audio, phase)), "text": text,
                "combined": np.column_stack((audio, text, phase))}
    if temporal:
        history = [unit_rows(frames[np.maximum(indices - lag, 0)]) for lag in (1, 2, 4)]
        features["history"] = np.column_stack((audio, *history, text, phase))
        features["history_hard_negatives"] = features["history"]
    return features, labels


def read_cohort(plan_path, native_path, temporal=False):
    plan = pinned(plan_path, plan_path.with_suffix(".sha256"))
    native = read_pinned(native_path / "summary.json", plan["native_summary_sha256"])
    anchors = {row["id"]: row for row in native["rows"]}
    readings = []
    for planned in plan["rows"]:
        key = planned["id"]
        anchor = anchors[key]
        if not anchor["native_replay_exact"] or planned["source_pcm_sha256"] != anchor["waveform_sha256"]:
            raise ValueError(f"Planned acoustic evidence no longer matches the native reference for {key}")
        if planned["status"] not in ("registered", "original_already_supported"):
            continue
        path = native_path / f"{key}.safetensors"
        if digest(path) != anchor["latent_sha256"]:
            raise ValueError(f"Native speech features changed for {key}")
        features, labels = code_features(load_file(path), anchor, planned, temporal)
        readings.append(Reading(key, planned["focus"], features, labels))
    covered = {row.key for row in readings}
    return readings, {"registered": len(plan["rows"]), "measured": len(readings), "plan_sha256": digest(plan_path),
                      "excluded": [row["id"] for row in plan["rows"] if row["id"] not in covered]}


def packed(readings, view):
    return np.concatenate([row.features[view] for row in readings]), np.concatenate([row.needs_edit for row in readings])


def fit(readings, view):
    features, targets = packed(readings, view)
    totals = Counter((row.family, bool(value)) for row in readings for value in row.needs_edit)
    weights = np.array([1 / totals[row.family, bool(value)] for row in readings for value in row.needs_edit])
    model = LogisticRegression(max_iter=500).fit(features, targets, sample_weight=weights / weights.mean())
    if view != "history_hard_negatives":
        return model
    scores = model.decision_function(features)
    first = 0
    for row in readings:
        negatives = np.flatnonzero(~row.needs_edit) + first
        count = max(1, (len(negatives) + 49) // 50)
        hardest = negatives[np.argsort(scores[negatives], kind="stable")[-count:]]
        weights[hardest] *= 8
        first += len(row.needs_edit)
    return model.fit(features, targets, sample_weight=weights / weights.mean())


def split(readings, family):
    return [row for row in readings if row.family != family], [row for row in readings if row.family == family]


def measure(readings, view, family, models):
    training, held = split(readings, family)
    negative_scores = []
    for calibration_family in sorted({row.family for row in training}):
        _, calibration = split(training, calibration_family)
        features, labels = packed(calibration, view)
        model = models[frozenset((family, calibration_family))]
        negative_scores.extend(model.decision_function(features)[~labels])
    # Choose the decision point on the other families. The held readings use their full emission clock.
    cutoff = float(max(negative_scores))
    features, labels = packed(held, view)
    scores = models[frozenset((family,))].decision_function(features)
    predicted = scores > cutoff
    return {"recordings": len(held), "positions": len(labels), "eligible_positions": int(labels.sum()),
            "average_precision": average_precision_score(labels, scores) if labels.any() else None,
            "roc_auc": roc_auc_score(labels, scores) if labels.any() else None,
            "cutoff": cutoff, "predicted_positions": int(predicted.sum()),
            "true_positives": int((predicted & labels).sum()), "false_positives": int((predicted & ~labels).sum())}


def run(args):
    readings, receipts = [], []
    for plan, native in args.cohort:
        cohort, receipt = read_cohort(plan.resolve(), native.resolve(), args.temporal)
        readings.extend(cohort)
        receipts.append(receipt)
    families = sorted({row.family for row in readings})
    if len({row.family for row in readings if row.needs_edit.any()}) < 3 or len({row.key for row in readings}) != len(readings):
        raise ValueError("The held-family locality probe needs unique, positive examples in at least three families")
    views = (*VIEWS, *TEMPORAL_VIEWS) if args.temporal else VIEWS
    results = {}
    for view in views:
        exclusions = [frozenset((family,)) for family in families]
        exclusions.extend(frozenset((left, right)) for index, left in enumerate(families) for right in families[index + 1:])
        models = {excluded: fit([row for row in readings if row.family not in excluded], view) for excluded in exclusions}
        folds = {family: measure(readings, view, family, models) for family in families}
        results[view] = {"folds": folds, **{field: sum(row[field] for row in folds.values())
                                          for field in ("true_positives", "false_positives", "eligible_positions", "positions")}}
        print(f"{len(results)}/{len(views)} {view} held-family folds complete", flush=True)
    write_json(args.out, {"scope": "Training-only sparse locality from original native frame and text features",
                          "label": "Measured candidate vowel positions eligible for human code replay",
                          "cohorts": receipts, "families": families, "views": results})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", nargs=2, type=Path, action="append", required=True, metavar=("PLAN", "NATIVE"))
    parser.add_argument("--temporal", action="store_true", help="compare causal acoustic history and hard negatives")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
