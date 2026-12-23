"""Fit a small learned floor readout over the original Sophon language representation."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fit_duplex_turn_readout import causal_schedule


DELAYS = (200, 350, 500, 800, 1300, 2000)


def load_features(directory):
    rows = [json.loads(line) for line in (directory / "cases.jsonl").read_text().splitlines()]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("duplicate original semantic feature receipts")
    features = []
    for row in rows:
        path = directory / "features" / row["feature_file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["feature_sha256"]:
            raise ValueError("original semantic representation changed")
        value = np.load(path, allow_pickle=False)
        if value.shape != (row["hidden_width"],) or not np.isfinite(value).all():
            raise ValueError("invalid original semantic representation")
        features.append(value)
    return rows, np.stack(features)


def collapse_linear(model):
    """Export the fitted standardization/PCA/logistic pipeline as one affine head."""
    scaler = model.steps[0][1]
    logistic = model.steps[-1][1]
    weight = logistic.coef_[0].astype(np.float64)
    bias = float(logistic.intercept_[0])
    if len(model.steps) == 3:
        pca = model.steps[1][1]
        weight = weight @ pca.components_
        bias -= float(weight @ pca.mean_)
    weight = weight / scaler.scale_
    bias -= float(weight @ scaler.mean_)
    return weight, bias


def calibrate(probabilities, labels, rows):
    p = np.asarray(probabilities, dtype=np.float32)
    distribution = np.column_stack((p, 1 - p, np.zeros_like(p), np.zeros_like(p)))
    examples = [({"id": row["floor_event_id"], "meeting": row["group"],
                  "checkpoint_delay_ms": row.get("checkpoint_delay_ms") or 200},) for row in rows]
    return causal_schedule(distribution, labels, SimpleNamespace(examples=examples), .01, DELAYS,
                           handoff_deadline_ms=1300)


def score_key(result):
    handoffs = result["calibration"]["handoff"]
    return (handoffs["releases_by_deadline"], handoffs["time_saved_before_fallback_ms"], handoffs["releases"],
            -result["calibration"]["within_pause"]["releases"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, features = load_features(args.features)
    provenance = json.loads((args.features / "provenance.json").read_text())
    if len(rows) != provenance["rows"]:
        raise ValueError("semantic collection is incomplete")
    train = [i for i, row in enumerate(rows) if row["split"] == "train"]
    calibration = [i for i, row in enumerate(rows) if row["split"] == "validation"]
    if not train or not calibration or {rows[i]["group"] for i in train} & {rows[i]["group"] for i in calibration}:
        raise ValueError("original semantic fit requires disjoint training and calibration meetings")
    labels = np.array([{"within_act_pause": 0, "speaker_handoff": 1, "backchannel": 2}[row["floor_label"]] for row in rows])
    events = Counter((rows[i]["group"], rows[i]["floor_event_id"]) for i in train)
    weights = np.array([1 / events[(rows[i]["group"], rows[i]["floor_event_id"])] for i in train])
    weights *= len(weights) / weights.sum()
    args.output.mkdir(parents=True, exist_ok=False)
    candidates = {"original": None}
    for name, dimensions, regularization in (("linear", None, .01), ("pca64", 64, .1), ("pca128", 128, .01)):
        steps = [StandardScaler()]
        if dimensions:
            steps.append(PCA(n_components=dimensions, svd_solver="randomized", random_state=4921))
        steps.append(LogisticRegression(C=regularization, max_iter=1000, class_weight="balanced", random_state=4921))
        pipeline = make_pipeline(*steps)
        pipeline.fit(features[train], labels[train] == 1, logisticregression__sample_weight=weights)
        candidates[name] = pipeline
    results = {}
    calibration_rows = [rows[i] for i in calibration]
    for name, candidate in candidates.items():
        probabilities = ([row["original_teacher_probabilities"]["finished"] for row in calibration_rows]
                         if candidate is None else candidate.predict_proba(features[calibration])[:, 1])
        schedule, metrics = calibrate(probabilities, labels[calibration], calibration_rows)
        results[name] = {"schedule": schedule, "calibration": metrics}
        print(json.dumps({"name": name, "done": len(results), "total": len(candidates), "calibration": metrics}), flush=True)
    selected = max(results, key=lambda name: score_key(results[name]))
    report = {"scope": "original 4B semantic head calibration, unseen test not evaluated", "provenance": provenance,
              "train": len(train), "calibration": len(calibration), "selected": selected, "results": results}
    if candidates[selected] is not None:
        weight, bias = collapse_linear(candidates[selected])
        expected = candidates[selected].predict_proba(features[calibration])[:, 1]
        logits = features[calibration].astype(np.float64) @ weight + bias
        observed = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
        error = float(np.max(np.abs(expected - observed)))
        if error > 1e-5:
            raise RuntimeError("exported original semantic affine readout changed its probabilities")
        head = {"weight": weight.tolist(), "bias": bias, "causal_schedule": results[selected]["schedule"],
                "original_model_config_sha256": provenance["model_config_sha256"], "export_max_probability_error": error}
        (args.output / "readout.json").write_text(json.dumps(head, indent=2) + "\n")
        report["readout_sha256"] = hashlib.sha256((args.output / "readout.json").read_bytes()).hexdigest()
    (args.output / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected": selected, "calibration": results[selected]["calibration"]}), flush=True)


if __name__ == "__main__":
    main()
