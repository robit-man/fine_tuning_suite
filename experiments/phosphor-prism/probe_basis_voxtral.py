"""Evaluate acoustic-only probes on the staged Voxtral feature snapshot."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from safetensors import safe_open
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from probe_dualturn_holding import verify


def inputs(root, split, pins, corrections):
    name = f"data/{split}.parquet"
    verify(root / name, pins[name])
    columns = ["recording_id", "feature_path", "locale", "seq_len", "steer", "intensity"]
    rows = pq.read_table(root / name, columns=columns).to_pylist()
    grouped = defaultdict(dict)
    recordings = {}
    for row in rows:
        key = row["recording_id"]
        row["feature_path"] = corrections.get(key, row["feature_path"])
        if key in recordings and recordings[key] != row:
            raise ValueError(f"inconsistent labels or features for recording {key}")
        recordings[key] = row
        grouped[row["feature_path"]][key] = row
    features = {}
    for name, members in sorted(grouped.items()):
        if name not in pins or Path(name).parent != Path("features"):
            raise ValueError(f"unexpected feature shard: {name}")
        verify(root / name, pins[name])
        with safe_open(root / name, framework="pt", device="cpu") as shard:
            for key, row in members.items():
                values = shard.get_tensor(key)
                if values.dtype != torch.bfloat16 or values.shape != (row["seq_len"], 3072):
                    raise ValueError(f"feature dimensions or dtype changed: {key}")
                digest = hashlib.sha256(values.view(torch.uint16).numpy()).hexdigest()
                features[key] = (values.float().mean(dim=0).numpy(), digest)
    return list(recordings.values()), features, len(rows)


def evaluate(train, test, train_features, test_features, label):
    if label == "steer":
        # A neutral rendition cannot be expected to sound like its series' target emotion.
        train = [row for row in train if row["intensity"] != "neutral"]
        test = [row for row in test if row["intensity"] != "neutral"]
    train_y, test_y = [row[label] for row in train], [row[label] for row in test]
    if not set(test_y) <= set(train_y):
        raise ValueError(f"test contains unseen {label} labels")
    duration = lambda rows: np.log([[row["seq_len"]] for row in rows])
    acoustic = lambda rows, features: np.stack([features[row["recording_id"]][0] for row in rows])
    base_train, base_test = duration(train), duration(test)
    controls = {"majority": (DummyClassifier(strategy="most_frequent"), base_train, base_test),
                "duration": (make_pipeline(StandardScaler(), RidgeClassifier(class_weight="balanced")), base_train, base_test),
                "pooled_audio": (make_pipeline(StandardScaler(), RidgeClassifier(solver="lsqr", class_weight="balanced")),
                                 acoustic(train, train_features), acoustic(test, test_features))}
    scores = {}
    for arm, (clf, train_x, test_x) in controls.items():
        prediction = clf.fit(train_x, train_y).predict(test_x)
        scores[arm] = {"accuracy": accuracy_score(test_y, prediction),
                       "macro_f1": f1_score(test_y, prediction, average="macro", zero_division=0)}
    return {"train_recordings": len(train), "test_recordings": len(test), "test_classes": len(set(test_y)), "results": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.snapshot
    pins = json.loads((root / "SNAPSHOT.json").read_text())
    repair = root / "HOLDOUT_FEATURE_PATHS.json"
    holdout = json.loads(repair.read_text())
    if pins["repo"] != "vxltxrllc/basis-global-emotions-voxtral-features" or pins["revision"] != holdout["revision"]:
        raise ValueError("holdout path repair must match the exact Voxtral snapshot")
    files = {item["path"]: item for item in pins["files"]}
    train, train_features, train_count = inputs(root, "train", files, {})
    test, test_features, test_count = inputs(root, "test", files, holdout["relative_feature_paths"])
    if train_features.keys() & test_features.keys() or {value[1] for value in train_features.values()} & {
        value[1] for value in test_features.values()
    }:
        raise ValueError("recording ID or exact acoustic features leak across the published split")
    report = {"scope": "local noncommercial CPU feature probes, recording-disjoint; speaker and series overlap unknown",
              "source": pins["repo"], "revision": pins["revision"], "path_repair_sha256": hashlib.sha256(repair.read_bytes()).hexdigest(),
              "train_rows": train_count, "test_rows": test_count, "train_recordings": len(train), "test_recordings": len(test),
              "corrected_test_feature_paths": len(holdout["relative_feature_paths"]),
              "results": {label: evaluate(train, test, train_features, test_features, label) for label in ("intensity", "steer")}}
    with args.out.open("x") as file:
        json.dump(report, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
