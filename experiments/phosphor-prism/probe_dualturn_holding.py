"""Probe end-of-turn versus a within-turn hold at known DualTurn boundaries."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SOURCE = "anyreach-ai/dualturn-otospeech-turn-taking"
SPLITS = ("train", "val", "test")
CHANNELS = (0, 1)
VARIABLES = ("vad", "eot", "hold", "mimi_feat")
HISTORY_FRAMES = 24
FALSE_RELEASE_LIMIT = 0.025


def verify(path, pin):
    size = path.stat().st_size
    if size != pin["bytes"]:
        raise ValueError(f"changed artifact size: {path.name}")
    algorithm = pin["algorithm"]
    if algorithm == "git-blob-sha1":
        digest = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
    elif algorithm == "sha256":
        digest = hashlib.sha256()
    else:
        raise ValueError(f"unsupported artifact digest: {algorithm}")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, lambda: digest)
    if digest.hexdigest() != pin["digest"]:
        raise ValueError(f"changed artifact: {path.name}")


def pool_causal(row):
    frames = row["num_frames"].as_py()
    for ch in CHANNELS:
        own = row[f"vad_ch{ch}"].values.to_numpy()
        partner = row[f"vad_ch{1-ch}"].values.to_numpy()
        ends = row[f"eot_ch{ch}"].values.to_numpy().astype(bool)
        holds = row[f"hold_ch{ch}"].values.to_numpy().astype(bool)
        mimi = row[f"mimi_feat_ch{ch}"].values.to_numpy().reshape(frames, 512)
        if any(vector.size != frames for vector in (own, partner, ends, holds)):
            raise ValueError("unaligned DualTurn frame labels")
        boundary = np.flatnonzero(ends ^ holds)
        boundary = boundary[boundary >= HISTORY_FRAMES]
        prior = boundary[:, None] - np.arange(HISTORY_FRAMES, 0, -1)
        # The labeled boundary provides the candidate time. Every input precedes that frame.
        vad = np.column_stack([signal[prior[:, -width:]].mean(axis=1)
                               for signal in (own, partner) for width in (4, 12, HISTORY_FRAMES)])
        acoustic = mimi[prior[:, -12:]].mean(axis=1, dtype=np.float32)
        yield vad, acoustic, ends[boundary]


def collect(root, count, split, assignments, pins):
    names = sorted(name for name in pins if name.startswith(f"data/{split}-") and name.endswith(".parquet"))
    if not 0 < count <= len(names):
        raise ValueError(f"invalid shard count for {split}")
    names = names[:count]
    features, vectors, labels, sessions = [], [], [], set()
    total_frames = 0
    for name in names:
        path = root / name
        verify(path, pins[name])
        columns = ["session_id", "num_frames", *(f"{value}_ch{ch}" for ch in CHANNELS for value in VARIABLES)]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1, columns=columns):
            row = {field: batch[field][0] for field in columns}
            session = row["session_id"].as_py()
            if session in sessions or assignments[session] != split:
                raise ValueError("repeated session or wrong pinned partition")
            sessions.add(session)
            total_frames += row["num_frames"].as_py()
            for base, acoustic, target in pool_causal(row):
                features.append(base)
                vectors.append(acoustic)
                labels.append(target)
    base = np.concatenate(features)
    combined = np.column_stack((base, np.concatenate(vectors)))
    labels = np.concatenate(labels)
    return {"vad": base, "vad_mimi": combined}, labels, {"sessions": len(sessions), "hours": total_frames / 45_000,
            "boundary_count": len(labels),
            "end_of_turn": int(labels.sum()), "within_turn_hold": int((~labels).sum()),
            "shards": {name: pins[name]["digest"] for name in names}}


def evaluate(logits, truth, cutoff):
    released = logits >= cutoff
    return {"release_recall": float(released[truth].mean()), "held_turn_false_release": float(released[~truth].mean()),
            "precision": float(truth[released].mean()) if released.any() else None,
            "auc": float(roc_auc_score(truth, logits)), "average_precision": float(average_precision_score(truth, logits))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--shards", type=int, nargs=3, metavar=("TRAIN", "VAL", "TEST"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.snapshot
    manifest = json.loads((root / "SNAPSHOT.json").read_text())
    if manifest["repo"] != SOURCE:
        raise ValueError("expected the pinned DualTurn snapshot")
    pins = {item["path"]: item for item in manifest["files"]}
    verify(root / "splits.json", pins["splits.json"])
    assignments = json.loads((root / "splits.json").read_text())["splits"]
    data = {split: collect(root, count, split, assignments, pins) for split, count in zip(SPLITS, args.shards, strict=True)}
    report = {"scope": "local noncommercial CPU probe at known VAD-derived boundaries; no replay, deployable artifact or live gate",
              "repo": SOURCE, "revision": manifest["revision"], "official_split_counts": dict(Counter(assignments.values())),
              "prefix_frames": HISTORY_FRAMES, "frames_per_second": 12.5, "validation_false_release_limit": FALSE_RELEASE_LIMIT,
              "cohorts": {split: data[split][2] for split in SPLITS}, "results": {}}
    train, train_y, _ = data["train"]
    val, val_y, _ = data["val"]
    test, test_y, _ = data["test"]
    for name in train:
        classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1_000, class_weight="balanced"))
        classifier.fit(train[name], train_y)
        val_scores = classifier.decision_function(val[name])
        negatives = np.sort(val_scores[~val_y])
        allowed = int(len(negatives) * FALSE_RELEASE_LIMIT)
        cutoff = float(np.nextafter(negatives[-allowed - 1], np.inf))
        report["results"][name] = {"cutoff": cutoff, "solver_iterations": int(classifier[-1].n_iter_[0]),
                                   "validation": evaluate(val_scores, val_y, cutoff),
                                   "test": evaluate(classifier.decision_function(test[name]), test_y, cutoff)}
    with args.out.open("x") as file:
        json.dump(report, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
