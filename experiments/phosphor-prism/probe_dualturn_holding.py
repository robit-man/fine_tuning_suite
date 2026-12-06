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
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SOURCE = "anyreach-ai/dualturn-otospeech-turn-taking"
SPLITS = ("train", "val", "test")
CHANNELS = (0, 1)
VARIABLES = ("vad", "eot", "hold", "mimi_feat")
HISTORY_FRAMES = 24
FALSE_RELEASE_LIMIT = 0.025
MLP_PARAMETERS = {"hidden_layer_sizes": (64,), "random_state": 347, "batch_size": 1024, "max_iter": 14}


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


def pool_causal(row, mel_root=None, mel_pins=None, *, temporal_mel=False):
    frames = row["num_frames"].as_py()
    session = row["session_id"].as_py()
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
        mel = None
        temporal = None
        if mel_root is not None:
            filename = f"sessions/{session}/mel_ch{ch}.npy"
            path = mel_root / filename
            verify(path, mel_pins[filename])
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if array.shape != (frames, 512) or array.dtype != np.float16:
                raise ValueError("MelTurn and DualTurn frame shapes differ")
            mel = array[prior[:, -12:]].mean(axis=1, dtype=np.float32)
            if temporal_mel:
                # Each mean uses a distinct part of the same causal 1.92-second history.
                final = array[prior[:, -4:]].mean(axis=1, dtype=np.float32)
                preceding = array[prior[:, -12:-4]].mean(axis=1, dtype=np.float32)
                earlier = array[prior[:, :12]].mean(axis=1, dtype=np.float32)
                temporal = np.column_stack((mel, final - preceding, preceding - earlier))
        yield vad, acoustic, mel, temporal, ends[boundary]


def collect(root, count, split, assignments, pins, mel_root=None, mel_pins=None, *, temporal_mel=False):
    names = sorted(name for name in pins if name.startswith(f"data/{split}-") and name.endswith(".parquet"))
    if not 0 < count <= len(names):
        raise ValueError(f"invalid shard count for {split}")
    names = names[:count]
    features, vectors, mel_vectors, temporal_vectors, labels, sessions = [], [], [], [], [], set()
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
            for base, acoustic, mel, temporal, target in pool_causal(row, mel_root, mel_pins, temporal_mel=temporal_mel):
                features.append(base)
                vectors.append(acoustic)
                if mel is not None:
                    mel_vectors.append(mel)
                if temporal is not None:
                    temporal_vectors.append(temporal)
                labels.append(target)
    base = np.concatenate(features)
    inputs = {"vad": base, "vad_mimi": np.column_stack((base, np.concatenate(vectors)))}
    if mel_root is not None:
        inputs["vad_mel"] = np.column_stack((base, np.concatenate(mel_vectors)))
    if temporal_mel:
        inputs["vad_temporal_mel"] = np.column_stack((base, np.concatenate(temporal_vectors)))
    labels = np.concatenate(labels)
    return inputs, labels, {"sessions": len(sessions), "hours": total_frames / 45_000,
            "boundary_count": len(labels),
            "end_of_turn": int(labels.sum()), "within_turn_hold": int((~labels).sum()),
            "shards": {name: pins[name]["digest"] for name in names}}


def evaluate(logits, truth, cutoff):
    released = logits >= cutoff
    return {"release_recall": float(released[truth].mean()), "held_turn_false_release": float(released[~truth].mean()),
            "precision": float(truth[released].mean()) if released.any() else None,
            "auc": float(roc_auc_score(truth, logits)), "average_precision": float(average_precision_score(truth, logits))}


def calibrated_result(validation_scores, validation_labels, test_scores, test_labels):
    validation_scores = np.asarray(validation_scores, dtype=np.float64)
    test_scores = np.asarray(test_scores, dtype=np.float64)
    negatives = np.sort(validation_scores[~validation_labels])
    allowed = int(len(negatives) * FALSE_RELEASE_LIMIT)
    cutoff = float(np.nextafter(negatives[-allowed - 1], np.inf))
    return {"cutoff": cutoff, "validation": evaluate(validation_scores, validation_labels, cutoff),
            "test": evaluate(test_scores, test_labels, cutoff)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--shards", type=int, nargs=3, metavar=("TRAIN", "VAL", "TEST"), required=True)
    parser.add_argument("--melturn", type=Path, help="Compare an aligned MelTurn derivative on the same named sessions")
    parser.add_argument("--temporal-mel", action="store_true", help="Compare nonlinear pooled and temporal context controls")
    parser.add_argument("--solo-vad-policy", type=Path, help="Export a local caller-only decision probe for offline replay")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.temporal_mel and args.melturn is None:
        parser.error("--temporal-mel requires the aligned --melturn snapshot")
    root = args.snapshot
    manifest = json.loads((root / "SNAPSHOT.json").read_text())
    if manifest["repo"] != SOURCE:
        raise ValueError("expected the pinned DualTurn snapshot")
    pins = {item["path"]: item for item in manifest["files"]}
    verify(root / "splits.json", pins["splits.json"])
    assignments = json.loads((root / "splits.json").read_text())["splits"]
    mel_pins, mel_source = None, None
    if args.melturn is not None:
        mel_source = json.loads((args.melturn / "SNAPSHOT.json").read_text())
        if mel_source["repo"] != "RootAccess4Life/melturn-otospeech":
            raise ValueError("expected the pinned MelTurn snapshot")
        mel_pins = {item["path"]: item for item in mel_source["files"]}
        verify(args.melturn / "splits.json", mel_pins["splits.json"])
        verify(args.melturn / "mel_stats_sources.json", mel_pins["mel_stats_sources.json"])
        if json.loads((args.melturn / "splits.json").read_text())["splits"] != assignments:
            raise ValueError("MelTurn and DualTurn source split registries differ")
        normalization = json.loads((args.melturn / "mel_stats_sources.json").read_text())["sessions"]
        if not normalization or any(assignments[session] != "train" for session in normalization):
            raise ValueError("MelTurn normalization includes non-training sessions")
    data = {split: collect(root, count, split, assignments, pins, args.melturn, mel_pins, temporal_mel=args.temporal_mel)
            for split, count in zip(SPLITS, args.shards, strict=True)}
    report = {"scope": "local noncommercial CPU probe at known VAD-derived boundaries; no replay, deployable artifact or live gate",
              "repo": SOURCE, "revision": manifest["revision"], "official_split_counts": dict(Counter(assignments.values())),
              "prefix_frames": HISTORY_FRAMES, "frames_per_second": 12.5, "validation_false_release_limit": FALSE_RELEASE_LIMIT,
              "cohorts": {split: data[split][2] for split in SPLITS}, "results": {}}
    if mel_source is not None:
        report["mel_source"] = {"repo": mel_source["repo"], "revision": mel_source["revision"],
                                "alignment": mel_source["alignment_with_dualturn"]}
    train, train_y, _ = data["train"]
    val, val_y, _ = data["val"]
    test, test_y, _ = data["test"]
    for name in train:
        if name == "vad_temporal_mel":
            continue
        classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1_000, class_weight="balanced"))
        classifier.fit(train[name], train_y)
        report["results"][name] = calibrated_result(classifier.decision_function(val[name]), val_y,
                                                    classifier.decision_function(test[name]), test_y)
        report["results"][name]["solver_iterations"] = int(classifier[-1].n_iter_[0])
    if args.temporal_mel:
        report["temporal_mel"] = {"windows_frames": [12, 8, 4], "nonlinear_controls": MLP_PARAMETERS}
        for name in ("vad", "vad_mel", "vad_temporal_mel"):
            classifier = make_pipeline(StandardScaler(), MLPClassifier(**MLP_PARAMETERS))
            classifier.fit(train[name], train_y)
            result = calibrated_result(classifier.predict_proba(val[name])[:, 1], val_y,
                                       classifier.predict_proba(test[name])[:, 1], test_y)
            result["solver_iterations"] = int(classifier[-1].n_iter_)
            report["results"][f"{name}_mlp"] = result
    if args.solo_vad_policy is not None:
        classifier = make_pipeline(StandardScaler(), MLPClassifier(**MLP_PARAMETERS))
        classifier.fit(train["vad"][:, :3], train_y)
        result = calibrated_result(classifier.predict_proba(val["vad"][:, :3])[:, 1], val_y,
                                   classifier.predict_proba(test["vad"][:, :3])[:, 1], test_y)
        scale, model = classifier.steps
        descriptor = {"schema": "prism-solo-vad-hold-probe.v1", "window_ms": [320, 960, 1920],
                      "mean": scale[1].mean_.tolist(), "scale": scale[1].scale_.tolist(),
                      "weights": [array.tolist() for array in model[1].coefs_],
                      "biases": [array.tolist() for array in model[1].intercepts_],
                      "minimum_release_probability": result["cutoff"],
                      "training_manifest_sha256": hashlib.sha256((root / "SNAPSHOT.json").read_bytes()).hexdigest()}
        with args.solo_vad_policy.open("x") as file:
            json.dump(descriptor, file, allow_nan=False)
            file.write("\n")
        result["solver_iterations"] = int(model[1].n_iter_)
        report["results"]["caller_vad_mlp"] = result
        report["caller_vad_policy_sha256"] = hashlib.sha256(args.solo_vad_policy.read_bytes()).hexdigest()
    with args.out.open("x") as file:
        json.dump(report, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
