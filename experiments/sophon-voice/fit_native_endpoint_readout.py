"""Fit a causal endpoint readout from archived native frames and measured word clocks."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np
from safetensors.torch import load_file
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_talker_codec_alignment import emitted_codes
from training_suite.sophon_speech import MARKUP


@dataclass(frozen=True)
class Recording:
    key: str
    speaker: str
    last_word: float
    target: float
    stock: float
    ticks: np.ndarray
    cursor: np.ndarray
    frames: np.ndarray
    previous: np.ndarray


def lexical_end(observation, text):
    recognized = [(word, span["end_s"]) for span in observation["word_spans"] for word in words(span["word"])]
    if text and [word for word, _ in recognized[:len(text)]] == text:
        return float(recognized[len(text) - 1][1])
    return None


def native_history(row, path, lookahead):
    if digest(path) != row["latent_sha256"]:
        raise ValueError(f"Original latent replay changed for {row['id']}")
    frames = load_file(path)["frames"].float().numpy()
    clock = row["text_alignment"]
    cursor = np.asarray(clock["pre_step_cursors"])
    if (not len(frames) or len(frames) != len(cursor) or emitted_codes(len(frames)) * 960 != row["replay_samples"]
            or not np.isfinite(frames).all()):
        raise ValueError(f"Original emission clock and saved frames disagree for {row['id']}")
    positions = np.arange(len(cursor))
    start = np.maximum.accumulate(np.where(np.r_[True, cursor[1:] != cursor[:-1]], positions, 0))
    remaining = len(clock["token_ids"]) - 1 - cursor
    ticks = np.array([emitted_codes(step + 1) * 960 / 24_000 for step in positions])
    # Only use signals available once the final native lookahead is in reach.
    keep = remaining <= lookahead
    features = np.stack((remaining, np.log1p(positions - start), ticks), axis=1)
    return ticks[keep], features[keep], frames[keep], frames[np.maximum(0, positions[keep] - 1)]


def load_recordings(args):
    if args.lookahead < 0:
        raise ValueError("The completion lookahead must be nonnegative")
    plan = read_pinned(args.plan, args.plan_sha256)
    panel = read_pinned(args.frozen_panel, args.frozen_panel_sha256)
    frozen = {tuple(words(MARKUP.sub("", text))) for _, _, text in panel}
    partitions = {"train": [], "validation": []}
    excluded = Counter()
    voice = None
    for source in plan["sources"]:
        directory = Path(source["stock"])
        capture = read_pinned(directory / "summary.json", source["summary_sha256"])
        identity = read_pinned(directory / "source.json", source["source_sha256"])
        if voice is None:
            voice = identity["voice_sha256"]
        if (identity.get("arm", "stock") != "stock" or identity["voice_sha256"] != voice
                or capture["completed"] != capture["replay_exact"] or len(capture["rows"]) != capture["completed"]):
            raise ValueError("Endpoint targets require exact stock replays with one pinned voice")
        index = {row["id"]: row for row in capture["rows"]}
        base = directory.parent
        timing = read_pinned(base / "ctc/summary.json", source["ctc_sha256"])
        clocks = {(row["parent"], row["label"]): row for row in timing["rows"]}
        split_path = next(path for path in (base / "split.json", base / "panel/folds.json")
                          if path.is_file() and digest(path) == source["split_sha256"])
        split = read_pinned(split_path, source["split_sha256"])
        for part, entries in split.get("groups", split).items():
            for key in entries:
                row = index[key]
                text = words(row["tagged_text"])
                if not text or tuple(text) in frozen:
                    excluded["empty_or_frozen_text"] += 1
                    continue
                human, native = (clocks[key, label] for label in ("human", "native"))
                ends = [lexical_end(item, text) for item in (human, native)]
                if None in ends:
                    excluded["inexact_word_prefix"] += 1
                    continue
                human_word, native_word = ends
                stock_end = row["replay_samples"] / 24_000
                deadline = native_word + (human["seconds"] - human_word)
                if (native["hash"] != row["waveform_sha256"] or not row["native_replay_exact"]
                        or abs(native["seconds"] - stock_end) > 1e-6 or not 0 < human_word <= human["seconds"]
                        or not 0 < native_word <= deadline <= stock_end):
                    raise ValueError(f"Missing or inconsistent original word clock for {key}")
                history = native_history(row, directory / f"{key}.safetensors", args.lookahead)
                partitions[part].append(Recording(key, human["speaker"], native_word, deadline, stock_end, *history))
    if not all(partitions.values()) or set(row.speaker for row in partitions["train"]) & set(
            row.speaker for row in partitions["validation"]):
        raise ValueError("The component comparison requires disjoint speakers and complete timing partitions")
    if any(not len(row.ticks) for rows in partitions.values() for row in rows):
        raise ValueError("A stock utterance never reached the native completion lookahead")
    return partitions, excluded, voice


def inputs(row, pca):
    if pca is None:
        return row.cursor
    current = pca.transform(row.frames)
    previous = pca.transform(row.previous)
    return np.column_stack((row.cursor, current, current - previous))


def train(rows, acoustic):
    pca = (PCA(n_components=16, whiten=True, svd_solver="randomized", random_state=0).fit(
        np.concatenate([row.frames for row in rows])) if acoustic else None)
    matrix = np.concatenate([inputs(row, pca) for row in rows])
    targets = np.concatenate([row.ticks >= row.target for row in rows])
    weights = np.concatenate([np.full(len(row.ticks), 1 / len(row.ticks)) for row in rows])
    scaler = StandardScaler().fit(matrix, sample_weight=weights)
    # Normalize weights to one per frame on average while balancing utterance lengths.
    model = LogisticRegression(C=.25, class_weight="balanced", max_iter=300).fit(
        scaler.transform(matrix), targets, sample_weight=weights / weights.mean())
    return pca, scaler, model


def predict(model, row):
    pca, scaler, classifier = model
    return classifier.predict_proba(scaler.transform(inputs(row, pca)))[:, 1]


def evaluate(rows, probabilities, threshold):
    decisions = []
    for row, posterior in zip(rows, probabilities, strict=True):
        crossing = np.flatnonzero(posterior >= threshold)
        stop = float(row.ticks[crossing[0]]) if len(crossing) else row.stock
        decisions.append({"id": row.key, "last_word_s": row.last_word, "target_s": row.target,
                          "stock_end_s": row.stock, "estimated_end_s": stop})
    result = {"mean_absolute_timing_error_s": mean(abs(row["estimated_end_s"] - row["target_s"]) for row in decisions),
              "before_last_word": sum(row["estimated_end_s"] < row["last_word_s"] for row in decisions),
              "before_recorded_tail": sum(row["estimated_end_s"] < row["target_s"] for row in decisions),
              "earlier_than_stock": sum(row["estimated_end_s"] < row["stock_end_s"] for row in decisions)}
    return result, decisions


def score_model(training, validation, acoustic, *, preserve_calibration_tail=False):
    folds = [None] * len(training)
    for fit, held in GroupKFold(n_splits=5).split(training, groups=[row.speaker for row in training]):
        model = train([training[index] for index in fit], acoustic)
        for index in held:
            folds[index] = predict(model, training[index])
    thresholds = np.unique(np.r_[np.concatenate(folds), 2.])
    safe = []
    safety_metric = "before_recorded_tail" if preserve_calibration_tail else "before_last_word"
    for threshold in thresholds:
        score, _ = evaluate(training, folds, threshold)
        if score[safety_metric] == 0:
            safe.append((score["mean_absolute_timing_error_s"], -threshold))
    _, descending = min(safe)
    threshold = float(-descending)
    checkpoint = train(training, acoustic)
    scores, decisions = evaluate(validation, [predict(checkpoint, row) for row in validation], threshold)
    pca, scaler, model = checkpoint
    weights = {"mean": scaler.mean_, "scale": scaler.scale_, "weight": model.coef_, "bias": model.intercept_}
    if pca is not None:
        weights.update(pca_mean=pca.mean_, pca_components=pca.components_, pca_variance=pca.explained_variance_)
    return {"threshold": threshold, "training_folds_error_s": min(safe)[0], "validation": scores,
            "validation_cases": decisions}, weights


def main(args):
    corpus, excluded, voice = load_recordings(args)
    train_rows, validation = corpus["train"], corpus["validation"]
    print(f"Verified {len(train_rows)} training and {len(validation)} speaker-disjoint validation recordings.", flush=True)
    stock, _ = evaluate(validation, [np.zeros(len(row.ticks)) for row in validation], 2.)
    artifacts = {}
    results = {}
    for view in ("cursor", "cursor_and_frames"):
        results[view], weights = score_model(train_rows, validation, acoustic=view == "cursor_and_frames",
                                             preserve_calibration_tail=args.preserve_calibration_tail)
        artifacts.update({f"{view}_{name}": value for name, value in weights.items()})
        print(f"Scored {view} on {len(validation)} validation recordings.", flush=True)
    args.out.mkdir(mode=0o700, exist_ok=True)
    checkpoint = args.out / "endpoint-readouts.npz"
    np.savez(checkpoint, **artifacts)
    acoustic = results["cursor_and_frames"]["validation"]
    advance = (acoustic["before_last_word"] == 0 and acoustic["earlier_than_stock"] > 0
               and acoustic["mean_absolute_timing_error_s"] < min(
                   stock["mean_absolute_timing_error_s"], results["cursor"]["validation"]["mean_absolute_timing_error_s"]))
    write_json(args.out / "comparison.json", {
        "scope": "Offline acoustic endpoint decision using original native frames and the recorded human phrase tail",
        "plan_sha256": args.plan_sha256, "frozen_panel_sha256": args.frozen_panel_sha256, "voice_sha256": voice,
        "training_recordings": len(train_rows), "validation_recordings": len(validation), "excluded": dict(excluded),
        "lookahead": args.lookahead, "stock": stock, "views": results,
        "preserve_calibration_tail": args.preserve_calibration_tail, "development_recheck": args.development_recheck,
        "meets_component_timing_gate": advance, "qualifies_for_native_replay": advance and not args.development_recheck,
        "checkpoint_sha256": digest(checkpoint),
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("plan", "frozen-panel", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("plan-sha256", "frozen-panel-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--lookahead", type=int, required=True)
    parser.add_argument("--preserve-calibration-tail", action="store_true",
                        help="Require the timing threshold to preserve the measured human tail in every calibration recording")
    parser.add_argument("--development-recheck", action="store_true",
                        help="Record timing evidence without qualifying a checkpoint on a previously scored split")
    main(parser.parse_args())
