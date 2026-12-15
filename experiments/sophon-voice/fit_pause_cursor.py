"""Use generated text position, punctuation and acoustic history to localize unvoiced gaps."""

import os
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from fit_pause_context import cutoff, dataset, report
from native_pause_support import native_context, native_frame_indices
from sklearn.ensemble import ExtraTreesClassifier
from tokenizers import Tokenizer


def history(x, n):
    a = np.pad(x, ((n - 1, 0), (0, 0)), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(a, n, axis=0)


def inputs(clip, row, tokenizer, joint):
    mel = clip["mel"].T.astype(float)
    # The local spectral profile and changes in the emitted conditioning.
    mu = clip["features"].T.astype(float)
    bands = np.column_stack(
        [
            np.logaddexp.reduce(2 * mel[:, i:j], axis=1) / 2
            for i, j in ((0, 3), (3, 6), (6, 12), (12, 24), (24, 40), (40, 60), (60, 80))
        ]
    )
    motion = np.column_stack([np.linalg.norm(np.diff(x, axis=0, prepend=x[:1]), axis=1) for x in (mu, mel)])
    changes = np.column_stack((bands, bands[:, :1] - bands[:, 1:], motion))
    result = [changes]
    for count in (3, 8):
        local = history(changes, count)
        result.extend((local.mean(-1), local.std(-1)))
    if joint:
        ends = np.arange(1, len(mel) + 1) * 480
        cursor = native_context(row, ends, tokenizer)
        progress, at = native_frame_indices(row, ends)
        elapsed = history(at[:, None], 8)[:, 0, :]
        dwell = (elapsed == at[:, None]).sum(-1)
        pace = np.column_stack([progress[at + 1] - progress[np.maximum(at + 1 - n, 0)] for n in (1, 2, 3)])
        result.extend((cursor, dwell, pace, history(cursor[:, 5:], 8).mean(-1)))
    return np.column_stack(result).astype(np.float32)


def rows_for(plan, split):
    origin = read_pinned(Path(plan["capture"]).parent / "plan.json", plan["source_plan"])
    spec = origin["sets"][split]
    rows = read_pinned(Path(spec["path"]) / "stock/summary.json", spec["pins"]["stock"])["rows"]
    return {r["id"]: r for r in rows}


def matrix(plan, split, tokenizer):
    rows = rows_for(plan, split)
    items = dataset(plan, split)
    ids = sorted(rows)
    data = []
    for key, clip, _ in items:
        joint = inputs(clip, rows[key], tokenizer, True)
        data.append(joint)
    acoustic = inputs(items[0][1], rows[items[0][0]], tokenizer, False).shape[1]
    x = np.vstack(data)
    masks = {k: np.concatenate([ref[k] for _, _, ref in items]) for k in items[0][2]}
    masks["utterance"] = np.concatenate([np.full(len(r["target"]), ids.index(key)) for key, _, r in items])
    return {"acoustic": x[:, :acoustic], "joint": x}, masks


def forest_state(model):
    # Portable numeric tables. No pickle is required to run the trained trees.
    arrays = []
    for estimator in model.estimators_:
        t = estimator.tree_
        counts = t.value[:, 0]
        arrays.append(
            np.column_stack(
                (t.children_left, t.children_right, t.feature, t.threshold, counts[:, 1] / counts.sum(1))
            )
        )
    return {"trees": np.concatenate(arrays), "lengths": np.array(list(map(len, arrays)))}


def predict(state, x):
    if not np.isfinite(x).all() or not len(x):
        raise ValueError("Missing acoustic inputs")
    result = np.zeros(len(x), dtype=float)
    index = np.arange(len(x))
    start = 0
    for length in state["lengths"]:
        nodes = state["trees"][start : start + length]
        at = np.zeros(len(x), dtype=int)
        for _ in range(64):
            inside = nodes[at, 0] >= 0
            if not inside.any():
                break
            current = nodes[at[inside]]
            go = x[index[inside], current[:, 2].astype(int)] > current[:, 3]
            at[inside] = np.where(go, current[:, 1], current[:, 0]).astype(int)
        else:
            raise ValueError("Invalid decision tree")
        result += nodes[at, 4]
        start += length
    if start != len(state["trees"]) or not start:
        raise ValueError("Incomplete forest")
    return result / len(state["lengths"])


def tokenizer_for(plan):
    if digest(Path(plan["tokenizer"])) != plan["tokenizer_sha256"]:
        raise ValueError("Unverified native tokenizer")
    return Tokenizer.from_file(plan["tokenizer"])


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or plan["kind"] != "pause_cursor_v1"
        or plan["primary"] != "joint"
        or plan["folds"] != 4
    ):
        raise ValueError("Expected registered CPU comparison")
    tokenizer = tokenizer_for(plan)
    args.out.mkdir(mode=0o700)
    train, masks = matrix(plan, "train", tokenizer)
    steps = 0
    weights, calibration, thresholds = {}, {}, {}
    for name, x in train.items():

        def fit(mask, x=x):
            model = ExtraTreesClassifier(
                n_estimators=plan["trees"],
                min_samples_leaf=4,
                max_depth=18,
                class_weight="balanced",
                n_jobs=2,
                random_state=plan["seed"],
            )
            return model.fit(x[mask], masks["target"][mask])

        scores = np.full(len(x), np.nan)
        for fold in range(plan["folds"]):
            inside = masks["utterance"] % plan["folds"] == fold
            scores[inside] = fit(~inside).predict_proba(x[inside])[:, 1]
            steps += 1
            print(f"{steps}/10 {name} fold {fold}", flush=True)
        threshold = max(cutoff(scores, masks["speech"], 0.0005), cutoff(scores, ~masks["gap"], 0.0025))
        thresholds[name] = threshold
        calibration[name] = report(scores, threshold, masks)
        final = fit(np.ones(len(x), dtype=bool))
        state = forest_state(final)
        if not np.allclose(predict(state, x), final.predict_proba(x)[:, 1], atol=1e-12, rtol=0):
            raise ValueError("Tree export changed predictions")
        path = args.out / (name + ".npz")
        np.savez_compressed(path, **state)
        weights[name] = digest(path)
        steps += 1
        print(f"{steps}/10 {name} exported", flush=True)
    print("validation started", flush=True)
    validation, mask = matrix(plan, "validation", tokenizer)
    results = {}
    for name, x in validation.items():
        with np.load(args.out / (name + ".npz")) as f:
            results[name] = report(predict(dict(f), x), thresholds[name], mask)
    write_json(
        args.out / "fit.json",
        {
            "code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
            "cutoffs": thresholds,
            "calibration": calibration,
            "weights": weights,
            "validation": results,
            "primary": plan["primary"],
        },
    )
    print("validation complete", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", required=True, type=Path)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
