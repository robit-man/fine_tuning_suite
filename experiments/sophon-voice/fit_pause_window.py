"""Learn pause structure within the mel prefix available when each frame first reaches HiFT."""

import os
from argparse import ArgumentParser
from pathlib import Path

import fit_pause_cursor as cursor
import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from fit_pause_context import cutoff, dataset, report
from sklearn.ensemble import ExtraTreesClassifier


def first_access(length, ends):
    ends = np.asarray(ends)
    if (
        not length
        or ends.ndim != 1
        or not len(ends)
        or ends.dtype.kind not in "iu"
        or ends[0] < 1
        or ends[-1] != length
        or (ends[1:] < ends[:-1]).any()
    ):
        raise ValueError("Incomplete vocoder schedule")
    return ends[np.searchsorted(ends, np.arange(length), side="right")].astype(int) - 1


def profile(mel, ends, available):
    """Use local changes in energy and spectral shape. Freeze each decision at first access."""
    mel = mel.T.astype(float)
    if mel.shape[1] != 80 or not np.isfinite(mel).all():
        raise ValueError("Invalid spectral input")
    ids = np.arange(len(mel))
    last = first_access(len(ids), ends)

    def total(a, b):
        return np.logaddexp.reduce(2 * mel[:, a:b], axis=1) / 2

    low = total(0, 3)
    speech = total(3, 60)
    high = total(60, 80)
    power = total(0, 80)
    fractions = np.exp(2 * (mel - power[:, None]))
    centroid = fractions @ np.arange(80)
    entropy = -(fractions * np.log(np.maximum(fractions, 1.0e-15))).sum(axis=1)
    x = np.column_stack(
        (low, speech, high, power, low - speech, high - speech, centroid, entropy, mel[:, 0] - mel[:, 2])
    )
    parts = [x]
    for offset in (2, 5, 10):
        left = np.maximum(ids - offset, 0)
        right = np.minimum(ids + offset, last) if available else ids
        idx = np.minimum(np.maximum(ids[:, None] + np.arange(-offset, offset + 1), 0), right[:, None])
        around = x[idx]
        parts.extend((around.mean(1), around.std(1), around.max(1) - x, x - around.min(1), x[left] - x))
        if available:
            parts.extend((x[right] - x, (right - ids)[:, None]))
    return np.column_stack(parts).astype(np.float32)


def features(clip, row, tokenizer, arm):
    joint = cursor.inputs(clip, row, tokenizer, True)
    extra = profile(clip["mel"], clip["windows"][:, 1], arm == "available")
    return np.column_stack((joint, extra))


def matrix(plan, split, tokenizer):
    if split not in ("train", "validation"):
        raise ValueError("No final split")
    rows = cursor.rows_for(plan, split)
    ids = sorted(rows)
    items = dataset(plan, split)
    blocks = {name: [] for name in ("trailing", "available")}
    for key, clip, _ in items:
        ends = clip["windows"][:, 1]
        full = profile(clip["mel"], ends, True)
        for i, n in enumerate(ends):
            prefix = profile(clip["mel"][:, :n], ends[: i + 1], True)
            if not np.array_equal(full[:n], prefix):
                raise ValueError("Unavailable acoustic context")
        for arm, values in blocks.items():
            values.append(features(clip, rows[key], tokenizer, arm))
    masks = {k: np.concatenate([r[k] for _, _, r in items]) for k in items[0][-1]}
    masks["utterance"] = np.concatenate([np.full(len(r["gap"]), ids.index(key)) for key, _, r in items])
    return {k: np.vstack(v) for k, v in blocks.items()}, masks


def assess(scores, threshold, masks):
    stats = report(scores, threshold, masks)
    stats["checks"].update(
        half_sites=stats["found"] >= 0.5 * stats["sites"] > 0,
        quarter_frames=stats["correct"] >= 0.25 * stats["targets"] > 0,
    )
    return stats


def calibrate(held, masks):
    return max(cutoff(held, masks["speech"], 0.0005), cutoff(held, ~masks["gap"], 0.0025))


def fit_export(plan, x, masks, labels, folder, name, step):
    def fit(indices):
        clf = ExtraTreesClassifier(
            n_estimators=plan["trees"],
            min_samples_leaf=4,
            max_depth=18,
            class_weight="balanced",
            n_jobs=2,
            random_state=plan["seed"],
        )
        return clf.fit(x[indices], labels[indices])

    held = np.full(len(x), np.nan)
    for fold in range(4):
        keep = masks["utterance"] % 4 == fold
        model = fit(~keep)
        # Always sum in tree order. Parallel additions can move a score across a strict cutoff.
        held[keep] = cursor.predict(cursor.forest_state(model), x[keep])
        if not np.allclose(held[keep], model.predict_proba(x[keep])[:, 1], atol=1.0e-12, rtol=0):
            raise ValueError("Fold probabilities diverged")
        step += 1
        print(f"{step}/10 {name} fold {fold}", flush=True)
    if not np.isfinite(held).all():
        raise ValueError("Incomplete predictions")

    model = fit(np.ones(len(x), dtype=bool))
    file = folder / (name + ".npz")
    np.savez_compressed(file, **cursor.forest_state(model))
    with np.load(file, allow_pickle=False) as f:
        actual = cursor.predict(dict(f), x)
    if not np.allclose(actual, model.predict_proba(x)[:, 1], atol=1.0e-12, rtol=0):
        raise ValueError("Export changed predictions")
    print(f"{step + 1}/10 {name} export", flush=True)
    return held, digest(file)


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    previous = read_pinned(args.plan.parent / "cursor/fit.json", plan["baseline"])
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or plan["kind"] != "pause_window_v1"
        or plan["primary"] != "available"
        or plan["folds"] != 4
        or plan["trees"] != 128
        or previous["code_sha256"] != digest(Path(cursor.__file__))
    ):
        raise ValueError("Wrong protocol")
    origin = read_pinned(args.plan.parent / "cursor-plan.json", previous["plan_sha256"])
    if any(origin[k] != plan[k] for k in ("source_plan", "summary", "tokenizer_sha256", "seed", "folds")):
        raise ValueError("Corpus or split changed")
    tokenizer = cursor.tokenizer_for(plan)
    args.out.mkdir(mode=0o700)
    train, masks = matrix(plan, "train", tokenizer)
    result = {}
    for i, (name, x) in enumerate(train.items()):
        held, weight_pin = fit_export(plan, x, masks, masks["target"], args.out, name, i * 5)
        threshold = calibrate(held, masks)
        result[name] = {
            "weight_sha256": weight_pin,
            "threshold": threshold,
            "crossfit": assess(held, threshold, masks),
        }
    print("validation started", flush=True)
    validation, masks = matrix(plan, "validation", tokenizer)
    for name, x in validation.items():
        info = result[name]
        with np.load(args.out / (name + ".npz"), allow_pickle=False) as f:
            scores = cursor.predict(dict(f), x)
        info["validation"] = assess(scores, info["threshold"], masks)
        info["passes"] = all(all(info[k]["checks"].values()) for k in ("crossfit", "validation"))
    write_json(
        args.out / "fit.json",
        {
            "plan_sha256": args.plan_sha256,
            "code_sha256": digest(Path(__file__)),
            "arms": result,
            "passes": result[plan["primary"]]["passes"],
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", required=True, type=Path)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", required=True, type=Path)
    run(cli.parse_args())
