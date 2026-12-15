"""Cross-fit gap estimates using within-step text timing and bounded local acoustics."""

import os
from argparse import ArgumentParser
from pathlib import Path

import fit_pause_cursor as cursor
import fit_pause_window as window
import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from audit_pause_events import distance
from fit_pause_context import dataset
from native_pause_support import emitted_codes, native_frame_indices
from sklearn.ensemble import ExtraTreesClassifier


def movement(row, tokenizer, n):
    """Use only the available advance step and earlier steps. The entire input text is known."""
    ids = np.arange(n)
    progress, at = native_frame_indices(row, (ids + 1) * 480)
    boundaries = 2 * emitted_codes(np.arange(len(progress)))
    start = boundaries[at]
    fraction = (ids + 0.5 - start) / (boundaries[at + 1] - start)
    speed = progress[at + 1] - progress[at]
    location = progress[at] + speed * fraction
    tokens = row["text_alignment"]["token_ids"]
    pre = np.asarray(row["text_alignment"]["pre_step_cursors"])[at]
    text = [tokenizer.decode([k], skip_special_tokens=True) for k in tokens]
    marks = np.array(
        [
            [int(any(c in ".?!…" for c in t) and not any(c.isdigit() for c in t)), int(any(c in ",;:—" for c in t))]
            for t in text
        ]
    )
    same = ids - np.maximum.accumulate(np.where(np.r_[True, pre[1:] != pre[:-1]], ids, 0))
    parts = [
        fraction,
        speed,
        location - pre,
        progress[at] - pre,
        progress[at + 1] - pre,
        np.minimum(same, 40),
        location - progress[np.maximum(at - 1, 0)],
    ]
    for breaks in (marks.any(1), marks[:, 0].astype(bool), marks[:, 1].astype(bool)):
        where = np.flatnonzero(breaks)
        if len(where):
            # The positions are sorted. Ties go to the earlier mark.
            idx = np.searchsorted(where, location)
            lo = where[np.maximum(0, idx - 1)]
            hi = where[np.minimum(len(where) - 1, idx)]
            nearby = np.where(np.abs(location - lo) <= np.abs(location - hi), lo, hi)
            diff = location - nearby
            parts.extend([np.clip(diff, -3, 3), np.minimum(np.abs(diff), 3), np.clip(pre - nearby, -3, 3)])
        else:
            parts.extend([np.full(n, 4.0)] * 3)
    return np.column_stack(parts)


def features(mel, conditioning, ends, row, tokenizer):
    """The first prefix touching a frame fixes its entire right context."""
    x = mel.T.astype(float)
    if (
        mel.shape != conditioning.shape
        or mel.shape[0] != 80
        or not all(np.isfinite(t).all() for t in (mel, conditioning))
    ):
        raise ValueError("Unexpected acoustic input")
    ids = np.arange(len(x))
    last = window.first_access(len(x), ends)

    def norm(a, b):
        return np.logaddexp.reduce(2 * x[:, a:b], axis=1) / 2

    def delta(arr):
        return np.linalg.norm(np.diff(arr, axis=0, prepend=arr[:1]), axis=1)

    low = norm(0, 3)
    speech = norm(3, 60)
    bands = np.column_stack(
        [low, speech, norm(60, 80), low - speech, delta(x), delta(conditioning.T.astype(float))]
    )
    parts = [movement(row, tokenizer, len(x)), bands, norm(3, 10), norm(10, 30), norm(30, 60), x[:, 0] - x[:, 2]]
    for shift in (3, 8):
        before = bands[np.maximum(ids[:, None] - np.arange(shift), 0)]
        after = bands[np.minimum(ids[:, None] + np.arange(shift), last[:, None])]
        for arr in (before, after):
            parts.extend([arr.mean(1), arr.std(1), arr[:, -1] - bands])
    return np.column_stack(parts).astype(np.float32)


def matrix(plan, split):
    if split not in ("train", "validation"):
        raise ValueError("Final group closed")
    rows = cursor.rows_for(plan, split)
    vocab = cursor.tokenizer_for(plan)
    items = dataset(plan, split)
    keys = sorted(rows)
    blocks = []
    for key, clip, _ in items:
        ends = clip["windows"][:, 1]
        full = features(clip["mel"], clip["features"], ends, rows[key], vocab)
        for i, n in enumerate(ends):
            prefix = features(clip["mel"][:, :n], clip["features"][:, :n], ends[: i + 1], rows[key], vocab)
            if not np.array_equal(full[:n], prefix):
                raise ValueError("Unavailable decoder features")
        blocks.append(full)
    labels = {k: np.concatenate([r[k] for _, _, r in items]) for k in items[0][2]}
    labels["utterance"] = np.concatenate([np.full(len(r["gap"]), keys.index(key)) for key, _, r in items])
    labels["distance"] = np.concatenate([distance(r["speech"]) for _, _, r in items])
    return np.vstack(blocks), labels


def importance(masks):
    # Weight the center of a supported gap more strongly. Protected frames keep their full cost.
    return np.where(masks["gap"], np.clip(masks["distance"] / 4, 0.25, 1.0), 1.0)


def train(x, labels, name, plan, out, offset):
    y = labels["gap"]
    weights = importance(labels) if name == "distance" else np.ones(len(y))
    scores = np.full(len(y), np.nan)
    for step in range(plan["folds"] + 1):
        test = labels["utterance"] % plan["folds"] == step
        model = ExtraTreesClassifier(
            n_estimators=plan["trees"],
            min_samples_leaf=4,
            max_depth=18,
            class_weight="balanced",
            n_jobs=2,
            random_state=plan["seed"],
        ).fit(x[~test], y[~test], sample_weight=weights[~test])
        state = cursor.forest_state(model)
        if step < plan["folds"]:
            scores[test] = cursor.predict(state, x[test])
        else:
            path = out / (name + ".npz")
            np.savez_compressed(path, **state)
            with np.load(path, allow_pickle=False) as f:
                if not np.allclose(cursor.predict(dict(f), x), model.predict_proba(x)[:, 1], rtol=0, atol=1.0e-12):
                    raise ValueError("Export changed probabilities")
        print(f"{offset + step + 1}/10 {name} {step}", flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("Missing training predictions")
    cutoff = window.calibrate(scores, labels)
    return {"threshold": cutoff, "weights": digest(path), "crossfit": window.assess(scores, cutoff, labels)}, scores


def registered(plan):
    root = Path(plan["source_dir"])
    fit = read_pinned(root / "support-ordered/fit.json", plan["parent"])
    prior = read_pinned(root / "support-ordered-plan.json", fit["plan_sha256"])
    if (
        plan["kind"] != "pause_phase_v1"
        or plan["folds"] != 4
        or plan["primary"] != "distance"
        or plan["trees"] != 160
        or any(
            plan[k] != prior[k] for k in ("capture", "summary", "source_plan", "tokenizer_sha256", "seed", "folds")
        )
    ):
        raise ValueError("Different training data or protocol")


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Expected CPU fitting")
    plan = read_pinned(args.plan, args.plan_sha256)
    registered(plan)
    args.out.mkdir(mode=0o700)
    x, masks = matrix(plan, "train")
    arms = {}
    scores = {}
    for i, name in enumerate(("uniform", "distance")):
        arms[name], scores[name] = train(x, masks, name, plan, args.out, i * 5)
    cache = args.out / "training.npz"
    np.savez_compressed(cache, **scores)
    permitted = all(arms[plan["primary"]]["crossfit"]["checks"].values())
    if permitted:
        print("validation started", flush=True)
        val, labels = matrix(plan, "validation")
        for arm, data in arms.items():
            path = args.out / (arm + ".npz")
            if digest(path) != data["weights"]:
                raise ValueError("Classifier changed")
            with np.load(path, allow_pickle=False) as f:
                data["validation"] = window.assess(cursor.predict(dict(f), val), data["threshold"], labels)
    write_json(
        args.out / "fit.json",
        {
            "code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
            "predictions": digest(cache),
            "arms": arms,
            "opened_validation": permitted,
            "passes": permitted and all(arms[plan["primary"]]["validation"]["checks"].values()),
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
