"""Learn short onset positions from native mel prefixes, with disjoint script calibration and scoring."""

import os
from argparse import ArgumentParser
from pathlib import Path

import build_attack_targets as targets
import fit_pause_cursor as cursor
import fit_pause_window as window
import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from fit_pause_phase import movement
from native_pause_support import emitted_codes, native_frame_indices
from sklearn.ensemble import ExtraTreesClassifier

GUARDS = ("frication", "quiet", "uncertain", "consonant")


def adjacent(mask, take):
    if mask.ndim != 1 or take.shape != mask.shape:
        raise ValueError("Require a recording index for each frame")
    same = take[:-1] == take[1:]
    result = mask.copy()
    result[1:] |= mask[:-1] & same
    result[:-1] |= mask[1:] & same
    return result


def text_inputs(row, tokenizer, n):
    terms = [tokenizer.decode([t], skip_special_tokens=True) for t in row["text_alignment"]["token_ids"]]
    # The input text is already known. Use only advance information through this step.
    starts = np.array([bool(s and s[0].isspace() and s.strip() and s.strip()[0].isalpha()) for s in terms])
    vowel = np.array([s.strip().lower().startswith(("a", "e", "i", "o", "u")) for s in terms])
    progress, at = native_frame_indices(row, (np.arange(n) + 1) * 480)
    bounds = 2 * emitted_codes(np.arange(len(progress)))
    fraction = (np.arange(n) + 0.5 - bounds[at]) / (bounds[at + 1] - bounds[at])
    position = progress[at] + fraction * (progress[at + 1] - progress[at])
    result = [movement(row, tokenizer, n)]
    for mask in (starts, starts & vowel, starts & ~vowel):
        indices = np.flatnonzero(mask)
        if not len(indices):
            result.append(np.full((n, 2), 5.0))
            continue
        d = position[:, None] - indices
        distance = d[np.arange(n), abs(d).argmin(axis=1)]
        result.append(np.column_stack((distance.clip(-5, 5), abs(distance).clip(0, 5))))
    return np.column_stack(result).astype(np.float32)


def acoustics(mel, ends):
    last = window.first_access(mel.shape[1], ends)
    t = np.arange(len(last))
    x = mel.T.astype(float)
    bands = np.column_stack([np.logaddexp.reduce(2 * x[:, i : i + 5], axis=1) / 2 for i in range(0, 80, 5)])
    change = bands - bands[np.maximum(0, t - 1)]
    future = bands[np.minimum(t + 1, last)] - bands
    return np.column_stack((window.profile(mel, ends, True), bands, change, future)).astype(np.float32)


def append_progress(original, traced):
    keys = (
        "id",
        "waveform_sha256",
        "latent_sha256",
        "text_alignment",
        "native_adapter_plans",
        "native_decoder_batches",
        "tagged_text",
        "native_replay_exact",
    )
    if not original["native_replay_exact"] or any(original[k] != traced[k] for k in keys):
        raise ValueError("Fractional trace does not match stock")
    return {**original, "advance_dynamics": traced["advance_dynamics"]}


def load(root, plan):
    data = read_pinned(root / "targets.json", plan["targets"])
    origin = read_pinned(root / "target-plan.json", data["plan_sha256"])
    native = read_pinned(root / "native/summary.json", origin["native"])
    schedule = read_pinned(root / "native-plan.json", native["plan_sha256"])
    if data["code_sha256"] != digest(Path(targets.__file__)) or native["exact"] != len(data["rows"]):
        raise ValueError("Different frame supervision")
    compat = read_pinned(Path(plan["trace"]), plan["trace_sha256"])
    if not compat["compatible"] or compat["cases"] != compat["matches"]:
        raise ValueError("Incompatible traces")
    traced = read_pinned(Path(compat["trace_summary_file"]), compat["trace_summary_sha256"])
    extra = {r["id"]: r for r in traced["rows"]}
    schedules = {}
    for group in schedule["groups"]:
        for r in read_pinned(Path(group["path"]) / "summary.json", group["summary"])["rows"]:
            if "advance_dynamics" not in r:
                if group["summary"] != compat["stock_sha256"] or group["source"] != compat["stock_source_sha256"]:
                    raise ValueError("Missing compatible timing evidence")
                r = append_progress(r, extra[r["id"]])
            schedules[r["waveform_sha256"]] = r
    tokenizer = cursor.tokenizer_for(plan)
    rows = data["rows"]
    families = sorted({r["family"] for r in rows})
    splits = {
        name: i % plan["folds"]
        for i, name in enumerate(np.random.default_rng(plan["seed"]).permutation(families).tolist())
    }
    x, text, labels = [], [], []
    for i, (item, record) in enumerate(zip(rows, native["rows"], strict=True)):
        if any(item[k] != v for k, v in record.items()):
            raise ValueError("Changed mel assignment")
        path = root / "native" / (item["sha256"] + ".npz")
        if digest(path) != item["mel_sha256"]:
            raise ValueError("Changed acoustic input")
        with np.load(path, allow_pickle=False) as f:
            mel, ends = f["mel"], f["windows"][:, 1]
        n = item["frames"]
        features = acoustics(mel, ends)
        for j, stop in enumerate(ends):
            if not np.array_equal(features[:stop], acoustics(mel[:, :stop], ends[: j + 1])):
                raise ValueError("Unavailable acoustic context")
        x.append(features)
        text.append(text_inputs(schedules[item["sha256"]], tokenizer, n))
        masks = {k: np.zeros(n, bool) for k in item["masks"]}
        for k, indices in item["masks"].items():
            masks[k][indices] = True
        labels.append({**masks, "fold": np.full(n, splits[item["family"]]), "take": np.full(n, i)})
    mask = {k: np.concatenate([r[k] for r in labels]) for k in labels[0]}
    mask["guard"] = np.logical_or.reduce([mask[k] for k in GUARDS])
    mask["near"] = adjacent(mask["positive"], mask["take"])
    if (mask["guard"] & mask["positive"]).any():
        raise ValueError("Protected training target")
    acoustic = np.vstack(x)
    return {"joint": np.column_stack((acoustic, np.vstack(text))), "acoustic": acoustic}, mask, splits


def cutoff(scores, guard, near):
    if not np.isfinite(scores).all() or not guard.any() or not (~near).any():
        raise ValueError("Invalid calibration inputs")
    return float(max(scores[guard].max(), np.quantile(scores[~near], 0.995, method="higher")))


def report(chosen, masks):
    near = masks["near"]
    target = masks["positive"]
    coverage = adjacent(chosen, masks["take"]) & target
    result = {
        "frames": len(target),
        "selected": int(chosen.sum()),
        "targets": int(target.sum()),
        "reached": int(coverage.sum()),
        "direct": int((chosen & target).sum()),
        "near": int((chosen & near).sum()),
        "protection": {k: {"frames": int(masks[k].sum()), "hits": int((chosen & masks[k]).sum())} for k in GUARDS},
    }
    checks = {
        "coverage": result["reached"] >= result["targets"] * 0.5 > 0,
        "direct": result["direct"] >= result["targets"] * 0.25 > 0,
        "precision": result["near"] >= result["selected"] * 0.25 > 0,
    }
    for k, v in result["protection"].items():
        checks[k] = v["frames"] > 0 and v["hits"] <= v["frames"] * (0 if k == "consonant" else 0.001)
    return {**result, "checks": checks, "passes": all(checks.values())}


def fit_arm(x, masks, plan, folder, key, step):
    positive = masks["positive"]
    support = masks["near"] & ~masks["guard"]
    # Train on a one-frame tolerance. Emphasize exact positions and protected negatives.
    weight = np.where(positive, 3.0, np.where(masks["guard"], 3.0, 1.0))

    def train(idx):
        if not positive[idx].any() or not masks["guard"][idx].any():
            raise ValueError("Missing class")
        model = ExtraTreesClassifier(
            n_estimators=plan["trees"],
            random_state=plan["seed"],
            n_jobs=3,
            max_depth=18,
            min_samples_leaf=3,
            class_weight="balanced",
        ).fit(x[idx], support[idx], sample_weight=weight[idx])
        state = cursor.forest_state(model)
        preds = cursor.predict(state, x)
        np.testing.assert_allclose(preds, model.predict_proba(x)[:, 1], rtol=1e-12, atol=1e-12)
        return state, preds

    scores = np.full(len(x), np.nan)
    chosen = np.zeros(len(x), bool)
    checkpoints = []
    for i in range(plan["folds"]):
        test = masks["fold"] == i
        cal = masks["fold"] == (i + 1) % plan["folds"]
        _, p = train(~(test | cal))
        threshold = cutoff(p[cal], masks["guard"][cal], masks["near"][cal])
        scores[test] = p[test]
        chosen[test] = p[test] > threshold
        checkpoints.append(
            {
                "test": i,
                "calibration": (i + 1) % plan["folds"],
                "cutoff": threshold,
                "targets": int(positive[test].sum()),
                "selected": int(chosen[test].sum()),
            }
        )
        print(f"{step + i + 1}/12 {key} test fold {i}", flush=True)
    thresholds = cutoff(scores, masks["guard"], masks["near"])
    state, _ = train(np.ones(len(x), bool))
    file = folder / (key + ".npz")
    np.savez_compressed(file, **state)
    print(f"{step + 6}/12 {key} all families", flush=True)
    return (
        {"folds": checkpoints, "crossfit": report(chosen, masks), "threshold": thresholds, "weights": digest(file)},
        scores,
        chosen,
    )


def run(args):
    plan = read_pinned(args.root / "fit-plan.json", args.plan_sha256)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or (
        plan["kind"],
        plan["folds"],
        plan["trees"],
        plan["primary"],
    ) != ("attack_selector_v1", 5, 160, "joint"):
        raise ValueError("Unexpected protocol")
    x, masks, splits = load(args.root, plan)
    args.out.mkdir(mode=0o700)
    models, predictions = {}, {}
    for i, (name, features) in enumerate(x.items()):
        models[name], predictions[name], predictions[name + "_selected"] = fit_arm(
            features, masks, plan, args.out, name, 6 * i
        )
    file = args.out / "predictions.npz"
    np.savez_compressed(file, **masks, **predictions)
    write_json(
        args.out / "fit.json",
        {
            "code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
            "folds": splits,
            "arms": models,
            "passes": models[plan["primary"]]["crossfit"]["passes"],
            "predictions_sha256": digest(file),
            "scope": plan["scope"],
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
