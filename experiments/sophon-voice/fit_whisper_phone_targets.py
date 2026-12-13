"""Distill checked two-strength phone updates into the causal native whisper head."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from audit_opening_breath import digest, read_pinned, write_json
from compare_expanded_whisper_spectrum import smooth_spectral_weights
from fit_native_whisper_spectrum import SpectralStreamState, WhisperVoicingGuard, apply_adapter, frame_context, input_file


def original_residual(mel, weights, plan, protect):
    return (apply_adapter(mel, weights, plan["max_log_mel_delta"], plan["inactive_log_mel_margin"],
                          causal_floor=plan["activity_floor_log_mel"], state=SpectralStreamState(), guard=protect) - mel).numpy()


def fit_correction(examples, alpha):
    actors = Counter(row["actor"] for row in examples)
    features, deltas, weights = [], [], []
    for row in examples:
        active = np.any(row["original"] != 0, axis=0)
        if not active.any():
            raise ValueError(f"No guarded correction frames for {row['id']}")
        x = frame_context(row["mel"].T.numpy())[active]
        y = (row["target"] - row["original"]).T[active]
        weight = 1.0 / (len(actors) * actors[row["actor"]] * len(x))
        features.extend(x)
        deltas.extend(y)
        weights.extend([weight] * len(x))
    x, y, weight = map(np.asarray, (features, deltas, weights))
    scale = np.maximum(0.1, np.sqrt(np.average(x**2, weights=weight, axis=0)))
    model = Ridge(alpha=alpha).fit(x / scale, y, sample_weight=weight)
    return {"coef": model.coef_ / scale, "bias": model.intercept_}


def measure(examples, weights, plan, protect):
    actors = Counter(row["actor"] for row in examples)
    error, largest_norm_shift = 0.0, 0.0
    for row in examples:
        old = row["original"]
        value = old if weights is None else original_residual(row["mel"], weights, plan, protect)
        active = np.any(old != 0, axis=0)
        if np.any(value[:, ~active] != 0):
            raise ValueError(f"The distilled head changed protected frames for {row['id']}")
        error += float(np.abs(value[:, active] - row["target"][:, active]).mean()) / (len(actors) * actors[row["actor"]])
        norm_shift = abs(float(np.linalg.norm(value) / np.linalg.norm(old)) - 1)
        largest_norm_shift = max(largest_norm_shift, norm_shift)
    return {"target_mae": error, "largest_correction_norm_shift": largest_norm_shift}


def run(args):
    plan = read_pinned(args.registration, args.registration_sha256)
    targets = read_pinned(args.targets, args.targets_sha256)
    training = read_pinned(args.training_plan, args.training_plan_sha256)
    admission, mels, adapter, spectral, guard = (input_file(plan[key]) for key in
                                                 ("admission", "mels", "adapter", "spectral", "guard"))
    if targets["registration_sha256"] != args.registration_sha256 or targets["strengths"] != plan["strengths"]:
        raise ValueError("The phone targets must come from the same training and strength registration")
    if adapter["admission_sha256"] != plan["admission"]["sha256"] or mels["registration_sha256"] != args.training_plan_sha256:
        raise ValueError("Distill only the admitted original native training frames")
    checkpoint = Path(plan["adapter"]["path"]).parent / "spectral-residual.npz"
    if digest(checkpoint) != adapter["weights_sha256"]:
        raise ValueError("Frozen native adaptation weights changed")
    with np.load(checkpoint, allow_pickle=False) as weights:
        parent = {key: weights[key] for key in ("coef", "bias")}
    smooth = spectral["smoothing_mel_bins"]
    smoothed_parent = smooth_spectral_weights(parent, smooth)
    protect = WhisperVoicingGuard(guard)
    admitted = {row["id"]:row["actor"] for row in admission["rows"] if row["admitted"]}
    mels_by_id = {row["id"]:row for row in mels["rows"]}
    script_by_id = {row["id"]:row["text_sha256"] for row in training["pairs"]}
    if {row["case"]:row["actor"] for row in targets["rows"]} != admitted or len(admitted) != len(targets["rows"]):
        raise ValueError("Each admitted training case requires one phone target receipt")
    rows = []
    for row in targets["rows"]:
        identity = row["case"]
        mel_receipt = mels_by_id[identity]
        mel_file = Path(plan["mels"]["path"]).parent / mel_receipt["file"]
        record = row["training_target"]
        file = args.targets.parent / "mel-targets" / record["file"]
        if not digest(mel_file) == mel_receipt["sha256"] == row["mel_sha256"] or digest(file) != record["sha256"]:
            raise ValueError(f"A pinned target or input changed for {identity}")
        mel = torch.from_numpy(np.load(mel_file, allow_pickle=False)).float()
        with np.load(file, allow_pickle=False) as arrays:
            original, target = arrays["original"], arrays["target"]
        if not np.array_equal(original, original_residual(mel, smoothed_parent, spectral, protect)):
            raise ValueError(f"The stored parent correction differs from runtime: {identity}")
        if target.shape != original.shape or not np.isfinite(target).all() or np.any(target[:, ~np.any(original != 0, axis=0)] != 0):
            raise ValueError(f"Malformed target correction or protected frame changed: {identity}")
        rows.append({"id": identity, "actor": row["actor"], "mel": mel, "original": original, "target": target})

    def candidate(examples, alpha):
        offset = fit_correction(examples, alpha)
        return {key: parent[key] + offset[key] for key in parent}

    alphas = (spectral["alpha"] / 10, spectral["alpha"], 10 * spectral["alpha"])
    groups = [script_by_id[row["id"]] for row in rows]
    folds = []
    for index, (learn, check) in enumerate(GroupKFold(n_splits=4).split(rows, groups=groups), 1):
        fitting, checking = [rows[i] for i in learn], [rows[i] for i in check]
        baseline = measure(checking, None, spectral, protect)
        measured = []
        for alpha in alphas:
            weights = smooth_spectral_weights(candidate(fitting, alpha), smooth)
            measured.append({"alpha": alpha, **measure(checking, weights, spectral, protect)})
        folds.append({"check_ids": [row["id"] for row in checking], "parent": baseline, "candidates": measured})
        print(f"fold {index}/4 checked {len(checking)} trained-actor scripts", flush=True)
    baseline = float(np.mean([fold["parent"]["target_mae"] for fold in folds]))
    measures = {alpha: float(np.mean([row["target_mae"] for fold in folds for row in fold["candidates"] if row["alpha"] == alpha]))
                for alpha in alphas}
    selected = min(alphas, key=measures.__getitem__)
    args.out.mkdir(mode=0o700)
    output = {"scope": "Fixed-excitation phonetic teacher distillation, with disjoint training-script checks",
              "inputs": "native-input", "registration_sha256": args.registration_sha256, "targets_sha256": args.targets_sha256,
              "plan_sha256": plan["spectral"]["sha256"], "training_plan_sha256": args.training_plan_sha256,
              "parent_target_mae": baseline, "candidate_target_mae": measures,
              "selected_alpha": selected if measures[selected] < baseline else None, "folds": folds}
    if output["selected_alpha"] is not None:
        path = args.out / "spectral-residual.npz"
        np.savez(path, **candidate(rows, selected))
        output["weights_sha256"] = digest(path)
    write_json(args.out / "fit.json", output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "targets", "training-plan", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration", "targets", "training-plan"):
        parser.add_argument(f"--{name}-sha256", required=True)
    run(parser.parse_args())
