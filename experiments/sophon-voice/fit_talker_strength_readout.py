"""Fit stock-anchored acoustic readouts on original Talker captures."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import digest, read_pinned, write_json
from calibrate_native_delivery_strength import capture_index
from score_native_delivery import measure
from score_native_strength_directions import comparison_index


TARGETS = ("voiced_fraction", "relative_rms_db_spread")
DIRECTIONS = ("shared-full", "shared-matched", "lexical")
ALPHAS = (1., 10., 100.)
WIDTH = 32
SEED = 20261212


@lru_cache(maxsize=1)
def projection(width):
    return (np.random.default_rng(SEED).standard_normal((width, WIDTH)) / np.sqrt(width)).astype(np.float32)


def control_features(styles, style, arm, count, stock_count):
    direction, level = arm.rsplit("-", 1)
    gain = int(level) / 100
    index = styles.index(style) * len(DIRECTIONS) + DIRECTIONS.index(direction)
    coded = np.zeros(len(styles) * len(DIRECTIONS))
    coded[index] = gain
    return np.r_[coded, coded * gain, np.log(count / stock_count)]


def feature_summary(features):
    return np.r_[features.mean(0), features.std(0), np.abs(np.diff(features, axis=0)).mean(0)]


def extract(task):
    from probe_perceived_strength import FEATURE_NAMES

    take, mel = task
    waveform = take["waveform"]
    latent = waveform.with_suffix(".safetensors")
    if digest(latent) != take["latent_sha256"]:
        raise ValueError(f"Original Talker frame digest changed for {waveform}")
    frames = load_file(latent)["frames"].astype(np.float32)
    if list(frames.shape) != take["latent_shape"] or frames.ndim != 2 or len(frames) < 2 or not np.isfinite(frames).all():
        raise ValueError(f"Invalid original frame sequence for {waveform}")
    if mel is None:
        features = frames @ projection(frames.shape[1])
    else:
        path, receipt = mel
        if digest(path) != receipt["mel_sha256"]:
            raise ValueError(f"Original decoder mel digest changed for {waveform}")
        mels = np.load(path, allow_pickle=False)
        if (list(mels.shape) != receipt["mel_shape"] or mels.ndim != 2 or mels.shape[0] != 80
                or mels.shape[1] < 2 or not np.isfinite(mels).all()):
            raise ValueError(f"Invalid original decoder mel sequence for {waveform}")
        features = mels.T.reshape(mels.shape[1], 20, 4).mean(2)
    summary = feature_summary(features)
    features = measure((waveform, take["waveform_sha256"]))
    return len(frames), summary, [features[FEATURE_NAMES.index(name)] for name in TARGETS]


def register_rows(args, calibration, direction):
    if (direction["panels"] != calibration["panels"] or direction["seed"] != calibration["seed"]
            or direction["calibration_sha256"] != args.calibration_sha256):
        raise ValueError("The two capture runs must use the same registered training scripts")
    baseline, stock_settings, stock_receipts = capture_index(calibration, args.stock, calibration["sources"], args.voice_sha256)
    matched, paired_settings, paired_receipts = comparison_index(args, direction, calibration)
    if stock_settings != paired_settings or not all(row["arms"]["0"]["waveform_sha256"] == row["arms"]["stock"]["waveform_sha256"]
                                                   for row in baseline):
        raise ValueError("The readout needs matched native captures and byte-exact zero-strength baselines")
    rows = {row["id"]: row for row in baseline}
    for row in rows.values():
        row["arms"] = {"stock": row["arms"]["stock"], **{f"shared-full-{arm}": take for arm, take in row["arms"].items()
                                                         if arm not in ("0", "stock")}}
    for other in matched:
        row = rows[other["id"]]
        if (row["script"] != other["script"] or row["fold"] != other["fold"]
                or row["arms"]["stock"]["waveform_sha256"] != other["arms"]["stock"]["waveform_sha256"]):
            raise ValueError("The matched direction case changed its original script or stock waveform")
        row["arms"].update({arm: take for arm, take in other["arms"].items() if arm != "stock"})
    return list(rows.values()), stock_settings, {"full_gain": stock_receipts, "matched_direction": paired_receipts}


def decoder_mels(args, rows, settings, sources):
    if args.native_mels is None:
        return {}
    receipt = read_pinned(args.native_mels, args.native_mels_sha256)
    if (receipt["preflight"] or receipt["calibration_sha256"] != args.calibration_sha256
            or receipt["direction_sha256"] != args.direction_sha256 or receipt["voice_sha256"] != args.voice_sha256
            or receipt["native_settings"] != settings or receipt["capture_receipts"] != sources):
        raise ValueError("Decoder mel receipts must come from the complete registered native capture")
    expected = {(row["id"], arm): take for row in rows for arm, take in row["arms"].items()}
    indexed = {}
    seen = set()
    for item in receipt["rows"]:
        key = (item["id"], item["arm"])
        take = expected[key]
        name = item["mel"]
        if (key in seen or Path(name).name != name or take["waveform_sha256"] != item["waveform_sha256"]
                or take["replay_samples"] != item["pcm_samples"]):
            raise ValueError(f"Invalid decoder mel replay identity for {key}")
        seen.add(key)
        indexed[take["waveform"]] = (args.native_mels.with_name(name), item)
    if len(seen) != len(expected) or len(indexed) != len(expected) or receipt["waveforms"] != len(expected):
        raise ValueError("Decoder mel receipt is missing registered pairs")
    return indexed


def observations(args, rows, mels):
    paths = {take["waveform"]: take for row in rows for take in row["arms"].values()}
    measured = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = ((take, mels.get(path)) for path, take in paths.items())
        for index, (path, measured_value) in enumerate(zip(paths, pool.map(extract, tasks), strict=True), 1):
            measured[path] = measured_value
            print(f"{index}/{len(paths)} {path.name}", flush=True)
    styles = sorted({row["style"] for row in rows})
    parameters, frame_features, targets, identities = [], [], [], []
    for row in rows:
        stock_count, stock_features, stock_target = measured[row["arms"]["stock"]["waveform"]]
        for arm, take in row["arms"].items():
            if arm == "stock":
                continue
            count, features, target = measured[take["waveform"]]
            parameters.append(control_features(styles, row["style"], arm, count, stock_count))
            frame_features.append(np.r_[parameters[-1], features - stock_features])
            targets.append(np.subtract(target, stock_target))
            identities.append({field: row[field] for field in ("id", "style", "script", "fold")} | {"arm": arm})
    return np.asarray(parameters), np.asarray(frame_features), np.asarray(targets), identities, styles, len(paths)


def model(x, y, alpha):
    scaler = StandardScaler(with_mean=False).fit(x)
    fit = Ridge(alpha=alpha, fit_intercept=False).fit(scaler.transform(x), y)
    return scaler, fit


def choose(x, y, folds):
    scale = np.mean(np.abs(y), axis=0).clip(min=1e-6)
    risks = {}
    for alpha in ALPHAS:
        losses = []
        for fold in np.unique(folds):
            held = folds == fold
            scaler, fit = model(x[~held], y[~held], alpha)
            losses.append(np.abs((fit.predict(scaler.transform(x[held])) - y[held]) / scale))
        risks[alpha] = float(np.concatenate(losses).mean())
    return min(risks, key=risks.get)


def cross_validate(x, y, folds):
    estimates = np.empty_like(y)
    choices = []
    for fold in np.unique(folds):
        held = folds == fold
        alpha = choose(x[~held], y[~held], folds[~held])
        scaler, fit = model(x[~held], y[~held], alpha)
        estimates[held] = fit.predict(scaler.transform(x[held]))
        choices.append({"held_fold": int(fold), "alpha": alpha, "held_observations": int(held.sum())})
    return estimates, choices


def held_error(target, baseline, native, scripts, feature="native_frame"):
    base_loss = np.abs(baseline - target)
    native_loss = np.abs(native - target)
    changes = np.stack([(native_loss - base_loss)[scripts == script].mean(0) for script in np.unique(scripts)])
    picks = np.random.default_rng(SEED).integers(len(changes), size=(4000, len(changes)))
    limits = np.quantile(changes[picks].mean(1), [.025, .975], axis=0).T
    return {name: {"stock_mae": float(np.abs(target[:, index]).mean()),
                   "condition_and_length_mae": float(base_loss[:, index].mean()),
                   f"{feature}_mae": float(native_loss[:, index].mean()),
                   "paired_difference_ci95": limits[index].tolist()}
            for index, name in enumerate(TARGETS)}


def fit(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("The native acoustic readout is a CPU fit")
    calibration = read_pinned(args.calibration, args.calibration_sha256)
    direction = read_pinned(args.direction, args.direction_sha256)
    rows, settings, receipts = register_rows(args, calibration, direction)
    mels = decoder_mels(args, rows, settings, receipts)
    feature = "decoder_mel" if mels else "native_frame"
    args.out.mkdir(mode=0o700)
    control, native, target, identities, styles, waveforms = observations(args, rows, mels)
    folds = np.array([row["fold"] for row in identities])
    scripts = np.array([row["script"] for row in identities])
    if len(np.unique(folds)) != 4 or any(len(set(folds[scripts == script])) != 1 for script in np.unique(scripts)):
        raise ValueError("The native readout requires script-disjoint registered folds")
    baseline, baseline_choices = cross_validate(control, target, folds)
    estimates, native_choices = cross_validate(native, target, folds)
    metrics = held_error(target, baseline, estimates, scripts, feature)
    admitted = all(row["paired_difference_ci95"][1] < 0 for row in metrics.values())
    candidate = None
    if admitted:
        selected = choose(native, target, folds)
        scaler, readout = model(native, target, selected)
        path = args.out / "readout.npz"
        np.savez(path, scaling=scaler.scale_, coefficients=readout.coef_)
        candidate = {"sha256": digest(path), "alpha": selected}
    write_json(args.out / "summary.json", {
        "scope": "Readout of original Talker acoustic changes on script-held folds within the registered training corpus",
        "calibration_sha256": args.calibration_sha256, "direction_sha256": args.direction_sha256,
        "native_settings": settings, "capture_receipts": receipts, "styles": styles, "directions": DIRECTIONS,
        "feature": feature, "native_mels_sha256": args.native_mels_sha256,
        "summary": {"mel_group_width": 4} if mels else {"projection_seed": SEED, "projection_width": WIDTH},
        "waveforms": waveforms, "observations": len(target),
        "script_count": len(np.unique(scripts)), "fold_choices": {"control": baseline_choices, "native": native_choices},
        "metrics": metrics, "selected_readout": candidate,
        "rows": [{**row, "observed": seen.tolist(), "control": first.tolist(), "native": second.tolist()}
                 for row, seen, first, second in zip(identities, target, baseline, estimates, strict=True)],
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("calibration", "direction", "capture", "stock", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("calibration", "direction", "voice"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--native-mels", type=Path)
    cli.add_argument("--native-mels-sha256")
    cli.add_argument("--workers", type=int, default=3, choices=(1, 2, 3, 4))
    args = cli.parse_args()
    if bool(args.native_mels) != bool(args.native_mels_sha256):
        cli.error("provide the original decoder mel receipt and its digest together")
    fit(args)
