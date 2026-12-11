"""Learn pitch-induced level compensation from mel frames available at vocoder time."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
import torch

from audit_opening_breath import digest, read_pinned, write_json
from emitted_loudness import apply_gain
from fit_emitted_loudness import input_wave, relative_power, window
from fit_expanded_native_axis_targets import ridge
from native_mel_pitch import MelPitch
from render_native_axis_control import FRAME_SECONDS, RAMP_SECONDS


def features(transform, native, observation, semitones):
    first, stop = observation["first_control_frame"], observation["control_end_frame"]
    if (native.ndim != 2 or native.shape != (80, observation["ready_frames"])
            or not 0 <= first < min(native.shape[1], stop) or not np.isfinite(native).all()):
        raise ValueError("Compensation needs a finite mel prefix with some target frames already present")
    left, right = observation["window_s"]
    frame_centers = (np.arange(native.shape[1]) + .5) * FRAME_SECONDS
    ramp = min(RAMP_SECONDS, (right - left) / 2)
    edge = np.clip(np.minimum(frame_centers - left, right - frame_centers) / ramp, 0, 1)
    control = (.5 - .5 * np.cos(np.pi * edge)) * semitones
    start = torch.from_numpy(native)[None]
    shifted = transform(start, torch.from_numpy(control.astype(np.float32))[None])[0].numpy()
    before, after = (np.exp(2 * view[:, first:stop].astype(np.float64)) for view in (native, shifted))

    def change_db(original, pitched):
        return 10 * np.log10(max(float(pitched.mean()), 1e-12) / max(float(original.mean()), 1e-12))

    bands = zip(np.split(before, 4), np.split(after, 4), strict=True)
    return np.array([change_db(before, after), *(change_db(a, b) for a, b in bands)])


def fit_model(values, target, groups, columns):
    data = values[:, :columns]
    center = data.mean(axis=0)
    scale = np.maximum(data.std(axis=0), 1e-6)
    counts = Counter(groups)
    weight = np.array([1 / counts[group] for group in groups])
    weight /= weight.mean()
    bias, beta = ridge((data - center) / scale, target, weight, penalty=4., robust_delta=1.5)
    return {"center": center, "scale": scale, "bias": bias, "beta": beta}


def predict(values, parameter, limit):
    columns = len(parameter["center"])
    return np.clip(parameter["bias"] + (values[:, :columns] - parameter["center"]) / parameter["scale"] @ parameter["beta"],
                   -limit, limit)


def train_sign(values, target, scripts, limit):
    methods = {"total_power": 1, "band_power": values.shape[1]}
    predictions = {method: np.empty(len(target)) for method in (*methods, "constant")}
    for script in sorted(set(scripts)):
        fitted, held = scripts != script, scripts == script
        predictions["constant"][held] = median(target[fitted])
        for name, columns in methods.items():
            parameter = fit_model(values[fitted], target[fitted], scripts[fitted], columns)
            predictions[name][held] = predict(values[held], parameter, limit)
    constant_error = np.abs(predictions["constant"] - target)
    summary = {}
    for name, estimate in predictions.items():
        error = np.abs(estimate - target)
        summary[name] = {"mae_db": float(error.mean()), "better_than_constant": int((error < constant_error).sum())}
    admitted = [name for name in methods
                if summary[name]["mae_db"] < summary["constant"]["mae_db"]
                and summary[name]["better_than_constant"] > len(target) / 2]
    selected = min(admitted, key=lambda name: summary[name]["mae_db"], default="constant")
    if selected == "constant":
        return selected, summary, None
    return selected, summary, fit_model(values, target, scripts, methods[selected])


def run(args):
    base = read_pinned(args.output_fit, args.output_fit_sha256)
    held = read_pinned(args.held / "summary.json", base["held_sha256"])
    labels = read_pinned(args.labels, base["clocks_sha256"])
    mel = read_pinned(args.mel_context, args.mel_context_sha256)
    if (mel["labels_sha256"] != base["clocks_sha256"] or mel["split_sha256"] != base["split_sha256"]
            or held["split_sha256"] != base["split_sha256"] or held["cohort"] != "check"
            or base["actuator_sha256"] != digest(Path(__file__).with_name("emitted_loudness.py"))
            or held["mel_pitch_source_sha256"] != digest(Path(__file__).with_name("native_mel_pitch.py"))):
        raise ValueError("Adaptive gain must use the original time, pitch and output-level evidence")
    by_name = {Path(row["directed"]).name: row for row in labels["rows"]}
    captured = {Path(row["id"]).name: row for row in mel["rows"]}
    check_ids = {row["id"] for row in held["rows"]}
    if len(captured) != len(labels["rows"]) or set(by_name) != set(captured):
        raise ValueError("Causal mel capture is incomplete")
    transform = MelPitch("cpu")
    if transform.filter_sha256 != held["mel_filter_sha256"]:
        raise ValueError("Causal compensation must use the original mel filter")
    values = {name: {} for name in ("down", "up")}
    for index, (name, observation) in enumerate(captured.items(), 1):
        label = by_name[name]
        path = args.mel_context.parent / observation["mel"]
        if (label["waveform_sha256"] != observation["waveform_sha256"] or digest(path) != observation["mel_sha256"]
                or observation["optimizer_check"] != (name in check_ids)):
            raise ValueError(f"Causal mel evidence or split changed for {name}")
        native = np.load(path, allow_pickle=False)
        with torch.no_grad():
            for sign, pitch in (("down", -3.), ("up", 3.)):
                values[sign][name] = features(transform, native, observation, pitch)
        print(f"progress {index}/{len(captured)} causal pitch-change features {name}", flush=True)
    predictions, results = {}, {}
    limit = base["level_limit_db"]
    check_names = sorted(check_ids)
    for sign, rows in base["training_observations"].items():
        names = [row["case"] for row in rows]
        if len(set(names)) != len(names) or set(names) != set(captured) - check_ids:
            raise ValueError("Gain supervision overlaps the reserved script-check cases")
        X = np.array([values[sign][name] for name in names])
        y = np.array([row["required_gain_db"] for row in rows])
        scripts = np.array([by_name[name]["script_sha256"] for name in names])
        selected, checks, parameter = train_sign(X, y, scripts, limit)
        fixed = base["learned_gain_db"][sign]
        estimated = np.full(len(check_names), fixed) if parameter is None else predict(
            np.array([values[sign][name] for name in check_names]), parameter, limit)
        predictions[sign] = {name: float(value) for name, value in zip(check_names, estimated, strict=True)}
        results[sign] = {"training_cases": len(names), "selected": selected, "training_script_checks": checks,
                         "weights": ({name: value.tolist() if isinstance(value, np.ndarray) else value
                                      for name, value in parameter.items()} if parameter else None)}
    args.out.mkdir(mode=0o700)
    write_json(args.out / "predictions.json", {"scope": "Frozen compensation predicted from the ready stock mel only",
                                               "gain_fit_sha256": args.output_fit_sha256, "mel_context_sha256": args.mel_context_sha256,
                                               "source_sha256": digest(Path(__file__)), "results": results, "gains_db": predictions})
    # Open the reserved PCM only after all model choices and gain predictions are frozen.
    for sign in results:
        metrics = []
        for case in held["rows"]:
            name = case["id"]
            _, stock = input_wave(args.held, case, "stock")
            _, pitched = input_wave(args.held, case, f"mel-{sign}")
            expected = relative_power(stock, case["spans"], case["focus"])
            fixed, _ = apply_gain(pitched, window(case), base["learned_gain_db"][sign])
            candidate, limited = apply_gain(pitched, window(case), predictions[sign][name])
            drift = [abs(relative_power(wave, case["spans"], case["focus"]) - expected) for wave in (fixed, candidate)]
            metrics.append({"id": name, "fixed_drift_db": drift[0], "predicted_drift_db": drift[1], "limited_samples": limited})
        results[sign]["held"] = {"rows": len(metrics),
                                 "lower_drift": sum(row["predicted_drift_db"] < row["fixed_drift_db"] for row in metrics),
                                 "median_paired_change_db": median(row["predicted_drift_db"] - row["fixed_drift_db"] for row in metrics),
                                 "cases": metrics}
    write_json(args.out / "summary.json", {"scope": "Reserved scripts at known word times, measured emitted level",
                                           "predictions_sha256": digest(args.out / "predictions.json"), "directions": results})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("output-fit", "held", "labels", "mel-context", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("output-fit-sha256", "mel-context-sha256"):
        parser.add_argument(f"--{name}", required=True)
    run(parser.parse_args())
