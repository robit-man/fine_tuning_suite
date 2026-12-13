"""Compare the phrase optimizer's mel-only energy signal with measured Talker speech."""

from argparse import ArgumentParser
from math import log
import os
from pathlib import Path

import numpy as np
import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_talker_strength_readout import (choose, control_features, decoder_mels, feature_summary, model, register_rows,
                                         SEED)
from probe_phrase_delivery_gradient import load_mel


def active_energy_summary(mel):
    """Describe relative level in active mel frames for four bands and the whole spectrum."""
    band_power = torch.logsumexp(2. * mel.reshape(4, 20, -1), dim=1)
    full = torch.logsumexp(band_power, dim=0, keepdim=True)
    levels = torch.cat((full, band_power)) * (10. / log(10.))
    quantiles = levels.new_tensor([.1, .5, .9])
    spans = []
    for band in levels:
        peak = torch.quantile(band, .9)
        active = band[band >= peak - 20.]
        spans.append(torch.quantile(active, quantiles).diff())
    return torch.cat(spans)


def acoustic_rows(rows, sources, previous):
    observed = {(row["id"], row["arm"]): row for row in previous["rows"]}

    def describe(take):
        mel = load_mel(sources[take["waveform"]])
        coarse = feature_summary(mel.T.reshape(mel.shape[-1], 20, 4).mean(2))
        envelope = active_energy_summary(torch.from_numpy(mel).double()).numpy()
        return coarse, envelope

    controls, mel_stats, envelope_stats, targets, receipts = [], [], [], [], []
    for row in rows:
        stock = row["arms"]["stock"]
        stock_stats, stock_energy = describe(stock)
        for arm, take in row["arms"].items():
            if arm == "stock":
                continue
            record = observed.pop((row["id"], arm))
            if any(record[key] != row[key] for key in ("script", "fold", "style")):
                raise ValueError("Phrase energy comparison requires the exact archived script folds")
            summary, energy = describe(take)
            controls.append(control_features(previous["styles"], row["style"], arm,
                                             take["latent_shape"][0], stock["latent_shape"][0]))
            mel_stats.append(summary - stock_stats)
            envelope_stats.append(energy - stock_energy)
            targets.append(record["observed"])
            receipts.append(record)
    if observed or len(receipts) != 288:
        raise ValueError("The energy comparison needs all 288 registered paired waveform responses")
    return np.asarray(controls), np.asarray(mel_stats), np.asarray(envelope_stats), np.asarray(targets), receipts


def fold_predictions(control, summary, envelope, targets, folds):
    old_design = np.column_stack((control, summary))
    designs = {"refit_mel_only": summary, "active_mel": np.column_stack((summary, envelope))}
    choices = {name: {} for name in designs}
    predictions = {name: np.empty(len(targets)) for name in ("full_archived", "optimizer_mel_terms", *designs)}
    for fold in np.unique(folds):
        held = folds == fold
        x, y = old_design[~held], targets[~held]
        scale, fit = model(x, y, choose(x, y, folds[~held]))
        predictions["full_archived"][held] = fit.predict(scale.transform(old_design[held]))[:, 1]
        predictions["optimizer_mel_terms"][held] = summary[held] @ (fit.coef_[1] / scale.scale_)[-summary.shape[1]:]
        for name, design in designs.items():
            energy = targets[:, 1:2]
            x, y = design[~held], energy[~held]
            alpha = choose(x, y, folds[~held])
            choices[name][int(fold)] = alpha
            scale, fit = model(x, y, alpha)
            predictions[name][held] = fit.predict(scale.transform(design[held])).reshape(-1)
    return predictions, choices


def paired_ci(errors, baseline, scripts):
    change = errors - baseline
    grouped = np.array([change[scripts == script].mean() for script in np.unique(scripts)])
    sampled = grouped[np.random.default_rng(SEED).integers(len(grouped), size=(4000, len(grouped)))].mean(1)
    return np.quantile(sampled, [.025, .975]).tolist()


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("The phrase energy readout comparison runs on CPU")
    calibration = read_pinned(args.calibration, args.calibration_sha256)
    direction = read_pinned(args.direction, args.direction_sha256)
    previous = read_pinned(args.previous_readout, args.previous_readout_sha256)
    rows, settings, captures = register_rows(args, calibration, direction)
    sources = decoder_mels(args, rows, settings, captures)
    if (previous["native_mels_sha256"] != args.native_mels_sha256 or previous["capture_receipts"] != captures
            or previous["native_settings"] != settings or previous["feature"] != "decoder_mel"):
        raise ValueError("The comparison requires the previously scored mels and captures")
    control, summary, envelope, targets, receipts = acoustic_rows(rows, sources, previous)
    folds = np.array([row["fold"] for row in receipts])
    scripts = np.array([row["script"] for row in receipts])
    grouped = {script: set(folds[scripts == script]) for script in np.unique(scripts)}
    if len(np.unique(folds)) != 4 or len(grouped) != 24 or any(len(value) != 1 for value in grouped.values()):
        raise ValueError("Expected 24 independent scripts assigned across four frozen folds")
    predicted, choices = fold_predictions(control, summary, envelope, targets, folds)
    np.testing.assert_allclose(predicted["full_archived"], [row["native"][1] for row in receipts], rtol=2e-5, atol=2e-6)
    errors = {name: np.abs(prediction - targets[:, 1]) for name, prediction in predicted.items()}
    comparisons = {name: paired_ci(errors["active_mel"], errors[name], scripts)
                   for name in ("optimizer_mel_terms", "refit_mel_only")}
    passed = all(interval[-1] < 0 for interval in comparisons.values())
    receipt = {
        "scope": "Relative waveform energy spread from frozen native decoder mels on training-only held-script folds",
        "previous_readout_sha256": args.previous_readout_sha256, "native_mels_sha256": args.native_mels_sha256,
        "source_sha256": digest(Path(__file__)), "waveforms": len(sources), "comparisons": len(receipts),
        "scripts": len(grouped), "archive_reproduced": True, "selected_ridge_by_fold": choices,
        "mae_db": {name: float(data.mean()) for name, data in errors.items()},
        "active_mel_difference_ci95_db": comparisons, "admit_gradient_check": passed,
        "rows": [{**{key: row[key] for key in ("id", "style", "arm", "script", "fold")},
                  "observed_db": row["observed"][1],
                  "predictions_db": {name: float(values[index]) for name, values in predicted.items()}}
                 for index, row in enumerate(receipts)],
    }
    if args.weights is not None:
        if digest(args.optimizer_weights) != args.optimizer_weights_sha256:
            raise ValueError("The original energy weights must match the deployed Talker readout")
        with np.load(args.optimizer_weights, allow_pickle=False) as original:
            coefficients = {"optimizer_mel_terms": original["coefficients"][-summary.shape[1]:]}
        alpha_by_model = {}
        for name, design in (("refit_mel_only", summary), ("active_mel", np.column_stack((summary, envelope)))):
            energy = targets[:, 1:2]
            alpha = choose(design, energy, folds)
            scale, fit = model(design, energy, alpha)
            coefficients[name] = fit.coef_.reshape(-1) / scale.scale_
            alpha_by_model[name] = alpha
        np.savez(args.weights, **coefficients)
        receipt["frozen_weights"] = {"sha256": digest(args.weights), "ridge": alpha_by_model,
                                     "optimizer_input_sha256": args.optimizer_weights_sha256}
    write_json(args.out, receipt)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("calibration", "direction", "native-mels", "previous-readout"):
        cli.add_argument(f"--{name}", type=Path, required=True)
        cli.add_argument(f"--{name}-sha256", required=True)
    for name in ("stock", "capture", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--voice-sha256", required=True)
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--optimizer-weights", type=Path)
    cli.add_argument("--optimizer-weights-sha256")
    args = cli.parse_args()
    if len({bool(args.weights), bool(args.optimizer_weights), bool(args.optimizer_weights_sha256)}) != 1:
        cli.error("Freezing the comparison requires both the output and the exact optimizer energy weights")
    run(args)
