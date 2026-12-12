"""Freeze the admitted acoustic readouts and verify their gradients on original decoder mels."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch
from torch import nn

from audit_opening_breath import digest, read_pinned, write_json
from fit_talker_phrase_voicing import inputs, original_predictor
from fit_talker_strength_readout import (choose, control_features, decoder_mels, feature_summary,
                                         model, register_rows)
from native_voicing import FEATURE_NAMES, SPECTRAL_FEATURE_NAMES, spectral_voicing_features, voicing_features


def differentiable_mel_summary(mel):
    bands = mel.T.reshape(mel.shape[-1], 20, 4).mean(dim=-1)
    return torch.cat((bands.mean(0), bands.std(0, correction=0), torch.diff(bands, dim=0).abs().mean(0)))


class PhraseDeliveryReadout(nn.Module):
    """Frozen voicing and relative energy responses on the original mel clock."""

    def __init__(self, predictor, voicing, energy):
        super().__init__()
        self.predictor = predictor
        for name in ("mean", "scale", "coefficients", "intercept"):
            self.register_buffer(name, torch.tensor(voicing[name], dtype=torch.float64))
        self.register_buffer("energy", torch.tensor(energy, dtype=torch.float64))

    def forward(self, mel):
        original = mel.double()[None]
        pitch = self.predictor(original, finalize=True)
        spectral = spectral_voicing_features(original, pitch.shape[-1])
        features = torch.cat((spectral, voicing_features(pitch)), dim=-1)[0]
        probabilities = (((features - self.mean) / self.scale) @ self.coefficients.T + self.intercept).softmax(-1)
        # The 10 ms analysis observes two centers per mel and one additional terminal center.
        counts = 2 * probabilities.sum(dim=0) + probabilities[-1]
        return torch.stack((counts[2] / counts[1:].sum(), differentiable_mel_summary(original[0]) @ self.energy))


def load_mel(source):
    path, receipt = source
    if digest(path) != receipt["mel_sha256"]:
        raise ValueError(f"Original mel changed for {path}")
    value = np.load(path, allow_pickle=False)
    if (list(value.shape) != receipt["mel_shape"] or value.ndim != 2 or value.shape[0] != 80
            or value.shape[1] < 2 or not np.isfinite(value).all()):
        raise ValueError(f"Invalid original decoder mel for {path}")
    return value


def freeze_energy(rows, sources, previous):
    styles = previous["styles"]
    baseline = {(row["id"], row["arm"]): row for row in previous["rows"]}
    design, targets, folds = [], [], []
    for row in rows:
        stock = row["arms"]["stock"]
        stock_mel = load_mel(sources[stock["waveform"]])
        stock_summary = feature_summary(stock_mel.T.reshape(stock_mel.shape[-1], 20, 4).mean(2))
        for arm, take in row["arms"].items():
            if arm == "stock":
                continue
            record = baseline.pop((row["id"], arm))
            if (record["script"], record["fold"]) != (row["script"], row["fold"]):
                raise ValueError("Energy refit requires the previous script-held folds")
            mel = load_mel(sources[take["waveform"]])
            summary = feature_summary(mel.T.reshape(mel.shape[-1], 20, 4).mean(2))
            control = control_features(styles, row["style"], arm, take["latent_shape"][0], stock["latent_shape"][0])
            design.append(np.r_[control, summary - stock_summary])
            targets.append(record["observed"])
            folds.append(row["fold"])
    if baseline or len(targets) != 288:
        raise ValueError("Energy refit requires all 288 paired measurements")
    features, actual, partitions = np.asarray(design), np.asarray(targets), np.asarray(folds)
    alpha = choose(features, actual, partitions)
    scaler, regression = model(features, actual, alpha)
    # Style and gain columns are constant within a gradient step; the final 60 weights follow the mel summary.
    return regression.coef_[1] / scaler.scale_, alpha


def checked_gradient(readout, mel):
    variable = torch.tensor(mel, dtype=torch.float64, requires_grad=True)
    response = readout(variable)
    checks = []
    for axis in range(len(response)):
        gradient, = torch.autograd.grad(response[axis], variable, retain_graph=axis + 1 < len(response))
        norm = gradient.norm()
        if not torch.isfinite(gradient).all() or norm <= 0:
            raise ValueError("Acoustic readout needs a finite nonzero gradient")
        direction = gradient / norm
        differences = []
        with torch.no_grad():
            for step in (1e-4, 1e-5, 1e-6, 1e-7):
                plus = readout(variable + step * direction)[axis]
                minus = readout(variable - step * direction)[axis]
                differences.append({"step": step, "slope": float((plus - minus) / (2 * step))})
        for estimate in differences[-2:]:
            torch.testing.assert_close(float(norm), estimate["slope"], rtol=.003, atol=1e-7)
        checks.append({"gradient_norm": float(norm), "finite_differences": differences})
    return response.detach().numpy(), checks


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Frozen readout verification uses CPU only")
    calibration = read_pinned(args.calibration, args.calibration_sha256)
    direction = read_pinned(args.direction, args.direction_sha256)
    rows, settings, sources = register_rows(args, calibration, direction)
    mels = decoder_mels(args, rows, settings, sources)
    mel_receipt = read_pinned(args.native_mels, args.native_mels_sha256)
    previous = read_pinned(args.previous_readout, args.previous_readout_sha256)
    phrase = read_pinned(args.phrase, args.phrase_sha256)
    selected = phrase["selected_readout"]
    if (selected is None or tuple(selected["features"]) != SPECTRAL_FEATURE_NAMES + FEATURE_NAMES
            or phrase["previous_readout_sha256"] != args.previous_readout_sha256
            or phrase["mel_receipt_sha256"] != args.native_mels_sha256
            or previous["native_mels_sha256"] != args.native_mels_sha256):
        raise ValueError("The CPU proof requires the admitted paired acoustic readouts")
    path = args.phrase.with_name("frame-voicing.npz")
    if digest(path) != selected["sha256"]:
        raise ValueError("Admitted frame voicing parameters changed")
    with np.load(path, allow_pickle=False) as source:
        voicing = dict(source)
    energy, alpha = freeze_energy(rows, mels, previous)
    predictor = original_predictor(args, mel_receipt)
    readout = PhraseDeliveryReadout(predictor, voicing, energy[-60:])
    results = []
    args.out.mkdir(mode=0o700)
    for count, row in enumerate(rows, 1):
        take = row["arms"]["stock"]
        source = mels[take["waveform"]]
        mel = load_mel(source)
        samples = take["replay_samples"]
        features = inputs(predictor, source, samples, 2 * mel.shape[1] + 1)
        probabilities = softmax(((features - voicing["mean"]) / voicing["scale"]) @ voicing["coefficients"].T
                                + voicing["intercept"], axis=1)
        expected = (probabilities[:, 2].sum() / probabilities[:, 1:].sum(),
                    feature_summary(mel.T.reshape(mel.shape[-1], 20, 4).mean(2)) @ energy[-60:])
        try:
            prediction, checks = checked_gradient(readout, mel)
        except (AssertionError, ValueError) as error:
            raise RuntimeError(f"Acoustic gradient check failed for {row['id']}: {error}") from error
        np.testing.assert_allclose(prediction, expected, rtol=1e-6, atol=2e-6)
        results.append({"id": row["id"], "style": row["style"], "mel_sha256": source[1]["mel_sha256"],
                        "prediction": prediction.tolist(), "voicing": checks[0], "relative_energy": checks[1]})
        print(f"{count}/{len(rows)} {row['id']} original acoustic readout gradients verified", flush=True)
    weights = args.out / "relative-energy.npz"
    np.savez(weights, coefficients=energy, styles=np.asarray(previous["styles"]))
    write_json(args.out / "summary.json", {
        "scope": "CPU frozen readout gradients at original mels, before any Talker or E2 optimization",
        "phrase_sha256": args.phrase_sha256, "previous_readout_sha256": args.previous_readout_sha256,
        "mel_receipt_sha256": args.native_mels_sha256, "voicing_sha256": selected["sha256"],
        "relative_energy_sha256": digest(weights), "relative_energy_ridge_alpha": alpha,
        "waveforms": len(results), "rows": results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("calibration", "direction", "stock", "capture", "native-mels", "previous-readout", "phrase",
                 "audit", "hift", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("calibration", "direction", "native-mels", "previous-readout", "phrase", "voice"):
        parser.add_argument(f"--{name}-sha256", required=True)
    run(parser.parse_args())
