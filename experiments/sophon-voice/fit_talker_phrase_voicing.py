"""Fit a phrase voicing readout using the original HiFT pitch predictor and frame labels."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import soundfile
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import digest, read_pinned, write_json
from fit_talker_strength_readout import decoder_mels, held_error, register_rows
from training_suite.training.sophon_voice.audit import _verified_sources


SAMPLE_RATE = 24_000
MEL_HOP = 480
CLASSES = ("inactive", "active_unvoiced", "active_voiced")


def labels(take):
    from probe_perceived_strength import speech_frames

    path = take["waveform"]
    if digest(path) != take["waveform_sha256"]:
        raise ValueError(f"Original waveform changed for {path}")
    signal, rate = soundfile.read(path, dtype="float32")
    if rate != SAMPLE_RATE or signal.shape != (take["replay_samples"],):
        raise ValueError(f"Original PCM timing changed for {path}")
    _, _, _, _, active, periodic = speech_frames(signal, rate)
    if not active.any() or len(active) != 2 * (len(signal) // MEL_HOP) + 1:
        raise ValueError(f"Waveform and native mel clocks disagree for {path}")
    return active.astype(np.int8) + periodic.astype(np.int8)


def original_predictor(args, mel_receipt):
    import torch
    from safetensors import safe_open

    audit = read_pinned(args.audit, mel_receipt["audit_sha256"])
    if (audit["conditioning"]["sha256"] != args.voice_sha256
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("Voicing study requires the audited Talker source and pinned default voice")
    if digest(args.hift) != audit["assets"]["e2/hift.safetensors"]["sha256"]:
        raise ValueError("Original HiFT weights differ from the mel capture audit")
    torch.set_num_threads(2)
    sys.path.insert(0, str(args.upstream))
    from sophon_expressive.cosyvoice_lite.f0_predictor import CausalConvRNNF0Predictor

    predictor = CausalConvRNNF0Predictor(num_class=1, in_channels=80, cond_channels=512)
    prefix = "f0_predictor."
    with safe_open(args.hift, framework="pt", device="cpu") as weights:
        predictor.load_state_dict({key.removeprefix(prefix): weights.get_tensor(key)
                                   for key in weights.keys() if key.startswith(prefix)}, strict=True)
    for child in predictor.modules():
        if torch.nn.utils.parametrize.is_parametrized(child, "weight"):
            torch.nn.utils.parametrize.remove_parametrizations(child, "weight")
    return predictor.to(torch.float64).eval().requires_grad_(False)


def inputs(predictor, source, samples, size):
    import torch

    from native_voicing import spectral_voicing_features, voicing_features

    path, entry = source
    if digest(path) != entry["mel_sha256"]:
        raise ValueError(f"Original decoder mel digest changed for {path}")
    mel = np.load(path, allow_pickle=False)
    if (list(mel.shape) != entry["mel_shape"] or mel.ndim != 2 or mel.shape[0] != 80
            or mel.shape[1] * MEL_HOP != samples or size != 2 * mel.shape[1] + 1 or not np.isfinite(mel).all()):
        raise ValueError(f"Original mel and PCM frame clocks disagree for {path}")
    with torch.inference_mode():
        original = torch.from_numpy(mel).double()[None]
        pitch = predictor(original, finalize=True)
        spectral = spectral_voicing_features(original, pitch.shape[-1])
        combined = torch.cat((spectral, voicing_features(pitch)), dim=-1)[0].numpy()
    # PCM analysis centers are spaced at 10 ms. The terminal center uses the final mel frame.
    return combined[np.minimum(np.arange(size) // 2, len(combined) - 1)]


def train(cases, keys, columns):
    counts = {}
    for key in keys:
        case = cases[key]
        counts[case["script"]] = counts.get(case["script"], 0) + len(case["labels"])
    features = np.concatenate([cases[key]["features"][:, :columns] for key in keys])
    targets = np.concatenate([cases[key]["labels"] for key in keys])
    weights = np.concatenate([np.full(len(cases[key]["labels"]), 1 / counts[cases[key]["script"]]) for key in keys])
    weights /= weights.mean()
    scaler = StandardScaler().fit(features, sample_weight=weights)
    model = LogisticRegression(C=.5, max_iter=300).fit(scaler.transform(features), targets, sample_weight=weights)
    if not np.array_equal(model.classes_, np.arange(len(CLASSES))):
        raise ValueError("Each fitting fold needs all three physical voicing classes")
    return scaler, model


def held_fractions(cases, folds, columns):
    predictions = {}
    for fold in folds:
        training = [key for key, case in cases.items() if case["fold"] != fold]
        scaler, model = train(cases, training, columns)
        for key, case in cases.items():
            if case["fold"] == fold:
                probabilities = model.predict_proba(scaler.transform(case["features"][:, :columns]))
                predictions[key] = float(probabilities[:, 2].sum() / probabilities[:, 1:].sum())
    return predictions


def run(args):
    from native_voicing import FEATURE_NAMES, SPECTRAL_FEATURE_NAMES

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("The phrase voicing readout uses CPU only")
    calibration = read_pinned(args.calibration, args.calibration_sha256)
    direction = read_pinned(args.direction, args.direction_sha256)
    rows, settings, sources = register_rows(args, calibration, direction)
    mels = decoder_mels(args, rows, settings, sources)
    mel_receipt = read_pinned(args.native_mels, args.native_mels_sha256)
    previous = read_pinned(args.previous_readout, args.previous_readout_sha256)
    if previous["native_mels_sha256"] != args.native_mels_sha256 or previous["feature"] != "decoder_mel":
        raise ValueError("Previous readout must score the identical decoder mel receipt")
    baseline_rows = {(row["id"], row["arm"]): row for row in previous["rows"]}
    cases = {(row["id"], arm): {"script": row["script"], "fold": row["fold"], "take": take}
             for row in rows for arm, take in row["arms"].items()}
    if len(cases) != 312 or set(baseline_rows) != {key for key in cases if key[1] != "stock"}:
        raise ValueError("The frame study requires the previous readout's complete paired denominator")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for count, (case, tracked) in enumerate(zip(cases.values(), pool.map(labels, (case["take"] for case in cases.values())),
                                                   strict=True), 1):
            case["labels"] = tracked
            print(f"{count}/{len(cases)} paired voicing labels measured", flush=True)
    predictor = original_predictor(args, mel_receipt)
    for case in cases.values():
        take = case["take"]
        case["features"] = inputs(predictor, mels[take["waveform"]], take["replay_samples"], len(case["labels"]))
    folds = {row["fold"] for row in rows}
    if len(folds) != 4 or len({row["script"] for row in rows}) != len(rows):
        raise ValueError("The frame study requires four disjoint script groups")
    names = SPECTRAL_FEATURE_NAMES + FEATURE_NAMES
    variants = {"frame_supervised": held_fractions(cases, folds, len(names)),
                "spectral_only": held_fractions(cases, folds, len(SPECTRAL_FEATURE_NAMES))}
    observed = np.asarray([row["observed"] for row in baseline_rows.values()])
    baseline = np.asarray([row["control"] for row in baseline_rows.values()])
    old_mel = np.asarray([row["native"] for row in baseline_rows.values()])
    scripts = np.asarray([row["script"] for row in baseline_rows.values()])
    metrics, measured = {}, {}
    fractions = {key: (row["labels"] == 2).sum() / (row["labels"] != 0).sum() for key, row in cases.items()}
    for index, (key, row) in enumerate(baseline_rows.items()):
        if (row["fold"], row["script"]) != (cases[key]["fold"], cases[key]["script"]) or not np.isclose(
            observed[index, 0], fractions[key] - fractions[key[0], "stock"], rtol=0, atol=1e-12
        ):
            raise ValueError("Waveform voicing fractions or held folds differ from the previous readout")
    for name, fractions in variants.items():
        deltas = [fractions[key] - fractions[key[0], "stock"] for key in baseline_rows]
        predictions = np.column_stack((deltas, old_mel[:, 1]))
        metrics[name] = held_error(observed, baseline, predictions, scripts, name)
        vs_mel = held_error(observed, old_mel, predictions, scripts, name)["voiced_fraction"]
        metrics[name]["voicing_vs_whole_mel_ci95"] = vs_mel["paired_difference_ci95"]
        measured[name] = deltas
    joint = metrics["frame_supervised"]
    passed = (all(joint[target]["paired_difference_ci95"][1] < 0 for target in ("voiced_fraction", "relative_rms_db_spread"))
              and joint["voicing_vs_whole_mel_ci95"][1] < 0)
    args.out.mkdir(mode=0o700)
    artifact = None
    if passed:
        scaler, model = train(cases, list(cases), len(names))
        path = args.out / "frame-voicing.npz"
        np.savez(path, mean=scaler.mean_, scale=scaler.scale_, coefficients=model.coef_, intercept=model.intercept_,
                 classes=model.classes_)
        artifact = {"sha256": digest(path), "features": names}
    write_json(args.out / "summary.json", {
        "scope": "CPU full-context native F0 and acoustic frame supervision on the same four script-held training folds",
        "calibration_sha256": args.calibration_sha256, "direction_sha256": args.direction_sha256,
        "mel_receipt_sha256": args.native_mels_sha256, "previous_readout_sha256": args.previous_readout_sha256,
        "audit_sha256": mel_receipt["audit_sha256"], "classes": CLASSES,
        "waveforms": len(cases), "paired_observations": len(observed), "scripts": len(set(scripts)),
        "label_counts": np.bincount(np.concatenate([row["labels"] for row in cases.values()])).tolist(),
        "whole_mel_voicing_mae": previous["metrics"]["voiced_fraction"]["decoder_mel_mae"],
        "metrics": metrics, "selected_readout": artifact,
        "rows": [{**row, **{name: values[index] for name, values in measured.items()}}
                 for index, row in enumerate(baseline_rows.values())],
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("calibration", "direction", "stock", "capture", "native-mels", "previous-readout", "audit", "hift", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("calibration", "direction", "native-mels", "previous-readout", "voice"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--workers", type=int, default=4, choices=(1, 2, 3, 4))
    run(parser.parse_args())
