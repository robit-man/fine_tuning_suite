"""Calibrate a causal mel-only voicing guard on native stock training audio."""

from argparse import ArgumentParser
from pathlib import Path

import librosa
import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from fit_native_whisper_spectrum import frame_context
from probe_native_whisper_excitation import RATE, read_audio
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

MEL_HOP = 480
ANALYSIS_WINDOW = 1536
MIN_VOICED_RECALL = 0.95


def stock_labels(signal, mel_frames):
    hop = MEL_HOP // 2
    pitch, voiced, _ = librosa.pyin(
        signal, sr=RATE, fmin=65, fmax=475, frame_length=ANALYSIS_WINDOW, hop_length=hop
    )
    rms = librosa.feature.rms(y=signal, frame_length=ANALYSIS_WINDOW, hop_length=hop)[0]
    active = rms > max(float(np.quantile(rms, 0.9)) * 0.1, 1e-5)
    # A 20 ms native frame is labeled by the center of its original PCM interval.
    eligible = active[1::2]
    labels = (voiced & np.isfinite(pitch))[1::2]
    if len(labels) != mel_frames or not eligible.any():
        raise ValueError("Stock PCM and its native mel do not share a measurable frame clock")
    return labels, eligible


def fit_view(features, labels, groups):
    script_weight = 1 / np.bincount(groups)[groups]

    def train(rows):
        weights = script_weight[rows]
        scaler = StandardScaler().fit(features[rows], sample_weight=weights)
        model = LogisticRegression(C=0.5, max_iter=300)
        model.fit(scaler.transform(features[rows]), labels[rows], sample_weight=weights / weights.mean())
        coefficients = model.coef_[0] / scaler.scale_
        intercept = model.intercept_[0] - scaler.mean_ @ coefficients
        return coefficients, float(intercept)

    scores = np.empty(len(labels), dtype=np.float64)
    for learn, test in GroupKFold(n_splits=4).split(features, labels, groups=groups):
        weights, bias = train(learn)
        scores[test] = np.einsum("fi,i->f", features[test], weights, dtype=np.float64) + bias
    positive = np.sort(scores[labels])
    required = int(np.ceil(MIN_VOICED_RECALL * len(positive)))
    threshold = float(positive[-required])
    retained = scores >= threshold
    voiced = int(labels.sum())
    unvoiced = int((~labels).sum())
    counts = {
        "voiced_frames": voiced,
        "voiced_retained": int(np.count_nonzero(labels & retained)),
        "unvoiced_frames": unvoiced,
        "unvoiced_protected": int(np.count_nonzero(~labels & ~retained)),
    }
    weights, bias = train(np.arange(len(labels)))
    return counts, {"coef": weights.tolist(), "intercept": bias, "threshold": threshold}


def fit(args):
    mels = read_pinned(args.mels, args.mels_sha256)
    stock = read_pinned(args.stock, args.stock_sha256)
    if (
        mels["stock_sha256"] != args.stock_sha256
        or mels["sample_rate_hz"] != RATE
        or mels["mel_hop_samples"] != MEL_HOP
        or stock["completed"] != stock["replay_exact"]
    ):
        raise ValueError("Voicing calibration requires the exact native training replay and sample clock")
    spectral, energy, labels, groups = [], [], [], []
    for group, (take, mel) in enumerate(zip(stock["rows"], mels["rows"], strict=True)):
        path = args.mels.parent / mel["file"]
        if (
            mel["id"] != take["id"]
            or mel["waveform_sha256"] != take["waveform_sha256"]
            or digest(path) != mel["sha256"]
        ):
            raise ValueError(f"Stock audio and its mel diverged for {take['id']}")
        matrix = np.load(path, allow_pickle=False).T
        signal = read_audio(args.stock.parent / f"{take['id']}.wav", take["waveform_sha256"])
        if matrix.shape != (len(signal) // MEL_HOP, 80) or len(signal) % MEL_HOP:
            raise ValueError(f"Stock audio and mel lengths disagree for {take['id']}")
        marked, active = stock_labels(signal, len(matrix))
        spectral.append(frame_context(matrix)[active])
        energy.append(matrix.mean(axis=1, keepdims=True)[active])
        labels.append(marked[active])
        groups.append(np.full(int(active.sum()), group))
        print(f"{group + 1}/{len(mels['rows'])} native stock labels", flush=True)
    truth, split = np.concatenate(labels), np.concatenate(groups)
    energy_counts, _ = fit_view(np.concatenate(energy), truth, split)
    spectral_counts, gate = fit_view(np.concatenate(spectral), truth, split)
    write_json(
        args.out,
        {
            "feature": "stock-mel-shape-and-previous-change",
            "scope": "Out-of-fold pYIN diagnostics on training scripts; not a rendered audio measurement",
            "stock_sha256": args.stock_sha256,
            "mels_sha256": args.mels_sha256,
            "scripts": len(groups),
            "minimum_voiced_recall": MIN_VOICED_RECALL,
            "energy": energy_counts,
            "spectral": spectral_counts,
            "gate": gate,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("stock", "mels", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("stock", "mels"):
        cli.add_argument(f"--{name}-sha256", required=True)
    fit(cli.parse_args())
