"""Fit a differentiable mel speaker-similarity probe on licensed source audio."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import median
import wave

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from hift_reference_oracle import SAMPLE_RATE, sha256, verify


def acoustic_summary(mels):
    """Pool the spectral envelope, variation, and frame transitions with soft activity weights."""
    if mels.ndim != 3 or mels.shape[-1] != 80 or mels.shape[1] < 2:
        raise ValueError("expected batch × time × 80 log-mel features")
    level = torch.logsumexp(mels[..., :60], dim=-1)
    active = torch.sigmoid((level - level.amax(dim=1, keepdim=True) + 3.) * 2.).unsqueeze(-1)
    weight = active / active.sum(dim=1, keepdim=True)
    mean = (weight * mels).sum(dim=1)
    std = (weight * (mels - mean[:, None]).square()).sum(dim=1).clamp_min(1e-6).sqrt()
    transitions = mels.diff(dim=1)
    delta = (weight[:, 1:] * transitions.square()).sum(dim=1).clamp_min(1e-6).sqrt()
    return torch.cat((mean, std, delta), dim=-1)


def predict(mels, weights):
    features = acoustic_summary(mels)
    normalized = (features - weights["mean"]) / weights["scale"]
    return F.normalize(normalized @ weights["readout"] + weights["bias"], dim=-1)


def read_split(cache, split):
    values, identities, speakers = [], [], []
    for line in (cache / f"{split}.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["split"] != split:
            raise ValueError("cached feature split changed")
        if "rejected" in row:
            continue
        path = (cache / row["feature_file"]).resolve(strict=True)
        if not path.is_relative_to(cache.resolve()):
            raise ValueError("cached feature filename escapes the verified cache")
        verify(path, row["feature_sha256"])
        features = load_file(path, device="cpu")
        values.append(acoustic_summary(features["speech_feat"]))
        identities.append(features["embedding"])
        speakers.append(row["speaker_id"])
    if not values:
        raise ValueError(f"empty eligible speaker probe split: {split}")
    return torch.cat(values), F.normalize(torch.cat(identities), dim=-1), speakers


def fit(args):
    from scipy.stats import rankdata, spearmanr

    contract = json.loads((args.cache / "contract.json").read_bytes())
    index = json.loads((args.cache / "summary.json").read_bytes())
    if contract["admission"]["lane"] != "deployable" or index["contract_sha256"] != sha256(args.cache / "contract.json"):
        raise ValueError("speaker probe needs the independently admitted human feature cache")
    x, y, train = read_split(args.cache, "train")
    check, target, dev = read_split(args.cache, "dev")
    if set(train) & set(dev) or {"train": len(train), "dev": len(dev)} != index["features_by_split"]:
        raise ValueError("speaker probe requires complete speaker-disjoint fitting and dev audio")
    mean, scale = x.mean(0), x.std(0).clamp_min(.01)
    z = (x - mean) / scale
    bias = y.mean(dim=0)
    covariance = (z.T @ z) / len(z)
    regularized = covariance + args.ridge * torch.eye(covariance.shape[0])
    readout = torch.linalg.solve(regularized, (z.T @ (y - bias)) / len(z)).contiguous()
    weights = {"mean": mean, "scale": scale, "bias": bias, "readout": readout}
    predicted = F.normalize(((check - mean) / scale) @ readout + bias, dim=-1)
    pairs = torch.triu_indices(len(dev), len(dev), offset=1)
    y_actual = (target @ target.T)[pairs[0], pairs[1]].numpy()
    y_predicted = (predicted @ predicted.T)[pairs[0], pairs[1]].numpy()
    same = torch.tensor([dev[i] == dev[j] for i, j in zip(*pairs.tolist(), strict=True)]).numpy()
    pos, neg = int(same.sum()), int((~same).sum())

    def auc(scores):
        return float((rankdata(scores)[same].sum() - pos * (pos + 1) / 2) / (pos * neg))

    args.out.mkdir(mode=0o700)
    path = args.out / "speaker-probe.safetensors"
    save_file(weights, path)
    report = {"scope": "linear mel-to-CAM++ training proxy, independent held-out speakers on recorded speech",
              "checkpoint_sha256": sha256(path), "cache_contract_sha256": index["contract_sha256"],
              "train": {"recordings": len(train), "speakers": len(set(train)), "sha256": sha256(args.cache / "train.jsonl")},
              "dev": {"recordings": len(dev), "speakers": len(set(dev)), "sha256": sha256(args.cache / "dev.jsonl")},
              "ridge": args.ridge, "target_per_clip_cosine_median": float(median((predicted * target).sum(-1).tolist())),
              "pairs": {"same_speaker": pos, "different_speaker": neg,
                        "camplusplus_auc": auc(y_actual), "probe_auc": auc(y_predicted),
                        "pairwise_spearman": float(spearmanr(y_actual, y_predicted).statistic)}}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def check_reconstructions(args):
    from scipy.stats import spearmanr
    from torchaudio.functional import resample
    from vllm_omni.model_executor.models.cosyvoice3.utils import mel_spectrogram

    weight_path = args.probe / "speaker-probe.safetensors"
    verify(weight_path, json.loads((args.probe / "summary.json").read_bytes())["checkpoint_sha256"])
    weights = load_file(weight_path, device="cpu")
    render_root = args.experiment / "renders"
    rows = list(map(json.loads, (render_root / "waveforms.jsonl").read_text().splitlines()))
    measured = {row["id"]: row["arms"] for row in json.loads((args.experiment / "acoustics/rows.json").read_bytes())}

    def encode(path, digest):
        verify(path, digest)
        import numpy as np

        with wave.open(str(path), "rb") as audio:
            if (audio.getframerate(), audio.getsampwidth(), audio.getnchannels()) != (SAMPLE_RATE, 2, 1):
                raise ValueError("reconstruction probe expects 24 kHz mono PCM16")
            values = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype(np.float32) / 32768
        signal = torch.from_numpy(values).unsqueeze(0)
        signal = resample(resample(signal, SAMPLE_RATE, 16_000), 16_000, SAMPLE_RATE)
        mels = mel_spectrogram(signal, n_fft=1920, num_mels=80, sampling_rate=SAMPLE_RATE, hop_size=480,
                               win_size=1920, fmin=0, fmax=None, center=False)
        return predict(mels.transpose(1, 2), weights)

    results = []
    for row in rows:
        source = encode(Path(row["source"]), row["source_sha256"])
        comparison = {}
        for name, arm in row["arms"].items():
            output = encode(render_root / arm["file"], arm["sha256"])
            comparison[name] = {"probe": float((source * output).sum()),
                                "camplusplus": measured[row["id"]][name]["speaker_cosine"]}
        results.append({"id": row["id"], "arms": comparison})
    baseline, candidate = args.arms
    deltas = {metric: [row["arms"][candidate][metric] - row["arms"][baseline][metric] for row in results]
              for metric in ("probe", "camplusplus")}
    agreed = sum((estimated > 0) == (absolute > 0) for estimated, absolute in zip(*deltas.values(), strict=True))
    args.out.mkdir(mode=0o700)
    (args.out / "rows.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    report = {"scope": "paired change in speaker similarity over frozen E2 renderings with different enrollment",
              "cases": len(results), "sign_agreement": agreed, "arms": list(args.arms),
              "median_delta": {name: median(values) for name, values in deltas.items()},
              "delta_rank_correlation": float(spearmanr(*deltas.values()).statistic)}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    train = stages.add_parser("fit")
    train.add_argument("--cache", type=Path, required=True)
    train.add_argument("--ridge", type=float, default=.3)
    train.add_argument("--out", type=Path, required=True)
    evaluate = stages.add_parser("reconstructions")
    for name in ("probe", "experiment", "out"):
        evaluate.add_argument(f"--{name}", type=Path, required=True)
    evaluate.add_argument("--arms", nargs=2, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_available():
        parser.error("run the offline speaker probe on an explicitly scoped CPU process")
    torch.set_num_threads(3)
    if args.stage == "fit":
        if not 0 < args.ridge <= 10:
            parser.error("ridge must be positive and bounded")
        fit(args)
    else:
        check_reconstructions(args)


if __name__ == "__main__":
    main()
