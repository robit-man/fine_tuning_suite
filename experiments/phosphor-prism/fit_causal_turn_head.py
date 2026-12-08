"""Compare a causal Qwen3-Omni audio head with duration and stock teacher controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoFeatureExtractor
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

from capture_turn_teacher import CLASSES, SAMPLES_PER_SECOND, audio_prefix
from probe_omni_donor_towers import load_tower


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signal_features(pcm):
    window = 320
    frames = np.pad(pcm, (0, -len(pcm) % window)).reshape(-1, window)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return np.array([len(pcm) / SAMPLES_PER_SECOND, rms.mean(), rms.max(),
                     np.mean(rms[-10:]), np.mean(rms[-25:]), np.mean(rms >= .01)],
                    dtype=np.float32)


@torch.inference_mode()
def acoustic_features(tower, processor, pcm):
    values = processor(pcm, sampling_rate=SAMPLES_PER_SECOND, padding=False,
                       return_attention_mask=True, return_tensors="pt")
    mask = values["attention_mask"].bool()[0]
    frames = tower(values["input_features"][0, :, mask].to("cuda", torch.bfloat16),
                   feature_lens=mask.sum().reshape(1).to("cuda")).last_hidden_state.float()
    if not frames.isfinite().all() or not frames.numel():
        raise RuntimeError("invalid acoustic feature sequence")
    return torch.cat((frames.mean(dim=0), frames[-4:].mean(dim=0)))


def prepare(manifest, teacher, tower, processor):
    originals = {r["waveform_sha256"]: r for r in read_rows(manifest)}
    observations = read_rows(teacher)
    expected_keys = {(digest, wait_ms) for digest in originals for wait_ms in (200, 500)}
    received_keys = {(row["waveform_sha256"], row["added_silence_ms"]) for row in observations}
    if received_keys != expected_keys or len(observations) != len(expected_keys):
        raise ValueError("each recording needs two matched teacher observations")
    target, soft, signal, audio, times = [], [], [], [], []
    for row in observations:
        source = originals[row["waveform_sha256"]]
        if (source["group"] != row["group"] or source["label"] != row["label"]
                or set(row["probabilities"]) != set(CLASSES)):
            raise ValueError("inconsistent teacher attribution")
        pcm = audio_prefix(manifest.parent / source["file"], row["waveform_sha256"])
        pcm = np.pad(pcm, (0, row["added_silence_ms"] * SAMPLES_PER_SECOND // 1000))
        torch.cuda.synchronize()
        start = time.monotonic()
        audio.append(acoustic_features(tower, processor, pcm))
        torch.cuda.synchronize()
        times.append((time.monotonic() - start) * 1000)
        signal.append(signal_features(pcm))
        target.append(CLASSES.index(row["label"]))
        soft.append([row["probabilities"][name] for name in CLASSES])
    return {"observations": observations, "target": torch.tensor(target, device="cuda"),
            "soft": torch.tensor(soft, device="cuda"),
            "signal": torch.as_tensor(np.stack(signal), device="cuda"),
            "audio": torch.stack(audio), "feature_ms": times}


def fit_head(train, eval_values, labels, teacher, teacher_weight):
    mean = train.mean(dim=0)
    scale = train.std(dim=0, unbiased=False).clamp_min(1e-3)
    divisor = scale * math.sqrt(train.shape[1])
    train, eval_values = (train - mean) / divisor, (eval_values - mean) / divisor
    layer = torch.nn.Linear(train.shape[1], len(CLASSES), device="cuda")
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.06, weight_decay=.1)
    for _ in range(160):
        optimizer.zero_grad()
        logits = layer(train)
        supervised = torch.nn.functional.cross_entropy(logits, labels)
        distill = -(teacher * logits.log_softmax(dim=-1)).sum(dim=-1).mean()
        loss = (1 - teacher_weight) * supervised + teacher_weight * distill
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        probs = layer(eval_values).softmax(dim=-1)
    if not probs.isfinite().all():
        raise RuntimeError("turn head produced non-finite probabilities")
    return probs, {"mean": mean.cpu(), "divisor": divisor.cpu(),
                   **{name: value.detach().cpu() for name, value in layer.state_dict().items()}}


def score(observations, probabilities):
    probabilities = probabilities.cpu().tolist()
    confusion = {label: {predicted: 0 for predicted in CLASSES} for label in CLASSES}
    done = including_hesitation = false_commits = 0
    rows = []
    for row, distribution in zip(observations, probabilities, strict=True):
        label = row["label"]
        prediction = CLASSES[max(range(len(CLASSES)), key=distribution.__getitem__)]
        confusion[label][prediction] += 1
        threshold = {200: .95, 500: .7}[row["added_silence_ms"]]
        commit = distribution[0] >= threshold
        done += commit and label == "finished"
        false_commits += commit and label != "finished"
        including_hesitation += label != "finished"
        rows.append({**{key: row[key] for key in ("group", "label", "file", "added_silence_ms")},
                     "probabilities": dict(zip(CLASSES, distribution, strict=True)),
                     "prediction": prediction, "commit_at_stock_threshold": commit})
    return {"correct": sum(confusion[label][label] for label in CLASSES), "cases": len(rows),
            "finished_released": done, "true_finished": len(rows) - including_hesitation,
            "premature_release": false_commits, "must_hold": including_hesitation, "confusion": confusion}, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("snapshot", "train", "eval", "teacher", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.startswith("GPU-") or "," in gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("turn fitting requires one broker-scoped CUDA device")
    train_items, eval_items = read_rows(args.train), read_rows(args.eval)
    for key in ("group", "waveform_sha256", "voice_sha256"):
        if {r[key] for r in train_items} & {r[key] for r in eval_items}:
            raise ValueError(f"held-out leakage on {key}")
    root = args.snapshot.resolve(strict=True)
    config = AutoConfig.from_pretrained(root, local_files_only=True).thinker_config.audio_config
    config._attn_implementation = "eager"
    processor = AutoFeatureExtractor.from_pretrained(root, local_files_only=True)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    tower, keys = load_tower(root, index, "thinker.audio_tower.",
                            Qwen3OmniMoeAudioEncoder(config).to("cuda", torch.bfloat16))
    args.out.mkdir(mode=0o700)
    (args.out / "resident").touch()
    train = prepare(args.train, args.teacher / "train.jsonl", tower, processor)
    evaluation = prepare(args.eval, args.teacher / "eval.jsonl", tower, processor)
    report = {"snapshot": str(root), "gpu_uuid": gpu, "tower_tensors": keys, "training_rows": len(train["target"]),
              "cohort_sha256": {"train": sha(args.train), "eval": sha(args.eval)},
              "median_feature_ms": round(float(np.median(evaluation["feature_ms"])), 3), "variants": {}}
    observations = evaluation["observations"]
    stock, rows = score(observations, evaluation["soft"])
    report["variants"]["stock_teacher"] = stock
    (args.out / "stock_teacher.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    for label, feature, teacher_weight in (("signal_only", "signal", 0.), ("audio_supervised", "audio", 0.),
                                           ("audio_distilled", "audio", .35)):
        probs, weights = fit_head(train[feature], evaluation[feature], train["target"], train["soft"], teacher_weight)
        summary, rows = score(observations, probs)
        report["variants"][label] = {"teacher_weight": teacher_weight, **summary}
        (args.out / f"{label}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        save_file(weights, args.out / f"{label}.safetensors")
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
