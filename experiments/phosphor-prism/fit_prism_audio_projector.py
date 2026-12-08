"""Distill a trained Qwen4 audio connector into a frozen native Qwen3-Omni audio path."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

from training_suite.models.native_omni_towers import load_bf16_tower
from training_suite.models.acoustic_input import encode_qwen_waveform
from training_suite.training.acoustic_feature_cache import AcousticFeatureCache
from training_suite.training.acoustic_projection import load_acoustic_connector
from training_suite.training.feature_alignment import fit_affine_ridge


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_pcm(path):
    raw = subprocess.check_output(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
                                   "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"])
    return np.frombuffer(raw, dtype="<f4")


def encode(samples, proc, tower):
    values = proc.feature_extractor(samples, sampling_rate=16_000, padding=False,
                                    return_attention_mask=True, return_tensors="pt")
    mask = values["attention_mask"].bool()[0]
    result = tower(values["input_features"][0, :, mask].to("cuda", torch.bfloat16),
                   feature_lens=mask.sum().reshape(1).to("cuda"))
    rows = result.last_hidden_state
    if rows.ndim != 2 or rows.shape[-1] != 2048 or not rows.is_cuda or not torch.isfinite(rows).all():
        raise RuntimeError("invalid original Qwen3-Omni acoustic features")
    return rows


def align_rows(rows, length):
    if rows.shape[0] == length:
        return rows
    return torch.nn.functional.interpolate(rows.T[None], size=length, mode="linear", align_corners=False)[0].T


def select_rows(manifest, train_count, eval_count):
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    rng = random.Random(81273)
    train, evaluation = (rng.sample([row for row in records if row["split"] == split], count)
                         for split, count in (("train", train_count), ("validation", eval_count)))
    for key in ("group_id", "sha256"):
        if {row[key] for row in train} & {row[key] for row in evaluation}:
            raise ValueError(f"audio fit and evaluation overlap on {key}")
    return train, evaluation


def metrics(rows, eval_inputs, eval_labels):
    cosine, losses, correct_order = [], [], 0
    for source, target in zip(eval_inputs, eval_labels, strict=True):
        result = rows(source)
        scores = torch.nn.functional.cosine_similarity(result, target, dim=-1)
        scrambled = torch.nn.functional.cosine_similarity(result, target.flip(0), dim=-1)
        cosine.append(scores.mean())
        losses.append((result - target).square().mean())
        correct_order += scores.mean().item() > scrambled.mean().item()
    return {"mean_clip_cosine": torch.stack(cosine).mean().item(),
            "mean_clip_mse": torch.stack(losses).mean().item(),
            "prefers_correct_time_order": correct_order, "clips": len(eval_labels)}


def no_ref_regeneration(path):
    raise FileNotFoundError(f"missing the pinned legacy acoustic feature for {path.name}")


@torch.inference_mode()
def run(args):
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.startswith("GPU-") or "," in gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("audio tower training requires one broker-scoped CUDA device")
    recipe = json.loads(args.reference_recipe.read_text())
    manifest = Path(recipe["speech_manifest"])
    if sha(manifest) != recipe["sha256"][str(manifest)]:
        raise RuntimeError("the reference audio corpus did not match its pinned manifest")
    train, evaluation = select_rows(manifest, args.train_clips, args.eval_clips)
    weights = args.donor / "model-00001-of-00015.safetensors"
    before = {"weights": sha(weights), "processor": sha(args.donor / "preprocessor_config.json"),
              "config": sha(args.donor / "config.json"), "code": sha(Path(__file__)),
              "transformers": args.transformers_revision, "torch": str(torch.__version__)}
    if before["weights"] != args.donor_shard_sha256:
        raise RuntimeError("Qwen3-Omni donor checkpoint did not match the strict tensor intake")
    fingerprint = hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest()
    donor_cache = AcousticFeatureCache(args.cache, extractor_sha256=fingerprint, output_width=2048)
    reference = AcousticFeatureCache(Path(recipe["feature_cache"]),
                                     extractor_sha256=recipe["feature_extractor_sha256"], output_width=1280)
    config = AutoConfig.from_pretrained(args.donor, local_files_only=True).thinker_config.audio_config
    proc = AutoProcessor.from_pretrained(args.donor, local_files_only=True)
    config._attn_implementation = "eager"
    index = json.loads((args.donor / "model.safetensors.index.json").read_text())["weight_map"]
    audio, keys = load_bf16_tower(args.donor, index, "thinker.audio_tower.",
                            Qwen3OmniMoeAudioEncoder(config).to("cuda", torch.bfloat16))
    connector = load_acoustic_connector(args.reference_connector, device="cuda:0", dtype=torch.float32)
    (args.out / "ready").write_text(gpu + "\n")

    def extract_partition(records):
        sources, targets, full_targets, receipts = [], [], [], []
        for row in records:
            path = Path(row["audio"])
            legacy = reference.get(path, audio_sha256=row["sha256"], encode=no_ref_regeneration).to("cuda", torch.float32)
            source = donor_cache.get(path, audio_sha256=row["sha256"],
                                     encode=lambda p: encode(read_pcm(p), proc, audio)).to("cuda", torch.float32)
            target = connector(legacy[None]).embeddings[0]
            sources.append(source)
            full_targets.append(target)
            targets.append(align_rows(target, source.shape[0]))
            receipts.append({"id": row["id"], "group": row["group_id"], "audio_file_sha256": row["sha256"],
                             "donor_rows": source.shape[0], "reference_rows": target.shape[0]})
        return sources, targets, full_targets, receipts

    train_x, train_y, _, train_receipts = extract_partition(train)
    eval_x, eval_y, full_eval_y, eval_receipts = extract_partition(evaluation)
    weights, bias = fit_affine_ridge(torch.cat(train_x), torch.cat(train_y), relative_penalty=.5)
    shuffled_targets = [align_rows(target, source.shape[0]) for source, target in
                        zip(train_x, [train_y[-1], *train_y[:-1]], strict=True)]
    shuffled_w, shuffled_b = fit_affine_ridge(torch.cat(train_x), torch.cat(shuffled_targets), relative_penalty=.5)
    mean = torch.cat(train_y).mean(0)
    # Qwen3-Omni exposes the exact stage the old affine connector consumed. Compare before exporting a new learned fit.
    tap_features = [encode_qwen_waveform(read_pcm(Path(row["audio"])), proc.feature_extractor, audio).float()
                    for row in evaluation]
    if any(features.shape != (target.shape[0], connector.config.source_width)
           for features, target in zip(tap_features, full_eval_y, strict=True)):
        raise RuntimeError("native pre-projection audio geometry differs from the preserved connector")

    def apply_preserved_connector(features):
        return connector(features[None]).embeddings[0]

    controls = {
        "paired": metrics(lambda source: source @ weights + bias, eval_x, eval_y),
        "identity": metrics(lambda source: source, eval_x, eval_y),
        "shuffled_utterance": metrics(lambda source: source @ shuffled_w + shuffled_b, eval_x, eval_y),
        "mean_only": metrics(lambda source: mean.expand_as(source), eval_x, eval_y),
        "native_tap_preserved_connector": metrics(apply_preserved_connector, tap_features, full_eval_y),
    }
    save_file({"weight": weights.T.contiguous().cpu(), "bias": bias.cpu()}, str(args.out / "audio_projector.safetensors"))
    probes = []
    for row, native, target, tapped in zip(evaluation[:4], eval_x[:4], full_eval_y[:4], tap_features[:4], strict=True):
        silent = encode(np.zeros_like(read_pcm(Path(row["audio"]))), proc, audio).float()
        if native.shape != silent.shape:
            raise RuntimeError("matched silence had a different sequence geometry")
        save_file({"bridged_audio": (native @ weights + bias).cpu(), "reference_audio": target.cpu(),
                   "tapped_audio": apply_preserved_connector(tapped).cpu(),
                   "bridged_silence": (silent @ weights + bias).cpu()},
                  str(args.out / f"{row['id']}.safetensors"))
        probes.append({key: row[key] for key in ("id", "transcript", "sha256")})
    (args.out / "native_probes.json").write_text(json.dumps(probes, indent=2) + "\n")
    (args.out / "cohort.json").write_text(json.dumps({"train": train_receipts, "held_out": eval_receipts}, indent=2) + "\n")
    report = {"scope": "native Qwen3-Omni audio to trained legacy Qwen4 acoustic space; clip-disjoint controls",
              "gpu_uuid": gpu, "donor_tensors": keys, "donor_identity": before,
              "reference_recipe_sha256": sha(args.reference_recipe), "reference_weights_sha256":
              sha(args.reference_connector / "bridge.safetensors"), "train_clips": len(train),
              "held_out_clips": len(evaluation), "exact_frame_counts": sum(
                  row["donor_rows"] == row["reference_rows"] for row in train_receipts + eval_receipts),
              "controls": controls, "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved()}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("donor", "reference-recipe", "reference-connector", "cache", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("donor-shard-sha256", "transformers-revision"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--train-clips", type=int, required=True)
    parser.add_argument("--eval-clips", type=int, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
