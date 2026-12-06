"""Strict-load the native donor towers and run acoustic and temporal controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder,
    Qwen3OmniMoeVisionEncoder,
)


def load_tower(checkpoint, weight_map, prefix, tower):
    by_shard = defaultdict(list)
    for key, shard in weight_map.items():
        if key.startswith(prefix):
            by_shard[shard].append(key)
    tensors = {}
    for shard, keys in by_shard.items():
        with safe_open(checkpoint / shard, framework="pt", device="cpu") as reader:
            for key in keys:
                tensor = reader.get_tensor(key)
                if tensor.dtype != torch.bfloat16:
                    raise ValueError(f"unexpected donor dtype for {key}: {tensor.dtype}")
                tensors[key.removeprefix(prefix)] = tensor
    tower.load_state_dict(tensors, strict=True)
    return tower.eval().requires_grad_(False), len(tensors)


def features(tensor):
    if not tensor.is_cuda or not tensor.numel() or not torch.isfinite(tensor).all():
        raise RuntimeError("donor did not produce finite CUDA features")
    raw = tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
            "sha256": hashlib.sha256(raw).hexdigest()}


def run(args):
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.startswith("GPU-") or "," in gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("donor parity requires one broker-scoped CUDA device")
    root = args.snapshot.resolve(strict=True)
    config = AutoConfig.from_pretrained(root, local_files_only=True).thinker_config
    proc = AutoProcessor.from_pretrained(root, local_files_only=True)
    weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    config.audio_config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    audio, audio_keys = load_tower(root, weight_map, "thinker.audio_tower.",
                                  Qwen3OmniMoeAudioEncoder(config.audio_config).to("cuda", torch.bfloat16))
    visual, visual_keys = load_tower(root, weight_map, "thinker.visual.",
                                    Qwen3OmniMoeVisionEncoder(config.vision_config).to("cuda", torch.bfloat16))
    args.out.mkdir(mode=0o700)
    (args.out / "resident").touch()
    raw = subprocess.check_output(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(args.audio),
                                   "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"])
    pcm = np.frombuffer(raw, dtype="<f4")
    video = torch.zeros(4, 3, 64, 64, dtype=torch.uint8)
    video[:2, 0, :32, :32] = 255
    video[2:, 2, 32:, 32:] = 224

    @torch.inference_mode()
    def encode_audio(samples):
        values = proc.feature_extractor(samples, sampling_rate=16_000, padding=False,
                                        return_attention_mask=True, return_tensors="pt")
        mask = values["attention_mask"].bool()[0]
        result = audio(values["input_features"][0, :, mask].to("cuda", torch.bfloat16),
                       feature_lens=mask.sum().reshape(1).to("cuda"))
        return features(result.last_hidden_state)

    @torch.inference_mode()
    def encode_video(frames):
        values = proc.video_processor(videos=[frames], do_sample_frames=False,
                                      return_tensors="pt")
        grid = values["video_grid_thw"].to("cuda")
        patches = values["pixel_values_videos"].to("cuda", torch.bfloat16)
        outputs, deepstack = visual(patches, grid_thw=grid)
        return {"grid_thw": grid.tolist(), "main": features(outputs),
                "deepstack": [features(tensor) for tensor in deepstack]}

    result = {"snapshot": str(root), "gpu_uuid": gpu, "torch": torch.__version__,
              "audio_tensor_count": audio_keys, "visual_tensor_count": visual_keys,
              "audio_input_sha256": hashlib.sha256(args.audio.read_bytes()).hexdigest(),
              "speech": encode_audio(pcm), "silence": encode_audio(np.zeros_like(pcm)),
              "video": encode_video(video), "reversed_video": encode_video(video.flip(0)),
              "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved()}
    if result["speech"] == result["silence"] or result["video"] == result["reversed_video"]:
        raise RuntimeError("paired input changes did not affect the donor features")
    (args.out / "probe.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
