"""Initialize a native Prism video projector against the frozen Qwen4 visual space."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, Qwen3VLVideoProcessor
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeVisionEncoder
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel

from training_suite.models.native_omni_towers import load_bf16_tower
from training_suite.training.feature_alignment import fit_affine_ridge

SIZE = 128
FPS = 2
TRAIN_SEED = 17041
EVAL_SEED = 19483
COLORS = {"red": (226, 26, 35), "green": (29, 186, 72), "blue": (26, 78, 229),
          "yellow": (241, 208, 37), "purple": (145, 51, 205), "orange": (240, 112, 22)}
PROBES = (("red", "blue"), ("green", "yellow"), ("orange", "purple"), ("blue", "green"))
NORMALIZATION = ("patch_size", "temporal_patch_size", "merge_size", "image_mean", "image_std")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def synthetic_clip(rng, split, colors):
    y, x = np.ogrid[:SIZE, :SIZE]
    background = rng.integers(55, 210, 3)
    background = np.broadcast_to(background, (SIZE, SIZE, 3)).copy().astype("uint8")
    center_x, center_y = rng.integers(50, 79, 2)
    radius = int(rng.integers(29, 43))
    frames = []
    for frame, color in enumerate(color for color in colors for _ in range(2)):
        xx = np.abs(x - (center_x + (frame - 1) * 3))
        yy = np.abs(y - center_y)
        if split == "train":
            shape = xx**2 + yy**2 <= radius**2 if rng.uniform() > .5 else np.maximum(xx, yy) <= radius
        else:
            shape = xx + yy < int(radius * 1.35)
        canvas = background.copy()
        canvas[shape] = COLORS[color]
        frames.append(canvas)
    return np.stack(frames)


@torch.inference_mode()
def encode_pair(frames, processor, donor, original):
    values = processor(videos=[frames], do_sample_frames=False, do_resize=False, return_tensors="pt")
    grid = values["video_grid_thw"].to("cuda")
    patches = values["pixel_values_videos"].to("cuda", torch.bfloat16)
    output = donor(patches, grid_thw=grid)
    if isinstance(output, tuple):
        source = output[0]
    else:
        source = output.pooler_output
    target = original(patches, grid_thw=grid).pooler_output
    if source.shape != target.shape or source.shape != (32, 2048):
        raise RuntimeError(f"unaligned native video geometry: {source.shape}, {target.shape}, {grid.tolist()}")
    if not torch.isfinite(source).all() or not torch.isfinite(target).all():
        raise RuntimeError("frozen visual encoder returned nonfinite features")
    return source.float(), target.float(), grid.cpu()


def encode_partition(processor, donor, original, *, train):
    rng = np.random.default_rng(TRAIN_SEED if train else EVAL_SEED)
    split = "train" if train else "held_out"
    inputs, labels, rows = [], [], []
    for i in range(64 if train else 24):
        colors = tuple(rng.choice(list(COLORS), size=2, replace=False).tolist())
        video = synthetic_clip(rng, split, colors)
        source, target, grid = encode_pair(video, processor, donor, original)
        inputs.append(source)
        labels.append(target)
        rows.append({"clip": f"{split}-{i:03}", "frame_sha256": hashlib.sha256(video.tobytes()).hexdigest(),
                     "colors": colors, "grid_thw": grid.tolist()})
    return torch.stack(inputs), torch.stack(labels), rows


def metrics(projected, target):
    cosine = torch.nn.functional.cosine_similarity(projected, target, dim=-1)
    swapped = target.reshape(target.shape[0], 2, 16, 2048).flip(1).reshape_as(target)
    reverse_cos = torch.nn.functional.cosine_similarity(projected, swapped, dim=-1)
    return {"mse": (projected - target).square().mean().item(), "cosine": cosine.mean().item(),
            "prefers_correct_order": int((cosine.mean(1) > reverse_cos.mean(1)).sum().item()),
            "total_clips": target.shape[0]}


def run(args):
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.startswith("GPU-") or "," in gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("the paired frozen encoders require one broker-scoped CUDA device")
    donor_config = AutoConfig.from_pretrained(args.donor, local_files_only=True).thinker_config.vision_config
    base_config = AutoConfig.from_pretrained(args.target, local_files_only=True).vision_config
    donor_config._attn_implementation = base_config._attn_implementation = "eager"
    donor_preprocessing = json.loads((args.donor / "preprocessor_config.json").read_text())
    target_preprocessing = json.loads((args.target_metadata / "video_preprocessor_config.json").read_text())
    if any(donor_preprocessing[name] != target_preprocessing[name] for name in NORMALIZATION):
        raise ValueError("the two native towers need different input transforms")
    processor = Qwen3VLVideoProcessor.from_pretrained(args.target_metadata, local_files_only=True)
    donor_index = json.loads((args.donor / "model.safetensors.index.json").read_text())["weight_map"]
    original_index = json.loads((args.target / "model.safetensors.index.json").read_text())["weight_map"]
    donor, donor_count = load_bf16_tower(args.donor, donor_index, "thinker.visual.",
                                     Qwen3OmniMoeVisionEncoder(donor_config).to("cuda", torch.bfloat16))
    original, original_count = load_bf16_tower(args.target, original_index, "model.visual.",
                                          Qwen4MoeVisionModel(base_config).to("cuda", torch.bfloat16))
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    training_x, training_y, training = encode_partition(processor, donor, original, train=True)
    eval_x, eval_y, held_out = encode_partition(processor, donor, original, train=False)
    if {x["frame_sha256"] for x in training} & {x["frame_sha256"] for x in held_out}:
        raise RuntimeError("a held-out video occurs in the fitting split")
    mapping, bias = fit_affine_ridge(training_x, training_y, relative_penalty=.5)
    shuffled_mapping, shuffled_bias = fit_affine_ridge(training_x, training_y.roll(1, dims=0), relative_penalty=.5)
    save_file({"weight": mapping.T.contiguous().cpu(), "bias": bias.cpu()}, str(args.out / "video_projector.safetensors"))
    report = {"scope": "synthetic video geometry bridge; both towers frozen; evaluation uses unseen diamond shapes, backgrounds and seeds",
              "gpu_uuid": gpu, "preprocessor_sha256": sha(args.target_metadata / "video_preprocessor_config.json"),
              "donor_tensors": donor_count, "qwen4_vision_tensors": original_count,
              "train_clips": len(training), "held_out_clips": len(held_out),
              "controls": {"identity": metrics(eval_x, eval_y),
                           "mean": metrics(training_y.mean((0, 1)).expand_as(eval_y), eval_y),
                           "paired": metrics(eval_x @ mapping + bias, eval_y),
                           "shuffled": metrics(eval_x @ shuffled_mapping + shuffled_bias, eval_y)}}
    probes = []
    rng = np.random.default_rng(30137)
    for index, colors in enumerate(PROBES):
        frames = synthetic_clip(rng, "held_out", colors)
        for direction, video in (("forward", frames), ("reverse", frames[::-1].copy())):
            source, target, grid = encode_pair(video, processor, donor, original)
            name = f"temporal-{index}-{direction}"
            save_file({"native_video": target.cpu(), "bridged_video": (source @ mapping + bias).cpu(),
                       "raw_donor_video": source.cpu(), "grid_thw": grid},
                      str(args.out / f"{name}.safetensors"))
            probes.append({"id": name, "color_order": colors if direction == "forward" else colors[::-1],
                           "fps": FPS, "rows": target.shape[0], "frames_sha256": hashlib.sha256(video.tobytes()).hexdigest()})
    for name, value in (("summary.json", report), ("cohort.json", {"train": training, "held_out": held_out}),
                        ("native_probes.json", probes)):
        (args.out / name).write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("donor", "target", "target-metadata", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
