"""Cache native acoustic input and freeze a small tool-supervised connector fit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fit_prism_audio_projector import read_pcm, sha
from training_suite.models.acoustic_input import encode_qwen_waveform
from training_suite.models.native_omni_towers import load_pinned_omni_audio_tower
from training_suite.sophon_native_server import configure_scoped_cuda, read_profile
from training_suite.training.acoustic_feature_cache import AcousticFeatureCache


def run(args):
    import hashlib

    import torch
    import transformers

    profile = read_profile(args.profile)
    donor_pins = profile["donor_safetensors"]
    reference = json.loads(args.reference_recipe.read_text())
    speech_manifest = Path(reference["speech_manifest"])
    if sha(speech_manifest) != reference["sha256"][str(speech_manifest)]:
        raise ValueError("speech replay manifest differs from the original frozen split")
    records = [json.loads(line) for line in speech_manifest.read_text().splitlines()]
    partitions = {split: [row for row in records if row["split"] == split][:limit]
                  for split, limit in (("train", args.train_clips), ("validation", args.validation_clips))}
    if len(partitions["train"]) != args.train_clips or len(partitions["validation"]) != args.validation_clips:
        raise ValueError("the frozen speech split cannot satisfy the requested control size")
    resolved = args.trajectories.resolve(strict=True)
    trajectory_rows = [json.loads(line) for line in resolved.read_text().splitlines()]
    screen_sha = sha(args.lexical_receipt)
    if not trajectory_rows or any(
        row["split"] != "train" or row["provenance"]["recording_fidelity_receipt_sha256"] != screen_sha
        or row["provenance"]["recording_fidelity"] != "exact_normalized_words_independent_whisper"
        for row in trajectory_rows
    ):
        raise ValueError("connector training requires lexically checked training-only trajectories")
    media_root = args.media_root.resolve(strict=True)
    work = [(Path(row["audio"]), row["sha256"]) for partition in partitions.values() for row in partition]
    for row in trajectory_rows:
        media, = row["media"]
        path = (media_root / media["path"]).resolve(strict=True)
        if not path.is_relative_to(media_root):
            raise ValueError("tool audio escapes the pinned training corpus")
        work.append((path, media["sha256"]))
    if len({digest for _, digest in work}) != len(work):
        raise ValueError("an acoustic recording occurs twice across the fit input groups")

    configure_scoped_cuda(args.cuda_memory_limit_mib)
    tower, tensor_count = load_pinned_omni_audio_tower(profile["donor_config"], donor_pins, device="cuda:0")
    extractor = transformers.AutoFeatureExtractor.from_pretrained(profile["donor_config"], local_files_only=True)
    identity = {"donor_pins": donor_pins, "torch": str(torch.__version__), "transformers": transformers.__version__,
                "capture_code": sha(Path(__file__)), "stage": "native_pre_proj2"}
    extractor_sha = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = AcousticFeatureCache(args.cache, extractor_sha256=extractor_sha, output_width=1280)
    (args.out / "ready").write_text(f"{tensor_count} BF16 tensors on CUDA\n")
    with torch.inference_mode():
        for path, digest in work:
            cache.get(path, audio_sha256=digest,
                      encode=lambda source: encode_qwen_waveform(read_pcm(source), extractor, tower))
    checkpoint = profile["connector"]
    inputs = (resolved, speech_manifest, args.lexical_receipt, checkpoint / "bridge.safetensors", checkpoint / "bridge_config.json")
    recipe = {"schema": reference["schema"], "activation_checkpointing": "non_reentrant",
              "speech_manifest": str(speech_manifest), "feature_cache": str(args.cache.resolve()),
              "feature_extractor_sha256": extractor_sha, "initial_connector": str(checkpoint),
              "teacher_trajectories": str(resolved), "teacher_media_root": str(media_root),
              "teacher_repeat": args.teacher_repeat, "train_clips": args.train_clips,
              "validation_clips": args.validation_clips, "train_evaluation_examples": 8,
              "updates": args.updates, "save_every": 8, "learning_rate": 0.00003, "seed": 81273,
              "sha256": {str(path): sha(path) for path in inputs}}
    summary = {"source": identity, "recordings_cached": len(work), "training_tool_recordings": len(trajectory_rows),
               "assistant_targets": sum(len(row["supervision"]["assistant_message_indices"]) for row in trajectory_rows),
               "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved()}
    (args.out / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "reference-recipe", "trajectories", "lexical-receipt", "media-root", "cache", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("train-clips", "validation-clips", "teacher-repeat", "updates", "cuda-memory-limit-mib"):
        parser.add_argument(f"--{name}", type=int, required=True)
    args = parser.parse_args()
    if min(args.train_clips, args.validation_clips, args.teacher_repeat, args.updates) < 1:
        parser.error("fit sizes and budgets must be positive")
    run(args)


if __name__ == "__main__":
    main()
