"""Cache native acoustic input and freeze a small tool-supervised connector fit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from fit_prism_audio_projector import read_pcm, sha
from training_suite.models.acoustic_input import encode_qwen_waveform
from training_suite.models.native_omni_towers import load_pinned_omni_audio_tower
from training_suite.sophon_native_server import configure_scoped_cuda, read_profile
from training_suite.training.acoustic_feature_cache import AcousticFeatureCache


def verified_synthetic_negatives(root, partition, source_digest):
    from prism_entity_tool_cases import entity_cases, replay_entity_case
    from render_prism_tool_curriculum import write_nonverbal
    from training_suite.datasets.sophon_tool_trajectories import json_bytes, sha256

    source = root / "trajectories.jsonl"
    if sha(source) != source_digest:
        raise ValueError(f"changed authored {partition} trajectories")
    original = {row["id"]: row for row in map(json.loads, source.read_text().splitlines())}
    checked = []
    with TemporaryDirectory() as directory:
        fixture = Path(directory) / "reproduced.wav"
        for index, case in enumerate(entity_cases(partition)):
            if case["request"]:
                continue
            identity = f"entity-{partition}-{index:03d}"
            row = original[identity]
            messages, targets = replay_entity_case(case)
            media, = row["media"]
            write_nonverbal(case, fixture)
            if (row["split"] != partition or row["group_id"] != case["group_id"] or row["messages"] != messages
                    or row["supervision"]["assistant_message_indices"] != targets or row["supervision"]["transcript"]
                    or row["provenance"]["behavior"] != case["behavior"]
                    or row["provenance"]["scenario_sha256"] != sha256(json_bytes(case))
                    or media["path"] != f"{identity}.wav" or media["sha256"] != sha(fixture)
                    or sha(root / media["path"]) != media["sha256"]):
                raise ValueError(f"synthetic acoustic provenance does not reproduce: {identity}")
            row["provenance"].update(recording_fidelity="verified_authored_nonspeech_waveform",
                                     authored_source_sha256=source_digest)
            checked.append(row)
    return checked


def verified_trajectories(path, root, partition, screen_sha, *, negatives_pin=None, out=None):
    path = path.resolve(strict=True)
    root = root.resolve(strict=True)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if not records or len({record["id"] for record in records}) != len(records):
        raise ValueError("matched tool supervision needs unique nonempty trajectory IDs")
    for row in records:
        if (row["split"] != partition or row["provenance"]["recording_fidelity_receipt_sha256"] != screen_sha
                or row["provenance"]["recording_fidelity"] != "exact_normalized_words_independent_whisper"):
            raise ValueError(f"invalid lexically checked {partition} trajectory: {row['id']}")
    if negatives_pin is not None:
        authored = verified_synthetic_negatives(root, partition, negatives_pin)
        records = [row for row in records if row["supervision"]["transcript"]] + authored
        path = out / f"{partition}-verified-trajectory.jsonl"
        with path.open("x") as stream:
            for row in records:
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    work = []
    for row in records:
        media, = row["media"]
        source = (root / media["path"]).resolve(strict=True)
        if not source.is_relative_to(root):
            raise ValueError("tool audio escapes the pinned corpus")
        work.append((source, media["sha256"]))
    return path, root, records, work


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
    screen_sha = sha(args.lexical_receipt)
    resolved, media_root, trajectory_rows, tool_audio = verified_trajectories(
        args.trajectories, args.media_root, "train", screen_sha,
        negatives_pin=args.entity_nonspeech_sha256[0] if args.entity_nonspeech_sha256 else None, out=args.out,
    )
    work = [(Path(row["audio"]), row["sha256"]) for partition in partitions.values() for row in partition]
    work.extend(tool_audio)
    validation_recipe = {}
    validation_count = 0
    if args.validation_trajectories:
        path, root, selected, validation_audio = verified_trajectories(
            args.validation_trajectories, args.validation_media_root, "validation", screen_sha,
            negatives_pin=args.entity_nonspeech_sha256[1] if args.entity_nonspeech_sha256 else None, out=args.out,
        )
        if {row["group_id"] for row in selected} & {row["group_id"] for row in trajectory_rows}:
            raise ValueError("entity recording groups overlap across training and validation")
        work.extend(validation_audio)
        validation_count = len(selected)
        validation_recipe = {"validation_trajectories": str(path), "validation_media_root": str(root),
                             "validation_examples_per_group": args.validation_examples_per_group}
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
    inputs = [resolved, speech_manifest, args.lexical_receipt, checkpoint / "bridge.safetensors", checkpoint / "bridge_config.json"]
    if validation_recipe:
        inputs.append(Path(validation_recipe["validation_trajectories"]))
    if args.entity_nonspeech_sha256:
        inputs.extend((media_root / "trajectories.jsonl", root / "trajectories.jsonl"))
    recipe = {"schema": reference["schema"], "activation_checkpointing": "non_reentrant",
              "speech_manifest": str(speech_manifest), "feature_cache": str(args.cache.resolve()),
              "feature_extractor_sha256": extractor_sha, "initial_connector": str(checkpoint),
              "teacher_trajectories": str(resolved), "teacher_media_root": str(media_root),
              "teacher_repeat": args.teacher_repeat, "train_clips": args.train_clips,
              "validation_clips": args.validation_clips, "train_evaluation_examples": 8,
              "updates": args.updates, "save_every": 8, "learning_rate": args.learning_rate, "seed": 81273,
              "sha256": {str(path): sha(path) for path in inputs}, **validation_recipe}
    summary = {"source": identity, "recordings_cached": len(work), "training_tool_recordings": len(trajectory_rows),
               "assistant_targets": sum(len(row["supervision"]["assistant_message_indices"]) for row in trajectory_rows),
               "validation_tool_recordings": validation_count,
               "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved()}
    if validation_recipe:
        for objective in ("joint", "transcript"):
            (args.out / f"{objective}-recipe.json").write_text(json.dumps({**recipe, "teacher_objective": objective}, indent=2) + "\n")
    else:
        (args.out / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "reference-recipe", "trajectories", "lexical-receipt", "media-root", "cache", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("train-clips", "validation-clips", "teacher-repeat", "updates", "cuda-memory-limit-mib"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--validation-trajectories", type=Path)
    parser.add_argument("--validation-media-root", type=Path)
    parser.add_argument("--validation-examples-per-group", type=int, default=8)
    parser.add_argument("--entity-nonspeech-sha256", nargs=2, metavar=("TRAIN", "VALIDATION"),
                        help="include hash-reproduced entity silence and tones independent of the lexical screen")
    parser.add_argument("--learning-rate", type=float, default=0.00003)
    args = parser.parse_args()
    if min(args.train_clips, args.validation_clips, args.teacher_repeat, args.updates, args.validation_examples_per_group) < 1:
        parser.error("fit sizes and budgets must be positive")
    if bool(args.validation_trajectories) != bool(args.validation_media_root):
        parser.error("validation trajectories and their media root must be supplied together")
    if args.entity_nonspeech_sha256 and not args.validation_trajectories:
        parser.error("entity synthetic negatives require a separate validation partition")
    run(args)


if __name__ == "__main__":
    main()
