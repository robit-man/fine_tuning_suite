"""Fit the frozen Qwen 4B connector on labeled audio with matched read-speech retention."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from evaluate_auditory_grounding import LETTERS, digest, order, question_for
from training_suite.sophon_native_server import configure_scoped_cuda, read_profile
from training_suite.training.acoustic_feature_cache import AcousticFeatureCache

SCHEMA = "robit.sophon-auditory-choice-fit.v1"
WIDTH = 1280


def freeze(args) -> dict:
    source = args.inventory.read_bytes()
    if digest(source) != args.inventory_sha256:
        raise ValueError("training inventory changed")
    groups = defaultdict(list)
    for line in source.splitlines():
        row = json.loads(line)
        if row["split"] in {"train", "validation"} and (row["corpus"] == "fsdd" or row["esc10"]):
            groups[row["corpus"], row["split"], row["label"]].append(row)
    cases = []
    for corpus in ("esc50", "fsdd"):
        labels = sorted(label for source, split, label in groups if source == corpus and split == "train")
        if len(labels) != 10:
            raise ValueError("the recipient expects a balanced ten-label corpus")
        for split, count in (("train", 16), ("validation", 4)):
            for label in labels:
                pool = sorted(groups[corpus, split, label], key=lambda row: order("fit", row["id"]))
                if len(pool) < count:
                    raise ValueError(f"too few source recordings in {corpus}/{split}/{label}")
                for audio in pool[:count]:
                    decoys = sorted((x for x in labels if x != label), key=lambda x: order(audio["id"], x))[:3]
                    choices = sorted([label, *decoys], key=lambda x: order("fit-options:" + audio["id"], x))
                    cases.append({**audio, "prompt": question_for(corpus, choices), "answer": LETTERS[choices.index(label)]})
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump({"schema": SCHEMA, "inventory_sha256": args.inventory_sha256, "cases": cases}, stream, indent=2)
        stream.write("\n")
    return {"manifest_sha256": digest(args.out.read_bytes()), "case_count": len(cases)}


def load_cases(args) -> tuple[list[dict], dict[str, Path]]:
    blob = args.manifest.read_bytes()
    if digest(blob) != args.manifest_sha256:
        raise ValueError("auditory training manifest changed")
    manifest = json.loads(blob)
    if manifest["schema"] != SCHEMA or len(manifest["cases"]) != 400:
        raise ValueError("expected the frozen auditory training and validation controls")
    cases = manifest["cases"]
    partitions = defaultdict(set)
    for row in cases:
        partitions[row["split"]].add(row["group_id"])
    if set(partitions) != {"train", "validation"} or partitions["train"] & partitions["validation"]:
        raise ValueError("auditory train and validation groups overlap")
    return cases, {"esc50": args.esc50.resolve(strict=True), "fsdd": args.fsdd.resolve(strict=True)}


def checked_path(row: dict, roots: dict[str, Path]) -> Path:
    root = roots[row["corpus"]]
    path = (root / row["audio"]).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("auditory dataset contains a path outside the pinned source")
    return path


def scripted_rows(args) -> list[tuple[dict, Path]]:
    if args.scripted_manifest is None:
        return []
    data = args.scripted_manifest.read_bytes()
    if digest(data) != args.scripted_manifest_sha256:
        raise ValueError("scripted tool trajectories changed")
    root = args.scripted_media_root.resolve(strict=True)
    rows = []
    seen = set()
    for line in data.splitlines():
        row = json.loads(line)
        media, = row["media"]
        path = (root / media["path"]).resolve(strict=True)
        if (not path.is_relative_to(root) or media["sha256"] in seen or row["split"] != "train"
                or row["provenance"]["source_kind"] != "scripted_sandbox"):
            raise ValueError("expected unique, source-verified scripted training recordings")
        rows.append((row, path))
        seen.add(media["sha256"])
    if not rows:
        raise ValueError("scripted trajectory input is empty")
    return rows


def extract(args) -> dict:
    import torch
    from transformers import AutoFeatureExtractor

    from training_suite.models.acoustic_input import encode_qwen_waveform
    from training_suite.training.audio_bridge_data import _read_resampled
    from training_suite.training.omni_encoder_bridge import load_omni_audio_encoder_from_gguf

    cases, roots = load_cases(args)
    profile = read_profile(args.profile)
    configure_scoped_cuda(args.cuda_memory_limit_mib)
    extractor = AutoFeatureExtractor.from_pretrained(profile["donor_config"], local_files_only=True)
    encoder, _ = load_omni_audio_encoder_from_gguf(
        profile["donor_projector"], omni_source=str(profile["donor_config"]), dtype=torch.bfloat16, device="cuda:0",
    )
    cache = AcousticFeatureCache(args.cache, extractor_sha256=args.extractor_sha256, output_width=WIDTH)
    args.ready.touch(exist_ok=False)
    inputs = [(checked_path(row, roots), row["sha256"]) for row in cases]
    inputs.extend((path, row["media"][0]["sha256"]) for row, path in scripted_rows(args))
    with torch.inference_mode():
        for path, sha in inputs:
            cache.get(path, audio_sha256=sha,
                      encode=lambda source: encode_qwen_waveform(_read_resampled(source), extractor, encoder))
    return {"feature_files_verified": len(inputs), "extractor_sha256": args.extractor_sha256,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() // (1024**2)}


def require_cached(path: Path):
    raise FileNotFoundError(f"frozen acoustic features are required for {path.name}")


def fit(args) -> dict:
    import torch

    from training_suite.models.backplane import load_cuda_backplane
    from training_suite.training.acoustic_projection import AcousticExample, fit_connector, load_acoustic_connector
    from training_suite.training.omni_encoder_bridge import save_bridge_checkpoint
    from training_suite.training.tool_acoustic_supervision import acoustic_tool_examples

    cases, roots = load_cases(args)
    profile = read_profile(args.profile)
    speech_blob = args.speech_manifest.read_bytes()
    if digest(speech_blob) != args.speech_manifest_sha256:
        raise ValueError("matched speech corpus changed")
    speech = defaultdict(list)
    for line in speech_blob.splitlines():
        row = json.loads(line)
        speech[row["split"]].append(row)
    if (len(speech["train"]) < 128 or len(speech["validation"]) < 32
            or {x["group_id"] for x in speech["train"]} & {x["group_id"] for x in speech["validation"]}):
        raise ValueError("matched speech retention requires disjoint source speakers")
    cache = AcousticFeatureCache(args.cache, extractor_sha256=args.extractor_sha256, output_width=WIDTH)
    prompt = "Listen to the audio and write only the exact spoken words."
    examples = defaultdict(list)
    for split, count in (("train", 128), ("validation", 32)):
        for row in speech[split][:count]:
            features = cache.get(Path(row["audio"]), audio_sha256=row["sha256"], encode=require_cached)
            examples[split].append(AcousticExample([{"role": "user", "content": prompt}], row["transcript"], features))
    for row in cases:
        features = cache.get(checked_path(row, roots), audio_sha256=row["sha256"], encode=require_cached)
        examples[row["split"]].append(AcousticExample([{"role": "user", "content": row["prompt"]}], row["answer"], features))
    all_hashes = {row["sha256"] for row in cases} | {row["sha256"] for part in speech.values() for row in part}
    scripted_targets = []
    for row, path in scripted_rows(args):
        sha = row["media"][0]["sha256"]
        if sha in all_hashes:
            raise ValueError("scripted audio overlaps an auditory or read-speech split")
        features = cache.get(path, audio_sha256=sha, encode=require_cached)
        targets = acoustic_tool_examples(row, features)
        if args.scripted_targets == "transcripts":
            targets = [AcousticExample([{"role": "user", "content": prompt}], row["supervision"]["transcript"], features)
                       for _ in targets]
        scripted_targets.extend(targets)
    examples["train"].extend(scripted_targets * args.scripted_repeats)
    if args.out.exists():
        raise FileExistsError(args.out)
    configure_scoped_cuda(args.cuda_memory_limit_mib)
    backplane, _ = load_cuda_backplane(profile["model"])
    if backplane.signature.architecture != "qwen3":
        raise ValueError("the auditory retention recipe requires the pinned Qwen 4B trunk")
    connector = load_acoustic_connector(profile["connector"], device="cuda:0", dtype=torch.float32)
    if (connector.config.source_width, connector.config.target_width) != (WIDTH, backplane.signature.hidden_width):
        raise ValueError("the donor span does not match the frozen connector and backplane")
    identity = {
        "manifest_sha256": args.manifest_sha256, "speech_manifest_sha256": args.speech_manifest_sha256,
        "profile_sha256": digest(args.profile.read_bytes()), "extractor_sha256": args.extractor_sha256,
        "initial_connector_sha256": digest((profile["connector"] / "bridge.safetensors").read_bytes()),
    }
    if scripted_targets:
        identity.update(scripted_manifest_sha256=args.scripted_manifest_sha256, scripted_targets=args.scripted_targets,
                        scripted_repeats=args.scripted_repeats)
    args.ready.touch(exist_ok=False)
    report = fit_connector(
        backplane, connector, examples["train"], examples["validation"], steps=len(examples["train"]),
        seed=42, rate=1e-5, input_sha256=digest(json.dumps(identity, sort_keys=True).encode()),
        state_path=args.state, resume=args.resume, save_every=8, train_evaluation_examples=24,
    )
    report["peak_reserved_mib"] = torch.cuda.max_memory_reserved() // (1024**2)
    save_bridge_checkpoint(args.out, connector, manifest={"schema": SCHEMA, **identity, "training": report})
    return {**identity, "updates": len(report["steps"]), "final_validation_loss": report["final_validation_loss"],
            "initial_validation_loss": report["initial_validation_loss"], "peak_reserved_mib": report["peak_reserved_mib"],
            "unique_scripted_targets": len(scripted_targets)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("freeze")
    prep.add_argument("--inventory", type=Path, required=True)
    prep.add_argument("--inventory-sha256", required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.set_defaults(run=freeze)
    extraction = sub.add_parser("extract")
    training = sub.add_parser("fit")
    for command in (extraction, training):
        for name in ("manifest", "profile", "ready", "esc50", "fsdd", "cache"):
            command.add_argument(f"--{name}", type=Path, required=True)
        for name in ("manifest-sha256", "extractor-sha256"):
            command.add_argument(f"--{name}", required=True)
        command.add_argument("--cuda-memory-limit-mib", type=int, required=True)
        command.add_argument("--scripted-manifest", type=Path)
        command.add_argument("--scripted-manifest-sha256")
        command.add_argument("--scripted-media-root", type=Path)
    extraction.set_defaults(run=extract)
    for name in ("speech-manifest", "state", "out"):
        training.add_argument(f"--{name}", type=Path, required=True)
    training.add_argument("--speech-manifest-sha256", required=True)
    training.add_argument("--resume", action="store_true")
    training.add_argument("--scripted-targets", choices=("tool_calls", "transcripts"), default="tool_calls")
    training.add_argument("--scripted-repeats", type=int, default=1)
    training.set_defaults(run=fit)
    args = parser.parse_args()
    if args.command != "freeze":
        inputs = (args.scripted_manifest, args.scripted_manifest_sha256, args.scripted_media_root)
        if any(inputs) and not all(inputs):
            parser.error("scripted trajectories require their manifest, hash and media root")
    if args.command == "fit" and args.scripted_repeats < 1:
        parser.error("scripted trajectory repeats must be positive")
    print(json.dumps(args.run(args)))


if __name__ == "__main__":
    main()
