"""Verify the native inputs_embeds path on pinned weights and audio."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from contextlib import nullcontext
from dataclasses import asdict
from fcntl import LOCK_EX, LOCK_NB, flock
from importlib.metadata import version
from pathlib import Path

import soundfile
import torch
from transformers import AutoConfig, AutoFeatureExtractor, AutoModelForCausalLM, AutoTokenizer

from training_suite.evals.audio_bridge import parse_tagged_audio_evidence, word_error_rate
from training_suite.models.acoustic_input import encode_qwen_waveform
from training_suite.models.backplane import NativeAudioBackplane
from training_suite.training.audio_bridge_data import _read_resampled
from training_suite.training.acoustic_feature_cache import AcousticFeatureCache
from training_suite.training.omni_encoder_bridge import (
    BridgeOutput,
    Qwen3AFinalProjectorBridge,
    Qwen3AFinalProjectorConfig,
    load_omni_audio_encoder_from_gguf,
    save_bridge_checkpoint,
)

from training_suite.training.acoustic_projection import AcousticExample, fit_connector, load_acoustic_connector
from training_suite.training.tool_acoustic_supervision import acoustic_tool_examples


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(path: Path, extractor, encoder, *, pre_proj1: bool = False, resample: bool = False):
    if resample:
        wav, rate = _read_resampled(path), 16_000
    else:
        wav, rate = soundfile.read(path, dtype="float32")
    if rate != 16_000:
        raise ValueError("expected 16 kHz mono")
    return encode_qwen_waveform(wav, extractor, encoder, pre_proj1=pre_proj1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--donor-config", type=Path, required=True)
    parser.add_argument("--donor-projector", type=Path, required=True)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--bridge", type=Path)
    parser.add_argument("--inkling-perception", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--train-manifest", type=Path)
    parser.add_argument("--evaluation-only", action="store_true", help="Decode a frozen validation split with a saved connector")
    parser.add_argument("--train-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="AdamW rate for the connector-only fit")
    parser.add_argument("--train-examples", type=int, default=16)
    parser.add_argument("--validation-examples", type=int, default=8)
    parser.add_argument("--train-evaluation-examples", type=int)
    parser.add_argument("--validation-decode-examples", type=int, default=0)
    parser.add_argument("--feature-cache", type=Path)
    parser.add_argument("--teacher-trajectories", type=Path)
    parser.add_argument("--teacher-media-root", type=Path)
    parser.add_argument(
        "--teacher-repeat", type=int, default=1,
        help="Number of deterministic copies of each verified teacher target in the training schedule",
    )
    parser.add_argument(
        "--teacher-control-asr", action="store_true",
        help="Keep the teacher waveforms and example count while replacing tool targets with reviewed transcripts",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--cuda-memory-limit-mib", type=int, help="PyTorch allocator ceiling inside the scoped broker budget")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.evaluation_only and (
        args.train_manifest is None or args.bridge is None or args.validation_decode_examples <= 0
        or args.checkpoint or args.state or args.resume or args.teacher_trajectories
    ):
        parser.error("evaluation-only requires a frozen manifest, connector, and decode budget")
    if not args.evaluation_only and (args.train_manifest is None) != (args.checkpoint is None):
        parser.error("--train-manifest and --checkpoint must be set together")
    if args.resume and (args.state is None or args.train_manifest is None):
        parser.error("--resume requires --state and --train-manifest")
    if (args.feature_cache or args.validation_decode_examples) and args.train_manifest is None:
        parser.error("feature caching and validation decoding require a training manifest")
    if (args.teacher_trajectories is None) != (args.teacher_media_root is None):
        parser.error("--teacher-trajectories and --teacher-media-root must be set together")
    if args.teacher_trajectories is not None and args.train_manifest is None:
        parser.error("teacher supervision requires a training manifest")
    if args.teacher_control_asr and args.teacher_trajectories is None:
        parser.error("the matched transcript control requires verified teacher trajectories")
    if args.teacher_repeat < 1 or (args.teacher_repeat != 1 and args.teacher_trajectories is None):
        parser.error("--teacher-repeat must be positive and requires verified trajectories when changed")
    if min(args.train_examples, args.validation_examples) <= 0 or args.validation_decode_examples < 0:
        parser.error("invalid training or validation example count")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("the connector learning rate must be positive and finite")
    if args.checkpoint is not None and args.checkpoint.exists():
        parser.error("connector checkpoint path already exists")
    for path in (args.first, args.second, args.donor_projector, args.train_manifest, args.teacher_trajectories):
        if path is not None and not path.is_file():
            parser.error(f"missing frozen probe file {path}")
    if torch.cuda.device_count() != 1:
        raise SystemExit("This probe requires exactly one broker-scoped CUDA device")
    if args.cuda_memory_limit_mib is not None:
        capacity = torch.cuda.get_device_properties(0).total_memory
        fraction = args.cuda_memory_limit_mib * 1024**2 / capacity
        if not 0 < fraction <= 1:
            parser.error("CUDA allocator limit must fit the broker-scoped device")
        torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    torch.manual_seed(42)
    device = "cuda:0"
    dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    attention = "eager" if config.model_type == "inkling2_loop_text" else "sdpa"
    messages = [{"role": "user", "content": "What words were spoken in this audio?"}]
    if args.inkling_perception:
        if config.model_type != "inkling2_loop_text":
            parser.error("--inkling-perception requires the Inkling audio template")
        from training_suite.training.audio_bridge_training import MEDIA_SUFFIX_PROMPT, MEDIA_SYSTEM_PROMPT

        messages = [
            {"role": "system", "content": MEDIA_SYSTEM_PROMPT},
            {"role": "user", "content": MEDIA_SUFFIX_PROMPT.split("<|im_end|>", 1)[0].strip()},
        ]
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, device_map={"": device},
        config=config, dtype=dtype, attn_implementation=attention,
    ).eval()
    backend = NativeAudioBackplane(model, tokenizer)
    extractor = AutoFeatureExtractor.from_pretrained(args.donor_config, local_files_only=True)
    encoder, donor_report = load_omni_audio_encoder_from_gguf(
        args.donor_projector, omni_source=str(args.donor_config), dtype=dtype, device=device,
    )
    if any(parameter.device.type != "cuda" for parameter in model.parameters()):
        raise RuntimeError("native model did not load entirely on CUDA")
    args.ready.write_text("ready\n")
    bridge = load_acoustic_connector(args.bridge, device=device, dtype=torch.float32) if args.bridge else None
    pre_proj1 = bridge is not None and hasattr(bridge, "input_projection")
    if pre_proj1 and args.train_manifest is not None and not args.evaluation_only:
        parser.error("the connector smoke fit writes affine checkpoints")
    with torch.no_grad():
        encoded = [encode(path, extractor, encoder, pre_proj1=pre_proj1) for path in (args.first, args.second)]
    if bridge is None:
        bridge = Qwen3AFinalProjectorBridge(
            Qwen3AFinalProjectorConfig(encoded[0].shape[-1], backend.signature.hidden_width)
        ).to(device).eval()

    @torch.inference_mode()
    def decode_validation(examples, *, receipt_identity: str | None = None):
        decodes = []
        directory = args.out.with_name(args.out.stem + "-rows") if receipt_identity is not None else None
        if directory is not None:
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (directory / "decode.lock").open("a") if directory else nullcontext() as lock:
            if lock is not None:
                flock(lock, LOCK_EX | LOCK_NB)
            for index, example in enumerate(examples[:args.validation_decode_examples]):
                path = directory / f"validation-{index+1:04d}.json" if directory is not None else None
                if path is not None and path.is_file():
                    row = json.loads(path.read_text())
                    prediction = row["prediction"]
                    if (row["identity"] != receipt_identity or prediction["reference"] != example.response
                            or prediction["word_error_rate"] != word_error_rate(example.response, prediction["transcription"])):
                        raise ValueError(f"saved validation row {index+1} differs from the frozen evaluation")
                    decodes.append(prediction)
                    continue
                features = example.features[None].to(device=device, dtype=next(bridge.parameters()).dtype)
                mask = torch.ones(features.shape[:2], device=device, dtype=torch.bool)
                packed = backend.pack(example.messages, bridge(features, mask))
                hypothesis = tokenizer.decode(
                    backend.generate(packed, max_new_tokens=args.max_new_tokens)[0], skip_special_tokens=True,
                )
                if args.evaluation_only and args.inkling_perception:
                    hypothesis = parse_tagged_audio_evidence(hypothesis)["speech_transcript"]
                prediction = {
                    "reference": example.response, "transcription": hypothesis,
                    "word_error_rate": word_error_rate(example.response, hypothesis),
                }
                if path is not None:
                    temporary = path.with_suffix(".partial")
                    with temporary.open("w", encoding="utf-8") as stream:
                        json.dump({"identity": receipt_identity, "prediction": prediction}, stream, allow_nan=False)
                        stream.write("\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                    temporary.replace(path)
                decodes.append(prediction)
        return decodes

    training = None
    validation_provenance = None
    evaluation_identity = None
    validation_before = []
    validation_examples = []
    if args.train_manifest is not None:
        records = [json.loads(line) for line in args.train_manifest.read_text().splitlines()]
        train = [row for row in records if row["split"] == "train"]
        validation = [row for row in records if row["split"] == "validation"]
        if {r["group_id"] for r in train} & {r["group_id"] for r in validation}:
            raise ValueError("speaker crossed the training and validation boundary")
        if (not args.evaluation_only and args.train_examples > len(train)) or args.validation_examples > len(validation):
            raise ValueError("the frozen acoustic split is shorter than the requested budget")
        if args.validation_decode_examples > args.validation_examples:
            raise ValueError("decode budget exceeds the selected validation budget")

        provenance = {
            "model_revision": args.model.name,
            "model_config_sha256": hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest(),
            "donor_config_sha256": hashlib.sha256((args.donor_config / "config.json").read_bytes()).hexdigest(),
            "audio_projector_sha256": digest(args.donor_projector),
            "corpus_sha256": hashlib.sha256(args.train_manifest.read_bytes()).hexdigest(),
            "initial_connector": "seed-42 float32 affine",
        }
        if args.bridge is not None:
            provenance["initial_connector"] = hashlib.sha256(
                (args.bridge / "bridge.safetensors").read_bytes()
            ).hexdigest()
        if args.teacher_trajectories is not None:
            provenance["teacher_trajectories_sha256"] = digest(args.teacher_trajectories)
        if args.teacher_control_asr:
            provenance["supervision_ablation"] = "replace_teacher_turns_with_reviewed_transcripts"
        if args.teacher_repeat != 1:
            provenance["teacher_repeat"] = args.teacher_repeat
        cache = None
        if args.feature_cache is not None:
            feature_identity = {
                key: provenance[key] for key in ("donor_config_sha256", "audio_projector_sha256")
            }
            feature_identity.update({
                "processor_sha256": hashlib.sha256(extractor.to_json_string().encode()).hexdigest(),
                "capture": "before_first_projection" if pre_proj1 else "before_second_projection", "torch": torch.__version__,
                "cuda_compute_capability": torch.cuda.get_device_capability(),
                "transformers": version("transformers"), "dtype": str(dtype), "sample_rate_hz": 16_000,
            })
            if args.teacher_trajectories is not None:
                feature_identity["teacher_resampler"] = {"scipy": version("scipy"), "soundfile": version("soundfile")}
            extractor_hash = hashlib.sha256(json.dumps(feature_identity, sort_keys=True).encode()).hexdigest()
            cache = AcousticFeatureCache(args.feature_cache, extractor_sha256=extractor_hash, output_width=encoded[0].shape[-1])
            provenance["feature_extractor"] = {**feature_identity, "sha256": extractor_hash}

        @torch.no_grad()
        def encode_training_audio(path, *, resample=False):
            return encode(path, extractor, encoder, pre_proj1=pre_proj1, resample=resample)

        def read_features(path, sha256, *, resample=False):
            if cache is not None:
                return cache.get(path, audio_sha256=sha256, encode=lambda p: encode_training_audio(p, resample=resample))
            if digest(path) != sha256:
                raise ValueError("training audio does not match its frozen source hash")
            return encode_training_audio(path, resample=resample)

        def example(row):
            return AcousticExample(messages, row["transcript"], read_features(Path(row["audio"]), row["sha256"]))

        teacher_examples = []
        if args.teacher_trajectories is not None:
            media_root = args.teacher_media_root.resolve(strict=True)
            held_out = {row["sha256"] for row in validation}
            for line in args.teacher_trajectories.read_text().splitlines():
                trajectory = json.loads(line)
                audio = trajectory["media"][0]
                source = (media_root / audio["path"]).resolve(strict=True)
                if not source.is_relative_to(media_root) or audio["sha256"] in held_out:
                    raise ValueError("teacher audio escaped its source or matches held-out audio")
                info = soundfile.info(source)
                if (audio["start_sample"], audio["end_sample"], audio["sample_rate_hz"], audio["channels"]) != (
                    0, info.frames, info.samplerate, info.channels,
                ):
                    raise ValueError("teacher acoustic supervision requires its complete frozen recording")
                features = read_features(source, audio["sha256"], resample=True)
                targets = acoustic_tool_examples(trajectory, features)
                if args.teacher_control_asr:
                    transcript = trajectory["supervision"].get("transcript")
                    if not isinstance(transcript, str) or not transcript.strip():
                        raise ValueError("matched transcript control requires a reviewed user transcript")
                    targets = [AcousticExample(messages, transcript, features) for _ in targets]
                teacher_examples.extend(targets)

        identity = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
        validation_examples = [example(row) for row in validation[:args.validation_examples]]
        if args.evaluation_only:
            validation_provenance = {
                **provenance, "code_sha256": digest(Path(__file__)), "attention": attention,
                "prompt": messages, "max_new_tokens": args.max_new_tokens, "seed": 42,
                "torch": torch.__version__, "transformers": version("transformers"),
                "compute_capability": torch.cuda.get_device_capability(),
            }
            evaluation_identity = hashlib.sha256(json.dumps(validation_provenance, sort_keys=True).encode()).hexdigest()
        else:
            validation_before = decode_validation(validation_examples)
            training = fit_connector(
                backend, bridge, [example(row) for row in train[:args.train_examples]] + teacher_examples * args.teacher_repeat,
                validation_examples, steps=args.train_steps,
                seed=42, rate=args.learning_rate, state_path=args.state, resume=args.resume,
                input_sha256=identity, save_every=args.save_every,
                train_evaluation_examples=args.train_evaluation_examples,
            )
            training["provenance"] = provenance
            training["corpus_examples"] = len(records)
            if teacher_examples:
                count_key = "matched_transcript_targets" if args.teacher_control_asr else "teacher_assistant_targets"
                training[count_key] = len(teacher_examples)
                if args.teacher_repeat != 1:
                    training["scheduled_teacher_examples"] = len(teacher_examples) * args.teacher_repeat
            save_bridge_checkpoint(args.checkpoint, bridge, manifest={
                "schema": "robit.sophon-native-acoustic-smoke.v1",
                "base_revision": args.model.name, "training": training,
            })
    with torch.inference_mode():
        ids = tokenizer.encode("The blue door", return_tensors="pt").to(device)
        text_by_ids = model(input_ids=ids, use_cache=False).logits
        text_by_embeds = model(inputs_embeds=model.get_input_embeddings()(ids), use_cache=False).logits
        max_difference = float((text_by_ids - text_by_embeds).abs().max())
        spans = [
            bridge(feature[None].to(next(bridge.parameters()).dtype), torch.ones(1, feature.shape[0], device=device, dtype=torch.bool))
            for feature in encoded
        ]
        spans.append(BridgeOutput(torch.zeros_like(spans[0].embeddings), spans[0].attention_mask))
        packed = [backend.pack(messages, span) for span in spans]
        logits = [backend.prefill(row).logits[0, -1].float() for row in packed]
        generations = [
            tokenizer.decode(backend.generate(row, max_new_tokens=args.max_new_tokens)[0], skip_special_tokens=True)
            for row in packed
        ]
    result = {
        "backbone": asdict(backend.signature),
        "model": args.model.resolve().name,
        "donor": donor_report,
        "connector": str(args.checkpoint or args.bridge or "seed-42 untrained affine control"),
        "training": training,
        "audio": [{
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "frames": len(feature),
        } for path, feature in zip((args.first, args.second), encoded, strict=True)],
        "text_ids_vs_embeddings_max_logit_difference": max_difference,
        "changed_audio_max_logit_difference": float((logits[0] - logits[1]).abs().max()),
        "zero_audio_max_logit_difference": float((logits[0] - logits[2]).abs().max()),
        "generations": generations,
        "validation_transcription": {
            "before": validation_before, "after": decode_validation(validation_examples, receipt_identity=evaluation_identity),
        },
        "device": torch.cuda.get_device_name(0),
        "cuda_peak_reserved_mib": round(torch.cuda.max_memory_reserved(0) / 1024**2, 3),
        "attention": attention,
        "prompt": messages,
    }
    if validation_provenance is not None:
        result["evaluation_provenance"] = validation_provenance
        result["evaluation_identity_sha256"] = evaluation_identity
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
