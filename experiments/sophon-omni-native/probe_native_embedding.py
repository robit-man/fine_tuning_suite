"""Verify the native inputs_embeds path on pinned weights and audio."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import soundfile
import torch
from transformers import AutoConfig, AutoFeatureExtractor, AutoModelForCausalLM, AutoTokenizer

from training_suite.models.backplane import NativeAudioBackplane
from training_suite.training.omni_encoder_bridge import (
    BridgeOutput,
    Qwen3AFinalProjectorBridge,
    Qwen3AFinalProjectorConfig,
    capture_audio_final_projector_input,
    load_omni_audio_encoder_from_gguf,
    pack_audio_feature_batch,
    save_bridge_checkpoint,
)

from training_suite.training.acoustic_projection import AcousticExample, fit_connector, load_acoustic_connector


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(path: Path, extractor, encoder, *, pre_proj1: bool = False):
    wav, rate = soundfile.read(path, dtype="float32")
    if rate != 16000 or wav.ndim != 1:
        raise ValueError("expected 16 kHz mono")
    inputs = extractor(
        [wav], sampling_rate=rate, return_tensors="pt", return_attention_mask=True,
        truncation=False, padding=True,
    )
    parameter = next(encoder.parameters())
    features, lengths = pack_audio_feature_batch(
        inputs.input_features.to(parameter.device, dtype=parameter.dtype),
        inputs.attention_mask.to(parameter.device),
    )
    if not pre_proj1:
        return capture_audio_final_projector_input(encoder, input_features=features, feature_lens=lengths)
    captured = []
    hook = encoder.proj1.register_forward_pre_hook(lambda _module, args: captured.append(args[0]))
    try:
        encoder(input_features=features, feature_lens=lengths, return_dict=True)
    finally:
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError("donor did not execute the pretrained first projection exactly once")
    return captured[0]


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
    parser.add_argument("--train-steps", type=int, default=16)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.train_manifest is None) != (args.checkpoint is None):
        parser.error("--train-manifest and --checkpoint must be set together")
    if args.resume and (args.state is None or args.train_manifest is None):
        parser.error("--resume requires --state and --train-manifest")
    if args.checkpoint is not None and args.checkpoint.exists():
        parser.error("connector checkpoint path already exists")
    if torch.cuda.device_count() != 1:
        raise SystemExit("This probe requires exactly one broker-scoped CUDA device")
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
    if pre_proj1 and args.train_manifest is not None:
        parser.error("the connector smoke fit writes affine checkpoints")
    with torch.no_grad():
        encoded = [encode(path, extractor, encoder, pre_proj1=pre_proj1) for path in (args.first, args.second)]
    if bridge is None:
        bridge = Qwen3AFinalProjectorBridge(
            Qwen3AFinalProjectorConfig(encoded[0].shape[-1], backend.signature.hidden_width)
        ).to(device).eval()
    training = None
    if args.train_manifest is not None:
        records = [json.loads(line) for line in args.train_manifest.read_text().splitlines()]
        train = [row for row in records if row["split"] == "train"]
        validation = [row for row in records if row["split"] == "validation"]
        if {r["group_id"] for r in train} & {r["group_id"] for r in validation}:
            raise ValueError("speaker crossed the training and validation boundary")

        @torch.no_grad()
        def example(row):
            path = Path(row["audio"])
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("training audio does not match its frozen source hash")
            return AcousticExample(messages, row["transcript"], encode(path, extractor, encoder))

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
        identity = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
        training = fit_connector(
            backend, bridge, [example(row) for row in train[:16]],
            [example(row) for row in validation[:8]], steps=args.train_steps,
            seed=42, rate=2e-4, state_path=args.state, resume=args.resume,
            input_sha256=identity,
        )
        training["provenance"] = provenance
        training["corpus_examples"] = len(records)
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
        "device": torch.cuda.get_device_name(0),
        "attention": attention,
        "prompt": messages,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
