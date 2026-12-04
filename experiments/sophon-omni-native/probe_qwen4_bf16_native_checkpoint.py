"""Inspect and run the original Qwen4 BF16 graph with explicit host n-gram tables."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from threading import Event

from prepare_qwen4_native_acoustic_probe import AUDIO_PROMPT, FIRST_REFERENCE, sha256
from training_suite.models.qwen4_audio_backplane import (
    Qwen4AudioBackplane,
    load_qwen4_text_checkpoint,
    place_qwen4_compute,
    verified_qwen4_codec,
)
from training_suite.training.omni_encoder_bridge import BridgeOutput


def atomic_result(path: Path, report: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def capture_cases(backplane, cases, max_new_tokens: int):
    import torch

    outputs = {}
    for label, prompt, media in cases:
        print(json.dumps({"started": label}), flush=True)
        started = time.monotonic()
        with torch.inference_mode():
            packed = backplane.pack([{"role": "user", "content": prompt}], media)
        tokens, stopped = backplane.generate_token_ids(packed, max_new_tokens=max_new_tokens, cancelled=Event())
        torch.cuda.synchronize()
        decoded = backplane.parse_assistant_ids(tokens, backplane.tokenizer) if stopped else None
        outputs[label] = {
            "stopped": stopped, "token_ids": tokens,
            "text": decoded["content"] if stopped else backplane.tokenizer.decode(tokens, skip_special_tokens=False),
            "calls": decoded["tool_calls"] if stopped else [],
            "generation_ms": (time.monotonic() - started) * 1000,
        }
        print(json.dumps({"finished": label, "stopped": stopped, "tokens_generated": len(tokens)}), flush=True)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--intake-only", action="store_true", help="Verify checkpoint load on the host and exit before inference")
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--cuda-memory-limit-mib", type=int)
    parser.add_argument("--ready", type=Path)
    parser.add_argument("--embedding-pair", type=Path, nargs=2)
    parser.add_argument("--embedding-frames", type=int, default=59)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--fit-recipe", type=Path)
    parser.add_argument("--fit-state", type=Path)
    parser.add_argument("--fit-checkpoint", type=Path)
    parser.add_argument("--fit-holdout-features", type=Path, nargs=2)
    parser.add_argument("--resume-fit", action="store_true")
    parser.add_argument("--tokenizer-code-sha256", required=True)
    parser.add_argument("--encoder-code-sha256", required=True)
    args = parser.parse_args()
    if args.out.exists() or args.embedding_frames <= 0 or args.max_new_tokens <= 0:
        parser.error("use a fresh receipt and positive inference limits")
    if not args.intake_only and not all((args.gpu_uuid, args.cuda_memory_limit_mib, args.ready, args.embedding_pair)):
        parser.error("live replay requires an exact CUDA scope, a readiness path, and the paired acoustic embeddings")
    fit_options = (args.fit_state, args.fit_checkpoint, args.fit_holdout_features)
    if (any(fit_options) and not all(fit_options)) or (args.fit_recipe is not None) != all(fit_options) or (
        args.fit_recipe is not None and args.intake_only
    ) or (args.resume_fit and args.fit_recipe is None):
        parser.error("connector fitting requires a live CUDA scope, recipe, state path and fresh checkpoint path")
    snapshot = args.snapshot.resolve(strict=True)
    import torch

    tokenizer, codec = verified_qwen4_codec(
        snapshot, tokenizer_sha256=args.tokenizer_code_sha256, encoder_sha256=args.encoder_code_sha256,
    )

    if args.fit_recipe is not None:
        from fit_qwen4_acoustic_connector import fit_cached_examples, load_examples

        training_examples = load_examples(args.fit_recipe)

    if not args.intake_only:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid or torch.cuda.device_count() != 1:
            raise RuntimeError("expected exactly the specified broker-scoped CUDA UUID")
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = args.cuda_memory_limit_mib * 1024**2 / total
        if not 0 < fraction < 1:
            raise ValueError("CUDA allocator budget must fit inside the assigned device")
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
    started = time.monotonic()
    model, table_names = load_qwen4_text_checkpoint(snapshot)
    params = dict(model.named_parameters())
    report = {
        "mode": "strict_offline_checkpoint_intake" if args.intake_only else "native_cuda_bf16_acoustic_pair",
        "model_type": model.config.model_type, "config_sha256": sha256(snapshot / "config.json"),
        "index_sha256": sha256(snapshot / "model.safetensors.index.json"),
        "torch_version": torch.__version__, "parameters": len(params),
        "attention": "eager", "experimental_hub_kernels": False,
        "native_host_ngram_tables": sorted(table_names),
        "host_lookup_bytes": sum(params[name].nbytes for name in table_names),
        "cuda_compute_weight_bytes": sum(tensor.nbytes for name, tensor in params.items() if name not in table_names),
        "load_seconds": time.monotonic() - started,
    }
    del params
    if args.intake_only:
        atomic_result(args.out, report)
        return
    place_qwen4_compute(model, table_names)
    backplane = Qwen4AudioBackplane(model, tokenizer, codec.Qwen4ChatEncoder(tokenizer), codec.parse_assistant_response_ids)
    torch.cuda.synchronize()
    with args.ready.open("x", encoding="utf-8") as ready:
        ready.write("ready\n")
    import numpy as np

    shape = (1, args.embedding_frames, backplane.signature.hidden_width)
    cases = [("text", f'Repeat these words verbatim: "{FIRST_REFERENCE}"', None)]
    for label, path in zip(("audio_a", "audio_b"), args.embedding_pair, strict=True):
        raw = path.read_bytes()
        expected = shape[1] * shape[2] * 4
        if len(raw) != expected:
            raise ValueError("the paired native acoustic file has an unexpected size")
        values = np.frombuffer(raw, dtype="<f4").copy().reshape(shape)
        if not np.isfinite(values).all():
            raise ValueError("the paired native acoustic file contains nonfinite values")
        span = BridgeOutput(torch.from_numpy(values), torch.ones(shape[:2], dtype=torch.bool))
        cases.append((label, AUDIO_PROMPT, span))

    report["outputs"] = capture_cases(backplane, cases, args.max_new_tokens)
    if args.fit_recipe is not None:
        from safetensors.torch import load_file

        connector, report["training"] = fit_cached_examples(
            backplane, args.fit_recipe, state=args.fit_state, checkpoint=args.fit_checkpoint,
            resume=args.resume_fit, examples=training_examples,
        )
        with torch.inference_mode():
            after = []
            for label, path in zip(("audio_a", "audio_b"), args.fit_holdout_features, strict=True):
                if sha256(path) != training_examples[0]["sha256"].get(str(path)):
                    raise ValueError("the raw acoustic controls differ from the frozen evaluation recipe")
                features = load_file(str(path), device="cuda:0")["features"].float()[None]
                span = connector(features, torch.ones(features.shape[:2], device="cuda:0", dtype=torch.bool))
                after.append((label, AUDIO_PROMPT, span))
        report["outputs_after_fit"] = capture_cases(backplane, after, args.max_new_tokens)
    report.update(gpu_uuid=args.gpu_uuid, peak_reserved_mib=torch.cuda.max_memory_reserved() / 1024**2)
    atomic_result(args.out, report)


if __name__ == "__main__":
    main()
