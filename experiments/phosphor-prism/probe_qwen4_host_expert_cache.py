"""Compare eager BF16 generation with bounded host expert weight reuse."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from threading import Event
from time import monotonic_ns

from audit_prism_spoken_branch import frozen_validation
from fit_ornith_intent_preferences import write_json
from tool_horizon_recording import file_sha
from training_suite.models.qwen4_audio_backplane import Qwen4HostExpertWeights


def generate(backplane, packed, token_count):
    import torch

    trace = []
    torch.cuda.synchronize()
    started = monotonic_ns()
    tokens, eos = backplane.generate_token_ids(packed, max_new_tokens=token_count,
                                              cancelled=Event(), trace_decode=trace.append)
    torch.cuda.synchronize()
    wall_ms = (monotonic_ns() - started) / 1e6
    timing, = trace
    tail_ms = (timing["decode_finished_ns"] - timing["first_token_ns"]) / 1e6
    identity = sha256(json.dumps([tokens, eos], separators=(",", ":")).encode()).hexdigest()
    return {"token_sha256": identity, "wall_ms": wall_ms, "after_first_token_ms": tail_ms,
            "generated_tokens": timing["generated_tokens"], "stop": timing["stop_reason"]}


def probe(args):
    import torch
    from training_suite.sophon_acoustic_session import INPUT_FRAME_BYTES
    from training_suite.sophon_native_server import (
        _DEFAULT_INPUT_FRAMES, _load_backplane, configure_scoped_cuda, load_native_acoustic_embedder, read_profile,
    )

    if not args.gpu.startswith("GPU-") or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("the probe requires exactly its reserved CUDA GPU")
    if file_sha(args.candidate_profile) != args.candidate_profile_sha256:
        raise ValueError("candidate profile changed")
    recipe_sha, held, _, _ = frozen_validation(args)
    profile = read_profile(args.candidate_profile)
    qwen4 = profile["qwen4"]
    if any(qwen4.get(key) for key in ("single_token_host_experts", "fused_bf16_decode", "fused_bf16_prefill",
                                     "resident_int8_experts", "int8_expert_layers", "sampling", "host_expert_cache_mib")):
        raise ValueError("use the original eager BF16 expert path and greedy generation in both arms")

    configure_scoped_cuda(args.memory_mib)
    backplane, runtime = _load_backplane(profile, None)
    embed, encoder = load_native_acoustic_embedder(profile, backplane.signature.hidden_width)
    max_samples = profile.get("max_input_frames", _DEFAULT_INPUT_FRAMES) * INPUT_FRAME_BYTES // 2
    prepared = []
    with torch.inference_mode():
        for pair in held:
            recording = pair["caller_recording"]
            pcm = (args.audio / f"{recording['prompt_sha256']}.pcm").read_bytes()
            if (len(pcm) != 2 * recording["samples"] or not 0 < recording["samples"] <= max_samples
                    or sha256(pcm).hexdigest() != recording["pcm_sha256"]):
                raise ValueError(f"registered caller PCM changed: {pair['id']}")
            media = embed(pcm, Event())
            if media is None:
                raise ValueError(f"native encoder rejected {pair['id']}")
            prepared.append((pair, backplane.pack(pair["acoustic_history"], media, tools=pair["tools"])))
    del embed

    layers = runtime["native_host_expert_layers"]
    device = torch.device("cuda:0")
    per_layer = args.cache_mib * 1024**2 // len(layers)
    banks = [backplane.model.get_submodule(f"model.layers.{layer}.mlp.experts") for layer in layers]
    originals = [bank.forward for bank in banks]
    caches = [Qwen4HostExpertWeights(bank, device, per_layer) for bank in banks]
    write_json(args.ready_file, {"gpu": args.gpu, "cases": len(prepared), "host_layers": layers})
    generate(backplane, prepared[0][1], 2)

    rows = []
    try:
        for index, (pair, packed) in enumerate(prepared):
            arms = ("eager", "cached") if index % 2 == 0 else ("cached", "eager")
            runs = {}
            for arm in arms:
                for bank, original, cache in zip(banks, originals, caches, strict=True):
                    cache.reset()
                    bank.forward = cache.forward if arm == "cached" else original
                runs[arm] = generate(backplane, packed, args.tokens)
                if arm == "cached":
                    runs[arm].update(hits=sum(cache.hits for cache in caches), misses=sum(cache.misses for cache in caches),
                                     peak_cache_bytes_upper_bound=sum(cache.peak_bytes for cache in caches))
            exact = runs["eager"]["token_sha256"] == runs["cached"]["token_sha256"]
            rows.append({"id": pair["id"], "same_generated_tokens": exact, "order": list(arms), "arms": runs})
            print(json.dumps({"phase": "paired_probe", "done": len(rows), "total": len(prepared),
                              "same_generated_tokens": exact}), flush=True)
    finally:
        for bank, original, cache in zip(banks, originals, caches, strict=True):
            bank.forward = original
            cache.reset()

    paired = [row["arms"]["cached"]["after_first_token_ms"] - row["arms"]["eager"]["after_first_token_ms"]
              for row in rows if row["same_generated_tokens"] and row["arms"]["eager"]["generated_tokens"] > 1]
    write_json(args.out, {"scope": "Greedy recorded-input prefix diagnostic on the complete frozen fit validation split",
                          "recipe_sha256": recipe_sha, "profile_sha256": args.candidate_profile_sha256,
                          "gpu": args.gpu, "acoustic_encoder": encoder, "cache_mib": args.cache_mib,
                          "token_budget": args.tokens, "rows": rows, "matching_timed_pairs": len(paired),
                          "median_cached_minus_eager_decode_ms": median(paired) if paired else None,
                          "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "packed", "audio", "caller-screen", "fit", "candidate-profile", "ready-file", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("gpu", "candidate-profile-sha256"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("memory-mib", "cache-mib", "tokens"):
        parser.add_argument(f"--{name}", type=int, required=True)
    args = parser.parse_args()
    if not 0 < args.cache_mib < args.memory_mib or not 1 < args.tokens <= 256:
        parser.error("provide a bounded cache and a fixed continuation budget of 2 to 256 tokens")
    probe(args)
