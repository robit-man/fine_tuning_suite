"""Measure a scaled dot-product kernel with Inkling's native relative bias and per-query sink."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace


def attention_with_sink(query, key, value, bias, mask, sinks, *, scale: float, groups: int):
    """Represent the sink as a zero key and value with its learned additive score."""
    import torch
    import torch.nn.functional as F

    additive = torch.broadcast_to(bias + mask, (*query.shape[:-1], key.shape[-2]))
    tail = (-key.shape[-2] - 1) % 8
    additive = F.pad(torch.cat((additive, sinks), dim=-1), (0, tail), value=float("-inf"))
    key = F.pad(key.repeat_interleave(groups, dim=1), (0, 0, 0, 1 + tail))
    value = F.pad(value.repeat_interleave(groups, dim=1), (0, 0, 0, 1 + tail))
    return F.scaled_dot_product_attention(query, key, value, attn_mask=additive, scale=scale).transpose(1, 2).contiguous()


def timed_cuda(fn) -> float:
    import torch

    for _ in range(4):
        fn()
    first = torch.cuda.Event(enable_timing=True)
    last = torch.cuda.Event(enable_timing=True)
    first.record()
    for _ in range(30):
        fn()
    last.record()
    last.synchronize()
    return first.elapsed_time(last) / 30


def probe(args) -> dict:
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers.models.inkling2_loop.modeling_inkling2_loop import eager_attention_forward

    from training_suite.sophon_native_server import configure_scoped_cuda

    config = json.loads(args.config.read_bytes())
    if config["model_type"] != "inkling2_loop_text":
        raise ValueError("expected the actual Inkling recurrent text model configuration")
    gpu = args.mode == "cuda"
    if gpu:
        configure_scoped_cuda(args.cuda_memory_limit_mib)
    device = "cuda:0" if gpu else "cpu"
    dtype = torch.bfloat16 if gpu else torch.float64
    hq, hk, dim = (config[key] for key in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    if hq % hk:
        raise ValueError("native Inkling head groups do not divide evenly")
    groups = hq // hk
    module = SimpleNamespace(num_key_value_groups=groups, training=False)
    scale = dim ** -0.5
    rng = torch.Generator(device=device).manual_seed(42)
    rows = []
    shapes = [(256, 256), (1, 128), (1, 1024), (1, 4096)] if gpu else [(8, 13), (1, 19)]
    for queries, keys in shapes:
        q = torch.randn((1, hq, queries, dim), generator=rng, device=device, dtype=dtype)
        k = torch.randn((1, hk, keys, dim), generator=rng, device=device, dtype=dtype)
        v = torch.randn(k.shape, generator=rng, device=device, dtype=dtype)
        relative = torch.randn((1, hq, queries, keys), generator=rng, device=device, dtype=dtype) * 0.2
        sinks = torch.randn((1, hq, queries, 1), generator=rng, device=device, dtype=dtype) * 5
        current = torch.arange(keys - queries, keys, device=device)
        future = torch.arange(keys, device=device) > current[:, None]
        mask = torch.zeros((1, 1, queries, keys), device=device, dtype=dtype).masked_fill(future, float("-inf"))

        def reference():
            return eager_attention_forward(module, q, k, v, mask, scale, position_bias=relative, sinks=sinks)[0]

        def candidate():
            return attention_with_sink(q, k, v, relative, mask, sinks, scale=scale, groups=groups)

        expected = reference()
        backend = SDPBackend.EFFICIENT_ATTENTION if gpu else SDPBackend.MATH
        with sdpa_kernel(backend):
            actual = candidate()
            elapsed = timed_cuda(candidate) if gpu else None
        no_sink = eager_attention_forward(module, q, k, v, mask, scale, position_bias=relative)[0]
        rows.append({
            "queries": queries, "keys": keys, "max_error": (actual - expected).abs().max().item(),
            "mean_error": (actual - expected).abs().mean().item(),
            "omitted_sink_max_delta": (no_sink - expected).abs().max().item(),
            "reference_ms": timed_cuda(reference) if gpu else None, "candidate_ms": elapsed,
        })
        if gpu and not args.ready.exists():
            args.ready.touch(exist_ok=False)
    return {"mode": args.mode, "backend": backend.name, "dtype": str(dtype), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu-reference", "cuda"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ready", type=Path)
    parser.add_argument("--cuda-memory-limit-mib", type=int)
    args = parser.parse_args()
    if args.mode == "cuda" and (args.ready is None or args.cuda_memory_limit_mib is None):
        parser.error("the CUDA benchmark needs the broker readiness path and allocator limit")
    if args.out.exists():
        parser.error("use a fresh attention probe receipt")
    result = probe(args)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
