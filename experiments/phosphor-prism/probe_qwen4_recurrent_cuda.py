"""Compare the pinned Qwen4 recurrent reference and optional CUDA fast path."""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
from statistics import median

from training_suite.sophon_native_server import configure_scoped_cuda


def kernel_pair(function):
    reference = inspect.unwrap(function)
    wrapped = function
    while wrapped is not reference:
        implementation = inspect.getclosurevars(wrapped).nonlocals.get("implementation")
        if implementation is not None and implementation.__module__.startswith("fla."):
            return reference, function, implementation.__module__
        wrapped = wrapped.__wrapped__
    raise RuntimeError(f"the pinned Transformers dispatch did not select FLA for {reference.__name__}")


def compare(reference, accelerated, inputs, options, *, count):
    import torch

    expected = reference(*inputs, **options)
    actual = accelerated(*inputs, **options)
    metrics = []
    for stock, fast in zip(expected, actual, strict=True):
        metrics.append(difference(stock, fast))
    timings = ([], [])
    for index in range(count):
        for lane in (index % 2, 1 - index % 2):
            kernel = (reference, accelerated)[lane]
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            kernel(*inputs, **options)
            end.record()
            end.synchronize()
            timings[lane].append(start.elapsed_time(end))
    return {"output": metrics[0], "recurrent_state": metrics[1], "median_reference_cuda_ms": median(timings[0]),
            "median_fast_cuda_ms": median(timings[1])}, expected[1], actual[1]


def difference(stock, fast):
    import torch

    stock_nonfinite = int((~torch.isfinite(stock)).sum())
    fast_nonfinite = int((~torch.isfinite(fast)).sum())
    record = {"shape": list(stock.shape), "dtype": str(stock.dtype), "exact": torch.equal(stock, fast),
              "reference_nonfinite": stock_nonfinite, "fast_nonfinite": fast_nonfinite,
              "max_abs": None, "relative_l2": None}
    if stock_nonfinite == fast_nonfinite == 0:
        error = fast.float() - stock.float()
        record.update(max_abs=float(error.abs().max()),
                      relative_l2=float(error.norm() / stock.float().norm().clamp_min(1.e-8)))
    return record


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise RuntimeError("the isolated kernel check requires its exact reserved CUDA UUID")
    configure_scoped_cuda(2048)
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
    )

    config = json.loads(args.config.read_text())["text_config"]
    if config["model_type"] != "qwen4_moe_text":
        raise ValueError("the probe measures the pinned Qwen4 MoE geometry")
    key_heads, value_heads = config["linear_num_key_heads"], config["linear_num_value_heads"]
    key_size, value_size = config["linear_key_head_dim"], config["linear_value_head_dim"]
    chunk = kernel_pair(torch_chunk_gated_delta_rule)
    recurrent = kernel_pair(torch_recurrent_gated_delta_rule)
    torch.manual_seed(2251)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").write_text(args.gpu + "\n")

    def tensors(length):
        dtype = torch.bfloat16
        q = torch.randn((1, length, key_heads, key_size), device="cuda", dtype=dtype)
        k = torch.randn_like(q)
        v = torch.randn((1, length, value_heads, value_size), device="cuda", dtype=dtype)
        g = -torch.rand((1, length, value_heads), device="cuda", dtype=torch.float32)
        beta = torch.rand(g.shape, device="cuda", dtype=dtype)
        # Qwen4 passes these by keyword. The fused recurrent signature inserts gk and gv before beta.
        return (q, k, v), {"g": g, "beta": beta}

    options = {"output_final_state": True, "use_qk_l2norm_in_kernel": True}
    rows = []
    with torch.inference_mode():
        for length in (96, 256, 512):
            data, gates = tensors(length)
            results, state, fast_state = compare(*chunk[:2], data, {**options, **gates}, count=20)
            inputs, step_gates = tensors(1)
            step_options = {**options, **step_gates}
            state_copy = state.clone()
            fast_copy = fast_state.clone()
            decode, _, _ = compare(*recurrent[:2], inputs, {**step_options, "initial_state": state}, count=30)
            after_ref, ref_state = recurrent[0](*inputs, initial_state=state, **step_options)
            after_fast, next_state = recurrent[1](*inputs, initial_state=fast_state, **step_options)
            record = {"prefix_tokens": length, "prefill": results, "single_token_same_state": decode,
                      "single_token_carried_output": difference(after_ref, after_fast),
                      "single_token_carried_state": difference(ref_state, next_state),
                      "initial_state_preserved": torch.equal(state, state_copy) and torch.equal(fast_state, fast_copy)}
            print(json.dumps(record), flush=True)
            rows.append(record)
    report = {"scope": "isolated CUDA recurrent kernel check, synthetic Qwen4 BF16 tensors",
              "gpu": args.gpu, "torch": torch.__version__, "chunk_implementation": chunk[-1],
              "recurrent_implementation": recurrent[-1], "trials": rows}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
