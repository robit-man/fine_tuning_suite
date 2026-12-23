"""Compare optional native Qwen4 recurrent kernels with the pinned PyTorch fallbacks."""
from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from training_suite.sophon_native_server import configure_scoped_cuda


def compare(reference, candidate):
    first, second = reference.float(), candidate.float()
    reference_finite = bool(torch.isfinite(first).all())
    candidate_finite = bool(torch.isfinite(second).all())
    if not reference_finite or not candidate_finite:
        return {"exact": False, "relative_l2": None, "max_absolute_error": None,
                "reference_finite": reference_finite, "finite": candidate_finite}
    difference = first - second
    norm = first.norm().clamp_min(1e-12)
    return {"exact": bool(torch.equal(reference, candidate)),
            "relative_l2": float(difference.norm() / norm),
            "max_absolute_error": float(difference.abs().max()),
            "reference_finite": reference_finite, "finite": candidate_finite}


def measure(function, args, kwargs, repeats=5):
    def invoke():
        # A recurrent update must start from the same state in each arm and
        # each timing round. Prepare that state before starting the clock.
        values = dict(kwargs)
        if values.get("initial_state") is not None:
            values["initial_state"] = values["initial_state"].clone()
        return values

    function(*args, **invoke())
    torch.cuda.synchronize()
    samples = []
    value = None
    for _ in range(repeats):
        values = invoke()
        torch.cuda.synchronize()
        start = perf_counter()
        value = function(*args, **values)
        torch.cuda.synchronize()
        samples.append((perf_counter() - start) * 1000)
    return value, median(samples)


def probe(name, wrapped, args, kwargs):
    reference = inspect.unwrap(wrapped)
    if reference is wrapped:
        raise RuntimeError(f"could not isolate the pinned PyTorch fallback for {name}")
    expected, reference_ms = measure(reference, args, kwargs)
    actual, candidate_ms = measure(wrapped, args, kwargs)
    expected = expected if isinstance(expected, tuple) else (expected,)
    actual = actual if isinstance(actual, tuple) else (actual,)
    if len(expected) != len(actual) or any((a is None) != (b is None) for a, b in zip(expected, actual)):
        raise ValueError("native kernel output/state structure changed")
    report = {"name": name, "reference_ms": reference_ms, "candidate_ms": candidate_ms,
              "speedup": reference_ms / max(candidate_ms, 1e-9),
              "outputs": [compare(a, b) for a, b in zip(expected, actual) if a is not None]}
    return report, expected, actual


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--component", choices=("fla", "mixed", "causal", "both"), default="both")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("native recurrent probe requires the exact broker GPU")
    configure_scoped_cuda(args.memory_mib)
    from transformers.models.qwen4_moe import modeling_qwen4_moe as native

    config = json.loads(args.config.read_text())["text_config"]
    keys, values = config["linear_num_key_heads"], config["linear_num_value_heads"]
    key_width, value_width = config["linear_key_head_dim"], config["linear_value_head_dim"]
    generator = torch.Generator(device="cuda").manual_seed(4921)
    report = {"scope": "fixed native Qwen4 BF16 component inputs; no full-model or speaker claim",
              "gpu": args.gpu, "torch": torch.__version__, "cases": []}

    def fixture(length):
        q = torch.randn(1, length, keys, key_width, generator=generator, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(q.shape, generator=generator, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, length, values, value_width, generator=generator, device="cuda", dtype=torch.bfloat16)
        g = -torch.rand(1, length, values, generator=generator, device="cuda")
        beta = torch.rand(1, length, values, generator=generator, device="cuda", dtype=torch.bfloat16)
        return q, k, v, g, beta

    args.ready.write_text("native recurrent component ready\n")
    def save(row):
        report["cases"].append(row)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({**row, "done": len(report["cases"])}), flush=True)

    if args.component != "causal":
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

        report["fla_core"] = importlib.metadata.version("fla-core")
        for length in (64, 256, 1024):
            inputs = fixture(length)
            # The actual native GatedDeltaNet supplies decay and beta by
            # keyword. FLA's recurrent function has additional parameters
            # between them; a positional beta would be interpreted as gk.
            options = {"g": inputs[3], "beta": inputs[4], "output_final_state": True,
                       "use_qk_l2norm_in_kernel": True}
            row, fallback, fast = probe(f"chunk-{length}", native.torch_chunk_gated_delta_rule, inputs[:3], options)
            explicit, _ = measure(chunk_gated_delta_rule, inputs[:3], options)
            row["native_wrapper_matches_explicit_fla"] = bool(torch.equal(fast[0], explicit[0]))
            save(row)
            if args.component == "mixed":
                reference_recurrent = inspect.unwrap(native.torch_recurrent_gated_delta_rule)
                reference_state, candidate_state = fallback[1], fast[1]
                reference_steps, candidate_steps = [], []
                for _ in range(8):
                    step = fixture(1)
                    step_options = {**options, "g": step[3], "beta": step[4]}
                    reference_output, reference_state = reference_recurrent(*step[:3], initial_state=reference_state, **step_options)
                    candidate_output, candidate_state = reference_recurrent(*step[:3], initial_state=candidate_state, **step_options)
                    reference_steps.append(reference_output)
                    candidate_steps.append(candidate_output)
                save({"name": f"reference-recurrent-after-accelerated-chunk-{length}",
                      "outputs": [compare(torch.cat(reference_steps, dim=1), torch.cat(candidate_steps, dim=1)),
                                  compare(reference_state, candidate_state)]})
                continue
            step = fixture(1)
            step_options = {**options, "g": step[3], "beta": step[4], "initial_state": fallback[1]}
            row, _, fast = probe(f"recurrent-after-{length}", native.torch_recurrent_gated_delta_rule, step[:3], step_options)
            explicit, _ = measure(fused_recurrent_gated_delta_rule, step[:3], step_options)
            row["native_wrapper_matches_explicit_fla"] = bool(torch.equal(fast[0], explicit[0]))
            save(row)

    if args.component in ("causal", "both"):
        import causal_conv1d

        report["causal_conv1d"] = importlib.metadata.version("causal-conv1d")
        channels = keys * key_width * 2 + values * value_width
        width = config["linear_conv_kernel_dim"]
        weights = torch.randn(channels, width, generator=generator, device="cuda", dtype=torch.bfloat16)
        for length in (64, 1024):
            x = torch.randn(1, length, channels, generator=generator, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
            row, _, _ = probe(f"causal-conv-{length}", native.causal_conv1d_fn, (x, weights), {"activation": "silu"})
            save(row)
        state = torch.randn(1, channels, width, generator=generator, device="cuda", dtype=torch.bfloat16)
        token = torch.randn(1, channels, 1, generator=generator, device="cuda", dtype=torch.bfloat16)
        def update_with_state(function):
            def update(x, weight, *, initial_state):
                result = function(x, initial_state, weight, activation="silu")
                return result, initial_state
            return update
        kwargs = {"initial_state": state}
        reference, reference_ms = measure(update_with_state(inspect.unwrap(native.causal_conv1d_update)), (token, weights), kwargs)
        actual, actual_ms = measure(update_with_state(native.causal_conv1d_update), (token, weights), kwargs)
        save({"name": "causal-conv-recurrent", "reference_ms": reference_ms, "candidate_ms": actual_ms,
              "speedup": reference_ms / max(actual_ms, 1e-9),
              "outputs": [compare(a, b) for a, b in zip(reference, actual)]})
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
