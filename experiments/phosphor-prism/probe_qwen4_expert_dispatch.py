"""Compare native single-token Qwen4 expert dispatch on pinned BF16 layer weights."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from safetensors import safe_open
import torch
from torch.nn import functional as F
from transformers.integrations.moe import batched_mm_experts_forward
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts, Qwen4MoeTextTopKRouter
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

from training_suite.models.qwen4_audio_backplane import _host_experts_forward, _host_experts_single_token_forward
from training_suite.sophon_native_server import configure_scoped_cuda


def sorted_eager_experts(experts, hidden_states, top_k_index, top_k_weights):
    """Run native eager projections in ascending expert order with one host transfer."""
    selected = sorted(enumerate(top_k_index[0].tolist()), key=lambda pair: pair[1])
    output = torch.zeros_like(hidden_states)
    for slot, expert in selected:
        gate, up = F.linear(hidden_states, experts.gate_up_proj[expert]).chunk(2, dim=-1)
        weighted = F.linear(experts.act_fn(gate) * up, experts.down_proj[expert]) * top_k_weights[0, slot]
        output.add_(weighted.to(output.dtype))
    return output


def load_layer(snapshot, index, config, layer, *, host_stored=False):
    prefix = f"model.language_model.layers.{layer}.mlp"
    with torch.device("meta"):
        experts = Qwen4MoeTextExperts(config)
        router = Qwen4MoeTextTopKRouter(config)
    pins = {}
    for module, key, field in (
        (experts, f"{prefix}.experts.gate_up_proj", "gate_up_proj"),
        (experts, f"{prefix}.experts.down_proj", "down_proj"),
        (router, f"{prefix}.gate.weight", "weight"),
    ):
        shard = index[key]
        with safe_open(snapshot / shard, framework="pt", device="cpu") as weights:
            source = weights.get_tensor(key)
            if source.shape != getattr(module, field).shape or source.dtype != torch.bfloat16:
                raise ValueError(f"checkpoint tensor does not match the native expert geometry: {key}")
            pins[key] = {"shard": shard, "bf16_sha256": sha256(memoryview(source.view(torch.uint8).numpy())).hexdigest()}
            target = source if host_stored and module is experts else source.to("cuda:0")
            module.register_parameter(field, torch.nn.Parameter(target, requires_grad=False))
    return experts.eval(), router.eval(), pins


def measure(run, fixtures, repeats):
    for fixture in fixtures[:8]:
        run(*fixture)
    torch.cuda.synchronize()
    rounds = []
    for _ in range(repeats):
        start = perf_counter()
        for fixture in fixtures:
            run(*fixture)
        torch.cuda.synchronize()
        rounds.append((perf_counter() - start) * 1000 / len(fixtures))
    return {"median_wall_ms_per_token": median(rounds), "rounds_ms_per_token": rounds}


@torch.inference_mode()
def run(args):
    if args.samples < 8 or args.repeats < 2:
        raise ValueError("use at least eight routed tokens and two timed rounds")
    configure_scoped_cuda(args.cuda_memory_limit_mib)
    model_config = json.loads((args.snapshot / "config.json").read_text())
    if model_config["model_type"] != "qwen4_moe":
        raise ValueError("expected the pinned Qwen4 MoE checkpoint")
    config = Qwen4MoeTextConfig.from_dict(model_config["text_config"])
    config._experts_implementation = "eager"
    index = json.loads((args.snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    generator = torch.Generator("cpu").manual_seed(4921)
    hidden = torch.randn((args.samples, config.hidden_size), generator=generator, dtype=torch.float32).to("cuda:0", torch.bfloat16)
    report = {
        "scope": "one routed synthetic token per call, real BF16 checkpoint expert and router weights, component wall time",
        "gpu": os.environ["CUDA_VISIBLE_DEVICES"], "torch": torch.__version__, "samples_per_layer": args.samples,
        "expert_storage": "cpu" if args.host_stored else "cuda",
        "snapshot": str(args.snapshot.resolve()), "config_sha256": sha256((args.snapshot / "config.json").read_bytes()).hexdigest(),
        "layers": {},
    }
    for layer in args.layer:
        experts, router, pins = load_layer(args.snapshot, index, config, layer, host_stored=args.host_stored)
        fixtures = []
        for state in hidden.split(1):
            _, probabilities, choices = router(state)
            fixtures.append((state, choices, probabilities))
        torch.cuda.synchronize()
        if not args.ready.exists():
            args.ready.touch()
        methods = {
            "eager": experts,
            "sorted_eager": lambda *fixture: sorted_eager_experts(experts, *fixture),
            "batched_mm": lambda *fixture: batched_mm_experts_forward(experts, *fixture),
        }
        if args.host_stored:
            methods = {
                "host_eager": lambda *fixture: _host_experts_forward(experts, *fixture),
                "host_single_token": lambda *fixture: _host_experts_single_token_forward(experts, *fixture),
            }
            prefill = [torch.cat([fixture[index] for fixture in fixtures[:8]]) for index in range(3)]
            if not torch.equal(methods["host_eager"](*prefill), methods["host_single_token"](*prefill)):
                raise RuntimeError("single-token dispatch changed a multi-token prefill")
        reference_forward = next(iter(methods.values()))
        reference = torch.cat([reference_forward(*fixture) for fixture in fixtures])
        results = {}
        for name, method in methods.items():
            observed = torch.cat([method(*fixture) for fixture in fixtures])
            results[name] = {
                "exact_tokens": int(observed.eq(reference).all(-1).sum()),
                "max_absolute_error": float((observed.float() - reference.float()).abs().max()),
                **measure(method, fixtures, args.repeats),
            }
        report["layers"][str(layer)] = {"weights": pins, "methods": results,
                                         "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}
        print(json.dumps({"layer": layer, "methods": results}), flush=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        del methods, method, fixtures, experts, router, reference, observed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--layer", required=True, type=int, action="append")
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--host-stored", action="store_true", help="Compare the existing and ordered host-transfer lanes")
    parser.add_argument("--cuda-memory-limit-mib", required=True, type=int)
    parser.add_argument("--ready", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args())
