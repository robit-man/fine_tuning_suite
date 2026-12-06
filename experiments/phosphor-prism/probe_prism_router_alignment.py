"""Capture native Qwen4 router and attention activations on matched speech and text."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from fit_prism_receipt_adapter import sha, write_json
from prism_expression_fit_data import load_examples, media_for
from training_suite.sophon_native_server import load_acoustic_stack, read_profile


def key(row):
    return row.name, row.level, row.input_sha256


@torch.inference_mode()
def run(args):
    profile = read_profile(args.profile)
    if profile["qwen4"].get("reasoning_effort") in (None, "off"):
        raise ValueError("the native router comparison requires thinking enabled")
    data = load_examples(args.renders, args.screen)["train"]
    preflight = json.loads(args.selection.read_text())
    eligible = {key(row): row for row in data}
    cohort = [(eligible[row["id"], row["delivery"], row["incoming_pcm_sha256"]],
               row["tools_visible"]) for row in preflight["training_pairs"]]
    tools = json.loads(args.parent_recipe.read_text())["expression_tool_definitions"]
    settings = profile["qwen4"]["adapter"]
    if sha(args.candidate) != args.candidate_sha256 or settings["sha256"] != preflight["parent_adapter_sha256"]:
        raise ValueError("paired router comparison adapter pins changed")
    decoder, embed, metadata = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    media = media_for((sample for sample, _ in cohort), embed)
    projections = {
        name: decoder.model.get_submodule(name) for name in metadata["native_attention_adapter_targets"]
    }
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", metadata)
    captured = {}
    tensors = {}

    def record_router(layer):
        def hook(_module, _inputs, output):
            logits, _, routes = output
            captured[f"router.{layer}"] = logits[-1].detach().float()
            captured[f"routes.{layer}"] = routes[-1].detach()
        return hook

    def record_projection(name):
        def hook(_module, _inputs, output):
            captured[f"projection.{name}"] = output.reshape(-1, output.shape[-1])[-1].detach().float()
        return hook

    with ExitStack() as stack:
        for index, layer in enumerate(decoder.model.model.layers):
            stack.callback(layer.mlp.gate.register_forward_hook(record_router(index)).remove)
        for name, layer in projections.items():
            stack.callback(layer.register_forward_hook(record_projection(name)).remove)
        for arm in ("parent", "candidate"):
            if arm == "candidate":
                with (safe_open(settings["path"], framework="pt", device="cpu") as parent,
                      safe_open(args.candidate, framework="pt", device="cpu") as candidate):
                    fields = ("schema", "base_index_sha256", "base_config_sha256", "rank", "alpha")
                    if any(parent.metadata()[field] != candidate.metadata()[field] for field in fields):
                        raise ValueError("candidate does not share the parent adapter geometry")
                    if parent.keys() != candidate.keys():
                        raise ValueError("candidate projection inventory changed")
                    for name, layer in projections.items():
                        layer.up.copy_(candidate.get_tensor(f"{name}.up"))
                        layer.down.copy_(candidate.get_tensor(f"{name}.down"))
            for i, (sample, visible) in enumerate(cohort):
                for modality in ("audio", "text"):
                    messages = sample.messages(profile["system_prompt"])
                    if modality == "text":
                        messages[-1]["content"] = sample.request
                    packed = decoder.pack(messages, media[sample.input_sha256] if modality == "audio" else None,
                                          tools=tools if visible else None)
                    captured.clear()
                    decoder.prefill(packed)
                    if len(captured) != 2 * len(decoder.model.model.layers) + len(projections):
                        raise RuntimeError("native activation hook inventory changed")
                    for name, value in captured.items():
                        tensors[f"{arm}.{i}.{modality}.{name}"] = value.cpu().contiguous()
            print(json.dumps({"arm": arm, "matched_audio_and_text_pairs": len(cohort)}), flush=True)
    arrays = args.out / "activations.safetensors"
    save_file(tensors, arrays)
    by_style = {}
    for style in sorted({sample.style for sample, _ in cohort}):
        cases = [i for i, (sample, _) in enumerate(cohort) if sample.style == style]
        by_style[style] = {"cases": len(cases)}
        for name, left, right in (
            ("parent_audio_vs_text", ("parent", "audio"), ("parent", "text")),
            ("candidate_audio_vs_text", ("candidate", "audio"), ("candidate", "text")),
            ("parent_vs_candidate_audio", ("parent", "audio"), ("candidate", "audio")),
        ):
            overlaps = []
            for i in cases:
                for layer in range(len(decoder.model.model.layers)):
                    a, b = (tensors[f"{arm}.{i}.{mode}.routes.{layer}"].tolist() for arm, mode in (left, right))
                    overlaps.append(len(set(a) & set(b)) / len(a))
            by_style[style][name] = sum(overlaps) / len(overlaps)
    write_json(args.out / "summary.json", {
        "scope": "native routes and attention outputs at the matched final prefill position, training recordings only",
        "profile_sha256": sha(args.profile), "candidate_sha256": args.candidate_sha256,
        "arrays_sha256": sha(arrays), "selection_sha256": sha(args.selection), "by_style": by_style,
        "cases": [{"case": sample.name, "level": sample.level, "style": sample.style,
                   "recording_sha256": sample.input_sha256, "schemas_visible": visible}
                  for sample, visible in cohort],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "candidate", "parent-recipe", "renders", "screen", "selection", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--candidate-sha256", required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    run(parser.parse_args())
