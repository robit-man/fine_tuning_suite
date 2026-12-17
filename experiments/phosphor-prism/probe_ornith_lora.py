"""Exercise a masked Ornith language-only optimizer step under a CUDA lease."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForConditionalGeneration

from training_suite.datasets.ornith_native_targets import tokenize_assistant_target

FIXTURES = (
    ("I couldn't stop laughing when the dog stole my toast.",
     "[laughter] Sounds like the dog had breakfast plans of its own."),
    ("Please repeat the word that I should emphasize. The word is now.",
     "The word to emphasize is <strong>now</strong>."),
    ("I put the keys on the table.", "Got it. The keys are on the table."),
)


def encode_native_turn(tokenizer, history, target, *, tools=None):
    complete, prefix_length = tokenize_assistant_target(tokenizer, history, target, tools=tools)
    tokens = torch.tensor([complete], dtype=torch.long, device="cuda")
    labels = tokens.clone()
    labels[:, :prefix_length] = -100
    return {"input_ids": tokens, "labels": labels, "use_cache": False}, tokens[:, :prefix_length]


def encode(tokenizer, prompt, reply, *, system="You are a voice assistant."):
    conversation = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    return encode_native_turn(tokenizer, conversation, {"role": "assistant", "content": reply})


def load_trainable(snapshot, *, allocator_mib=None, host_frozen_layers=0):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.startswith("GPU-") or torch.cuda.device_count() != 1 or "," in visible:
        raise RuntimeError("the probe requires exactly one broker-scoped CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("the scoped GPU does not support BF16")
    if allocator_mib is not None:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, allocator_mib * 1024**2 / total), device=0)
    torch.manual_seed(90210)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    device_map = {"": 0}
    host_prefixes = ()
    if host_frozen_layers:
        config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
        count = config.text_config.num_hidden_layers
        if not 0 < host_frozen_layers < count:
            raise ValueError("Host offload must retain the final trainable text layer on CUDA")
        # Explicit child placement keeps every trainable projection resident.
        # Accelerate reloads the frozen, original BF16 weights on the same GPU
        # for execution. No quantized weights or CPU attention are introduced.
        root = "model.language_model"
        host_prefixes = tuple(f"{root}.layers.{i}." for i in range(host_frozen_layers))
        device_map = {"model.visual": 0, "lm_head": 0, f"{root}.embed_tokens": 0,
                      f"{root}.norm": 0, f"{root}.rotary_emb": 0,
                      **{f"{root}.layers.{i}": "cpu" if i < host_frozen_layers else 0 for i in range(count)}}
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16, device_map=device_map,
    )
    for name, parameter in base.named_parameters():
        if name.startswith(host_prefixes):
            if parameter.device.type not in {"cpu", "meta"}:
                raise RuntimeError(f"Frozen Ornith host placement changed: {name}")
        elif parameter.device.type != "cuda":
            raise RuntimeError(f"Ornith resident weight left the scoped GPU: {name}")
    index = base.config.text_config.num_hidden_layers - 1
    prefix = f"model.language_model.layers.{index}.self_attn"
    targets = [f"{prefix}.{layer}_proj" for layer in ("q", "v", "o")]
    modules = dict(base.named_modules())
    if not all(isinstance(modules.get(target), torch.nn.Linear) for target in targets):
        raise RuntimeError("validated native Ornith attention targets are missing")
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, target_modules=targets,
    ))
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    if len(trainable) != 2 * len(targets) or any(".lora_" not in name for name in trainable):
        raise RuntimeError("unexpected trainable tensors")
    if any(parameter.device.type != "cuda" for parameter in trainable.values()):
        raise RuntimeError("Ornith trainable adapter tensors must remain on the scoped GPU")
    return visible, tokenizer, model, targets, trainable


def run(args):
    visible, tokenizer, model, targets, trainable = load_trainable(args.snapshot)
    batches = [encode(tokenizer, *fixture)[0] for fixture in FIXTURES]
    args.out.mkdir(mode=0o700)
    (args.out / "resident").touch()
    optimizer = torch.optim.AdamW(trainable.values(), lr=5e-4)
    model.eval()
    with torch.no_grad():
        baseline = [model(**batch).loss.item() for batch in batches]
    optimizer.zero_grad()
    training_losses = []
    for batch in batches:
        loss = model(**batch).loss
        loss.div(len(batches)).backward()
        training_losses.append(loss.item())
    norm = torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0, error_if_nonfinite=True).item()
    if norm <= 0:
        raise RuntimeError("the Ornith adapter received no gradient")
    optimizer.step()
    with torch.no_grad():
        updated = [model(**batch).loss.item() for batch in batches]
    if not all(math.isfinite(loss) for loss in baseline + updated + training_losses):
        raise RuntimeError("non-finite optimizer probe loss")
    model.save_pretrained(args.out / "adapter")
    result = {
        "scope": "one optimizer step on three authored text fixtures; engineering smoke",
        "snapshot": str(args.snapshot), "gpu_uuid": visible, "torch": torch.__version__,
        "targets": targets, "trainable_parameters": sum(p.numel() for p in trainable.values()),
        "labeled_tokens": [batch["labels"].ne(-100).sum().item() for batch in batches],
        "loss_before": baseline, "loss_after": updated, "unclipped_gradient_norm": norm,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    (args.out / "probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
