"""Exercise a masked Ornith language-only optimizer step under a CUDA lease."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

FIXTURES = (
    ("I couldn't stop laughing when the dog stole my toast.",
     "[laughter] Sounds like the dog had breakfast plans of its own."),
    ("Please repeat the word that I should emphasize. The word is now.",
     "The word to emphasize is <strong>now</strong>."),
    ("I put the keys on the table.", "Got it. The keys are on the table."),
)


def encode(tokenizer, prompt, reply, *, system="You are a voice assistant."):
    conversation = [{"role": "system", "content": system},
                    {"role": "user", "content": prompt}]
    prefix = tokenizer.apply_chat_template(conversation, tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    complete = tokenizer.apply_chat_template(
        [*conversation, {"role": "assistant", "content": reply}],
        tokenize=False, add_generation_prompt=False, enable_thinking=False,
    )
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    all_ids = tokenizer(complete, add_special_tokens=False)["input_ids"]
    if all_ids[:len(prefix_ids)] != prefix_ids or len(all_ids) <= len(prefix_ids):
        raise RuntimeError("native template does not isolate the assistant target")
    tokens = torch.tensor([all_ids], dtype=torch.long, device="cuda")
    labels = tokens.clone()
    labels[:, :len(prefix_ids)] = -100
    return {"input_ids": tokens, "labels": labels, "use_cache": False}, tokens[:, :len(prefix_ids)]


def load_trainable(snapshot):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.startswith("GPU-") or torch.cuda.device_count() != 1 or "," in visible:
        raise RuntimeError("the probe requires exactly one broker-scoped CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("the scoped GPU does not support BF16")
    torch.manual_seed(90210)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
    )
    if {parameter.device.type for parameter in base.parameters()} != {"cuda"}:
        raise RuntimeError("Ornith weights must remain resident on the scoped GPU")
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
