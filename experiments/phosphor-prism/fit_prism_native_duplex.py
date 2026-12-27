"""Fit the existing Prism connector on the native speech, floor and action contract."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
import time
import wave

import numpy as np
import torch
from torch.nn import functional as F

from plan_prism_native_scope import plan
from training_suite.models.acoustic_input import encode_qwen_waveform
from training_suite.models.qwen4_audio_backplane import TURN_REASONING
from training_suite.models.qwen4_tool_adapter import adapter_parameters
from training_suite.models.qwen4_mapped_lookup import map_frozen_lookups
from training_suite.sophon_model_floor import LETTERS, LABELS, question
from training_suite.sophon_native_server import (
    _load_backplane, configure_scoped_cuda, load_native_acoustic_components, read_profile,
)
from training_suite.sophon_speculative_response import DIRECT_AUDIO_RESPONSE_INSTRUCTION
from training_suite.training.acoustic_projection import scheduled_examples
from training_suite.training.audio_bridge_training import (
    MEDIA_INSTRUCTION, MEDIA_SYSTEM_PROMPT, _sampling_group, _select_validation_records, load_audio_bridge_records,
)
from training_suite.training.omni_encoder_bridge import save_bridge_checkpoint


def native_example(backplane, row, prompt):
    if row["objective"] == "native_floor_decision":
        message, _ = question()
        if message != row["native_floor_instruction"]:
            raise ValueError("the floor prompt differs from original supervision")
        return [{"role": "user", "content": message}], None, row["assistant_target"]
    if row["objective"] == "media_perception":
        return [{"role": "system", "content": MEDIA_SYSTEM_PROMPT},
                {"role": "user", "content": MEDIA_INSTRUCTION}], None, row["assistant_target"]
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": ""}]
    messages, tools, _ = backplane.direct_acoustic_prompt(messages, row["tools"], 1)
    if messages[-1]["content"] != DIRECT_AUDIO_RESPONSE_INSTRUCTION:
        raise ValueError("the spoken training prompt differs from runtime")
    target = {"role": "assistant", "content": row["assistant_target"]}
    if row["native_tool_calls"]:
        target["tool_calls"] = row["native_tool_calls"]
    return messages, tools, target


def floor_loss(backplane, row, logits, labels):
    """Retain the teacher's four-way distribution and independent release labels."""
    _, order = question()
    choices = [backplane.tokenizer.tokenize_segment(letter, allow_special=False) for letter in LETTERS]
    if any(len(ids) != 1 for ids in choices):
        raise ValueError("expected four native answer tokens")
    ids = [tokens[0] for tokens in choices]
    if labels[0].item() != ids[LETTERS.index(row["assistant_target"])]:
        raise ValueError("the supervised letter is not the first native answer token")
    student = logits[0, ids]
    target = student.new_tensor([row["teacher_probabilities"][LABELS[index]] for index in order])
    teacher = F.kl_div(student.log_softmax(dim=0), target, reduction="sum")
    if row["floor_label"] == "teacher_only":
        return .15 * teacher
    finished = order.index(0)
    margin = student[finished] - torch.logsumexp(student[[i for i in range(4) if i != finished]], dim=0)
    signed = margin if row["floor_label"] == "speaker_handoff" else -margin
    release = torch.sigmoid(-signed).square() * F.softplus(-signed)
    return F.cross_entropy(logits, labels) + .15 * teacher + .5 * release


def fit(args, profile, rows, cycle):
    configure_scoped_cuda(args.cuda_memory_limit_mib)
    profile["qwen4"]["host_expert_layers"] = 0
    size = plan(profile, args.cuda_memory_limit_mib, 6800)
    if not size["host_expert_layers"]:
        profile["qwen4"].update(host_expert_cpu_threads=0, host_expert_cpu_prefill=False)
    backplane, metadata = _load_backplane(profile, None)
    backplane.native_duplex = True
    backplane.model.requires_grad_(False).eval()
    metadata["mapped_lookup_bytes"] = map_frozen_lookups(backplane.model, profile["model"])
    backplane.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    targets = metadata["native_attention_adapter_targets"]
    layers = {name: backplane.model.get_submodule(name) for name in targets}
    attention = adapter_parameters(layers)
    for param in attention.values():
        param.requires_grad_(True)
    original = {name: (layer.down.detach().clone(), layer.up.detach().clone()) for name, layer in layers.items()}
    from safetensors import safe_open
    from safetensors.torch import save_file
    with safe_open(profile["qwen4"]["adapter"]["path"], framework="pt", device="cpu") as source:
        adapter_metadata = source.metadata()
        if set(attention) != set(source.keys()):
            raise ValueError("incomplete native attention adapter")
    extractor, tower, connector, donor = load_native_acoustic_components(profile, backplane.signature.hidden_width)
    connector.requires_grad_(True)
    parameter = next(connector.parameters())
    (args.out / "ready").touch()
    train = [r for r in rows if r["split"] == "train"]
    validation = _select_validation_records([r for r in rows if r["split"] == "validation"], limit=90, seed=42)
    examples = [SimpleNamespace(target_kind=_sampling_group(r)) for r in train]
    order = scheduled_examples(examples, cycle, args.steps, 42)
    cache = {}

    def features(row):
        key = row["audio_sha256"]
        if key not in cache:
            path = Path(row["audio_path"])
            if sha256(path.read_bytes()).hexdigest() != key:
                raise ValueError(f"changed recording: {row['id']}")
            with wave.open(str(path), "rb") as stream:
                if stream.getparams()[:3] != (1, 2, 16000):
                    raise ValueError("unsupported native audio")
                pcm = stream.readframes(stream.getnframes())
            waveform = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            with torch.no_grad():
                cache[key] = encode_qwen_waveform(waveform, extractor, tower,
                    pre_proj1=hasattr(connector, "input_projection")).cpu()
        return cache[key].to(device=parameter.device, dtype=parameter.dtype)

    @torch.inference_mode()
    def text_reference(messages, tools, target, transcript, labels):
        # Match the same assistant labels under the frozen text model.
        # This reference is training-only and cannot make a runtime decision.
        reference = [*messages[:-1], {"role": "user", "content": "Words heard: " + transcript + "\n" + messages[-1]["content"]}]
        ids, targets = backplane.encoder.render_tokens_and_labels(
            [*reference, target], tools, **backplane.thinking_controls())
        sequence = torch.tensor([ids], device=parameter.device)
        gold = torch.tensor(targets[1:], device=parameter.device)
        positions = gold.ne(-100).nonzero(as_tuple=True)[0]
        if not torch.equal(gold[positions], labels):
            raise ValueError("paired text and speech labels differ")
        for name, layer in layers.items():
            layer.reference = original[name]
        try:
            backplane.model.eval()
            return backplane.model(input_ids=sequence, logits_to_keep=positions, use_cache=False).logits[0].float()
        finally:
            for layer in layers.values():
                layer.reference = None
            backplane.model.train()

    def loss(row):
        backplane.model.train(torch.is_grad_enabled())
        messages, tools, target = native_example(backplane, row, profile["system_prompt"])
        span = connector(features(row)[None])
        packed = backplane.pack(messages, span, tools=tools, audio_index=len(messages) - 1, response=target)
        labels = packed.labels[0, 1:]
        positions = labels.ne(-100).nonzero(as_tuple=True)[0]
        with torch.inference_mode(not torch.is_grad_enabled()):
            logits = backplane.model(inputs_embeds=packed.inputs_embeds, ple_input_ids=packed.input_ids,
                                    logits_to_keep=positions, use_cache=False).logits[0].float()
        labels = labels[positions]
        if row["objective"] == "native_floor_decision":
            return floor_loss(backplane, row, logits, labels)
        result = F.cross_entropy(logits, labels)
        if torch.is_grad_enabled() and row["objective"] == "native_acoustic_turn":
            result = result + F.cross_entropy(logits[:1], labels[:1])
            if not row.get("transcript"):
                return result
            teacher = text_reference(messages, tools, target, row["transcript"], labels)
            result = result + .15 * F.kl_div(logits.log_softmax(dim=-1), teacher.softmax(dim=-1),
                                             reduction="batchmean")
        return result

    @torch.no_grad()
    def validate(step):
        started = time.monotonic()
        groups = defaultdict(list)
        with (args.out / f"validation-{step:06d}.jsonl").open("x", buffering=1) as log:
            for index, row in enumerate(validation, 1):
                value = float(loss(row))
                group = row.get("floor_label") or _sampling_group(row)
                groups[group].append(value)
                log.write(json.dumps(dict(step=step, done=index, total=len(validation), loss=value,
                                          elapsed_s=time.monotonic() - started)) + "\n")
        return {key: mean(values) for key, values in groups.items()}

    def save_selected(event):
        checkpoint = args.out / "best"
        save_bridge_checkpoint(checkpoint, connector, manifest=event)
        save_file({key: value.detach().cpu() for key, value in attention.items()},
                  checkpoint / "attention.safetensors",
                  metadata={**adapter_metadata, "checkpoint_update": str(event["step"])})

    initial = validate(0)
    best, best_step = 1., 0
    save_selected({"step": 0, "validation": initial})
    started = time.monotonic()
    optimizer = torch.optim.AdamW([{"params": connector.parameters(), "lr": 3e-6},
                                  {"params": list(attention.values()), "lr": 1e-6}])
    with (args.out / "progress.jsonl").open("x", buffering=1) as log:
        for step, index in enumerate(order, 1):
            optimizer.zero_grad(set_to_none=True)
            row = train[index]
            value = loss(row)
            if not value.isfinite():
                raise ValueError("nonfinite native loss")
            value.backward()
            for parameters in (connector.parameters(), attention.values()):
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
                if not norm:
                    raise ValueError("a native training target received no gradient")
            optimizer.step()
            event = dict(step=step, training_loss=float(value.detach()), group=_sampling_group(row), id=row["id"],
                         elapsed_seconds=time.monotonic() - started)
            if step % 40 == 0 or step == args.steps:
                results = validate(step)
                score = mean(results[k] / initial[k] for k in initial)
                event.update(validation=results, selection_score=score)
                if score < best:
                    best, best_step = score, step
                    save_selected(event)
            log.write(json.dumps(event) + "\n")
    return dict(best_step=best_step, selection_score=best, initial=initial, validation_rows=len(validation),
                size=size, runtime=metadata, donor=donor, unique_audio=len(cache),
                attention_parameters=sum(p.numel() for p in attention.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("profile", "manifest", "out", "plan"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    parser.add_argument("--steps", type=int, default=120)
    args = parser.parse_args()
    if sha256(args.manifest.read_bytes()).hexdigest() != "f48832c2d1d319325bf33b8e685cd6335a72c6ff490a19c1416883c08491d6b3":
        raise ValueError("screened native corpus changed")
    profile = read_profile(args.profile)
    rows = load_audio_bridge_records(args.manifest)
    cycle = json.loads(args.plan.read_text())["sample_cycle"]
    state = TURN_REASONING.set("off")
    try:
        report = fit(args, profile, rows, cycle)
        (args.out / "training_report.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        TURN_REASONING.reset(state)


if __name__ == "__main__":
    main()
