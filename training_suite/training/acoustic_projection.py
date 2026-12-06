"""Controlled connector training on frozen acoustic features and a native trunk."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AcousticEntityFocus:
    value: str
    argument: str | None = None


@dataclass(frozen=True)
class AcousticExample:
    messages: list[dict]
    response: str | dict
    features: Any
    tools: list[dict] | None = None
    audio_index: int | None = None
    target_kind: str | None = None
    source_id: str | None = None
    entity_focus: AcousticEntityFocus | None = None


def scheduled_examples(train, cycle: list[str], steps: int, seed: int) -> list[int]:
    """Give each requested target group fixed exposure and shuffle within each group."""
    available: dict[str, list[int]] = {}
    for index, example in enumerate(train):
        available.setdefault(example.target_kind or "clean_speech", []).append(index)
    if not cycle or set(cycle) != available.keys():
        raise ValueError("the acoustic sampling cycle must cover every available target and only those targets")
    rng = random.Random(seed)
    remaining: dict[str, list[int]] = {group: [] for group in available}
    order = []
    for step in range(steps):
        group = cycle[step % len(cycle)]
        if not remaining[group]:
            remaining[group].extend(available[group])
            rng.shuffle(remaining[group])
        order.append(remaining[group].pop())
    return order


def fit_connector(
    backplane, connector, train, validation, *, steps: int, seed: int, rate: float,
    state_path: Path | None = None, resume: bool = False, input_sha256: str | None = None,
    save_every: int = 1, train_evaluation_examples: int | None = None, loss_for_packed=None,
    evaluation_groups: dict[str, list[AcousticExample]] | None = None,
    sample_cycle: list[str] | None = None,
    loss_for_example=None,
):
    """Fit the projection while preserving gradients through frozen model inputs."""
    import torch

    if not train or not validation or steps <= 0 or rate <= 0:
        raise ValueError("connector fit needs training and validation items and a positive budget")
    if save_every <= 0 or (train_evaluation_examples is not None and train_evaluation_examples <= 0):
        raise ValueError("checkpoint interval and training evaluation sample size must be positive")
    train_evaluation = train[:train_evaluation_examples]
    evaluation_groups = evaluation_groups or {}
    if any(not items for items in evaluation_groups.values()):
        raise ValueError("named acoustic evaluation groups cannot be empty")
    backplane.model.requires_grad_(False).eval()
    parameter = next(connector.parameters())
    optimizer = torch.optim.AdamW(connector.parameters(), lr=rate)
    rng = random.Random(seed)
    if resume and (state_path is None or not state_path.is_file()):
        raise ValueError("resume requires a local connector state file")
    if state_path is not None and not input_sha256:
        raise ValueError("connector state requires a digest of the frozen inputs")
    if state_path is not None and state_path.exists() and not resume:
        raise FileExistsError(state_path)

    def default_loss(packed):
        return backplane.model(
            inputs_embeds=packed.inputs_embeds, attention_mask=packed.attention_mask,
            labels=packed.labels, use_cache=False,
        ).loss

    packed_loss = default_loss if loss_for_packed is None else loss_for_packed

    def loss(item: AcousticExample):
        features = item.features.to(device=parameter.device, dtype=parameter.dtype)[None]
        span = connector(features, torch.ones(features.shape[:2], dtype=torch.bool, device=parameter.device))
        options = {} if item.audio_index is None else {"audio_index": item.audio_index}
        if item.tools:
            options["tools"] = item.tools
        packed = backplane.pack(item.messages, span, response=item.response, **options)
        value = packed_loss(packed) if loss_for_example is None else loss_for_example(packed, item)
        if not bool(torch.isfinite(value)):
            raise RuntimeError("non-finite connector loss")
        return value

    @torch.no_grad()
    def evaluate(items) -> float:
        connector.eval()
        return sum(float(loss(item)) for item in items) / len(items)

    identity = {
        "schema": "robit.sophon-connector-state.v1", "seed": seed, "learning_rate": rate,
        "train_examples": len(train), "validation_examples": len(validation),
        "input_sha256": input_sha256,
    }
    if len(train_evaluation) != len(train):
        identity["train_evaluation_examples"] = len(train_evaluation)
    if evaluation_groups:
        identity["additional_evaluation_sizes"] = {name: len(items) for name, items in evaluation_groups.items()}
    sampled = None
    if sample_cycle is not None:
        identity["sample_cycle"] = list(sample_cycle)
        sampled = scheduled_examples(train, sample_cycle, steps, seed)
    order = list(range(len(train)))
    start_step = 0
    if resume:
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state.get("identity") != identity:
            raise ValueError("connector state does not match the requested inputs and hyperparameters")
        connector.load_state_dict(state["connector"])
        optimizer.load_state_dict(state["optimizer"])
        report = state["report"]
        order = state["order"]
        start_step = len(report["steps"])
        if start_step > steps or sorted(order) != list(range(len(train))):
            raise ValueError("connector state has an invalid step count or sample order")
        rng.setstate(state["shuffle_state"])
        torch.set_rng_state(state["cpu_rng_state"])
        if parameter.is_cuda:
            torch.cuda.set_rng_state(state["cuda_rng_state"], device=parameter.device)
    else:
        report = {
            **identity, "initial_train_loss": evaluate(train_evaluation),
            "initial_validation_loss": evaluate(validation), "steps": [],
        }
        if evaluation_groups:
            report["initial_group_loss"] = {name: evaluate(items) for name, items in evaluation_groups.items()}
    connector.train()
    for step in range(start_step, steps):
        if sampled is None:
            index = step % len(order)
            if index == 0:
                rng.shuffle(order)
            sample = order[index]
        else:
            sample = sampled[step]
        optimizer.zero_grad(set_to_none=True)
        item = train[sample]
        current_loss = loss(item)
        current_loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(connector.parameters(), 1.0, error_if_nonfinite=True))
        if grad <= 0:
            raise RuntimeError("connector gradient did not reach the acoustic projection")
        optimizer.step()
        step_receipt = {"step": step + 1, "loss": float(current_loss.detach()), "grad_norm": grad}
        if item.target_kind is not None:
            step_receipt.update(target_kind=item.target_kind, source_id=item.source_id)
        if item.entity_focus is not None:
            step_receipt["entity_focus"] = item.entity_focus.argument or "transcript"
        report["steps"].append(step_receipt)
        if state_path is not None and ((step + 1) % save_every == 0 or step + 1 == steps):
            temporary = state_path.with_suffix(state_path.suffix + ".partial")
            torch.save({
                "identity": identity, "report": report, "order": order,
                "connector": connector.state_dict(), "optimizer": optimizer.state_dict(),
                "shuffle_state": rng.getstate(), "cpu_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state(parameter.device) if parameter.is_cuda else None,
            }, temporary)
            temporary.replace(state_path)
    report["final_train_loss"] = evaluate(train_evaluation)
    report["final_validation_loss"] = evaluate(validation)
    if evaluation_groups:
        report["final_group_loss"] = {name: evaluate(items) for name, items in evaluation_groups.items()}
    return report


def load_acoustic_connector(checkpoint: Path, *, device, dtype):
    """Load a frozen affine or released two-layer Qwen3A connector."""
    import json

    from training_suite.training.omni_encoder_bridge import (
        Qwen3AFinalProjectorBridge,
        Qwen3AFinalProjectorConfig,
        load_bridge_checkpoint,
    )

    config = json.loads((checkpoint / "bridge_config.json").read_text())["bridge"]
    architecture = config["architecture"]
    if architecture == "qwen3a-final-projector":
        return load_bridge_checkpoint(checkpoint, device=device, dtype=dtype).eval()
    if architecture != "qwen3a-two-layer-projector":
        raise ValueError(f"unsupported acoustic connector architecture {architecture}")

    from safetensors.torch import load_file
    from torch import nn
    from torch.nn import functional as F

    class TwoLayerProjector(Qwen3AFinalProjectorBridge):
        def __init__(self):
            super().__init__(Qwen3AFinalProjectorConfig(
                source_width=config["source_width"], target_width=config["target_width"]
            ))
            self.input_projection = nn.Linear(config["input_width"], config["source_width"])

        def forward(self, features, feature_attention_mask=None):
            intermediate = F.gelu(self.input_projection(features))
            return super().forward(intermediate, feature_attention_mask)

    connector = TwoLayerProjector()
    connector.load_state_dict(load_file(str(checkpoint / "bridge.safetensors")), strict=True)
    return connector.to(device=device, dtype=dtype).eval()
