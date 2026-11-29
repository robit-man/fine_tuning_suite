"""Frozen Inkling pre-coda capture and native model readout."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from memory import by_token


@dataclass
class Boundary:
    hidden: torch.Tensor
    blocks: torch.Tensor
    masks: dict
    distances: dict
    positions: torch.Tensor

    def to(self, device):
        def move(tensor):
            return tensor.to(device, non_blocking=True) if isinstance(tensor, torch.Tensor) else tensor
        return Boundary(move(self.hidden), move(self.blocks),
                        {key: move(value) for key, value in self.masks.items()},
                        {key: move(value) for key, value in self.distances.items()}, move(self.positions))


class CaptureComplete(Exception):
    def __init__(self, boundary):
        self.boundary = boundary


class Inkling(nn.Module):
    def __init__(self, checkpoint, experts="grouped_mm", device="cuda"):
        from transformers import AutoConfig, AutoTokenizer
        from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
        # The pinned loader's Inkling-specific conversion handles the mixed packed
        # experts. The original modelopt marker is not a generic quantizer.
        if hasattr(config, "quantization_config"):
            del config.quantization_config
        model, loading = Inkling2LoopForConditionalGeneration.from_pretrained(
            checkpoint, config=config, dtype=torch.bfloat16, device_map="cpu",
            experts_implementation=experts, output_loading_info=True, local_files_only=True,
        )
        if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("unexpected_keys"):
            raise RuntimeError(f"checkpoint did not convert exactly: {loading}")
        self.model = model.to(device).eval().requires_grad_(False)
        self.device = device
        from data import labels_from_tokenizer
        self.register_buffer("label_ids", torch.tensor(labels_from_tokenizer(self.tokenizer), device=device))

    @property
    def text(self):
        return self.model.model.language_model

    @property
    def core_end(self):
        return self.text.config.loop_layer_index_end

    @property
    def width(self):
        return self.text.config.hidden_size

    @torch.no_grad()
    def capture(self, batch):
        masks, distances = {}, {}

        def collect_mask(module, inputs, kwargs, attn_type):
            masks[attn_type] = kwargs.get("attention_mask")
            distances[attn_type] = kwargs.get("relative_distance")
            masks["linear_attention"] = kwargs.get("conv_mask")

        def stop_at_coda(module, inputs, kwargs):
            collect_mask(module, inputs, kwargs, module.attention_type)
            raise CaptureComplete(Boundary(inputs[0], inputs[1], masks, distances, kwargs["position_ids"]))

        hooks = []
        # One completed full-attention layer supplies the mask and distances
        # needed by the coda's full-attention layer.
        for layer in self.text.layers[: self.core_end]:
            def hook(module, inputs, kwargs):
                collect_mask(module, inputs, kwargs, module.attention_type)
            hooks.append(layer.register_forward_pre_hook(hook, with_kwargs=True))
        hooks.append(self.text.layers[self.core_end].register_forward_pre_hook(stop_at_coda, with_kwargs=True))
        try:
            self.text(input_ids=batch["ids"], attention_mask=batch["mask"], use_cache=False)
        except CaptureComplete as result:
            return result.boundary
        finally:
            for hook in hooks:
                hook.remove()
        raise RuntimeError("did not reach the Inkling coda")

    def read_labels(self, hidden):
        # Restrict the normal output projection to the 26 allowed vocabulary
        # rows, which is equivalent to masking other logits after projection.
        logits = F.linear(hidden, self.model.lm_head.weight.index_select(0, self.label_ids)).float()
        return self.model.logit_softcap(logits)

    def coda(self, boundary, batch, residual=None):
        positions = batch["mask"].sum(dim=1) - 1
        hidden, blocks = boundary.hidden, boundary.blocks
        if residual is not None:
            mask = F.one_hot(positions, num_classes=hidden.shape[1]).to(hidden.dtype)
            hidden = hidden + mask.unsqueeze(-1) * residual.to(hidden.dtype).unsqueeze(1)
        for layer in self.text.layers[self.core_end :]:
            out = layer(hidden, blocks, attention_mask=boundary.masks[layer.attention_type],
                        relative_distance=boundary.distances[layer.attention_type],
                        conv_mask=boundary.masks["linear_attention"], position_ids=boundary.positions)
            if layer.is_block_boundary:
                blocks = torch.cat((blocks, hidden.unsqueeze(-2)), dim=-2)
            hidden = out
        mixed = self.text.final_input(blocks, hidden)[0]
        return self.read_labels(self.text.norm(by_token(mixed, positions)).to(boundary.hidden.dtype))

    def forward(self, batch):
        output = self.text(input_ids=batch["ids"], attention_mask=batch["mask"], use_cache=False)
        return self.read_labels(by_token(output.last_hidden_state, batch["mask"].sum(dim=1) - 1))

    @contextmanager
    def depth(self, passes):
        old = self.text.config.loop_num_passes
        self.text.config.loop_num_passes = passes
        try:
            yield
        finally:
            self.text.config.loop_num_passes = old


class LowRankLinear(nn.Module):
    def __init__(self, base, rank, conditional=False):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)
        self.condition = nn.Linear(4, rank, bias=False, device=base.weight.device) if conditional else None
        self.pass_number = 2
        self.depth = 3

    @property
    def weight(self):
        return self.base.weight

    def forward(self, matrix):
        update = self.down(matrix.float())
        if self.condition is not None:
            index = self.pass_number
            budget = self.depth
            cond = update.new_tensor([index / 5, budget / 5, index / budget, (budget - index) / 5])
            update = update + self.condition(cond)
        return self.base(matrix) + self.up(update).to(matrix.dtype)


@contextmanager
def coda_lora(model, rank):
    adapters = nn.ModuleDict()
    layers = model.text.layers[model.core_end:]
    for index, layer in enumerate(layers):
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            projection = getattr(layer.self_attn, name)
            adapters[f"coda{index}_{name}"] = LowRankLinear(projection.linear, rank)
            projection.linear = adapters[f"coda{index}_{name}"]
    try:
        yield adapters
    finally:
        for index, layer in enumerate(layers):
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                getattr(layer.self_attn, name).linear = adapters[f"coda{index}_{name}"].base


@contextmanager
def conditioned_gates(model, rank):
    adapters = nn.ModuleDict()
    start = model.text.config.loop_layer_index_start
    end = model.core_end
    physical = model.text.config.num_hidden_layers
    hooks = []
    for index in range(start, end):
        layer = model.text.layers[index]
        local = []
        for kind in ("q", "k", "v", "mlp"):
            gate = getattr(layer, f"{kind}_message_gate")
            key = f"layer{index}_{kind}"
            wrapper = LowRankLinear(gate.down_proj, rank, conditional=True)
            gate.down_proj = wrapper
            adapters[key] = wrapper
            local.append(wrapper)

        def condition(module, inputs, kwargs, local=local):
            offset = kwargs.get("cache_offset", 0)
            for wrapper in local:
                wrapper.pass_number = 1 if not offset else (offset - physical + start) // (end - start) + 2
                wrapper.depth = model.text.config.loop_num_passes

        hooks.append(layer.register_forward_pre_hook(condition, with_kwargs=True))
    try:
        yield adapters
    finally:
        for hook in hooks:
            hook.remove()
        for index in range(start, end):
            layer = model.text.layers[index]
            for kind in ("q", "k", "v", "mlp"):
                getattr(layer, f"{kind}_message_gate").down_proj = adapters[f"layer{index}_{kind}"].base
