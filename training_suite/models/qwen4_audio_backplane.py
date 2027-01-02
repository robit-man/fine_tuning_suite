"""Feed projected acoustic frames into Qwen4 while retaining its native token n-grams."""

from __future__ import annotations

import contextvars
import json
import hashlib
import importlib
import re
from collections import OrderedDict
from concurrent.futures import CancelledError, TimeoutError as FutureTimeout
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from itertools import takewhile
from pathlib import Path
from threading import Event, Lock
from time import monotonic_ns
from typing import Any

from training_suite.models.backplane import BackplaneSignature
from training_suite.models.native_turn import NativeAssistantFormatError, NativeAssistantTurn, _tool_call

QWEN4_REASONING_EFFORTS = ("off", "low", "high", "xhigh")
# A client-selected reasoning level for the turn being decoded, or None to use the profile's level.
TURN_REASONING: contextvars.ContextVar[str | None] = contextvars.ContextVar("qwen4_turn_reasoning", default=None)
_CONVERSATION_REASONING_BUDGET: contextvars.ContextVar[int | None] = contextvars.ContextVar("qwen4_conversation_reasoning_budget", default=None)
# Keep the split aligned to the pinned Qwen4 recurrent prefill chunk size.
_PREFILL_CHUNK_SIZE = 64
_MIN_SYSTEM_PREFIX_TOKENS = 1_024


@dataclass(frozen=True)
class Qwen4AudioInput:
    input_ids: Any
    inputs_embeds: Any | None = None
    labels: Any | None = None
    position_ids: Any | None = None
    rope_delta: Any | None = None
    system_prefix_tokens: int = 0


@dataclass
class Qwen4SystemPrefixCache:
    """Exact system and tool prefix snapshots before any caller audio."""

    tokens: Any | None = None
    state: Any | None = None
    task_prefix: Qwen4SystemPrefixCache | None = None


def expand_audio_tokens(tokens, audio_token_id, spans):
    """Expand one native placeholder per projected span, preserving their message order."""
    anchors = [index for index, token in enumerate(tokens) if token == audio_token_id]
    if len(anchors) != len(spans):
        raise ValueError("Qwen4 renderer emitted the wrong number of acoustic placeholders")
    expanded, positions = [], []
    start = 0
    for anchor, span in zip(anchors, spans, strict=True):
        expanded.extend(tokens[start:anchor])
        positions.extend(range(len(expanded), len(expanded) + len(span)))
        expanded.extend([audio_token_id] * len(span))
        start = anchor + 1
    expanded.extend(tokens[start:])
    return expanded, positions


def past_audio_parts(messages):
    history, spans = [], []
    for message in messages:
        if "_projected_audio" not in message:
            history.append(message)
            continue
        content = message["content"]
        if message["role"] != "user" or not isinstance(content, (str, list)):
            raise ValueError("an earlier acoustic span must belong to a user message")
        rendered = {key: value for key, value in message.items() if key != "_projected_audio"}
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        rendered["content"] = [{"type": "audio"}, *parts]
        history.append(rendered)
        spans.append(message["_projected_audio"])
    return history, spans


def load_qwen4_conditional_checkpoint(snapshot: Path, *, attention="eager"):
    """Strictly load the original conditional checkpoint."""
    import torch
    from transformers import Qwen4MoeForConditionalGeneration

    composite, report = Qwen4MoeForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16, output_loading_info=True,
        use_kernels=False, attn_implementation=attention,
    )
    if errors := {name: sorted(values) for name, values in report.items() if values}:
        raise RuntimeError(f"the original Qwen4 source has strict load errors: {errors}")
    if composite.config.model_type != "qwen4_moe" or composite.config.text_config.tie_word_embeddings:
        raise ValueError("unexpected Qwen4 conditional model configuration")
    return composite


def load_qwen4_text_checkpoint(snapshot: Path, *, attention="eager"):
    """Verify the original conditional checkpoint and retain its exact text trunk."""
    return qwen4_text_trunk(load_qwen4_conditional_checkpoint(snapshot, attention=attention))


def qwen4_text_trunk(composite):
    from accelerate import init_empty_weights
    from transformers import Qwen4MoeForCausalLM

    with init_empty_weights():
        text = Qwen4MoeForCausalLM(composite.config.text_config)
    text.model, text.lm_head = composite.model.language_model, composite.lm_head
    text.generation_config = composite.generation_config
    text.eval().requires_grad_(False)
    table_names = {
        name for name, tensor in text.named_parameters()
        if name.endswith(".ple_embedding.ngram_embedding.weight") and tensor.device.type == "cpu"
    }
    if len(table_names) != len(text.config.ple_layer_ids) or not table_names:
        raise RuntimeError("the complete original native n-gram tables must be available on the host")
    return text, table_names


def _host_experts_forward(self, hidden_states, top_k_index, top_k_weights, *, compute_on_cpu=False):
    """Preserve the native eager expert calculation with explicit host weight storage."""
    import torch
    from torch.nn import functional as F

    if not hidden_states.is_cuda:
        raise RuntimeError("host-stored experts require CUDA input and compute")
    device = hidden_states.device
    if compute_on_cpu:
        hidden_states = hidden_states.cpu()
        top_k_index = top_k_index.cpu()
        top_k_weights = top_k_weights.cpu()
    mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
    active = mask.sum(dim=(-1, -2)).nonzero().flatten().tolist()
    output = torch.zeros_like(hidden_states)
    for expert in active:
        if expert == self.num_experts:
            continue
        slot, token = torch.where(mask[expert])
        gate_up = self.gate_up_proj[expert].to(hidden_states.device)
        down = self.down_proj[expert].to(hidden_states.device)
        gate, up = F.linear(hidden_states[token], gate_up).chunk(2, dim=-1)
        contribution = F.linear(self.act_fn(gate) * up, down)
        contribution = contribution * top_k_weights[token, slot, None]
        output.index_add_(0, token, contribution.to(output.dtype))
    return output.to(device)


def _host_experts_single_token_forward(self, hidden_states, top_k_index, top_k_weights, *, compute_on_cpu=False):
    """Read active experts once and keep BF16 accumulation in native expert order."""
    import torch
    from torch.nn import functional as F

    if hidden_states.shape[0] != 1 or not torch.is_inference_mode_enabled() or not hidden_states.is_cuda:
        return _host_experts_forward(self, hidden_states, top_k_index, top_k_weights)

    selected = sorted(((expert, slot) for slot, expert in enumerate(top_k_index[0].tolist())
                       if expert != self.num_experts))
    if len({expert for expert, _ in selected}) != len(selected):
        return _host_experts_forward(self, hidden_states, top_k_index, top_k_weights)

    device = hidden_states.device
    if compute_on_cpu:
        hidden_states = hidden_states.cpu()
        top_k_weights = top_k_weights.cpu()
    output = torch.zeros_like(hidden_states)
    for expert, slot in selected:
        gate_up = self.gate_up_proj[expert].to(hidden_states.device)
        down = self.down_proj[expert].to(hidden_states.device)
        gate, up = F.linear(hidden_states, gate_up).chunk(2, dim=-1)
        contribution = F.linear(self.act_fn(gate) * up, down) * top_k_weights[0, slot]
        output.add_(contribution.to(output.dtype))
    return output.to(device)


def _host_experts_cpu_decode(self, hidden_states, top_k_index, top_k_weights):
    """Evaluate selected frozen host experts in BF16 and return to the scoped CUDA device."""
    return _host_experts_single_token_forward(self, hidden_states, top_k_index, top_k_weights, compute_on_cpu=True)


def _host_experts_cpu_compute(self, hidden_states, top_k_index, top_k_weights):
    """Keep frozen host BF16 matrices resident for both prefill and decode."""
    if hidden_states.shape[0] == 1:
        return _host_experts_cpu_decode(self, hidden_states, top_k_index, top_k_weights)
    return _host_experts_forward(self, hidden_states, top_k_index, top_k_weights, compute_on_cpu=True)


class Qwen4HostExpertWeights:
    """Reuse frozen BF16 device copies without changing the eager projections."""

    def __init__(self, experts, device, byte_budget):
        self.experts = experts
        self.device = device
        self.byte_budget = byte_budget
        self.weights = OrderedDict()
        self.lock = Lock()
        self.num_experts = experts.num_experts
        self.act_fn = experts.act_fn
        self.gate_up_proj = _HostExpertMatrix(self, "gate_up_proj")
        self.down_proj = _HostExpertMatrix(self, "down_proj")
        self.reset()

    def reset(self):
        with self.lock:
            self.weights.clear()
            self.bytes = self.hits = self.misses = self.peak_bytes = 0

    def _device_weight(self, name, expert):
        key = name, expert
        if key in self.weights:
            self.weights.move_to_end(key)
            self.hits += 1
            return self.weights[key]
        self.misses += 1
        source = getattr(self.experts, name)[expert]
        size = source.nbytes
        if size > self.byte_budget:
            return source
        while self.bytes + size > self.byte_budget:
            _, oldest = self.weights.popitem(last=False)
            self.bytes -= oldest.nbytes
            del oldest
        matrix = source.to(self.device)
        self.weights[key] = matrix
        self.bytes += size
        self.peak_bytes = max(self.peak_bytes, self.bytes)
        return matrix

    def read(self, name, expert):
        import torch

        with self.lock:
            weight = self._device_weight(name, expert)
            if weight.is_cuda:
                weight.record_stream(torch.cuda.current_stream(weight.device))
            return weight

    def forward(self, hidden, indices, routing):
        import torch

        use_cache = hidden.shape[0] == 1 and torch.is_inference_mode_enabled()
        return _host_experts_forward(self if use_cache else self.experts, hidden, indices, routing)


class _HostExpertMatrix:
    def __init__(self, weights, name):
        self.weights = weights
        self.name = name

    def __getitem__(self, expert):
        return self.weights.read(self.name, expert)


def place_qwen4_compute(model, table_names: set[str], *, host_expert_layers: tuple[int, ...] = (),
                        single_token_host_experts: bool = False, host_expert_cache_mib: int = 0,
                        host_expert_cpu_threads: int = 0, host_expert_cpu_prefill: bool = False) -> None:
    """Use one scoped CUDA device with explicit storage for PLE and optional frozen expert banks."""
    from types import MethodType

    import torch
    from torch import nn

    if torch.cuda.device_count() != 1:
        raise RuntimeError("the Qwen4 backplane requires one scoped CUDA device")
    if single_token_host_experts and not host_expert_layers:
        raise ValueError("single-token host expert dispatch requires host-stored Qwen4 experts")
    if type(host_expert_cache_mib) is not int or host_expert_cache_mib < 0:
        raise ValueError("host expert cache size must be a nonnegative MiB count")
    if host_expert_cache_mib and (not host_expert_layers or single_token_host_experts):
        raise ValueError("host expert caching requires the eager host expert dispatch")
    if type(host_expert_cpu_threads) is not int or host_expert_cpu_threads < 0 or (
            host_expert_cpu_threads and (not host_expert_layers or single_token_host_experts or host_expert_cache_mib)):
        raise ValueError("CPU expert decode requires host-stored experts, without other single-token dispatch or caching")
    if type(host_expert_cpu_prefill) is not bool or (host_expert_cpu_prefill and not host_expert_cpu_threads):
        raise ValueError("CPU expert prefill requires CPU expert threads")
    host_names = set(table_names)
    host_forward = _host_experts_single_token_forward if single_token_host_experts else _host_experts_forward
    if host_expert_cpu_threads:
        import os

        torch.set_num_threads(min(host_expert_cpu_threads, len(os.sched_getaffinity(0))))
        host_forward = _host_experts_cpu_compute if host_expert_cpu_prefill else _host_experts_cpu_decode
    cache_bytes = host_expert_cache_mib * 1024**2 // max(len(host_expert_layers), 1)
    for index in host_expert_layers:
        prefix = f"model.layers.{index}.mlp.experts"
        experts = model.get_submodule(prefix)
        if type(experts).__name__ != "Qwen4MoeTextExperts" or model.training:
            raise ValueError(f"host expert storage requires the frozen native Qwen4 experts at layer {index}")
        for name, parameter in experts.named_parameters(recurse=False):
            if parameter.requires_grad or parameter.device.type != "cpu" or parameter.dtype != torch.bfloat16:
                raise ValueError(f"host expert storage requires frozen BF16 CPU weights at layer {index}")
            host_names.add(f"{prefix}.{name}")
        if cache_bytes:
            experts.forward = Qwen4HostExpertWeights(experts, torch.device("cuda:0"), cache_bytes).forward
        else:
            experts.forward = MethodType(host_forward, experts)
    with torch.no_grad():
        for name, parameter in list(model.named_parameters()):
            if name not in host_names:
                owner, _, field = name.rpartition(".")
                model.get_submodule(owner).register_parameter(
                    field, nn.Parameter(parameter.to("cuda:0"), requires_grad=False),
                )
        for name, buffer in list(model.named_buffers()):
            owner, _, field = name.rpartition(".")
            setattr(model.get_submodule(owner), field, buffer.to("cuda:0"))
    actual = {name for name, parameter in model.named_parameters() if parameter.device.type != "cuda"}
    if actual != host_names:
        raise RuntimeError("Qwen4 compute weights did not stay on the one scoped CUDA device")


def enable_fused_bf16_experts(model, *, host_expert_layers, decode, prefill, int8_expert_layers=()):
    """Warm fused kernels and install them only on native resident expert banks."""
    import torch

    kernels = {}
    if decode:
        from training_suite.models.qwen4_int8_decode import routed_bf16_decode

        kernels[1] = routed_bf16_decode
    if prefill:
        from training_suite.models.qwen4_int8_prefill import routed_bf16_prefill

        kernels[8] = routed_bf16_prefill

    def bind(experts):
        original = experts.forward

        def forward(hidden, top_k_index, top_k_weights):
            tokens = hidden.shape[0]
            kernel = kernels.get(1 if tokens == 1 else 8)
            if (kernel is not None and tokens and hidden.is_cuda and hidden.dtype == torch.bfloat16
                    and torch.is_inference_mode_enabled()):
                return kernel(experts, hidden, top_k_index, top_k_weights)
            return original(hidden, top_k_index, top_k_weights)

        return forward

    if not kernels or torch.cuda.device_count() != 1 or model.training:
        raise RuntimeError("fused BF16 experts require a kernel and one scoped CUDA device with an eval model")
    excluded = set(host_expert_layers).union(int8_expert_layers)
    resident = [model.get_submodule(f"model.layers.{index}.mlp.experts")
                for index in range(model.config.num_hidden_layers) if index not in excluded]
    if not resident:
        raise ValueError("fused BF16 experts require a resident native bank")
    warmed = set()
    for experts in resident:
        if type(experts).__name__ != "Qwen4MoeTextExperts" or experts.training:
            raise ValueError("fused BF16 experts require frozen native Qwen4 expert modules")
        gate, down = experts.gate_up_proj, experts.down_proj
        if any(weight.requires_grad or not weight.is_cuda or weight.dtype != torch.bfloat16
               or not weight.is_contiguous() for weight in (gate, down)):
            raise ValueError("fused BF16 experts require contiguous original CUDA weights")
        geometry = gate.shape, down.shape
        if geometry in warmed:
            continue
        with torch.inference_mode():
            slots = model.config.num_experts_per_tok
            indices = torch.arange(slots, device="cuda:0").unsqueeze(0)
            for tokens, kernel in kernels.items():
                hidden = torch.zeros((tokens, gate.shape[-1]), device="cuda:0", dtype=torch.bfloat16)
                weights = torch.full((tokens, slots), 1 / slots, device="cuda:0", dtype=torch.bfloat16)
                kernel(experts, hidden, indices.expand(tokens, slots), weights)
            torch.cuda.synchronize()
        warmed.add(geometry)

    for experts in resident:
        experts.forward = bind(experts)
    return len(resident)


def verified_qwen4_codec(snapshot: Path, *, tokenizer_sha256: str, encoder_sha256: str):
    """Check the exact checkpoint Python files before loading the native local chat codec."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    for name, expected in (
        ("tokenization_qwen4.py", tokenizer_sha256), ("encoding_qwen4.py", encoder_sha256),
    ):
        with (snapshot / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"the native Qwen4 code does not match the pin for {name}")
    tokenizer_class = get_class_from_dynamic_module(
        "tokenization_qwen4.Qwen4Tokenizer", str(snapshot), local_files_only=True,
    )
    tokenizer = tokenizer_class.from_pretrained(snapshot, local_files_only=True)
    codec = importlib.import_module(type(tokenizer).__module__.rsplit(".", 1)[0] + ".encoding_qwen4")
    return tokenizer, codec


_TOOL_FUNCTION_BODY = re.compile(
    r"\r?\n<function=[A-Za-z0-9_.-]+>\r?\n(?P<body>.*?)</function>\r?\n", re.DOTALL
)
_TOOL_PARAMETER_BODY = re.compile(
    r"\s*<parameter=[^<>\r\n]+>(?P<newline>\r?\n)?(?P<value>.*?)\r?\n</parameter>", re.DOTALL
)


class _AssistantCodecTokenizer:
    """Keep native token boundaries and accept an inline parameter value."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def tokenize_segment(self, *args, **kwargs):
        return self.tokenizer.tokenize_segment(*args, **kwargs)

    def decode(self, *args, **kwargs):
        text = self.tokenizer.decode(*args, **kwargs)
        function = _TOOL_FUNCTION_BODY.fullmatch(text)
        if function is None:
            return text
        body = function["body"]
        cursor = 0
        insertions = []
        while body[cursor:].strip():
            parameter = _TOOL_PARAMETER_BODY.match(body, cursor)
            if parameter is None:
                return text
            if parameter["newline"] is None:
                if "\n<parameter=" in parameter["value"]:
                    return text
                insertions.append(function.start("body") + parameter.start("value"))
            cursor = parameter.end()
        for position in reversed(insertions):
            text = text[:position] + "\n" + text[position:]
        return text


class Qwen4AudioBackplane:
    """Use a loaded native Qwen4 text MoE and its checkpoint-supplied chat codec."""

    supports_speech_prefix = True
    supports_decode_timing = True

    def __init__(self, model, tokenizer, encoder, parse_assistant_ids, *,
                 think: bool | None = None, reasoning_effort: str | None = None,
                 defer_eos_in_native_blocks: bool = False, sampling: dict | None = None,
                 thinking_budget: int | None = None, incremental_speech: bool = False,
                 native_direct_stream: bool = False, stable_native_prefix: bool = False):
        config = model.config
        self.sampling = validate_sampling(sampling)
        if thinking_budget is not None and (type(thinking_budget) is not int or thinking_budget < 1):
            raise ValueError("Qwen4 thinking_budget must be a positive integer")
        self.thinking_budget = thinking_budget
        if type(incremental_speech) is not bool:
            raise ValueError("Qwen4 incremental speech requires a boolean")
        self.incremental_acoustic_speech = incremental_speech
        if type(native_direct_stream) is not bool:
            raise ValueError("Qwen4 native direct streaming requires a boolean")
        self.direct_acoustic_streaming = native_direct_stream
        self.native_duplex = False
        self.private_acoustic_prefix_approval = native_direct_stream
        self.direct_acoustic_system_prefix_cache = True
        if type(stable_native_prefix) is not bool:
            raise ValueError("Qwen4 stable native prefix requires a boolean")
        self.stable_native_prefix = stable_native_prefix
        if config.model_type != "qwen4_moe_text" or not config.ple_layer_ids:
            raise ValueError("Qwen4 acoustic input requires the native PLE-enabled text MoE")
        self.signature = BackplaneSignature(config.model_type, config.hidden_size, config.max_position_embeddings, "model-owned")
        if model.get_input_embeddings().weight.shape[-1] != self.signature.hidden_width:
            raise ValueError("Qwen4 embedding width differs from its text configuration")
        marker = tokenizer.tokenize_segment("<|audio_pad|>", allow_special=True)
        think_start = tokenizer.tokenize_segment("<think>", allow_special=True)
        if len(marker) != 1 or len(think_start) != 1 or marker == think_start:
            raise ValueError("Qwen4 tokenizer lacks discrete audio and thinking control tokens")
        self.model, self.tokenizer, self.encoder = model, tokenizer, encoder
        self.parse_assistant_ids = parse_assistant_ids
        self._think = False if think is None else think
        if reasoning_effort is not None:
            if reasoning_effort not in QWEN4_REASONING_EFFORTS or think not in (None, reasoning_effort != "off"):
                raise ValueError("unsupported or conflicting native Qwen4 reasoning controls")
            self._think = reasoning_effort != "off"
        self._reasoning_effort = reasoning_effort
        self.audio_token_id, self.think_start_id = marker[0], think_start[0]
        try:
            think_end = tokenizer.tokenize_segment("</think>", allow_special=True)
        except (KeyError, ValueError):
            think_end = []
        self.think_end_id = think_end[0] if len(think_end) == 1 and think_end[0] != think_start[0] else None
        if thinking_budget is not None and self.think_end_id is None:
            raise ValueError("Qwen4 thinking_budget requires a discrete </think> control token")
        self.defer_eos_in_native_blocks = defer_eos_in_native_blocks
        self._native_block_ends = {}
        if defer_eos_in_native_blocks:
            delimiters = [think_start, *(
                tokenizer.tokenize_segment(tag, allow_special=True)
                for tag in ("</think>", "<tool_call>", "</tool_call>")
            )]
            if any(len(tokens) != 1 for tokens in delimiters) or len({tokens[0] for tokens in delimiters}) != 4:
                raise ValueError("Qwen4 native block delimiters must be distinct control tokens")
            think_open, think_close, tool_open, tool_close = (tokens[0] for tokens in delimiters)
            self._native_block_ends = {think_open: think_close, tool_open: tool_close}

    @property
    def reasoning_effort(self) -> str | None:
        return TURN_REASONING.get() or self._reasoning_effort

    @property
    def think(self) -> bool:
        selected = TURN_REASONING.get()
        return self._think if selected is None else selected != "off"

    def thinking_controls(self) -> dict:
        options = {"enable_thinking": self.think}
        if self.reasoning_effort is not None:
            options["reasoning_effort"] = self.reasoning_effort
        return options

    def pack(self, messages, media=None, *, tools=None, audio_index=None, response=None,
             cache_system_prefix=False) -> Qwen4AudioInput:
        import torch

        if not all(isinstance(message.get("content"), str) for message in messages):
            raise ValueError("the Qwen4 native acoustic path requires text messages and one projected span")
        history, spans = past_audio_parts(messages)
        table = self.model.get_input_embeddings()
        device = table.weight.device
        if media is not None:
            index = len(history) - 1 if audio_index is None else audio_index
            if not 0 <= index < len(history) or history[index].get("role") != "user":
                raise ValueError("the Qwen4 projected span must belong to a user message")
            embeddings, mask = media.embeddings, media.attention_mask
            if (embeddings.ndim != 3 or embeddings.shape[0] != 1 or embeddings.shape[-1] != self.signature.hidden_width
                    or mask.shape != embeddings.shape[:2] or mask.dtype != torch.bool or not mask.any()):
                raise ValueError("invalid projected Qwen4 acoustic span")
            history[index] = {**history[index], "content": [
                {"type": "audio"}, {"type": "text", "text": history[index]["content"]},
            ]}
            spans.append(embeddings[mask])
        elif audio_index is not None:
            raise ValueError("an audio index requires a projected span")

        thinking = self.thinking_controls()
        system_prefix_tokens = 0
        if cache_system_prefix and response is None:
            segments = self.encoder.encode(history, tools, add_generation_prompt=True, **thinking)
            leading = list(takewhile(lambda segment: segment.tag.startswith(("sys/", "tools/")), segments))
            prefix = self.encoder.to_tokens(leading)
            system_prefix_tokens = len(prefix) // _PREFILL_CHUNK_SIZE * _PREFILL_CHUNK_SIZE
            token_ids = prefix + self.encoder.to_tokens(segments[len(leading):])
        else:
            token_ids = self.encoder.render_tokens(history, tools, add_generation_prompt=True, **thinking)
        labels = None
        if response is not None:
            if isinstance(response, str) and response.strip():
                response = {"role": "assistant", "content": response}
            if media is None or not isinstance(response, dict) or response.get("role") != "assistant":
                raise ValueError("Qwen4 acoustic supervision requires a projected span and one assistant message")
            complete_ids, complete_labels = self.encoder.render_tokens_and_labels(
                [*history, response], tools, **thinking,
            )
            if complete_ids[:len(token_ids)] != token_ids or len(complete_ids) != len(complete_labels):
                raise ValueError("Qwen4 assistant supervision changed the native generation prefix")
            target_labels = complete_labels[len(token_ids):]
            if not any(label != -100 for label in target_labels):
                raise ValueError("Qwen4 assistant supervision has no trainable tokens")
            labels = torch.tensor([[-100] * len(token_ids) + target_labels], device=device, dtype=torch.long)
            token_ids = complete_ids

        inputs_embeds = None
        if spans:
            if any(span.ndim != 2 or not len(span) or span.shape[-1] != self.signature.hidden_width for span in spans):
                raise ValueError("invalid projected Qwen4 acoustic rows")
            if labels is not None:
                anchors = [i for i, token in enumerate(token_ids) if token == self.audio_token_id]
                for anchor, span in reversed(list(zip(anchors, spans, strict=True))):
                    labels = torch.cat((labels[:, :anchor], labels.new_full((1, len(span)), -100), labels[:, anchor + 1:]), dim=1)
            token_ids, positions = expand_audio_tokens(token_ids, self.audio_token_id, spans)
        ids = torch.tensor([token_ids], device=device, dtype=torch.long)
        if spans:
            rows = torch.cat([span.to(device=device, dtype=table.weight.dtype) for span in spans]).unsqueeze(0)
            inputs_embeds = table(ids).index_copy(1, ids.new_tensor(positions), rows)
        if not 0 < ids.shape[1] <= self.signature.context_limit:
            raise ValueError("Qwen4 input exceeds its native context")
        return Qwen4AudioInput(ids, inputs_embeds, labels, system_prefix_tokens=system_prefix_tokens)

    def prefill(self, packed: Qwen4AudioInput):
        """The native PLE layer sees real text IDs and audio pad IDs at projected positions."""
        options = {"input_ids": packed.input_ids} if packed.inputs_embeds is None else {
            "inputs_embeds": packed.inputs_embeds, "ple_input_ids": packed.input_ids,
        }
        if packed.position_ids is not None:
            options["position_ids"] = packed.position_ids
        return self.model(**options, use_cache=True, logits_to_keep=1)

    def _prefill_with_system_cache(self, packed, snapshot, *, retain_existing_prefix=False):
        import torch

        available = packed.system_prefix_tokens
        if available < _MIN_SYSTEM_PREFIX_TOKENS or not available < packed.input_ids.shape[1]:
            return self.prefill(packed), 0, 0
        if packed.position_ids is not None or packed.labels is not None:
            raise ValueError("Qwen4 system prefix caching requires plain text positions without supervision")

        length = snapshot.tokens.shape[1] if snapshot.tokens is not None else 0
        hit = 0 < length <= available and torch.equal(snapshot.tokens, packed.input_ids[:, :length])
        if not hit:
            # Native task rounds can have a different system/tool catalog.
            # Keep the reusable conversational prefix instead of replacing it
            # with a one-round cache that the next caller turn cannot reuse.
            if length and retain_existing_prefix:
                if snapshot.task_prefix is not None:
                    return self._prefill_with_system_cache(packed, snapshot.task_prefix, retain_existing_prefix=True)
                return self.prefill(packed), 0, 0
            length = self.warm_system_prefix(packed, snapshot)

        tokens = packed.input_ids[:, length:]
        options = {"input_ids": tokens} if packed.inputs_embeds is None else {
            "inputs_embeds": packed.inputs_embeds[:, length:], "ple_input_ids": tokens,
        }
        # Indexed compression and the linear/PLE recurrent state have in-place updates.
        logits = self.model(**options, cache=deepcopy(snapshot.state), use_cache=True, logits_to_keep=1)
        return logits, length if hit else 0, 0 if hit else length

    def warm_system_prefix(self, packed, snapshot):
        length = packed.system_prefix_tokens
        if length < _MIN_SYSTEM_PREFIX_TOKENS or not length < packed.input_ids.shape[1]:
            return 0
        if packed.position_ids is not None or packed.labels is not None:
            raise ValueError("Qwen4 system prefix warming requires plain unsupervised text positions")
        prefix = packed.input_ids[:, :length].clone()
        state = self.prefill(Qwen4AudioInput(prefix)).cache
        if state.get_seq_length() != length:
            raise RuntimeError("Qwen4 native cache length disagrees with the system prefix")
        snapshot.tokens, snapshot.state = prefix, state
        return length

    def supervised_loss(self, packed: Qwen4AudioInput):
        if packed.inputs_embeds is None or packed.labels is None:
            raise ValueError("Qwen4 supervised loss requires packed acoustic embeddings and assistant labels")
        return self.model(inputs_embeds=packed.inputs_embeds, ple_input_ids=packed.input_ids,
                          labels=packed.labels, use_cache=False).loss

    def generate_token_ids(self, packed: Qwen4AudioInput, *, max_new_tokens: int, cancelled: Event, observe=None,
                           trace_decode=None, system_prefix_cache=None, retain_existing_prefix=False):
        """Return native IDs and whether the model emitted a pinned stop token.

        Decoding is greedy unless the backplane was given sampling settings. A thinking
        budget closes the native reasoning block once it has used that many tokens, so
        the spoken answer always keeps the rest of the generation budget.
        """
        import torch

        if cancelled.is_set():
            return None
        with torch.inference_mode():
            if not 0 < max_new_tokens <= self.signature.context_limit - packed.input_ids.shape[1]:
                raise ValueError("Qwen4 generation budget exceeds the remaining native context")
            stop = self.model.generation_config.eos_token_id
            stop_ids = {stop} if isinstance(stop, int) else set(stop or ())
            if not stop_ids:
                raise ValueError("Qwen4 generation requires pinned stop tokens")
            block_ends = self._native_block_ends if self.defer_eos_in_native_blocks else {}
            if block_ends and stop_ids & (block_ends.keys() | block_ends.values()):
                raise ValueError("Qwen4 stop tokens overlap its native block delimiters")
            close_id = block_ends.get(self.think_start_id) if self.think else None
            tokens = [self.think_start_id] if self.think else []
            seeded = len(tokens)
            reason_start = 0 if self.think else None
            reason_close = None
            reasoning_end = None
            first_token_ns = None
            reasoning_closed_ns = None
            if trace_decode is not None:
                ends = self.tokenizer.tokenize_segment("</think>", allow_special=True)
                reason_close = ends[0] if len(ends) == 1 and ends[0] != self.think_start_id else None
                prefill_started_ns = monotonic_ns()

            def finish(stop_reason):
                if trace_decode is None:
                    return
                trace_decode({
                    "prefill_started_ns": prefill_started_ns,
                    "first_token_ns": first_token_ns,
                    "reasoning_closed_ns": reasoning_closed_ns,
                    "decode_finished_ns": monotonic_ns(),
                    "prompt_tokens": packed.input_ids.shape[1],
                    "reused_prefix_tokens": reused_prefix_tokens,
                    "built_prefix_tokens": built_prefix_tokens,
                    "generated_tokens": len(tokens) - seeded,
                    "reasoning_tokens": (
                        (reasoning_end if reasoning_end is not None else len(tokens)) - reason_start - 1
                        if reason_start is not None and reason_close is not None else None
                    ),
                    "stop_reason": stop_reason,
                })

            logits, reused_prefix_tokens, built_prefix_tokens = (
                self._prefill_with_system_cache(packed, system_prefix_cache, retain_existing_prefix=retain_existing_prefix)
                if system_prefix_cache is not None else (self.prefill(packed), 0, 0)
            )
            decision_budget = _CONVERSATION_REASONING_BUDGET.get()
            sampling = self.sampling if decision_budget is None else None
            generator = sampling_generator(sampling, logits.logits.device)
            thinking = self.think
            thinking_budget = self.thinking_budget if decision_budget is None else decision_budget
            for step in range(max_new_tokens):
                if cancelled.is_set():
                    finish("cancelled")
                    return None
                scores = logits.logits[:, -1]
                if (thinking and thinking_budget is not None and self.think_end_id is not None
                        and len(tokens) - seeded >= thinking_budget):
                    token = torch.tensor([[self.think_end_id]], device=scores.device)
                else:
                    token = choose_token(scores, tokens[seeded:], sampling, generator)
                token_id = token.item()
                if token_id == self.think_end_id:
                    thinking = False
                if trace_decode is not None and first_token_ns is None:
                    first_token_ns = monotonic_ns()
                if token_id in stop_ids:
                    if close_id is None:
                        finish("eos")
                        return tokens, True
                    scores = scores.clone()
                    scores[:, list(stop_ids)] = -torch.inf
                    token = choose_token(scores, tokens[seeded:], sampling, generator)
                    token_id = token.item()
                    if token_id == self.think_end_id:
                        thinking = False
                    if not bool(torch.isfinite(scores[0, token_id])):
                        raise RuntimeError("Qwen4 has no finite continuation inside its native assistant block")
                if close_id is None:
                    close_id = block_ends.get(token_id)
                elif token_id == close_id:
                    close_id = None
                if trace_decode is not None and reasoning_end is None:
                    if step == 0 and reason_start is None and token_id == self.think_start_id:
                        reason_start = len(tokens)
                    elif reason_start is not None and token_id == reason_close:
                        reasoning_end = len(tokens)
                        reasoning_closed_ns = monotonic_ns()
                tokens.append(token_id)
                if observe is not None and observe(tokens):
                    observe = None
                if step + 1 < max_new_tokens:
                    options = {}
                    if packed.rope_delta is not None:
                        options["position_ids"] = packed.rope_delta + packed.input_ids.shape[1] + step
                    logits = self.model(input_ids=token, cache=logits.cache, use_cache=True, logits_to_keep=1, **options)
            finish("budget")
            return tokens, False

    def native_floor(self, media, *, previous_reply=""):
        """Use the resident Qwen4 acoustic trunk and a fresh, private turn-question cache."""
        import torch
        from training_suite.sophon_model_floor import LETTERS, probabilities, question

        text, order = question(previous_reply)
        reasoning = TURN_REASONING.set("off")
        try:
            with torch.inference_mode():
                # The floor query has no visual attachment. Avoid touching
                # the concurrent reply's current and retained visual state.
                packed = Qwen4AudioBackplane.pack(self, [{"role": "user", "content": text}], media, audio_index=0)
                logits = Qwen4AudioBackplane.prefill(self, packed).logits[0, -1].float()
                scores = {}
                for letter in LETTERS:
                    choices = [ids[0] for spelling in (letter, " " + letter, "\n" + letter)
                               if len(ids := self.tokenizer.tokenize_segment(spelling, allow_special=False)) == 1]
                    if not choices:
                        raise ValueError("Qwen4 lacks a native turn answer token")
                    scores[letter] = float(logits[choices].max())
                return probabilities(scores, order)
        finally:
            TURN_REASONING.reset(reasoning)

    def _conversation_assessment(self, messages, *, cancelled, media=None, deliberate=False, output_tokens=32):
        # The intent decision has a tiny text-only output space. Use the
        # resident backbone without consuming the main turn's reasoning budget.
        reasoning = TURN_REASONING.set("low" if deliberate else "off")
        budget = _CONVERSATION_REASONING_BUDGET.set(32 if deliberate else 0)
        try:
            turn = self.complete_turn(messages, media=media, audio_index=len(messages) - 1 if media is not None else None,
                                      max_new_tokens=output_tokens + (32 if deliberate else 0), cancelled=cancelled)
        finally:
            _CONVERSATION_REASONING_BUDGET.reset(budget)
            TURN_REASONING.reset(reasoning)
        if turn is None or turn.calls:
            return None
        return turn.text.strip()

    def classify_conversation(self, messages, choices, *, cancelled, media=None, deliberate=False):
        text = self._conversation_assessment(messages, cancelled=cancelled, media=media, deliberate=deliberate,
                                              output_tokens=64 if "task" in choices else 32)
        if text is None:
            return None
        # Some checkpoints express the same native intent as a JSON object,
        # even when the requested response is a single decision word.
        candidate = text.strip()
        if candidate.startswith("```") and candidate.endswith("```"):
            candidate = candidate.partition("\n")[2][:-3].strip()
        if candidate.startswith("{"):
            try:
                data = json.loads(candidate)
            except ValueError:
                data = None
            if isinstance(data, dict) and isinstance(data.get("decision"), str):
                decision = data["decision"].strip().casefold()
                if decision == "task" and "task" in choices:
                    words = data.get("acknowledgment", "")
                    return "task", words if isinstance(words, str) else ""
                return decision if decision in choices else None
        if "task" in choices:
            category, _, speech = text.partition("|")
            if category.strip().casefold() == "task":
                return "task", speech.strip()
        category, separator, _ = text.partition(":")
        if separator and category.strip().casefold() in choices:
            decision = category.strip().casefold()
            return ("task", "") if decision == "task" else decision
        decision = text.casefold()
        return decision if decision in choices else None

    def task_acknowledgment(self, messages, *, cancelled):
        return self._conversation_assessment(messages, cancelled=cancelled, output_tokens=48)

    def review_public_speech(self, messages, *, cancelled, max_new_tokens):
        text = self._conversation_assessment(messages, cancelled=cancelled, output_tokens=max_new_tokens)
        if text is None:
            return None
        candidate = text.strip()
        if candidate.startswith("```") and candidate.endswith("```"):
            candidate = candidate.partition("\n")[2][:-3].strip()
        if candidate.startswith("{"):
            try:
                data = json.loads(candidate)
            except ValueError:
                return None
            if isinstance(data, dict):
                return data.get("act")
        return candidate

    def review_speech_sentences(self, messages, *, cancelled, max_new_tokens):
        text = self._conversation_assessment(messages, cancelled=cancelled, output_tokens=max_new_tokens)
        if text is None:
            return None
        candidate = text.strip()
        if candidate.startswith("```") and candidate.endswith("```"):
            candidate = candidate.partition("\n")[2][:-3].strip()
        try:
            data = json.loads(candidate)
        except ValueError:
            return None
        return data.get("roles") if isinstance(data, dict) else None

    def rephrase_public_speech(self, messages, *, cancelled, max_new_tokens):
        text = self._conversation_assessment(messages, cancelled=cancelled, output_tokens=max_new_tokens)
        if text is None:
            return None
        try:
            data = json.loads(text.strip())
        except ValueError:
            return None
        return data.get("reply") if isinstance(data, dict) else None

    def classify_conversation_audio(self, messages, choices, *, media, cancelled, deliberate=False):
        system, *history = messages
        prompt = [{**system, "content": system["content"] + (
            " Listen to the attached original audio to resolve recognition uncertainty or who is addressed. "
            "Return the decision word without transcribing the speech."
        )}, *history]
        return self.classify_conversation(prompt, choices, media=media, cancelled=cancelled, deliberate=deliberate)

    def classify_address_evidence(self, messages, *, media, cancelled):
        # A missing name or question is not evidence of background speech.
        # Check affirmative addressee evidence before suppressing an isolated
        # conversational statement, using the original audio again.
        from sophon_harness.conversation_recovery import grounded_addressee_evidence

        _, user = messages
        data = json.loads(user["content"])
        prompt = [{"role": "system", "content": (
            "Find positive evidence of a different addressee in the latest utterance. Use the original audio, "
            "recognized words and conversation history. An ordinary statement or request may be addressed to "
            "Phosphor without its name. Do not treat the absence of a question, a wake word, or a change of topic "
            "as proof of another addressee. Return OTHER_ADDRESS followed by | and a short verbatim quote from "
            "latest_room_speech that explicitly addresses another person. Return SIDE_EXCHANGE followed by | "
            "and a verbatim quote only if recent_unaddressed_room_speech establishes an ongoing separate exchange "
            "and the current quote continues it. Otherwise return AMBIGUOUS."
        )}, user]
        text = self._conversation_assessment(prompt, media=media, cancelled=cancelled, deliberate=True, output_tokens=48)
        if text is None:
            return None
        category, _, quote = text.partition("|")
        grounded = grounded_addressee_evidence(category.strip().casefold(), quote, data["latest_room_speech"],
                                               room_context=bool(data["recent_unaddressed_room_speech"]))
        return "elsewhere" if grounded else "ambiguous"

    def direct_acoustic_prompt(self, history, tools, audio_index):
        from sophon_harness.conversation_recovery import (
            CONTROL_GUIDANCE, CONTROL_TOOL, control_present,
        )
        from training_suite.sophon_runtime import _with_system_notice
        if getattr(self, "native_duplex", False) and isinstance(history[audio_index]["content"], str):
            from training_suite.sophon_speculative_response import (
                LIVE_AUDIO_INSTRUCTION, LIVE_SPEAKER_GUIDANCE, NATIVE_ACOUSTIC_LIVE_PROMPT,
            )

            prompt = list(history)
            # Preserve the session's selected personality and delivery
            # instructions, including the private device context.
            prompt[0] = {**prompt[0], "content": "\n\n".join(
                (NATIVE_ACOUSTIC_LIVE_PROMPT, history[0]["content"], LIVE_SPEAKER_GUIDANCE,
                 LIVE_AUDIO_INSTRUCTION))}
            index = audio_index
        else:
            prompt, index = _with_system_notice(history, audio_index, CONTROL_GUIDANCE)
        definitions = list(tools)
        if not control_present(definitions):
            definitions.append(CONTROL_TOOL)
        return prompt, definitions, index

    @property
    def live_public_delivery_review(self):
        return self.native_duplex

    @property
    def deferred_reference_review(self):
        return self.native_duplex

    def review_live_delivery(self, messages, *, media, heard, cancelled):
        return self._conversation_assessment(messages, cancelled=cancelled,
                                             media=None if heard else media, output_tokens=12)

    def review_live_address(self, messages, *, media, heard, cancelled):
        return self._conversation_assessment(messages, cancelled=cancelled,
                                             media=None if heard else media, output_tokens=10)

    def extract_live_repetition(self, messages, *, cancelled):
        return self._conversation_assessment(messages, cancelled=cancelled, output_tokens=96)

    @contextmanager
    def fast_live_reply(self):
        fast = getattr(self, "native_duplex", False) and TURN_REASONING.get() is None
        token = TURN_REASONING.set("off") if fast else None
        try:
            yield
        finally:
            if token is not None:
                TURN_REASONING.reset(token)

    def complete_direct_acoustic_turn(self, history, media, tools, audio_index, max_new_tokens, cancelled, *,
                                      on_speech_prefix=None, on_speech_approved=None, trace_decode=None,
                                      system_prefix_cache=None, defer_reference_review=False):
        """Prepare a model-owned native acoustic reply or action under the commit fence."""
        from sophon_harness.conversation_recovery import (
            copied_caller_reply, prefixed_caller_reply, repeated_reply_span, resolve_disposition,
        )
        from training_suite.models.native_turn import validate_visible_turn

        prompt, definitions, index = self.direct_acoustic_prompt(history, tools, audio_index)
        published = ""

        def prepare(text):
            nonlocal published
            on_speech_prefix(text)
            published = text

        # The initial acoustic reply uses the trained speech template. Tool
        # continuations retain the selected reasoning profile and receipts.
        with self.fast_live_reply():
            turn = self.complete_turn(prompt, media=media, tools=definitions, audio_index=index,
                                      max_new_tokens=max_new_tokens, cancelled=cancelled,
                                      on_speech_prefix=prepare if on_speech_prefix is not None else None,
                                      trace_decode=trace_decode, system_prefix_cache=system_prefix_cache,
                                      refresh_conversation_prefix=True)
        if turn is None or cancelled.is_set():
            return None
        turn = resolve_disposition(validate_visible_turn(turn))
        if turn.disposition == "intentional_repeat":
            # The conversational path confirms the request to repeat
            # independently of the reply decoder's selected disposition.
            return None
        if turn.disposition == "ignored":
            return turn
        caller = getattr(media, "transcript_evidence", None) or getattr(media, "user_text", None)
        reference = getattr(media, "transcript_future", None)
        if not caller and reference is not None:
            if defer_reference_review and not reference.done():
                # The runtime owns the final recognition and delivery fences.
                # Keep the completed private draft available to that review.
                return turn
            # Audio encoding, decoding and private speech can overlap the
            # recognizer. Give its evidence a bounded chance to catch up
            # before the direct path releases public speech or a tool call.
            try:
                caller = reference.result(timeout=1.5)
            except (CancelledError, FutureTimeout):
                return None
            if cancelled.is_set() or not caller:
                return None
            media.transcript_evidence = caller
            media.user_text = caller
        if turn.calls:
            return turn
        if not turn.text or (
                copied_caller_reply(turn.text, caller) or prefixed_caller_reply(turn.text, caller)
                or repeated_reply_span(turn.text)):
            return None
        if on_speech_approved is not None and published and (turn.text == published or (
                turn.text.startswith(published) and turn.text[len(published):len(published) + 1].isspace())):
            on_speech_approved()
        return turn

    def complete_turn(
        self, messages, *, media=None, tools=None, audio_index=None, max_new_tokens: int, cancelled: Event,
        on_speech_prefix=None, trace_decode=None, system_prefix_cache=None, refresh_conversation_prefix=False,
    ) -> NativeAssistantTurn | None:
        import torch

        if cancelled.is_set():
            return None
        if trace_decode is not None:
            pack_started_ns = monotonic_ns()
        pack_options = {"cache_system_prefix": True} if system_prefix_cache is not None else {}
        with torch.inference_mode():
            packed = self.pack(messages, media, tools=tools, audio_index=audio_index, **pack_options)

        def trace(timing):
            trace_decode({"pack_started_ns": pack_started_ns, **timing})

        published = ""

        def observe(tokens):
            nonlocal published
            incremental = getattr(self, "incremental_acoustic_speech", False)
            if sentence := self._speakable_sentence(tokens):
                if not published or (sentence.startswith(published) and sentence[len(published):len(published) + 1].isspace()):
                    on_speech_prefix(sentence)
                    published = sentence
                return not incremental
            return False

        options = {"observe": observe} if on_speech_prefix is not None else {}
        if trace_decode is not None:
            options["trace_decode"] = trace
        if system_prefix_cache is not None:
            options["system_prefix_cache"] = system_prefix_cache
            if self.stable_native_prefix and not refresh_conversation_prefix:
                options["retain_existing_prefix"] = True
        generation = self.generate_token_ids(packed, max_new_tokens=max_new_tokens, cancelled=cancelled, **options)
        if generation is None or cancelled.is_set():
            return None
        tokens, finished = generation
        from training_suite import live_transcript

        try:
            raw = self.tokenizer.decode(list(tokens), skip_special_tokens=False)
        except Exception as exc:
            raw = f"[decode failed: {exc}]"
        live_transcript.record("model_output", raw=raw, tokens=len(tokens), finished=bool(finished),
                               max_new_tokens=max_new_tokens, thinking_budget=self.thinking_budget,
                               sampling=self.sampling if _CONVERSATION_REASONING_BUDGET.get() is None else None,
                               history_messages=len(messages),
                               history_tail=live_transcript.history_tail(messages))
        live_transcript.training_round(messages, tools=tools, audio_index=audio_index, raw=raw, finished=bool(finished))
        if not finished:
            raise RuntimeError("Qwen4 exhausted the token budget before finishing the turn")
        try:
            decoded = self.parse_assistant_ids(tokens, _AssistantCodecTokenizer(self.tokenizer))
            calls = tuple(_tool_call(call, "arguments") for call in decoded["tool_calls"])
        except ValueError as exc:
            raise NativeAssistantFormatError("native assistant reply did not match its response format") from exc
        return NativeAssistantTurn((decoded["content"] or "").strip(), calls)

    def _speakable_sentence(self, tokens):
        """Use the original assistant codec before considering any public prefix."""
        from training_suite.sophon_speech import speakable_sentence

        try:
            decoded = self.parse_assistant_ids(tokens, self.tokenizer)
        except ValueError:
            # An incomplete native thinking or tool block has no validated text.
            return None
        if decoded["tool_calls"]:
            return None
        return speakable_sentence(decoded["content"] or "")


_SAMPLING_KEYS = {"temperature", "top_p", "top_k", "repetition_penalty", "seed"}


def validate_sampling(sampling: dict | None) -> dict | None:
    """Check optional live decoding settings; None keeps exact greedy decoding."""
    if sampling is None:
        return None
    if not isinstance(sampling, dict) or not sampling.keys() <= _SAMPLING_KEYS:
        raise ValueError(f"Qwen4 sampling accepts only {sorted(_SAMPLING_KEYS)}")
    temperature = sampling.get("temperature", 1.0)
    top_p = sampling.get("top_p", 1.0)
    top_k = sampling.get("top_k", 0)
    penalty = sampling.get("repetition_penalty", 1.0)
    seed = sampling.get("seed")
    if (not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2
            or not isinstance(top_p, (int, float)) or not 0 < top_p <= 1
            or type(top_k) is not int or top_k < 0
            or not isinstance(penalty, (int, float)) or not 1 <= penalty <= 2
            or (seed is not None and type(seed) is not int)):
        raise ValueError("Qwen4 sampling needs temperature 0-2, top_p in (0, 1], top_k >= 0, "
                         "repetition_penalty 1-2 and an optional integer seed")
    return dict(sampling)


def sampling_generator(sampling: dict | None, device):
    import torch

    if not sampling or sampling.get("temperature", 1.0) == 0:
        return None
    generator = torch.Generator(device=device)
    if sampling.get("seed") is None:
        generator.seed()
    else:
        generator.manual_seed(sampling["seed"])
    return generator


def choose_token(scores, generated: list[int], sampling: dict | None, generator):
    """Pick the next token greedily, or by penalized top-k/top-p sampling."""
    import torch

    if not sampling:
        return scores.argmax(-1, keepdim=True)
    scores = scores.float().clone()
    penalty = sampling.get("repetition_penalty", 1.0)
    if penalty != 1.0 and generated:
        ids = torch.tensor(sorted(set(generated)), device=scores.device)
        values = scores[:, ids]
        scores[:, ids] = torch.where(values > 0, values / penalty, values * penalty)
    temperature = sampling.get("temperature", 1.0)
    if temperature == 0:
        return scores.argmax(-1, keepdim=True)
    scores = scores / temperature
    top_k = sampling.get("top_k", 0)
    if 0 < top_k < scores.shape[-1]:
        kth = torch.topk(scores, top_k, dim=-1).values[..., -1:]
        scores = scores.masked_fill(scores < kth, -torch.inf)
    top_p = sampling.get("top_p", 1.0)
    if top_p < 1.0:
        ordered, order = torch.sort(scores, descending=True, dim=-1)
        cumulative = torch.softmax(ordered, dim=-1).cumsum(-1)
        drop = cumulative - torch.softmax(ordered, dim=-1) > top_p
        scores = scores.scatter(-1, order, ordered.masked_fill(drop, -torch.inf))
    probabilities = torch.softmax(scores, dim=-1)
    return torch.multinomial(probabilities, 1, generator=generator)
