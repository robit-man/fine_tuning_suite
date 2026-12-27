"""Direct acoustic replies from the same DuplexJev model that decides the floor."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from time import monotonic

import torch
from torch import nn

from training_suite.models.native_turn import decode_native_turn
from training_suite.sophon_affect import AFFECT_GUIDANCE
from training_suite.sophon_original_turn import acoustic_features
from training_suite.sophon_speech import speakable_prefix, validate_speech_text


INSTRUCTIONS = (
    "You are Phosphor. You hear the caller directly and your words are spoken aloud. "
    "Give a short natural answer to conversation, explanations or requests to read aloud. "
    "For work needing a tool, a live lookup or verification, briefly say what you will do "
    "and delegate the original audio to the device assistant. It hears the caller directly. "
    "Use delegate for requests depending on external facts or actions. Report results only after receiving evidence. "
    "Use conversation_disposition for silence, unrelated talk or speech addressed to someone else. "
    "Follow requested wording and delivery exactly. " + AFFECT_GUIDANCE
)
TOOLS = [
    {"type": "function", "function": {
        "name": "delegate", "description": "Ask the device assistant to carry out the caller's request.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "conversation_disposition", "description": "Stay silent when the caller is not addressing you.",
        "parameters": {"type": "object", "properties": {"action": {"const": "ignore"}},
                       "required": ["action"], "additionalProperties": False}}},
]
_RESPONSE = ContextVar("sophon_first_response", default=False)
RANK = 8


@dataclass(frozen=True)
class FirstResponse:
    speech: str
    delegated: bool = False
    ignored: bool = False

    @property
    def decision(self):
        if self.ignored:
            return "elsewhere"
        return "task" if self.delegated else "reply"


def parse_response(raw):
    turn = decode_native_turn("qwen3", raw)
    if turn.text:
        validate_speech_text(turn.text)
    if not turn.calls and turn.text:
        return FirstResponse(turn.text)
    if len(turn.calls) != 1:
        raise ValueError("expected one conversational decision")
    call = turn.calls[0]
    if call.name == "conversation_disposition" and call.arguments == {"action": "ignore"} and not turn.text:
        return FirstResponse("", ignored=True)
    if call.name == "delegate" and not call.arguments:
        return FirstResponse(turn.text, delegated=True)
    raise ValueError("invalid first response")


def response_prompt(tokenizer, count, history=()):
    messages = [{"role": "system", "content": INSTRUCTIONS}]
    for row in history[-4:]:
        if row["role"] in ("user", "assistant") and isinstance(row.get("content"), str) and row["content"].strip():
            messages.append({"role": row["role"], "content": row["content"]})
    marker = tokenizer.convert_ids_to_tokens(151669)
    messages.append({"role": "user", "content": marker * count})
    return tokenizer.apply_chat_template(messages, tools=TOOLS, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


class ResponseProjection(nn.Module):
    """The turn question always takes the original, unmodified projection."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, RANK, bias=False, device=base.weight.device)
        self.up = nn.Linear(RANK, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        result = self.base(x)
        if _RESPONSE.get():
            delta = self.up(self.down(x.to(self.down.weight.dtype)))
            result = result + (delta * 2).to(result.dtype)
        return result


def attach_adapter(model, path=None):
    model.requires_grad_(False)
    weights = {}
    for index, layer in enumerate(model.language_model.model.layers[-12:]):
        for name in ("q_proj", "v_proj"):
            projection = ResponseProjection(getattr(layer.self_attn, name))
            setattr(layer.self_attn, name, projection)
            for key, weight in projection.named_parameters():
                if weight.requires_grad:
                    weights[f"{index}.{name}.{key}"] = weight
    if path is not None:
        from safetensors.torch import load_file

        values = load_file(str(path))
        if values.keys() != weights.keys() or any(value.shape != weights[key].shape or not value.isfinite().all()
                                                    for key, value in values.items()):
            raise ValueError("incompatible first response adapter")
        with torch.no_grad():
            for key, weight in weights.items():
                weight.copy_(values[key])
                weight.requires_grad_(False)
    return weights


class FirstResponder:
    """Generate from the original audio, with a private speech prefix and a fresh KV cache per turn."""

    def __init__(self, policy, adapter=None):
        self.model, self.processor = policy.model, policy.processor
        self.tokenizer = self.processor.tokenizer
        self.device = self.model.get_input_embeddings().weight.device
        self.adapted = adapter is not None
        if adapter is not None:
            attach_adapter(self.model, adapter)

    def encode(self, pcm, history=()):
        features, _ = acoustic_features(self.model, self.processor, pcm)
        count = int(features["audio_token_len"].sum())
        prompt = response_prompt(self.tokenizer, count, history)
        ids = self.tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt").to(self.device)
        if int((ids == self.model.config.audio_token_index).sum()) != count:
            raise ValueError("native response prompt lost audio positions")
        return ids, {key: value.to(self.device) for key, value in features.items()}

    @torch.inference_mode()
    def generate(self, pcm, cancelled, *, history=(), on_prefix=None, trace=None, maximum=120):
        started = monotonic()
        if cancelled.is_set():
            return None
        if trace:
            trace(event="first_response_started", phase="start", adapted=self.adapted)
        state = _RESPONSE.set(self.adapted)
        try:
            ids, features = self.encode(pcm, history)
            if cancelled.is_set():
                return None
            output = self.model(input_ids=ids, use_cache=True, logits_to_keep=1, **features)
            tokens = []
            prefix = None
            for index in range(maximum):
                if cancelled.is_set():
                    return None
                token = int(output.logits[0, -1].argmax())
                if index == 0 and trace:
                    trace(event="first_response_token", elapsed_s=monotonic() - started)
                if token == self.tokenizer.eos_token_id:
                    break
                tokens.append(token)
                if on_prefix is not None and not prefix:
                    text = self.tokenizer.decode(tokens, clean_up_tokenization_spaces=False)
                    if "<" not in text:
                        try:
                            prefix = speakable_prefix(text)
                        except ValueError:
                            # A partial delivery control is not yet speakable.
                            prefix = None
                        if prefix:
                            on_prefix(prefix)
                output = self.model.language_model(input_ids=output.logits.new_tensor([[token]], dtype=torch.long),
                                                   past_key_values=output.past_key_values, use_cache=True,
                                                   logits_to_keep=1)
            else:
                raise ValueError("first response exceeded the token budget")
            raw = self.tokenizer.decode(tokens, clean_up_tokenization_spaces=False)
            return parse_response(raw)
        finally:
            _RESPONSE.reset(state)
            if trace:
                trace(event="first_response_finished", phase="end", elapsed_s=monotonic() - started,
                      cancelled=cancelled.is_set())
