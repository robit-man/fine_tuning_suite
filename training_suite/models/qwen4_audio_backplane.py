"""Feed projected acoustic frames into Qwen4 while retaining its native token n-grams."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event
from typing import Any

from training_suite.models.backplane import BackplaneSignature
from training_suite.models.native_turn import NativeAssistantTurn, _tool_call


@dataclass(frozen=True)
class Qwen4AudioInput:
    input_ids: Any
    inputs_embeds: Any | None = None
    labels: Any | None = None


class Qwen4AudioBackplane:
    """Use a loaded native Qwen4 text MoE and its checkpoint-supplied chat codec."""

    def __init__(self, model, tokenizer, encoder, parse_assistant_ids, *, think: bool = False):
        config = model.config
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
        self.parse_assistant_ids, self.think = parse_assistant_ids, think
        self.audio_token_id, self.think_start_id = marker[0], think_start[0]

    def pack(self, messages, media=None, *, tools=None, audio_index=None, response=None) -> Qwen4AudioInput:
        import torch

        if not all(isinstance(message.get("content"), str) for message in messages):
            raise ValueError("the Qwen4 native acoustic path requires text messages and one projected span")
        history = list(messages)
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
        elif audio_index is not None:
            raise ValueError("an audio index requires a projected span")

        token_ids = self.encoder.render_tokens(history, tools, add_generation_prompt=True, enable_thinking=self.think)
        labels = None
        if response is not None:
            if isinstance(response, str) and response.strip():
                response = {"role": "assistant", "content": response}
            if media is None or not isinstance(response, dict) or response.get("role") != "assistant":
                raise ValueError("Qwen4 acoustic supervision requires a projected span and one assistant message")
            complete_ids, complete_labels = self.encoder.render_tokens_and_labels(
                [*history, response], tools, enable_thinking=self.think,
            )
            if complete_ids[:len(token_ids)] != token_ids or len(complete_ids) != len(complete_labels):
                raise ValueError("Qwen4 assistant supervision changed the native generation prefix")
            target_labels = complete_labels[len(token_ids):]
            if not any(label != -100 for label in target_labels):
                raise ValueError("Qwen4 assistant supervision has no trainable tokens")
            labels = torch.tensor([[-100] * len(token_ids) + target_labels], device=device, dtype=torch.long)
            token_ids = complete_ids

        ids = torch.tensor([token_ids], device=device, dtype=torch.long)
        inputs_embeds = None
        if media is not None:
            locations = (ids[0] == self.audio_token_id).nonzero().flatten()
            if locations.numel() != 1:
                raise ValueError("Qwen4 renderer must emit one native acoustic placeholder")
            index = int(locations.item())
            span = embeddings[mask].unsqueeze(0).to(device=device, dtype=table.weight.dtype)
            ids = torch.cat((ids[:, :index], ids[:, index:index + 1].expand(1, span.shape[1]), ids[:, index + 1:]), dim=1)
            inputs_embeds = torch.cat((table(ids[:, :index]), span, table(ids[:, index + span.shape[1]:])), dim=1)
            if labels is not None:
                labels = torch.cat((labels[:, :index], labels.new_full((1, span.shape[1]), -100),
                                    labels[:, index + 1:]), dim=1)
        if not 0 < ids.shape[1] <= self.signature.context_limit:
            raise ValueError("Qwen4 input exceeds its native context")
        return Qwen4AudioInput(ids, inputs_embeds, labels)

    def prefill(self, packed: Qwen4AudioInput):
        """The native PLE layer sees real text IDs and audio pad IDs at projected positions."""
        options = {"input_ids": packed.input_ids} if packed.inputs_embeds is None else {
            "inputs_embeds": packed.inputs_embeds, "ple_input_ids": packed.input_ids,
        }
        return self.model(**options, use_cache=True, logits_to_keep=1)

    def supervised_loss(self, packed: Qwen4AudioInput):
        if packed.inputs_embeds is None or packed.labels is None:
            raise ValueError("Qwen4 supervised loss requires packed acoustic embeddings and assistant labels")
        return self.model(inputs_embeds=packed.inputs_embeds, ple_input_ids=packed.input_ids,
                          labels=packed.labels, use_cache=False).loss

    def generate_token_ids(self, packed: Qwen4AudioInput, *, max_new_tokens: int, cancelled: Event):
        """Return native greedy IDs and whether the model emitted a pinned stop token."""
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
            logits = self.prefill(packed)
            tokens = [self.think_start_id] if self.think else []
            for step in range(max_new_tokens):
                if cancelled.is_set():
                    return None
                token = logits.logits[:, -1].argmax(-1, keepdim=True)
                token_id = token.item()
                if token_id in stop_ids:
                    return tokens, True
                tokens.append(token_id)
                if step + 1 < max_new_tokens:
                    logits = self.model(input_ids=token, cache=logits.cache, use_cache=True, logits_to_keep=1)
            return tokens, False

    def complete_turn(
        self, messages, *, media=None, tools=None, audio_index=None, max_new_tokens: int, cancelled: Event,
    ) -> NativeAssistantTurn | None:
        import torch

        if cancelled.is_set():
            return None
        with torch.inference_mode():
            packed = self.pack(messages, media, tools=tools, audio_index=audio_index)
        generation = self.generate_token_ids(packed, max_new_tokens=max_new_tokens, cancelled=cancelled)
        if generation is None or cancelled.is_set():
            return None
        tokens, finished = generation
        if not finished:
            raise RuntimeError("Qwen4 exhausted the token budget before finishing the turn")
        decoded = self.parse_assistant_ids(tokens, self.tokenizer)
        calls = tuple(_tool_call(call, "arguments") for call in decoded["tool_calls"])
        return NativeAssistantTurn((decoded["content"] or "").strip(), calls)
