"""Native language model input for a projected audio span.

The backend retains its own tokenizer, decoder, cache and recurrence. The caller
owns acoustic encoding and must provide a width-matched trained connector when
evaluating capability.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from training_suite.training.omni_encoder_bridge import (
    BridgeOutput,
    PackedLanguageInputs,
    pack_language_sections,
)

_AUDIO_ANCHOR = "\ufdd0"
_INKLING_AUDIO_MARKER = "<|unused_200053|>"


@dataclass(frozen=True)
class BackplaneSignature:
    architecture: str
    hidden_width: int
    context_limit: int
    recurrence: str


def load_cuda_backplane(model_path: str | Path) -> tuple[NativeAudioBackplane, str]:
    """Load the supported native language trunks on a single scoped CUDA device."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.device_count() != 1:
        raise RuntimeError("the native backplane requires one scoped CUDA device")
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if config.model_type not in {"qwen3", "inkling2_loop_text", "inkling2_loop"}:
        raise ValueError(f"unsupported native language checkpoint {config.model_type}")
    if config.model_type == "inkling2_loop":
        from transformers import AutoModelForImageTextToText, AutoProcessor

        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        model, report = AutoModelForImageTextToText.from_pretrained(
            model_path, local_files_only=True, device_map={"": "cuda:0"}, config=config,
            dtype=torch.bfloat16, attn_implementation="eager", output_loading_info=True,
        )
        if errors := {key: value for key, value in report.items() if value}:
            raise RuntimeError(f"native Inkling conditional checkpoint has strict load errors: {errors}")
        if any(parameter.device.type != "cuda" for parameter in model.parameters()):
            raise RuntimeError("native Inkling vision and language weights did not load entirely on CUDA")
        return NativeAudioBackplane(model.eval(), processor.tokenizer, processor=processor), "eager"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    attention = "eager" if config.model_type == "inkling2_loop_text" else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, device_map={"": "cuda:0"}, config=config,
        dtype=torch.bfloat16, attn_implementation=attention,
    ).eval()
    if any(parameter.device.type != "cuda" for parameter in model.parameters()):
        raise RuntimeError("native model did not load entirely on CUDA")
    return NativeAudioBackplane(model, tokenizer), attention


class NativeAudioBackplane:
    """Pack and execute a native audio turn using a loaded supported trunk."""

    def __init__(self, model: Any, tokenizer: Any, *, processor: Any = None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.processor = processor
        config = getattr(model.config, "text_config", model.config)
        architecture = config.model_type
        if architecture == "qwen3":
            recurrence = "none"
        elif architecture == "inkling2_loop_text":
            recurrence = "model-owned"
            if tokenizer.convert_tokens_to_ids(_INKLING_AUDIO_MARKER) in {
                None, tokenizer.unk_token_id,
            }:
                raise ValueError("Inkling tokenizer lacks its native media delimiter")
        else:
            raise ValueError(f"unsupported native audio backplane {architecture}")
        limit = getattr(config, "max_position_embeddings", None)
        if limit is None:
            limit = getattr(model.config, "max_position_embeddings", None)
        if limit is None:
            limit = getattr(config, "model_max_length", None)
        if not isinstance(limit, int) or limit <= 0:
            raise ValueError("backbone does not declare a native context limit")
        self.signature = BackplaneSignature(architecture, int(config.hidden_size), limit, recurrence)
        table = model.get_input_embeddings()
        if table.weight.shape[-1] != self.signature.hidden_width:
            raise ValueError("native token embedding width disagrees with backbone configuration")

    def sections(
        self, messages: list[dict], *, tools: list[dict] | None = None,
        response: str | dict | None = None, audio_index: int | None = None,
    ) -> tuple[str, str]:
        """Render the exact native chat template around one projected audio span."""
        index = len(messages) - 1 if audio_index is None else audio_index
        if not 0 <= index < len(messages) or messages[index].get("role") != "user":
            raise ValueError("a native audio span must be attached to a user message")
        if not all(isinstance(m.get("content"), str) for m in messages):
            raise ValueError("native audio turns require text message content")
        if any(_AUDIO_ANCHOR in m["content"] for m in messages):
            raise ValueError("message contains the reserved audio sentinel")
        content = messages[index]["content"]
        if self.signature.architecture == "inkling2_loop_text":
            content = [
                {"type": "text", "text": _AUDIO_ANCHOR},
                {"type": "text", "text": content},
            ]
            options = {"reasoning_effort": "none"}
        else:
            content = _AUDIO_ANCHOR + "\n" + content
            options = {}
        template_messages = [*messages]
        template_messages[index] = {**messages[index], "content": content}
        if response is not None:
            if isinstance(response, str):
                if not response.strip() or _AUDIO_ANCHOR in response:
                    raise ValueError("invalid assistant response")
                response = {"role": "assistant", "content": response}
            elif (not isinstance(response, dict) or response.get("role") != "assistant" or not isinstance(response.get("content"), str)
                  or _AUDIO_ANCHOR in response["content"] or not response.get("tool_calls")):
                raise ValueError("structured target requires an assistant tool message")
            template_messages.append(response)
        rendered = self.tokenizer.apply_chat_template(
            template_messages, tools=tools, tokenize=False,
            add_generation_prompt=response is None, **options,
        )
        if rendered.count(_AUDIO_ANCHOR) != 1:
            raise ValueError("native template did not retain exactly one audio anchor")
        if self.signature.architecture == "inkling2_loop_text":
            placeholder = "<|message_user|><|content_text|>" + _AUDIO_ANCHOR
            if placeholder + "<|end_message|>" not in rendered:
                raise ValueError("Inkling did not render its native audio placeholder block")
            before, after = rendered.split(placeholder, maxsplit=1)
            return before + "<|message_user|>" + _INKLING_AUDIO_MARKER, after
        before, after = rendered.split(_AUDIO_ANCHOR, maxsplit=1)
        return before, after

    def pack(
        self, messages: list[dict], media: BridgeOutput | None = None, *,
        tools: list[dict] | None = None, response: str | dict | None = None,
        audio_index: int | None = None,
    ):
        """Pack native tokens and optionally place a projected audio span among them."""
        import torch

        table = self.model.get_input_embeddings()
        device = table.weight.device
        if media is not None and (
            media.embeddings.ndim != 3 or media.embeddings.shape[0] != 1
            or media.embeddings.shape[-1] != self.signature.hidden_width
            or media.attention_mask.shape != media.embeddings.shape[:2] or not bool(media.attention_mask.any())
        ):
            raise ValueError("audio span must have one valid row with the backbone's native width")
        if any(isinstance(message.get("content"), list) for message in messages):
            if self.processor is None or response is not None:
                raise ValueError("joint image input requires a native processor and an inference turn")
            from training_suite.models.inkling_media import pack_inkling_media

            return pack_inkling_media(self, messages, media, tools=tools, audio_index=audio_index)

        def tokenize(text: str):
            return self.tokenizer.encode(text, add_special_tokens=False, return_tensors="pt").to(device)

        if media is None:
            if response is not None or audio_index is not None:
                raise ValueError("audio supervision and audio placement require a projected span")
            options = {"reasoning_effort": "none"} if self.signature.recurrence == "model-owned" else {}
            rendered = self.tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=False, add_generation_prompt=True, **options,
            )
            ids = tokenize(rendered)
            if not 0 < ids.shape[1] <= self.signature.context_limit:
                raise ValueError("packed text turn is empty or exceeds the backbone context")
            return PackedLanguageInputs(table(ids), torch.ones_like(ids, dtype=torch.bool), None)

        prefix, suffix = self.sections(messages, tools=tools, audio_index=audio_index)
        prefix_ids, suffix_ids = tokenize(prefix), tokenize(suffix)
        suffix_labels = None
        if response is not None:
            full_prefix, full_suffix = self.sections(
                messages, tools=tools, response=response, audio_index=audio_index,
            )
            if prefix != full_prefix or not full_suffix.startswith(suffix):
                raise ValueError("native assistant response does not share the generation prefix")
            if isinstance(response, dict):
                complete_ids = tokenize(full_suffix)
                if not torch.equal(complete_ids[:, : suffix_ids.shape[1]], suffix_ids):
                    raise ValueError("native tool target changed the prompt token boundary")
                target = complete_ids[:, suffix_ids.shape[1]:]
            else:
                target = tokenize(full_suffix[len(suffix):])
            if not target.numel():
                raise ValueError("assistant response has no supervised tokens")
            suffix_labels = torch.cat((torch.full_like(suffix_ids, -100), target), dim=1)
            suffix_ids = torch.cat((suffix_ids, target), dim=1)

        packed = pack_language_sections(
            prefix_embeddings=table(prefix_ids),
            prefix_attention_mask=torch.ones_like(prefix_ids, dtype=torch.bool),
            media=BridgeOutput(
                media.embeddings.to(device=device, dtype=table.weight.dtype),
                media.attention_mask.to(device=device),
            ),
            suffix_embeddings=table(suffix_ids),
            suffix_attention_mask=torch.ones_like(suffix_ids, dtype=torch.bool),
            suffix_labels=suffix_labels,
        )
        if packed.inputs_embeds.shape[1] > self.signature.context_limit:
            raise ValueError("packed native audio turn exceeds the backbone context")
        return packed

    def prefill(self, packed):
        """Run a native forward pass. Returned caches remain owned by the trunk."""
        return self.model(
            inputs_embeds=packed.inputs_embeds, attention_mask=packed.attention_mask,
            use_cache=True, **getattr(packed, "vision_kwargs", {}),
        )

    def generate(self, packed, *, max_new_tokens: int, cancelled=None):
        """Generate using the backbone's native cache and decoding loop."""
        if not 0 < max_new_tokens <= self.signature.context_limit - packed.inputs_embeds.shape[1]:
            raise ValueError("generation budget would exceed the backbone context")
        options = dict(getattr(packed, "vision_kwargs", {}))
        if cancelled is not None:
            from transformers import StoppingCriteriaList

            options["stopping_criteria"] = StoppingCriteriaList([
                lambda _ids, _scores, **_kwargs: cancelled.is_set(),
            ])
        return self.model.generate(
            inputs_embeds=packed.inputs_embeds, attention_mask=packed.attention_mask,
            max_new_tokens=max_new_tokens, do_sample=False, **options,
        )
