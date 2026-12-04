"""Pack original Inkling vision inputs alongside a projected acoustic span."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PIL import Image

from training_suite.training.omni_encoder_bridge import BridgeOutput, pack_language_sections


@dataclass(frozen=True)
class PackedInklingMedia:
    inputs_embeds: Any
    attention_mask: Any
    vision_kwargs: dict


def pack_inkling_media(backplane, messages, media: BridgeOutput | None, *, tools=None, audio_index=None):
    """Keep the native image placeholder sequence and insert audio at its trained delimiter."""
    import torch

    config = backplane.model.config
    if config.model_type != "inkling2_loop" or not hasattr(backplane.model, "get_image_features"):
        raise ValueError("images require Inkling's original conditional generation model")
    marker = "<|unused_200053|>"
    content_type = "<|content_text|>"
    roles = [dict(message) for message in messages]
    images = 0
    for message in roles:
        content = message.get("content")
        if isinstance(content, str):
            if marker in content:
                raise ValueError("message contains the reserved audio marker")
            continue
        if not isinstance(content, list):
            raise ValueError("image messages require typed text and image content")
        for part in content:
            if not isinstance(part, dict):
                raise ValueError("native image parts require typed content objects")
            if part.get("type") == "image" and isinstance(part.get("image"), Image.Image):
                images += 1
            elif part.get("type") != "text" or not isinstance(part.get("text"), str) or marker in part["text"]:
                raise ValueError("native image parts must supply a decoded in-memory image or text")
    if not images:
        raise ValueError("native vision packing requires an image")
    if media is not None:
        index = len(roles) - 1 if audio_index is None else audio_index
        if not 0 <= index < len(roles) or roles[index].get("role") != "user":
            raise ValueError("a projected audio span requires a user message")
        existing = roles[index]["content"]
        parts = [{"type": "text", "text": existing}] if isinstance(existing, str) else existing
        roles[index]["content"] = [{"type": "text", "text": marker}, *parts]
    elif audio_index is not None:
        raise ValueError("an audio position requires a projected span")
    processed = backplane.processor.apply_chat_template(
        roles, tools=tools, tokenize=True, return_dict=True, return_tensors="pt",
        add_generation_prompt=True, reasoning_effort="none",
    )
    table = backplane.model.get_input_embeddings()
    device = table.weight.device
    ids = processed["input_ids"].to(device)
    mask = processed["attention_mask"].to(device)
    grid = processed["image_grid_thw"].to(device)
    pixels = processed["pixel_values"].to(device=device)
    if grid.shape[0] != images or int((ids == config.image_token_id).sum()) != int(grid.prod(-1).sum()):
        raise ValueError("native image placeholder count differs from the processor's image grid")
    if media is None:
        features, attention = table(ids), mask
    else:
        marker_id = backplane.tokenizer.convert_tokens_to_ids(marker)
        slot = (ids[0] == marker_id).nonzero().flatten()
        if slot.numel() != 1 or int(slot[0]) <= 0:
            raise ValueError("vision processor did not preserve a single audio marker")
        index = int(slot[0])
        if int(ids[0, index - 1]) != backplane.tokenizer.convert_tokens_to_ids(content_type):
            raise ValueError("audio marker is outside its native user content block")
        keep = torch.arange(ids.shape[1], device=device) != index - 1
        ids, mask = ids[:, keep], mask[:, keep]
        packed = pack_language_sections(
            prefix_embeddings=table(ids[:, :index]), prefix_attention_mask=mask[:, :index],
            media=BridgeOutput(media.embeddings.to(device=device, dtype=table.weight.dtype), media.attention_mask.to(device)),
            suffix_embeddings=table(ids[:, index:]), suffix_attention_mask=mask[:, index:],
        )
        features, attention = packed.inputs_embeds, packed.attention_mask
    if features.shape[1] > backplane.signature.context_limit:
        raise ValueError("packed native media turn exceeds the backbone context")
    return PackedInklingMedia(features, attention, {"pixel_values": pixels, "image_grid_thw": grid})
