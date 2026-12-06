"""Timestamped video tokens from the native Omni visual tower in Prism's Qwen4 trunk."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from types import MethodType, SimpleNamespace
from typing import Any

from training_suite.models.qwen4_audio_backplane import (
    Qwen4AudioBackplane, Qwen4AudioInput, expand_audio_tokens, past_audio_parts,
)


@dataclass(frozen=True)
class LayerwiseVideoRows:
    embeddings: Any
    residuals: tuple[Any, ...]


@dataclass(frozen=True)
class Qwen4LayerwiseVideoInput(Qwen4AudioInput):
    visual_positions: Any = field(kw_only=True)
    layer_residuals: tuple[Any, ...] = field(kw_only=True)


def _add_visual_rows(positions, rows, sequence_length, streams):
    def hook(_layer, _args, hidden):
        if hidden.shape != (1, sequence_length, rows.shape[-1] * streams):
            raise RuntimeError("Qwen4 visual prefill changed the native decoder stream shape")
        update = rows.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(0).repeat(1, 1, streams)
        return hidden.index_add(1, positions, update)

    return hook


@contextmanager
def video_layer_residuals(model, packed):
    """Attach projected Omni taps after blocks 0–2 for this prefill only."""
    if not isinstance(packed, Qwen4LayerwiseVideoInput):
        yield
        return
    layers = model.model.layers[:3]
    streams = model.config.hc_count
    with ExitStack() as stack:
        for layer, rows in zip(layers, packed.layer_residuals, strict=True):
            stack.enter_context(layer.register_forward_hook(_add_visual_rows(
                packed.visual_positions, rows, packed.input_ids.shape[1], streams,
            )))
        yield


def check_digest(path: Path, expected: str, *, artifact: str = "Prism video input") -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"pinned {artifact} SHA-256 changed: {path.name}")


def pinned_video_formatter(snapshot, processor_sha256, config):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    check_digest(snapshot / "processing_qwen4.py", processor_sha256)
    processor = get_class_from_dynamic_module(
        "processing_qwen4.Qwen4VLProcessor", str(snapshot), local_files_only=True,
    )
    settings = json.loads((snapshot / "video_preprocessor_config.json").read_text())
    native = SimpleNamespace(
        video_processor=SimpleNamespace(merge_size=config.spatial_merge_size,
                                        temporal_patch_size=config.temporal_patch_size,
                                        timestamp_anchor=settings.get("timestamp_anchor")),
        image_processor=SimpleNamespace(merge_size=config.spatial_merge_size),
        vision_start_token="<|vision_start|>", vision_end_token="<|vision_end|>",
        video_token="<|video_pad|>", image_token="<|image_pad|>",
    )
    native.replace_video_token = MethodType(processor.replace_video_token, native)
    native.replace_image_token = MethodType(processor.replace_image_token, native)
    native._calculate_timestamps = MethodType(processor._calculate_timestamps, native)
    return native


def _anchor(ids, needle):
    matches = [index for index in range(len(ids)) if ids[index:index + len(needle)] == needle]
    if len(matches) != 1:
        raise ValueError("native codec must emit one designated media placeholder")
    return matches[0]


def pack_video_rows(backplane, geometry, formatter, history, video, grid, fps, *, tools=None, audio=None,
                    frame_count=None, response=None, past_audio=()):
    return _pack_visual_rows(backplane, geometry, formatter, history, video, grid, "video", tools=tools,
                             audio=audio, response=response, fps=fps, frame_count=frame_count, past_audio=past_audio)


def pack_image_rows(backplane, geometry, formatter, history, image, grid, *, tools=None, audio=None, response=None,
                    past_audio=()):
    return _pack_visual_rows(backplane, geometry, formatter, history, image, grid, "image", tools=tools,
                             audio=audio, response=response, past_audio=past_audio)


def _pack_visual_rows(backplane, geometry, formatter, history, visual, grid, kind, *, tools, audio, response,
                      fps=None, frame_count=None, past_audio=()):
    import torch

    tokenizer = backplane.tokenizer
    table = backplane.model.get_input_embeddings()
    device = table.weight.device
    grid = grid.to(device)
    image = kind == "image"
    processor = formatter.image_processor if image else formatter.video_processor
    merge = processor.merge_size
    if grid.shape != (1, 3) or int(grid.min()) < 1:
        raise ValueError("a visual turn needs one positive grid")
    temporal, height, width = grid[0].tolist()
    if image and temporal != 1:
        raise ValueError("a current image needs one temporal patch")
    tiles = temporal * (height // merge) * (width // merge)
    layerwise = visual if not image and isinstance(visual, LayerwiseVideoRows) else None
    if layerwise is not None:
        visual = layerwise.embeddings
        if len(layerwise.residuals) != 3 or any(rows.shape != visual.shape for rows in layerwise.residuals):
            raise ValueError("each native visual tap needs the same video grid and Qwen4 width")
    if height % merge or width % merge or visual.shape != (tiles, backplane.signature.hidden_width):
        raise ValueError(f"{kind} features do not match the native Qwen4 grid")
    thinking = backplane.thinking_controls()
    prefix = backplane.encoder.render_tokens(history, tools, add_generation_prompt=True, **thinking)
    target_ids, target_labels = [], []
    if response is not None:
        if isinstance(response, str) and response.strip():
            response = {"role": "assistant", "content": response}
        if not isinstance(response, dict) or response.get("role") != "assistant":
            raise ValueError("native visual supervision requires one assistant response")
        full_ids, full_labels = backplane.encoder.render_tokens_and_labels(
            [*history, response], tools, **thinking,
        )
        if full_ids[:len(prefix)] != prefix or len(full_ids) != len(full_labels):
            raise ValueError("visual supervision changed the native generation prefix")
        target_ids, target_labels = full_ids[len(prefix):], full_labels[len(prefix):]
        if not any(label != -100 for label in target_labels):
            raise ValueError("native visual response has no trainable tokens")
    marker = tokenizer.tokenize_segment(f"<|vision_start|><|{kind}_pad|><|vision_end|>", allow_special=True)
    if len(marker) != 3:
        raise ValueError(f"checkpoint lacks the native {kind} delimiters")
    start = _anchor(prefix, marker)
    if image:
        native_text = formatter.replace_image_token({"image_grid_thw": grid}, 0)
        prefix[start + 1:start + 2] = tokenizer.tokenize_segment(native_text, allow_special=True)
    else:
        if not 0.1 <= fps <= 30:
            raise ValueError("a video turn needs a valid frame rate")
        patch = processor.temporal_patch_size
        if frame_count is None:
            frame_count = temporal * patch
        elif (frame_count + patch - 1) // patch != temporal:
            raise ValueError("the supplied frame count differs from the processed video grid")
        metadata = SimpleNamespace(fps=fps, frames_indices=list(range(frame_count)))
        native_text = formatter.replace_video_token({"video_grid_thw": grid, "video_metadata": [metadata]}, 0)
        prefix[start:start + len(marker)] = tokenizer.tokenize_segment(native_text, allow_special=True)
    spans = list(past_audio)
    if audio is not None:
        spans.append(audio)
    if spans:
        if any(span.ndim != 2 or not len(span) or span.shape[1] != backplane.signature.hidden_width for span in spans):
            raise ValueError("projected audio must contain native width rows")
        prefix, audio_positions = expand_audio_tokens(prefix, backplane.audio_token_id, spans)
    if not 0 < len(prefix) + len(target_ids) <= backplane.signature.context_limit:
        raise ValueError("Qwen4 multimodal turn exceeds the native context")
    ids = torch.tensor([prefix + target_ids], dtype=torch.long, device=device)
    labels = torch.tensor([[-100] * len(prefix) + target_labels], dtype=torch.long, device=device) if target_ids else None
    visual_mask = ids == marker[1]
    visual_positions = visual_mask[0].nonzero(as_tuple=True)[0]
    if visual_positions.numel() != tiles:
        raise RuntimeError(f"native {kind} marker expansion disagrees with the feature rows")
    modality = visual_mask.to(torch.int) * (1 if image else 2)
    position, delta = geometry.get_rope_index(ids, modality, **{f"{kind}_grid_thw": grid})
    # Activation checkpointing can make frozen token embeddings a gradient leaf.
    embeddings = table(ids).index_copy(1, visual_positions, visual.to(device, table.weight.dtype).unsqueeze(0))
    if spans:
        rows = torch.cat([span.to(device=device, dtype=table.weight.dtype) for span in spans]).unsqueeze(0)
        embeddings = embeddings.index_copy(1, ids.new_tensor(audio_positions), rows)
    if layerwise is not None:
        return Qwen4LayerwiseVideoInput(ids, embeddings, labels, position_ids=position, rope_delta=delta,
                                        visual_positions=visual_positions, layer_residuals=layerwise.residuals)
    return Qwen4AudioInput(ids, embeddings, labels, position_ids=position, rope_delta=delta)


class Qwen4VideoBackplane(Qwen4AudioBackplane):
    """Attach the current image or clip to an audio turn, including tool continuations."""

    accepts_current_video = True

    def __init__(self, *args, geometry, formatter, encode_video, encode_image=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.geometry = geometry
        self.formatter = formatter
        self.encode_video = encode_video
        self.encode_image = encode_image
        self.accepts_current_image = encode_image is not None
        self._current_visual = None
        self._visual_features = None
        self._generation_lock = RLock()

    def complete_turn(self, *args, **kwargs):
        with self._generation_lock:
            return super().complete_turn(*args, **kwargs)

    def observe_camera(self, image, question, *, cancelled):
        """Inspect a portal-captured still with the resident native vision tower."""
        from PIL import Image

        if not self.accepts_current_image:
            raise ValueError("the native profile has no original image processor")
        url = image["image_url"]["url"]
        prefix = "data:image/jpeg;base64,"
        if not url.startswith(prefix):
            raise ValueError("expected a local JPEG still")
        raw = base64.b64decode(url[len(prefix):], validate=True)
        with Image.open(io.BytesIO(raw), formats=["JPEG"]) as photo:
            photo.thumbnail((1_024, 1_024))
            pixels = photo.convert("RGB")
        prompt = "Describe the visible evidence in this still, in one or two factual sentences."
        if isinstance(question, str) and question.strip():
            prompt += f" The user asked: {question}"
        with self._generation_lock:
            try:
                answer = self.complete_turn([{"role": "user", "content": [
                    {"type": "text", "text": prompt}, {"type": "image", "image": pixels},
                ]}], max_new_tokens=256, cancelled=cancelled)
            finally:
                self._current_visual = self._visual_features = None
        if answer is None or answer.calls or not answer.text:
            raise ValueError("the resident backplane returned no visible evidence")
        return answer.text

    def prefill(self, packed):
        with video_layer_residuals(self.model, packed):
            return super().prefill(packed)

    def pack(self, messages, media=None, *, tools=None, audio_index=None, response=None, cache_system_prefix=False):
        import torch

        visuals = [(index, part) for index, message in enumerate(messages) if isinstance(message.get("content"), list)
                   for part in message["content"] if part.get("type") in ("image", "video")]
        if not visuals:
            self._current_visual, self._visual_features = None, None
            return super().pack(messages, media, tools=tools, audio_index=audio_index, response=response,
                                cache_system_prefix=cache_system_prefix)
        if len(visuals) != 1:
            raise ValueError("the multimodal route expects a single current image or clip")
        index, visual = visuals[0]
        kind = visual["type"]
        if kind == "image" and not self.accepts_current_image:
            raise ValueError("the profile has no pinned original image processor")
        # A visual-only turn keeps its attachment on the user message through tool reinjection.
        turn_index = audio_index
        if turn_index is None:
            turn_index = next((i for i in range(len(messages) - 1, -1, -1) if messages[i]["role"] == "user"), None)
        if index != turn_index or messages[index]["role"] != "user":
            raise ValueError(f"{kind} must belong to the current user turn")
        history, past_audio = past_audio_parts(messages)
        parts = [part if part is not visual else {"type": kind} for part in messages[index]["content"]]
        audio = None
        if media is not None:
            mask = media.attention_mask
            if (media.embeddings.ndim != 3 or media.embeddings.shape[0] != 1 or mask.dtype != torch.bool
                    or mask.shape != media.embeddings.shape[:2]):
                raise ValueError("invalid audio span for the visual turn")
            audio = media.embeddings[mask]
            parts.insert(0, {"type": "audio"})
        history[index] = {**messages[index], "content": parts}
        if self._current_visual is not visual:
            self._visual_features = (self.encode_image(visual["image"]) if kind == "image"
                                     else self.encode_video(visual["frames"]))
            self._current_visual = visual
        rows, grid = self._visual_features
        if kind == "image":
            return pack_image_rows(self, self.geometry, self.formatter, history, rows, grid,
                                   tools=tools, audio=audio, response=response, past_audio=past_audio)
        return pack_video_rows(self, self.geometry, self.formatter, history, rows, grid, visual["fps"],
                               tools=tools, audio=audio, frame_count=len(visual["frames"]), response=response,
                               past_audio=past_audio)


def video_frontend(settings, vision_config):
    from transformers import Qwen3VLVideoProcessor

    metadata = settings["processor"]
    check_digest(metadata / "video_preprocessor_config.json", settings["preprocessor_sha256"])
    processor = Qwen3VLVideoProcessor.from_pretrained(metadata, local_files_only=True)
    formatter = pinned_video_formatter(metadata, settings["processor_sha256"], vision_config)
    if (processor.merge_size != vision_config.spatial_merge_size
            or processor.temporal_patch_size != vision_config.temporal_patch_size):
        raise ValueError("video preprocessing is incompatible with the original Qwen4 geometry")
    return formatter, processor


def vision_feature_rows(output, deepstack_count=0):
    import torch

    pooled = output[0] if isinstance(output, tuple) else output.pooler_output
    if not deepstack_count:
        return pooled
    taps = getattr(output, "deepstack_features", None)
    if taps is None or len(taps) != deepstack_count or any(tap.shape != pooled.shape for tap in taps):
        raise ValueError("the pinned Omni video tower returned incomplete or misaligned deepstack rows")
    return torch.cat([pooled, *taps], dim=-1)


def bind_video_encoder(tower, processor, device, project=None, *, deepstack_count=0, frame_size=128):
    import numpy as np
    import torch

    @torch.inference_mode()
    def encode_video(frames):
        video = np.stack([np.asarray(frame.resize((frame_size, frame_size))) for frame in frames])
        values = processor(videos=[video], do_sample_frames=False, do_resize=False, return_tensors="pt")
        grid = values["video_grid_thw"].to(device)
        patches = values["pixel_values_videos"].to(device, torch.bfloat16)
        output = tower(patches, grid_thw=grid, **({"return_dict": True} if deepstack_count else {}))
        features = vision_feature_rows(output, deepstack_count)
        return (features if project is None else project(features)), grid

    return encode_video


def load_original_video(settings, composite, *, device):
    import torch

    formatter, processor = video_frontend(settings, composite.config.vision_config)
    tower = composite.model.visual.to(device=device, dtype=torch.bfloat16).eval()
    encode_video = bind_video_encoder(tower, processor, device, frame_size=settings.get("frame_size", 128))
    return formatter, encode_video, len(tower.state_dict())


def combine_video_encoders(original, donor, residuals):
    import torch

    @torch.inference_mode()
    def encode_video(frames):
        original_rows, grid = original(frames)
        features, donor_grid = donor(frames)
        if not torch.equal(grid, donor_grid) or original_rows.shape[0] != features.shape[0]:
            raise ValueError("original and Omni video rows disagree on clip geometry")
        return LayerwiseVideoRows(original_rows, residuals(features)), grid

    return encode_video


def load_combined_video(settings, composite, donor_root, donor_pins, *, device, model_root):
    from training_suite.models.qwen4_video_residuals import load_layerwise_projector

    formatter, original, original_count = load_original_video(settings, composite, device=device)
    _, tower, processor, donor_count = load_omni_video_encoder(
        settings, donor_root, donor_pins, composite.config.vision_config, device=device,
    )
    if video_deepstack_count(tower, settings) != 3:
        raise ValueError("combined video requires three native Omni taps")
    donor = bind_video_encoder(tower, processor, device, deepstack_count=3, frame_size=settings["frame_size"])
    residuals = load_layerwise_projector(settings, model_root, donor_pins, tap_width=tower.config.out_hidden_size,
                                        output_width=composite.config.text_config.hidden_size, device=device)
    return formatter, combine_video_encoders(original, donor, residuals), original_count + donor_count


def load_original_image(settings, composite, *, device):
    import torch
    from transformers import Qwen2VLImageProcessor

    snapshot = settings["processor"]
    check_digest(snapshot / "preprocessor_config.json", settings["image_preprocessor_sha256"], artifact="Qwen4 image processor")
    processor = Qwen2VLImageProcessor.from_pretrained(snapshot, local_files_only=True)
    config = composite.config.vision_config
    if (processor.merge_size != config.spatial_merge_size or processor.patch_size != config.patch_size
            or processor.temporal_patch_size != config.temporal_patch_size):
        raise ValueError("image preprocessing is incompatible with the original Qwen4 geometry")
    model = composite.model
    tower = model.visual.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)

    @torch.inference_mode()
    def encode_image(image):
        values = processor(images=[image], return_tensors="pt")
        grid = values["image_grid_thw"].to(device)
        result = model.get_image_features(values["pixel_values"].to(device), image_grid_thw=grid, return_dict=True)
        rows, = result.pooler_output
        return rows, grid

    return encode_image, len(tower.state_dict())


def load_omni_video_encoder(settings, donor_root, donor_pins, vision_config, *, device):
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeVisionEncoder

    from training_suite.models.native_omni_towers import load_bf16_tower

    index = donor_root / "model.safetensors.index.json"
    check_digest(index, donor_pins["index_sha256"])
    check_digest(donor_root / "config.json", donor_pins["config_sha256"])
    check_digest(donor_root / "preprocessor_config.json", donor_pins["preprocessor_sha256"])
    weights = json.loads(index.read_text())["weight_map"]
    shards = {shard for name, shard in weights.items() if name.startswith("thinker.visual.")}
    if not shards or set(settings["shards"]) != shards:
        raise ValueError("native Omni video pins must cover the exact vision shards")
    for shard, digest in settings["shards"].items():
        check_digest(donor_root / shard, digest)
    config = AutoConfig.from_pretrained(donor_root, local_files_only=True).thinker_config.vision_config
    config._attn_implementation = "eager"
    tower, count = load_bf16_tower(donor_root, weights, "thinker.visual.",
                                  Qwen3OmniMoeVisionEncoder(config).to(device, torch.bfloat16))
    formatter, processor = video_frontend(settings, vision_config)
    return formatter, tower, processor, count


def load_video_projection(settings, donor_root, donor_pins, vision_config, *, width, device, model_root):
    import torch
    from safetensors.torch import load_file

    formatter, tower, processor, count = load_omni_video_encoder(settings, donor_root, donor_pins, vision_config, device=device)
    path = settings["projector"]
    check_digest(path, settings["projector_sha256"])
    state = load_file(str(path), device=device)
    deepstack_count = video_deepstack_count(tower, settings)
    input_width = tower.config.out_hidden_size * (1 + deepstack_count)
    if (set(state) != {"weight", "bias"} or state["weight"].shape != (width, input_width)
            or state["bias"].shape != (width,)):
        raise ValueError("video projection dimensions do not match the native donor and Qwen4")
    weight, bias = state["weight"].float(), state["bias"].float()
    if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
        raise ValueError("video projection weights must be finite")

    layerwise = None
    if "layerwise_projector" in settings:
        from training_suite.models.qwen4_video_residuals import load_layerwise_projector

        if deepstack_count != 3:
            raise ValueError("layerwise video needs the three pinned Omni taps")
        layerwise = load_layerwise_projector(settings, model_root, donor_pins, tap_width=tower.config.out_hidden_size,
                                             output_width=width, device=device)

    def project(features):
        pooled = torch.nn.functional.linear(features.float(), weight, bias)
        return pooled if layerwise is None else LayerwiseVideoRows(pooled, layerwise(features))

    encode_video = bind_video_encoder(tower, processor, device, project, deepstack_count=deepstack_count,
                                      frame_size=settings.get("frame_size", 128))
    return formatter, encode_video, count


def video_deepstack_count(tower, settings):
    layout = settings.get("features", "pooler")
    if layout == "pooler":
        return 0
    if layout != "pooler_deepstack" or not tower.config.deepstack_visual_indexes:
        raise ValueError("Omni video features need a supported layout and pinned deepstack taps")
    return len(tower.config.deepstack_visual_indexes)
