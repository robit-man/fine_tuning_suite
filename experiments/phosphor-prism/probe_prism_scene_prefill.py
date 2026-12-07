"""Verify frozen scene-recall inputs at Prism's native prefill boundary on one GPU."""

import argparse
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

from replay_prism_visual_history import digest, verified_audio, write_json
from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.models.qwen4_audio_backplane import verified_qwen4_codec
from training_suite.models.qwen4_video_backplane import (
    Qwen4VideoBackplane, load_combined_video, load_original_image, load_original_video,
)
from training_suite.sophon_acoustic_websocket import _control, _with_current_media
from training_suite.sophon_harness_session import PhosphorConversation
from training_suite.sophon_live_client import read_turn_media
from training_suite.sophon_native_server import configure_scoped_cuda, load_native_acoustic_embedder, read_profile


def tensor_digest(value):
    from hashlib import sha256
    import torch

    return sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def load_prefill(profile, weights):
    import torch
    from safetensors import safe_open
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeModel, Qwen4MoeVisionModel

    root = profile["model"]
    config = Qwen4MoeConfig.from_pretrained(root, local_files_only=True)
    config.vision_config._attn_implementation = profile["qwen4"].get("attention", "sdpa")
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.visual."
    sources = {}
    for name, shard in index.items():
        if name.startswith(prefix):
            sources.setdefault(shard, []).append(name)
    tensors = {}
    for shard, names in sources.items():
        with safe_open(root / shard, framework="pt", device="cpu") as file:
            tensors.update({name.removeprefix(prefix): file.get_tensor(name) for name in names})
    vision = Qwen4MoeVisionModel(config.vision_config)
    vision.load_state_dict(tensors, strict=True, assign=True)
    geometry = Qwen4MoeModel.__new__(Qwen4MoeModel)
    torch.nn.Module.__init__(geometry)
    geometry.config = config
    geometry.visual = vision
    composite = SimpleNamespace(model=geometry, config=config)
    settings = profile["prism_video"]
    video_source = settings["source"]
    if video_source == "qwen4_original":
        formatter, video, video_count = load_original_video(settings, composite, device="cuda:0")
    elif video_source == "qwen4_with_omni_residuals":
        formatter, video, video_count = load_combined_video(settings, composite, profile["donor_config"],
                                                           profile["donor_safetensors"], device="cuda:0", model_root=root)
    else:
        raise ValueError("scene prefill requires Qwen4 original visual rows")
    image, image_count = load_original_image(settings, composite, device="cuda:0")
    tokenizer, codec = verified_qwen4_codec(root, tokenizer_sha256=profile["qwen4"]["tokenizer_sha256"],
                                           encoder_sha256=profile["qwen4"]["encoder_sha256"])
    key = "model.language_model.embed_tokens.weight"
    token_shard = weights.enter_context(safe_open(root / index[key], framework="pt", device="cpu"))
    source = token_shard.get_slice(key)

    class TokenLookup:
        # Read only the rows requested by the native formatter. The lookup and
        # encoder computation use CUDA, without loading the full text decoder.
        weight = torch.empty((0, config.text_config.hidden_size), device="cuda:0", dtype=torch.bfloat16)

        def __call__(self, ids):
            unique, position = ids.unique(return_inverse=True)
            rows = torch.cat([source[row:row + 1] for row in unique.tolist()]).to(self.weight)
            return torch.nn.functional.embedding(position, rows)

    lookup = TokenLookup()
    language = SimpleNamespace(config=config.text_config, get_input_embeddings=lambda: lookup)
    plane = Qwen4VideoBackplane(language, tokenizer, codec.Qwen4ChatEncoder(tokenizer), None,
                               geometry=geometry, formatter=formatter, encode_video=video, encode_image=image,
                               reasoning_effort=profile["qwen4"].get("reasoning_effort"))
    metadata = {"vision_tensors": {"image": image_count, "video": video_count},
                "vision_shards": sorted(sources), "text_embedding_shard": index[key],
                "video_source": video_source, "video_frame_size": settings.get("frame_size", 128),
                "layerwise_projector_sha256": settings.get("layerwise_projector_sha256")}
    return plane, metadata


def probe(args):
    from contextlib import ExitStack
    import torch

    if digest(args.panel) != args.panel_sha256:
        raise ValueError("the registered caller and visual panel changed")
    profile = read_profile(args.profile)
    panel = json.loads(args.panel.read_text())
    configure_scoped_cuda(args.memory_mib)
    with ExitStack() as weights, torch.inference_mode():
        plane, metadata = load_prefill(profile, weights)
        embed, donor = load_native_acoustic_embedder(profile, plane.signature.hidden_width)
        markers = {kind: plane.tokenizer.tokenize_segment(f"<|{kind}_pad|>", allow_special=True)[0]
                   for kind in ("audio", "image", "video")}
        audio_media = [embed(verified_audio(args.panel.parent, item), Event()) for item in panel["prompts"]]
        audio = [media.embeddings[media.attention_mask] for media in audio_media]
        write_json(args.out / "ready", {**metadata, **donor})
        records = {}
        for episode in panel["episodes"]:
            manifest = args.panel.parent / episode["media_manifest"]
            if digest(manifest) != episode["media_sha256"]:
                raise ValueError("the registered media schedule changed")
            turns = []

            def collect(messages, *, media, **_options):
                packed = plane.pack(messages, media)
                ids, embeddings = packed.input_ids, packed.inputs_embeds
                extracted = {kind: embeddings[ids == marker] for kind, marker in markers.items()}
                reference = torch.cat(audio[:len(turns) + 1]).to(embeddings)
                if not torch.equal(reference, extracted["audio"]):
                    raise AssertionError("the native prefill lost or changed the committed acoustic history")
                residuals = getattr(packed, "layer_residuals", ())
                if residuals:
                    positions = (ids[0] == markers["video"]).nonzero(as_tuple=True)[0]
                    if len(residuals) != 3 or not torch.equal(positions, packed.visual_positions):
                        raise AssertionError("the donor taps do not belong to the native video positions")
                    if any(not tap.isfinite().all() or not tap.any() or tap.shape != extracted["video"].shape for tap in residuals):
                        raise AssertionError("expected three finite and nonzero fitted donor taps")
                turns.append({"slots": {kind: {"count": len(rows), "sha256": tensor_digest(rows)}
                                          for kind, rows in extracted.items()}, "tokens": ids.shape[-1],
                              "embedding_sha256": tensor_digest(embeddings), "input_ids_sha256": tensor_digest(ids),
                              "layerwise_sha256": [tensor_digest(tap) for tap in residuals],
                              "position_sha256": tensor_digest(packed.position_ids) if packed.position_ids is not None else None})
                yield NativeAssistantTurn("Recorded.", ())

            conversation = PhosphorConversation(collect, conversation_visual=plane.conversation_visual)
            for media, attachment in zip(audio_media, read_turn_media(manifest), strict=True):
                _, _, scene = _control(json.dumps({"type": "input.speech_stopped", "through_seq": 0, **attachment}),
                                       accepts_current_image=True, accepts_current_video=True)
                messages = _with_current_media([{"role": "system", "content": profile["system_prompt"]},
                                                {"role": "user", "content": ""}], scene)
                list(conversation(messages, media=media, cancelled=Event()))
            records[episode["id"]] = turns

        forward, reverse, missing = (records[name] for name in ("forward", "reverse", "missing"))
        for index, (normal, backwards, absent) in enumerate(zip(forward, reverse, missing, strict=True)):
            n, r, m = (record["slots"] for record in (normal, backwards, absent))
            if not (n["audio"] == r["audio"] == m["audio"] and n["image"] == r["image"] == m["image"]):
                raise AssertionError("the paired scenes changed the audio or still-image evidence")
            if not (m["video"]["count"] == 0 and n["video"]["count"] == r["video"]["count"] > 0
                    and n["video"]["sha256"] != r["video"]["sha256"]
                    and n["video"] == forward[0]["slots"]["video"] and r["video"] == reverse[0]["slots"]["video"]
                    and normal["input_ids_sha256"] == backwards["input_ids_sha256"]
                    and normal["position_sha256"] == backwards["position_sha256"]):
                raise AssertionError(f"the registered video order did not survive through turn {index + 1}")
            if metadata["layerwise_projector_sha256"] is not None:
                n_taps, r_taps, m_taps = (record["layerwise_sha256"] for record in (normal, backwards, absent))
                if not (len(n_taps) == len(r_taps) == 3 and not m_taps and n_taps != r_taps
                        and n_taps == forward[0]["layerwise_sha256"] and r_taps == reverse[0]["layerwise_sha256"]):
                    raise AssertionError(f"the ordered donor taps did not survive through turn {index + 1}")
        write_json(args.out / "scene-prefill.json", {
            "scope": "Original Qwen4 token rows and geometry, original Qwen4 vision, original Qwen3-Omni audio, "
                     "trained connector and production conversation packing. Scripted prior replies. No decoder inference.",
            "panel_sha256": args.panel_sha256, "profile_sha256": digest(args.profile), **metadata, **donor,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2, "episodes": records,
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "panel", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--panel-sha256", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    probe(parser.parse_args())
