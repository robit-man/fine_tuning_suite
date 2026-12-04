"""Verify native joint image and audio packing on a reduced Inkling CPU graph."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor
from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig, Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

from training_suite.models.backplane import NativeAudioBackplane
from training_suite.training.omni_encoder_bridge import BridgeOutput


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processor", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("joint graph receipt already exists")
    processor = AutoProcessor.from_pretrained(args.processor, local_files_only=True)
    text = Inkling2LoopTextConfig(
        vocab_size=201024, unpadded_vocab_size=200058, hidden_size=32, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, swa_num_attention_heads=4,
        swa_num_key_value_heads=2, swa_head_dim=8, d_rel=4, rel_extent=32, sliding_window_size=32,
        max_position_embeddings=256, moe_intermediate_size=16, n_routed_experts=4, num_experts_per_tok=2,
        n_layers_per_attn_res_block=1, loop_layer_index_start=1, loop_layer_index_end=2,
        loop_num_passes=3, loop_gate_rank=4,
    )
    vision = Inkling2VisionConfig(
        hidden_size=32, text_hidden_size=32, num_attention_heads=4, num_hidden_layers=1,
        projection_hidden_dim=32, posemb_grid_size=8, patch_size=20, spatial_merge_size=2,
    )
    config = Inkling2LoopConfig(text_config=text, vision_config=vision, image_token_id=200054)
    config._attn_implementation = "eager"
    torch.set_num_threads(3)
    torch.manual_seed(42)
    model = Inkling2LoopForConditionalGeneration(config).eval().cpu()
    backend = NativeAudioBackplane(model, processor.tokenizer, processor=processor)
    mask = torch.ones((1, 5), dtype=torch.bool)
    features = torch.randn((1, 5, 32))

    def pack(color, acoustic):
        request = [{"role": "user", "content": [
            {"type": "image", "image": Image.new("RGB", (96, 96), color)},
            {"type": "text", "text": "Describe the image and audio."},
        ]}]
        return backend.pack(request, BridgeOutput(acoustic, mask))

    with torch.inference_mode():
        full = pack((0, 255, 0), features)
        green = backend.prefill(full).logits[0, -1]
        red = backend.prefill(pack((255, 0, 0), features)).logits[0, -1]
        silence = backend.prefill(pack((0, 255, 0), torch.zeros_like(features))).logits[0, -1]
        completion = backend.generate(full, max_new_tokens=2)
    report = {
        "mode": "untrained_reduced_native_cpu_graph", "processor": "Inkling2Processor",
        "loop_applications": text.total_num_hidden_layers, "sequence_positions": full.inputs_embeds.shape[1],
        "generated_tokens": completion.shape[-1], "changed_image_max_logit_delta": float((green - red).abs().max()),
        "zero_audio_max_logit_delta": float((green - silence).abs().max()),
    }
    if min(report["changed_image_max_logit_delta"], report["zero_audio_max_logit_delta"]) <= 0 or report["generated_tokens"] != 2:
        raise RuntimeError("the native graph failed a joint-input counterfactual or cached generation")
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
