"""Exercise the original Qwen4 codec and PLE acoustic path on a small CPU graph."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path

from training_suite.models.qwen4_audio_backplane import Qwen4AudioBackplane
from training_suite.training.omni_encoder_bridge import BridgeOutput


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--tokenizer-code-sha256", required=True)
    parser.add_argument("--encoder-code-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a fresh receipt path")
    for filename, expected in (
        ("tokenization_qwen4.py", args.tokenizer_code_sha256), ("encoding_qwen4.py", args.encoder_code_sha256),
    ):
        measured = hashlib.sha256((args.snapshot / filename).read_bytes()).hexdigest()
        if measured != expected:
            parser.error(f"source hash mismatch for {filename}")

    import torch
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    source = AutoConfig.from_pretrained(args.snapshot, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True, trust_remote_code=True)
    codec = importlib.import_module(type(tokenizer).__module__.rsplit(".", 1)[0] + ".encoding_qwen4")
    encoder = codec.Qwen4ChatEncoder(tokenizer)
    config = Qwen4MoeTextConfig(
        vocab_size=source.text_config.vocab_size, hidden_size=32, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
        layer_types=["linear_attention", "linear_attention", "indexed_attention"],
        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
        moe_intermediate_size=16, shared_expert_intermediate_size=16, num_experts_per_tok=2, num_experts=4,
        hc_count=2, hc_lowrank=8, ple_layer_ids=[2], ple_embed_dim=32, heads_per_ngram=2,
        ngram_vocab_size_base=64, split_ngram_parts=2, make_ngram_vocab_size_divisible_by=8,
        indexer_n_heads=2, indexer_head_dim=8, indexer_budget=16, indexer_compress_ratio=2,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 1, 1]},
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
    )
    config._attn_implementation = "eager"
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = Qwen4MoeForCausalLM(config).eval().cpu()
    backplane = Qwen4AudioBackplane(model, tokenizer, encoder, codec.parse_assistant_response_ids)
    messages = [{"role": "user", "content": "Listen and answer briefly."}]
    features = torch.randn(1, 5, config.hidden_size)
    mask = torch.tensor([[True, True, True, True, False]])
    span = BridgeOutput(features, mask)
    call_target = [{"role": "assistant", "content": "I'll check.", "tool_calls": [{
        "id": "fixture_call", "type": "function", "function": {"name": "weather", "arguments": {"city": "Seattle", "days": 3}},
    }]}]
    target_ids = encoder.render_tokens(messages + call_target, enable_thinking=False)
    open_call = tokenizer.tokenize_segment("<tool_call>", allow_special=True)[0]
    native_call = codec.parse_assistant_response_ids(target_ids[target_ids.index(open_call):], tokenizer)["tool_calls"]
    if native_call != [{"name": "weather", "arguments": {"city": "Seattle", "days": 3}}]:
        raise RuntimeError("checkpoint codec did not preserve the native typed tool call")

    with torch.inference_mode():
        text = backplane.pack(messages)
        native_text = backplane.prefill(text).logits
        table = model.get_input_embeddings()
        explicit_text = model(
            inputs_embeds=table(text.input_ids), ple_input_ids=text.input_ids, use_cache=True, logits_to_keep=1,
        ).logits
        packed = backplane.pack(messages, span)
        original = backplane.prefill(packed)
        erased = backplane.prefill(backplane.pack(messages, BridgeOutput(torch.zeros_like(features), mask))).logits
        changed_ids = torch.where(packed.input_ids == backplane.audio_token_id, tokenizer.eos_token_id, packed.input_ids)
        changed_ple = model(
            inputs_embeds=packed.inputs_embeds, ple_input_ids=changed_ids, use_cache=True, logits_to_keep=1,
        ).logits
        next_id = original.logits[:, -1].argmax(-1, keepdim=True)
        stepped = model(input_ids=next_id, cache=original.cache, use_cache=True, logits_to_keep=1)
        cold_next = model(
            inputs_embeds=torch.cat((packed.inputs_embeds, table(next_id)), dim=1),
            ple_input_ids=torch.cat((packed.input_ids, next_id), dim=1), use_cache=True, logits_to_keep=1,
        ).logits

    assert torch.equal(native_text, explicit_text)
    torch.testing.assert_close(stepped.logits, cold_next, atol=1e-4, rtol=1e-3)
    model.requires_grad_(False)
    gradient_features = features.clone().requires_grad_(True)
    supervised = backplane.pack(messages, BridgeOutput(gradient_features, mask), response=call_target[0])
    assert torch.equal(supervised.input_ids[:, :packed.input_ids.shape[1]], packed.input_ids)
    assert torch.all(supervised.labels[:, :packed.input_ids.shape[1]] == -100)
    assert torch.count_nonzero(supervised.labels != -100) > 4
    loss = backplane.supervised_loss(supervised)
    loss.backward()
    assert torch.isfinite(gradient_features.grad).all() and gradient_features.grad[0, :4].abs().sum() > 0
    assert gradient_features.grad[0, 4].abs().sum() == 0 and not any(p.grad is not None for p in model.parameters())
    proof = {
        "mode": "small_untrained_qwen4_native_cpu_graph", "native_model": type(model).__name__,
        "installed_source_type": source.model_type, "tokenizer": type(tokenizer).__name__,
        "audio_pad_token_id": backplane.audio_token_id,
        "media_positions": int((packed.input_ids == backplane.audio_token_id).sum()),
        "prefill_positions": packed.input_ids.shape[1], "cached_positions": int(stepped.cache.get_seq_length()),
        "codec_typed_tool_call": native_call[0],
        "text_id_embedding_max_logit_delta": float((native_text - explicit_text).abs().max()),
        "changed_audio_max_logit_delta": float((original.logits - erased).abs().max()),
        "changed_ple_ids_max_logit_delta": float((original.logits - changed_ple).abs().max()),
        "cached_vs_cold_max_logit_delta": float((stepped.logits - cold_next).abs().max()),
        "supervision": {"assistant_target_tokens": int((supervised.labels != -100).sum()),
                        "loss": float(loss.detach()), "acoustic_gradient_norm": float(gradient_features.grad.norm()),
                        "all_backplane_weights_frozen": True},
    }
    if min(proof["changed_audio_max_logit_delta"], proof["changed_ple_ids_max_logit_delta"]) <= 0:
        raise RuntimeError("both the projected frames and native PLE tokens must influence Qwen4 logits")
    if proof["media_positions"] != 4 or proof["cached_positions"] != proof["prefill_positions"] + 1:
        raise RuntimeError("native audio positions or cache advancement do not match")
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(proof, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(proof))


if __name__ == "__main__":
    main()
