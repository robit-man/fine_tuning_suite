"""Use the pinned Qwen tokenizer and embedding tensor in the shared-token ridge control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gguf import GGUFWriter
from safetensors import safe_open

from training_suite.training.bridge_initialization import initialize_bridge_from_token_spaces


def write_embedding_table(snapshot: Path, output: Path) -> None:
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    tokenizer = json.loads((snapshot / "tokenizer.json").read_text())
    config = json.loads((snapshot / "config.json").read_text())
    if config["model_type"] != "qwen3" or tokenizer["model"]["type"] != "BPE":
        raise ValueError("expected the Qwen3 dense backbone and its BPE tokenizer")
    tensor_name = "model.embed_tokens.weight"
    shard = index["weight_map"][tensor_name]
    with safe_open(snapshot / shard, framework="pt", device="cpu") as handle:
        table = handle.get_tensor(tensor_name).float().contiguous().numpy()
    if table.shape != (config["vocab_size"], config["hidden_size"]):
        raise ValueError("the token table does not match the pinned model configuration")
    tokens = [f"[padded_token_{index}]" for index in range(len(table))]
    # 5 is UNUSED in GGUF. Preserve real token IDs and exclude added controls
    # and unused padded embedding slots from textual alignment.
    kinds = [5] * len(tokens)
    for token, index in tokenizer["model"]["vocab"].items():
        tokens[index], kinds[index] = token, 1
    for token in tokenizer["added_tokens"]:
        index = token["id"]
        tokens[index], kinds[index] = token["content"], 3 if token["special"] else 4

    writer = GGUFWriter(str(output), "qwen3")
    try:
        writer.add_token_list(tokens)
        writer.add_token_types(kinds)
        writer.add_tensor("token_embd.weight", table)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--donor-text-gguf", type=Path, required=True)
    parser.add_argument("--donor-projector-gguf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    table = args.out / "qwen4b-embedding-table.gguf"
    write_embedding_table(args.model, table)
    report = initialize_bridge_from_token_spaces(
        omni_text_gguf=args.donor_text_gguf,
        target_text_gguf=table,
        omni_projector_gguf=args.donor_projector_gguf,
        output_dir=args.out / "ridge-init",
        device="cpu",
        max_tokens=16_384,
        holdout_tokens=2_048,
        ridge=1e-3,
        seed=42,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
