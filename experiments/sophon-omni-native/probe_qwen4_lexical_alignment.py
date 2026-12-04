"""Test whether exact shared byte tokens support a Qwen3-to-Qwen4 connector initializer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from tiktoken.load import load_tiktoken_bpe
from transformers.convert_slow_tokenizer import bytes_to_unicode

from training_suite.training.bridge_initialization import _fit_affine_ridge, _score
from training_suite.training.omni_encoder_bridge import (
    Qwen3AFinalProjectorBridge, Qwen3AFinalProjectorConfig, load_bridge_checkpoint, save_bridge_checkpoint,
)


def read_token_rows(model: Path, name: str, ids: list[int]) -> torch.Tensor:
    source = json.loads((model / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"][name]
    with safe_open(model / source, framework="pt", device="cpu") as weights:
        return weights.get_tensor(name)[ids].float().contiguous()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--connector", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a fresh alignment run directory")
    torch.set_num_threads(3)
    ridge, seed = 1e-3, 42
    train_count, validation_count = 16_384, 2_048
    source_lexicon = json.loads((args.source / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    target_lexicon = load_tiktoken_bpe(str(args.target / "tiktoken.model"))
    byte_decoder = {char: byte for byte, char in bytes_to_unicode().items()}
    source_bytes = {bytes(byte_decoder[char] for char in token): token_id for token, token_id in source_lexicon.items()}
    shared = sorted(source_bytes.keys() & target_lexicon.keys())
    generator = torch.Generator(device="cpu").manual_seed(seed)
    indices = torch.randperm(len(shared), generator=generator)[:train_count + validation_count].tolist()
    if len(indices) != train_count + validation_count:
        raise RuntimeError("too few exact byte-token pairs")
    x_ids = [source_bytes[shared[index]] for index in indices]
    y_ids = [target_lexicon[shared[index]] for index in indices]
    source = read_token_rows(args.source, "model.embed_tokens.weight", x_ids)
    target = read_token_rows(args.target, "model.language_model.embed_tokens.weight", y_ids)
    x_train, x_val = source.split([train_count, validation_count])
    y_train, y_val = target.split([train_count, validation_count])
    mapping, offset = _fit_affine_ridge(x_train, y_train, ridge=ridge, torch=torch)
    shuffled = y_train[torch.randperm(train_count, generator=generator)]
    null_mapping, null_offset = _fit_affine_ridge(x_train, shuffled, ridge=ridge, torch=torch)
    connector = load_bridge_checkpoint(args.connector, device="cpu", dtype=torch.float32)
    if connector.config.target_width != source.shape[1] or not isinstance(connector, Qwen3AFinalProjectorBridge):
        raise ValueError("expected the frozen Qwen3 affine bridge for the measured input basis")
    candidate = Qwen3AFinalProjectorBridge(Qwen3AFinalProjectorConfig(connector.config.source_width, target.shape[1]))
    with torch.no_grad():
        candidate.projection.weight.copy_(mapping.T @ connector.projection.weight)
        candidate.projection.bias.copy_(mapping.T @ connector.projection.bias + offset)
        features = torch.randn(1, 8, connector.config.source_width, generator=generator)
        torch.testing.assert_close(candidate(features).embeddings, connector(features).embeddings @ mapping + offset,
                                   atol=1e-5, rtol=1e-4)
    identity = [[x, y] for x, y in zip(x_ids, y_ids, strict=True)]
    report = {
        "schema": "robit.sophon-qwen4-lexical-alignment.v1", "status": "lexical_initializer_only", "seed": seed, "ridge": ridge,
        "source_revision": args.source.name, "target_revision": args.target.name,
        "source_tokenizer_sha256": digest(args.source / "tokenizer.json"), "target_tokenizer_sha256": digest(args.target / "tiktoken.model"),
        "parent_connector_sha256": digest(args.connector / "bridge.safetensors"), "shared_exact_byte_tokens": len(shared),
        "training_tokens": train_count, "holdout_tokens": validation_count,
        "paired_token_ids_sha256": hashlib.sha256(json.dumps(identity).encode()).hexdigest(),
        "fitted_holdout": _score(x_val, y_val, mapping, offset, torch=torch),
        "shuffled_holdout": _score(x_val, y_val, null_mapping, null_offset, torch=torch),
        "mean_holdout": _score(x_val, y_val, torch.zeros_like(mapping), y_train.mean(dim=0), torch=torch),
    }
    args.out.mkdir(mode=0o700)
    save_bridge_checkpoint(args.out / "connector", candidate, manifest=report)
    (args.out / "token-pairs.json").write_text(json.dumps(identity) + "\n", encoding="utf-8")
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
