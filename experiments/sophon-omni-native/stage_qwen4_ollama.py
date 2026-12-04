"""Stage the exact OBLITERATUS source and base tokenizer compatibility data for llama.cpp."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

VARIANT = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"
VARIANT_REVISION = "1db0dcad57bcdd6d865ef0794ff42b6ba4dc3f12"
BASE = "Qwen/Qwen4-35B-A3B"
BASE_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
OLLAMA_VERSION = "0.40.21"
OLLAMA_SOURCE = "e0e730131950d51c7a75b4381237212d9d1652e1"
LLAMA_SOURCE = "59b716523f1ba73be12a9f0f51eb4c072b7fa523"
ARCHIVE_SHA = "cd138f8e33433ad7d5c227859e7dc04f6333e69fb1ad1729da5d972602064d7b"
META = {
    "config.json": "a90841e170467bb35177c7eff0c9221b1383bb514d40fccbcf38fcf10849ac6c",
    "tokenizer_config.json": "530726b89874b5718007a8d85e36a05616c370ce236a90dc5c6fcf7d3d7fb589",
    "model.safetensors.index.json": "f7d6fce8d439bbb55a27945f527e941a44c546fbb5f6b6fef6dbd97ecd3da334",
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
    "generation_config.json": "b9aa8f5966389cd4dced72004370e9d744da217c81a68c7616ed68a1d004ea6c",
}
SHARDS = {
    "model-00001-of-00003.safetensors": (
        49_920_614_640, "31a18b17562e0f8d0ff0848565982cff246e7fa599ec42337a88d17856f169a2",
    ),
    "model-00002-of-00003.safetensors": (
        49_832_664_456, "707000611f1502cd9ae15306bc1cdfeba84003d8ac986d29c91df961dbd1ab14",
    ),
    "model-00003-of-00003.safetensors": (
        12_176_192_248, "45728fa3524d2878c6c67377551d88ba09f56ba6ca88664dd3f0933a7a708849",
    ),
}
VISION_SHARD = "model-00003-of-00003.safetensors"
TOKENIZER_FILES = ("tiktoken.model", "encoding_qwen4.py", "tokenization_qwen4.py")
COMPAT_FILES = ("tokenizer.json", "vocab.json", "merges.txt", "tokenizer_config.json", "chat_template.jinja")
PROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json")


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot(cache: Path, repository: str, revision: str):
    return (cache / f"models--{repository.replace('/', '--')}" / "snapshots" / revision).resolve(strict=True)


def validate(cache: Path) -> tuple[Path, Path, dict]:
    variant = snapshot(cache, VARIANT, VARIANT_REVISION)
    base = snapshot(cache, BASE, BASE_REVISION)
    for name, expected in META.items():
        if sha256(variant / name) != expected:
            raise ValueError(f"variant's pinned {name} differs")
    shape = read(variant / "config.json")
    stock_shape = read(base / "config.json")
    vision = shape["vision_config"]
    stock_vision = stock_shape["vision_config"]
    if shape["architectures"] != ["Qwen4MoeForConditionalGeneration"] or any(
        vision.get(key) != value for key, value in stock_vision.items()
    ):
        raise ValueError("unexpected Qwen4 model class or base vision geometry differs")
    tokenizer = {}
    for name in TOKENIZER_FILES:
        tokenizer[name] = sha256(variant / name)
        if tokenizer[name] != sha256(base / name):
            raise ValueError(f"the base tokenizer compatibility JSON cannot stand in for modified {name}")
    actual_tokens = read(variant / "tokenizer_config.json")["added_tokens_decoder"]
    base_tokens = read(base / "tokenizer_config.json")["added_tokens_decoder"]
    if actual_tokens != base_tokens:
        raise ValueError("variant and base added-token IDs or metadata differ")
    provenance = read(variant / "PROVENANCE.json")
    if provenance["license"] != "apache-2.0" or provenance["base_models"] != [BASE]:
        raise ValueError("unexpected license or upstream lineage")
    index = read(variant / "model.safetensors.index.json")["weight_map"]
    counts = dict(Counter(".".join(name.split(".")[:2]) for name in index))
    vision_shards = {file for name, file in index.items() if name.startswith("model.visual.")}
    if set(index.values()) != SHARDS.keys() or counts.get("model.visual") != 333 or vision_shards != {VISION_SHARD}:
        raise ValueError("the variant's weight index differs from the pinned layout")
    acquired = {}
    for name, (length, digest) in SHARDS.items():
        file = variant / name
        acquired[name] = file.is_file()
        if acquired[name] and (file.stat().st_size != length or not file.is_symlink() or file.resolve().name != digest):
            raise ValueError(f"variant's {name} differs from its content-addressed LFS pin")
    aliases = {
        **{f"tokenizer-compat/{name}": sha256(base / "tokenizer-compat" / name) for name in COMPAT_FILES},
        **{name: sha256(base / name) for name in PROCESSOR_FILES},
    }
    receipt = {
        "schema": "robit.qwen4-obliteratus-ollama-staging.v1",
        "source_repository": VARIANT, "source_revision": VARIANT_REVISION,
        "base_repository": BASE, "base_revision": BASE_REVISION,
        "license": "Apache-2.0", "target": "robit/qwen4-35b-a3b-obliterated:latest",
        "native": {"ollama": OLLAMA_VERSION, "ollama_source": OLLAMA_SOURCE, "llama_cpp_source": LLAMA_SOURCE,
                   "ollama_linux_amd64_sha256": ARCHIVE_SHA, "gguf_architecture": "qwen4exp",
                   "renderer": "qwen4", "parser": "qwen4"},
        "source_metadata_sha256": META, "source_provenance_sha256": sha256(variant / "PROVENANCE.json"),
        "shared_tokenizer_files_sha256": tokenizer, "added_token_count": len(actual_tokens),
        "base_compatibility_files_sha256": aliases, "upstream_license_sha256": sha256(base / "LICENSE"),
        "weight_index_counts": counts,
        "source_shards": {name: {"size": length, "sha256": digest, "acquired": acquired[name]}
                          for name, (length, digest) in SHARDS.items()},
    }
    return variant, base, receipt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--vocab-only", action="store_true", help="stage metadata before any shard arrives")
    mode.add_argument("--vision-only", action="store_true", help="stage only the exact shard containing all vision weights")
    args = ap.parse_args()
    variant, base, receipt = validate(args.cache)
    shards = {VISION_SHARD} if args.vision_only else set() if args.vocab_only else set(SHARDS)
    if any(not receipt["source_shards"][name]["acquired"] for name in shards):
        raise SystemExit("required exact OBLITERATUS weights are still staging in the shared HF cache")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    source = args.out / "source"
    source.mkdir(mode=0o700)
    for item in variant.iterdir():
        if not item.is_file() or (item.name in SHARDS and item.name not in shards):
            continue
        if item.name == "model.safetensors.index.json" and shards != SHARDS.keys():
            continue
        (source / item.name).symlink_to(item.resolve())
    (args.out / "source-index.json").symlink_to((variant / "model.safetensors.index.json").resolve())
    receipt["staged_shards"] = sorted(shards)
    (source / "tokenizer-compat").mkdir(mode=0o700)
    for name in receipt["base_compatibility_files_sha256"]:
        if (source / name).exists():
            raise ValueError(f"native compatibility overlay would replace the variant's original {name}")
        (source / name).symlink_to((base / name).resolve())
    (args.out / "LICENSE").write_bytes((base / "LICENSE").read_bytes())
    (args.out / "NOTICE").write_text(
        "Qwen4-35B-A3B base weights and tokenizer by Qwen (Alibaba), Apache-2.0.\n"
        f"Representation-modified checkpoint published by {VARIANT}, revision {VARIANT_REVISION}.\n"
        "This package converts that checkpoint to GGUF and applies Q4_K_M quantization.\n"
        f"Base tokenizer compatibility and vision processor assets: {BASE}, revision {BASE_REVISION}.\n",
        encoding="utf-8",
    )
    (args.out / "source.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
