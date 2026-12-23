"""Export the unmodified native acoustic encoder for the Phosphor turn component."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from safetensors import safe_open
from safetensors.torch import save_file


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-projector", action="store_true")
    args = parser.parse_args()
    index_path = args.model / "model.safetensors.index.json"
    config_path = args.model / "config.json"
    index = json.loads(index_path.read_text())["weight_map"]
    encoder_names = {name: shard for name, shard in index.items() if name.startswith("audio_tower.")}
    if not encoder_names:
        raise ValueError("checkpoint does not have a native acoustic encoder")
    args.output.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for shard in sorted(set(encoder_names.values())):
        with safe_open(args.model / shard, framework="pt", device="cpu") as source:
            for name, owner in encoder_names.items():
                if owner == shard:
                    tensors[name.removeprefix("audio_tower.")] = source.get_tensor(name).contiguous()
    save_file(tensors, args.output / "encoder.safetensors")
    config = json.loads(config_path.read_text())
    (args.output / "encoder-config.json").write_text(json.dumps(config["audio_config"], indent=2) + "\n")
    shutil.copyfile(args.model / "preprocessor_config.json", args.output / "preprocessor_config.json")
    # Every exported tensor is the original weight value and dtype, without a merge or quantization.
    exported = args.output / "encoder.safetensors"
    with safe_open(exported, framework="pt", device="cpu") as output:
        if set(output.keys()) != set(tensors):
            raise RuntimeError("encoder export inventory changed")
        for name, value in tensors.items():
            import torch
            if not torch.equal(value, output.get_tensor(name)):
                raise RuntimeError(f"encoder export changed {name}")
    metadata = {"source": "adventists-ai/DuplexJev-4B-Para", "revision": args.source_revision,
                "source_config_sha256": digest(config_path), "source_index_sha256": digest(index_path),
                "native_audio_full_length": config["audio_full_length"], "stack_factor": config["stack_factor"],
                "tensor_count": len(tensors), "encoder_parameters": sum(value.numel() for value in tensors.values()),
                "files": {name: {"sha256": digest(args.output / name), "size_bytes": (args.output / name).stat().st_size}
                          for name in ("encoder.safetensors", "encoder-config.json", "preprocessor_config.json")}}
    if args.native_projector:
        projector_names = {name: shard for name, shard in index.items() if name.startswith("multi_modal_projector.")}
        if not projector_names:
            raise ValueError("original native projector inventory missing")
        projector_tensors = {}
        for shard in sorted(set(projector_names.values())):
            with safe_open(args.model / shard, framework="pt", device="cpu") as source:
                for name, owner in projector_names.items():
                    if owner == shard:
                        projector_tensors[name.removeprefix("multi_modal_projector.")] = source.get_tensor(name).contiguous()
        save_file(projector_tensors, args.output / "projector.safetensors")
        (args.output / "projector-config.json").write_text(json.dumps(config, indent=2) + "\n")
        with safe_open(args.output / "projector.safetensors", framework="pt", device="cpu") as exported:
            for name, value in projector_tensors.items():
                if not torch.equal(value, exported.get_tensor(name)):
                    raise ValueError(f"native projector export changed {name}")
        for name in ("projector.safetensors", "projector-config.json"):
            path = args.output / name
            metadata["files"][name] = {"sha256": digest(path), "size_bytes": path.stat().st_size}
        metadata["projector_tensor_count"] = len(projector_tensors)
        metadata["projector_parameters"] = sum(value.numel() for value in projector_tensors.values())
    (args.output / "encoder.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
