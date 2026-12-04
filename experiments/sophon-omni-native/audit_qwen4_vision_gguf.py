"""Trace every native Qwen4 vision tensor through the pinned projector conversion."""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import gguf
import numpy as np
import torch
from conversion.qwen4exp import Qwen4ExpVisionModel
from safetensors import safe_open

from stage_qwen4_ollama import META, SHARDS, sha256


def audit(source: Path, index: Path, projector: Path | None) -> dict:
    if sha256(index) != META["model.safetensors.index.json"]:
        raise ValueError("expected the exact published OBLITERATUS weight index")
    original = {
        name: shard for name, shard in json.loads(index.read_text(encoding="utf-8"))["weight_map"].items()
        if name.startswith("model.visual.")
    }
    if len(original) != 333 or len(set(original.values())) != 1:
        raise ValueError("unexpected variant visual tensor inventory")
    shard_name = next(iter(original.values()))
    converter = Qwen4ExpVisionModel(source, gguf.LlamaFileType.MOSTLY_F16, projector or source / "unused.gguf")
    projected = {}
    sha = None
    actual = projector is not None
    if projector is not None:
        gguf_reader = gguf.GGUFReader(str(projector), "r")
        projected = {tensor.name: tensor for tensor in gguf_reader.tensors}
        if len(projected) != len(gguf_reader.tensors):
            raise ValueError("duplicate tensors in the projector GGUF")
        sha = sha256(projector)
        handle = safe_open(source / shard_name, framework="pt", device="cpu")
    else:
        handle = nullcontext(None)

    mapping = {}
    output_names = set()
    source_values = 0
    stored_values = 0
    rounded_values = 0
    with handle as weights:
        for name in sorted(original):
            if actual:
                tensor = weights.get_tensor(name)
                source_values += tensor.numel()
            else:
                # Shape-only exercise of the stock name map before any tensor blob is present.
                shape = (1, 1, 2, 1, 1) if name.endswith("patch_embed.proj.weight") else (1,)
                tensor = torch.empty(shape, device="meta")
            target = converter.filter_tensors((name, lambda: tensor))
            if target is None:
                raise ValueError(f"vision converter dropped source tensor {name}")
            clean_name, _ = target
            bid = next((int(part) for part in clean_name.split(".") if part.isdigit()), None)
            entries = list(converter.modify_tensors(tensor, clean_name, bid))
            if not entries:
                raise ValueError(f"no GGUF mapping for vision tensor {name}")
            mapping[name] = [entry[0] for entry in entries]
            for target_name, converted in entries:
                if target_name in output_names:
                    raise ValueError(f"multiple vision tensors map to {target_name}")
                output_names.add(target_name)
                if actual:
                    item = projected[target_name]
                    if item.tensor_type not in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32):
                        raise ValueError(f"unexpected native projector dtype for {target_name}")
                    original_values = converted.float().contiguous().numpy()
                    expected = original_values.astype(item.data.dtype, copy=False)
                    if not np.array_equal(expected.view(np.uint8), item.data.view(np.uint8)):
                        raise ValueError(f"converted projector data differs from the exact source for {name}")
                    restored = item.data.astype(np.float32, copy=False)
                    stored_values += restored.size
                    rounded_values += int(np.count_nonzero(original_values.view(np.uint32) != restored.view(np.uint32)))
    if actual and output_names != projected.keys():
        raise ValueError("GGUF projector tensors differ from the complete exact-source mapping")
    if actual and source_values != stored_values:
        raise ValueError("GGUF projector changes the number of source values")
    mapping_json = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()
    return {
        "source_tensors": len(mapping), "target_tensors": len(output_names),
        "source_weight_index_sha256": META["model.safetensors.index.json"],
        "source_shard": shard_name, "source_shard_sha256": SHARDS[shard_name][1],
        "mapping_sha256": hashlib.sha256(mapping_json).hexdigest(), "projector_sha256": sha,
        "data_checked": projector is not None, "source_to_gguf": mapping,
        "source_values": source_values if actual else None,
        "stored_values": stored_values if actual else None,
        "rounded_values": rounded_values if actual else None,
        "numerically_lossless": rounded_values == 0 if actual else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--index", required=True, type=Path)
    ap.add_argument("--projector", type=Path)
    ap.add_argument("--require-lossless", action="store_true")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    result = audit(args.source, args.index, args.projector)
    if args.require_lossless and result["numerically_lossless"] is not True:
        raise SystemExit("the projector must preserve every source value without rounding")
    with args.out.open("x", encoding="utf-8") as output:
        output.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
