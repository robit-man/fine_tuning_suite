"""Run the pinned upstream Sophon voice-conditioning frontend offline on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from sophon_realtime.clone import from_clip


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--frontend", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("voice conditioning output already exists")
    sources = {
        name: digest(args.frontend / name) for name in ("speech_tokenizer_v3.onnx", "campplus.onnx")
    }
    torch.set_num_threads(2)
    with torch.inference_mode():
        tensors = from_clip(str(args.reference), str(args.frontend))
    if (
        tensors.keys() != {"speech_token", "speech_feat", "embedding"}
        or any(value.device.type != "cpu" or value.numel() == 0 or not bool(value.isfinite().all()) for value in tensors.values())
        or tensors["speech_feat"].shape[1] != 2 * tensors["speech_token"].shape[1]
    ):
        raise ValueError("upstream voice conditioning returned invalid tensor data")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    payload = args.out / "conditioning.pt"
    torch.save(tensors, payload)
    loaded = torch.load(payload, map_location="cpu", weights_only=True)
    if any(not torch.equal(tensors[key], loaded[key]) for key in tensors):
        raise RuntimeError("voice conditioning changed after serialization")
    report = {
        "schema": "robit.sophon-e2e-voice-conditioning.v1", "device": "cpu",
        "reference_sha256": digest(args.reference), "frontend_sha256": sources,
        "conditioning_sha256": digest(payload),
        "tensors": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in tensors.items()},
    }
    (args.out / "conditioning.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
