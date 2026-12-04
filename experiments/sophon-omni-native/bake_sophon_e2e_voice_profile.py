"""Bake a prepared reference into a separate original Sophon standalone layout."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from sophon_expressive.cosyvoice_lite.prelookahead import PreLookaheadLayer
from torch.nn import functional as F


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standalone-layout", type=Path, required=True)
    parser.add_argument("--conditioning", type=Path, required=True)
    parser.add_argument("--language", choices=("en", "zh", "ja"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("voice profile layout already exists")
    source = args.standalone_layout.resolve(strict=True)
    speaker = source / "voices/chelsie.safetensors"
    decoder = source / "e2/model.safetensors"
    voice = load_file(speaker, device="cpu")
    conditioning = torch.load(args.conditioning, map_location="cpu", weights_only=True)
    language = args.language
    frame_count = voice[f"prompt_mu.{language}"].shape[2]
    token_count = frame_count // 2
    tokens = conditioning["speech_token"]
    spectrogram = conditioning["speech_feat"]
    embedding = conditioning["embedding"]
    if (
        frame_count % 2 or tokens.ndim != 2 or tokens.shape[0] != 1 or tokens.shape[1] < token_count
        or spectrogram.ndim != 3 or spectrogram.shape[0] != 1 or spectrogram.shape[1] < frame_count
        or spectrogram.shape[2] != 80 or embedding.shape != (1, 192)
        or not all(bool(value.isfinite().all()) for value in (tokens, spectrogram, embedding))
        or not 0 <= int(tokens.min()) <= int(tokens.max()) < 6561
    ):
        raise ValueError("reference conditioning cannot fill the original decoder prompt")
    torch.set_num_threads(2)
    lookahead = PreLookaheadLayer(in_channels=80, channels=1024, pre_lookahead_len=3).eval()
    with safe_open(decoder, framework="pt", device="cpu") as file:
        table = file.get_tensor("adapter.emb.weight").float()
        lookahead.load_state_dict({
            key.removeprefix("adapter.pla."): file.get_tensor(key)
            for key in file.keys() if key.startswith("adapter.pla.")
        }, strict=True)
    with torch.inference_mode():
        prepared = {
            f"prompt_mu.{language}": lookahead(F.embedding(tokens[:, :token_count].long(), table)).repeat_interleave(2, dim=1).transpose(1, 2),
            f"prompt_mel.{language}": spectrogram[:, :frame_count].transpose(1, 2),
            f"spk.{language}": F.normalize(embedding.float(), dim=-1),
        }
    for name, value in prepared.items():
        if value.shape != voice[name].shape or not bool(value.isfinite().all()):
            raise ValueError(f"voice tensor differs from the original standalone ABI: {name}")
        voice[name] = value.to(dtype=voice[name].dtype).contiguous()

    args.out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{args.out.name}-", dir=args.out.parent) as temp:
        layout = Path(temp) / "layout"
        (layout / "voices").mkdir(mode=0o700, parents=True)
        for name in ("base", "e2", "talker220"):
            (layout / name).symlink_to((source / name).resolve(strict=True), target_is_directory=True)
        payload = layout / "voices/chelsie.safetensors"
        save_file(voice, payload)
        report = {
            "schema": "robit.sophon-e2e-baked-voice-profile.v1", "device": "cpu",
            "qualification": "pending_live_speech", "language": language,
            "conditioning_sha256": digest(args.conditioning), "original_voice_sha256": digest(speaker),
            "original_decoder_sha256": digest(decoder), "baked_voice_sha256": digest(payload),
            "replaced_keys": sorted(prepared), "decoder_prompt_frames": frame_count,
        }
        (layout / "voice-profile.json").write_text(json.dumps(report, indent=2) + "\n")
        layout.rename(args.out)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
