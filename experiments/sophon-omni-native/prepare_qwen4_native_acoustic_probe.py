"""Prepare fixed audio and text input for the Qwen4 quantized native acoustic probe."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import wave
from pathlib import Path

FIRST_REFERENCE = "Say hello in a short sentence."
AUDIO_PROMPT = "Listen to the audio and write only the exact spoken words."


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as stream:
        if stream.getparams()[:3] != (1, 2, 16_000) or not 0 < stream.getnframes() <= 480_000:
            raise ValueError("expected a frozen mono 16 kHz PCM16 recording of up to 30 seconds")
        return stream.readframes(stream.getnframes())


def make_embeddings(args) -> None:
    import numpy as np
    import torch
    from transformers import AutoFeatureExtractor

    from training_suite.models.acoustic_input import encode_qwen_waveform
    from training_suite.training.acoustic_projection import load_acoustic_connector
    from training_suite.training.omni_encoder_bridge import load_omni_audio_encoder_from_gguf

    if torch.cuda.device_count() != 1:
        raise RuntimeError("acoustic input capture requires one broker-scoped CUDA device")
    fraction = args.cuda_memory_limit_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("the acoustic capture needs an allocator limit within its scoped GPU")
    torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    audio = [pcm(path) for path in args.audio]
    length = max(map(len, audio))
    if args.out.exists():
        raise FileExistsError(args.out)
    device = "cuda:0"
    extractor = AutoFeatureExtractor.from_pretrained(args.donor_config, local_files_only=True)
    encoder, donor_report = load_omni_audio_encoder_from_gguf(
        args.donor_projector, omni_source=str(args.donor_config), dtype=torch.bfloat16, device=device,
    )
    connector = load_acoustic_connector(args.connector, device=device, dtype=torch.float32)
    if connector.config.target_width != 2048 or args.ready.exists():
        raise ValueError("need a Qwen4-width connector and a fresh readiness file")
    args.ready.write_text("ready\n", encoding="utf-8")
    parameter = next(connector.parameters())
    with torch.inference_mode():
        waveforms = [np.frombuffer(value.ljust(length, b"\0"), dtype="<i2").astype(np.float32) / 32_768
                     for value in audio]
        frozen = [encode_qwen_waveform(value, extractor, encoder, pre_proj1=hasattr(connector, "input_projection"))
                  for value in waveforms]
        spans = []
        for features in frozen:
            features = features.unsqueeze(0).to(device=parameter.device, dtype=parameter.dtype)
            valid = torch.ones(features.shape[:2], dtype=torch.bool, device=parameter.device)
            spans.append(connector(features, valid))
        arrays = [span.embeddings[span.attention_mask].float().cpu().numpy() for span in spans]
    if arrays[0].shape != arrays[1].shape or not all(np.isfinite(array).all() for array in arrays):
        raise RuntimeError("paired acoustic features require matched finite native spans")
    args.out.mkdir(mode=0o700)
    records = []
    for name, wav_path, unpadded, array in zip("ab", args.audio, audio, arrays, strict=True):
        output = args.out / f"embeddings-{name}.f32"
        output.write_bytes(array.astype("<f4", copy=False).tobytes())
        records.append({"wav_sha256": sha256(wav_path), "unpadded_samples": len(unpadded) // 2,
                        "embeddings": output.name, "embedding_sha256": sha256(output)})
    if args.include_features:
        from safetensors.torch import save_file

        for name, record, features in zip("ab", records, frozen, strict=True):
            path = args.out / f"donor-features-{name}.safetensors"
            save_file({"features": features.cpu().contiguous()}, str(path), metadata={"source_wave_sha256": record["wav_sha256"]})
            record.update(donor_features=path.name, donor_features_sha256=sha256(path))
    report = {
        "dtype": "float32_le", "encoding": "row_major", "embedding_shape": list(arrays[0].shape),
        "acoustic_inputs": records, "zero_padded_samples": length // 2,
        "encoder_dtype": donor_report["dtype"], "encoder_mapping_tensors": donor_report["mapped_parameter_tensors"],
        "connector_sha256": sha256(args.connector / "bridge.safetensors"),
        "extractor_config_sha256": hashlib.sha256(extractor.to_json_string().encode()).hexdigest(),
        "peak_reserved_mib": torch.cuda.max_memory_reserved() // (1024**2),
    }
    (args.out / "embeddings.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def make_tokens(args) -> None:
    from transformers import AutoTokenizer

    if (sha256(args.snapshot / "tokenization_qwen4.py") != args.tokenizer_code_sha256
            or sha256(args.snapshot / "encoding_qwen4.py") != args.encoder_code_sha256):
        raise ValueError("Qwen4 codec source does not match the frozen hashes")
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True, trust_remote_code=True)
    codec = importlib.import_module(type(tokenizer).__module__.rsplit(".", 1)[0] + ".encoding_qwen4")
    encoder = codec.Qwen4ChatEncoder(tokenizer)
    text = encoder.render_tokens([{"role": "user", "content": f'Repeat these words verbatim: "{FIRST_REFERENCE}"'}],
                                 add_generation_prompt=True, enable_thinking=False)
    audio = encoder.render_tokens([{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": AUDIO_PROMPT}]}],
                                  add_generation_prompt=True, enable_thinking=False)
    if text.count(248076) != 0 or audio.count(248076) != 1:
        raise RuntimeError("Qwen4 codec did not preserve the acoustic marker contract")
    args.out.mkdir(mode=0o700)
    for name, tokens in (("text", text), ("audio", audio)):
        (args.out / f"{name}-tokens.txt").write_text(" ".join(map(str, tokens)) + "\n", encoding="utf-8")
    report = {
        "source_revision": args.snapshot.name, "audio_marker": 248076, "audio_marker_index": audio.index(248076),
        "text_prompt_tokens": len(text), "audio_prompt_tokens_before_expansion": len(audio),
        "tokenizer_code_sha256": args.tokenizer_code_sha256, "encoder_code_sha256": args.encoder_code_sha256,
        "text_tokens_sha256": sha256(args.out / "text-tokens.txt"), "audio_tokens_sha256": sha256(args.out / "audio-tokens.txt"),
    }
    (args.out / "tokens.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    embeddings = commands.add_parser("embeddings")
    for name in ("donor-config", "donor-projector", "connector", "ready", "out"):
        embeddings.add_argument(f"--{name}", type=Path, required=True)
    embeddings.add_argument("--audio", type=Path, nargs=2, required=True)
    embeddings.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    embeddings.add_argument("--include-features", action="store_true", help="Retain the frozen donor spans for paired connector tests")
    embeddings.set_defaults(run=make_embeddings)
    tokens = commands.add_parser("tokens")
    tokens.add_argument("--snapshot", type=Path, required=True)
    tokens.add_argument("--out", type=Path, required=True)
    tokens.add_argument("--tokenizer-code-sha256", required=True)
    tokens.add_argument("--encoder-code-sha256", required=True)
    tokens.set_defaults(run=make_tokens)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
