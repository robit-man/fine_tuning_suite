"""Fill the native acoustic feature cache for more manifest clips, under the exact identity of an existing cache.

The identity is recomputed the way probe_native_embedding.py computed it; the run refuses to start unless it
matches --expect-identity, and unless re-encoding an already-cached clip reproduces the stored features.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor-config", type=Path, required=True)
    parser.add_argument("--donor-projector", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--expect-identity", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import soundfile
    import torch
    from safetensors.torch import load_file
    from transformers import AutoFeatureExtractor

    from training_suite.models.acoustic_input import encode_qwen_waveform
    from training_suite.training.acoustic_feature_cache import AcousticFeatureCache
    from training_suite.training.omni_encoder_bridge import load_omni_audio_encoder_from_gguf

    dtype = torch.bfloat16
    extractor = AutoFeatureExtractor.from_pretrained(args.donor_config, local_files_only=True)
    identity = {
        "donor_config_sha256": digest(args.donor_config / "config.json"),
        "audio_projector_sha256": digest(args.donor_projector),
        "processor_sha256": hashlib.sha256(extractor.to_json_string().encode()).hexdigest(),
        "capture": "before_second_projection", "torch": torch.__version__,
        "cuda_compute_capability": torch.cuda.get_device_capability(),
        "transformers": version("transformers"), "dtype": str(dtype), "sample_rate_hz": 16_000,
        "teacher_resampler": {"scipy": version("scipy"), "soundfile": version("soundfile")},
    }
    sha = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if sha != args.expect_identity:
        raise SystemExit(f"feature identity {sha} differs from the cache {args.expect_identity}: {identity}")
    encoder, _ = load_omni_audio_encoder_from_gguf(args.donor_projector, omni_source=str(args.donor_config),
                                                   dtype=dtype, device="cuda:0")
    cache = AcousticFeatureCache(args.cache, extractor_sha256=sha, output_width=1280)
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]

    @torch.no_grad()
    def encode(path):
        wav, rate = soundfile.read(path, dtype="float32")
        if rate != 16_000:
            raise ValueError("expected 16 kHz mono")
        return encode_qwen_waveform(wav, extractor, encoder)

    cached = [row for row in rows if (cache.directory / f"{row['sha256']}.safetensors").exists()]
    if not cached:
        raise SystemExit("no already-cached clip to reproduce")
    stored = load_file(str(cache.directory / f"{cached[0]['sha256']}.safetensors"))["features"].float()
    fresh = encode(Path(cached[0]["audio"])).float().cpu()
    drift = (stored - fresh).abs().max().item() if stored.shape == fresh.shape else float("inf")
    if drift > 0.05:
        raise SystemExit(f"re-encoding a cached clip drifted by {drift}")
    added = 0
    for index, row in enumerate(rows):
        if not (cache.directory / f"{row['sha256']}.safetensors").exists():
            cache.get(Path(row["audio"]), audio_sha256=row["sha256"], encode=encode)
            added += 1
        if index % 250 == 0:
            print(json.dumps({"row": index, "added": added}), flush=True)
    args.out.write_text(json.dumps({"identity": sha, "rows": len(rows), "added": added,
                                    "reproduction_max_abs_drift": drift}, indent=1) + "\n")


if __name__ == "__main__":
    main()
