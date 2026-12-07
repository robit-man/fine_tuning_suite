"""Measure the original HiFT against log-mels extracted from held-out human speech."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import wave

SAMPLE_RATE = 24_000
HOP = 480


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"input digest mismatch for {path}")


def render(args):
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from torchaudio.functional import resample

    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not gpu or not gpu.startswith("GPU-") or "," in gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("the HiFT run requires exactly one broker-scoped CUDA device")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    verify(args.audit, args.audit_sha256)
    verify(args.corpus, args.corpus_sha256)
    audit = json.loads(args.audit.read_bytes())
    revision = subprocess.check_output(["git", "-C", args.upstream, "rev-parse", "HEAD"], text=True).strip()
    if revision != audit["source_revision"] or args.snapshot.name != audit["model"]["revision"]:
        raise ValueError("HiFT requires the original audited source and model revisions")
    for filename, digest in audit["upstream_sources"].items():
        verify(args.upstream / "sophon_expressive" / filename, digest)
    weights = args.snapshot / "e2" / "hift.safetensors"
    verify(weights, audit["assets"]["e2/hift.safetensors"]["sha256"])

    sys.path.insert(0, str(args.upstream))
    from sophon_expressive.e2_model import build_hift

    feature_module = importlib.import_module("vllm_omni.model_executor.models.cosyvoice3.utils")
    verify(Path(feature_module.__file__), args.mel_source_sha256)
    mel_spectrogram = feature_module.mel_spectrogram
    vocoder = build_hift()
    vocoder.load_state_dict(load_file(weights, device="cpu"), strict=True)
    vocoder = vocoder.cuda().eval().requires_grad_(False)

    corpus = json.loads(args.corpus.read_bytes())
    rows = sorted((row for row in corpus["samples"] if row["split"] == "dev" and row["language"] == "en"),
                  key=lambda row: (row["audio"]["sha256"], row["id"]))[:args.cases]
    if len(rows) != args.cases or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("the held-out human cohort cannot supply the requested distinct cases")
    args.out.mkdir(mode=0o700)
    run = {
        "scope": "complete-feature native HiFT diagnostic using measured human audio and fixed weights",
        "gpu_uuid": gpu, "weight_sha256": sha256(weights), "upstream_revision": revision, "model": audit["model"],
        "corpus": str(args.corpus.resolve()), "corpus_sha256": args.corpus_sha256,
        "mel_source_sha256": args.mel_source_sha256, "torch": torch.__version__,
        "vllm_omni": importlib.metadata.version("vllm-omni"), "sampler": "ascending source WAV digest",
        "seed": args.seed, "cases": [row["id"] for row in rows], "sample_rate_hz": SAMPLE_RATE,
        "mel_bins": 80, "mel_hop_samples": HOP,
        "arms": ["source_24k_mels", "prompt_frontend_mels"],
    }
    (args.out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    # The official voice frontend performs the 16 kHz round trip before extracting the mel prompt.
    def measure_mel(signal):
        return mel_spectrogram(signal, n_fft=1920, num_mels=80, sampling_rate=SAMPLE_RATE,
                               hop_size=HOP, win_size=1920, fmin=0, fmax=None, center=False)

    root = args.corpus.resolve().parent
    with (args.out / "waveforms.jsonl").open("x", encoding="utf-8", buffering=1) as ledger, torch.inference_mode():
        for index, row in enumerate(rows):
            sample_id = row["id"]
            source = (root / row["audio"]["path"]).resolve(strict=True)
            if not source.is_relative_to(root) or Path(sample_id).name != sample_id:
                raise ValueError("unsafe corpus path or sample ID")
            verify(source, row["audio"]["sha256"])
            with wave.open(str(source), "rb") as pcm:
                if (pcm.getnchannels(), pcm.getsampwidth(), pcm.getframerate(), pcm.getnframes()) != (
                    1, 2, SAMPLE_RATE, row["audio"]["frames"],
                ):
                    raise ValueError(f"unexpected held-out waveform layout for {sample_id}")
                signal = torch.from_numpy(np.frombuffer(pcm.readframes(pcm.getnframes()), dtype="<i2").astype(np.float32))
            signal = signal.unsqueeze(0).cuda() / 32768
            source_mel = measure_mel(signal)
            prompt_mel = measure_mel(resample(resample(signal, SAMPLE_RATE, 16_000), 16_000, SAMPLE_RATE))
            arms = {}
            for arm, features in zip(run["arms"], (source_mel, prompt_mel), strict=True):
                torch.cuda.manual_seed(args.seed + index)
                torch.cuda.synchronize()
                start = perf_counter()
                output, _ = vocoder.inference(features, finalize=True)
                torch.cuda.synchronize()
                elapsed = perf_counter() - start
                if output.shape != (1, features.shape[-1] * HOP) or not torch.isfinite(output).all():
                    raise RuntimeError(f"invalid output waveform for {sample_id} in {arm}")
                rendered_features = measure_mel(output)
                common = min(source_mel.shape[-1], rendered_features.shape[-1])
                spectral_error = (source_mel[..., :common] - rendered_features[..., :common]).abs().mean().item()
                audio = (output.squeeze(0).mul(32768).round().clamp(-32768, 32767).cpu().numpy().astype("<i2"))
                dest = args.out / f"{sample_id}-{arm}.wav"
                with wave.open(str(dest), "wb") as pcm:
                    pcm.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                    pcm.writeframes(audio.tobytes())
                arms[arm] = {"file": dest.name, "sha256": sha256(dest), "samples": len(audio),
                             "mel_rows": int(features.shape[-1]), "source_log_mel_mae": spectral_error,
                             "render_s": round(elapsed, 6)}
            result = {"id": sample_id, "speaker": row["speaker_id"], "reference": row["text_verbatim"],
                      "source": str(source), "source_sha256": row["audio"]["sha256"],
                      "source_samples": row["audio"]["frames"], "arms": arms}
            print(json.dumps(result, ensure_ascii=False), file=ledger)
            print(f"{index + 1}/{len(rows)} {sample_id}", flush=True)
            if index == 0:
                (args.out / "ready").touch()
    (args.out / "completed").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "upstream", "snapshot", "corpus", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("audit-sha256", "corpus-sha256", "mel-source-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    if args.cases < 1 or args.memory_mib < 1:
        parser.error("case count and leased memory budget must be positive")
    render(args)


if __name__ == "__main__":
    main()
