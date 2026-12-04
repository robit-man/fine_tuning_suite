"""Compare frozen Qwen3-Omni and Sophon ASR features on identical MMAU Mini audio."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from math import gcd
from pathlib import Path

import numpy as np

RATE = 16000
MEL_HOP = 160
DURATIONS = (400, 640, 800, 1120)  # In mel frames. All are whole Sophon input token steps.
PER_CELL = 3
BINS = 12
SEED = 20261203
NULL_DRAWS = 999
SOPHON_SOURCE = "2eddefbdee84fe32e4b27b8c1b67b5e3af0e68b6"
SOPHON_CHECKPOINT = "adventists-ai/Sophon-Realtime-4B-E2E"
SOPHON_REVISION = "a22679ad0017328835854d262e73679ef85b3429"
QWEN_REVISION = "26291f793822fb6be9555850f06dfe95f2d7e695"
QWEN_META = {
    "config.json": "eab5093d47807aaf894119506b238b2b1cee70d08456e894fee9a012d88f2e0d",
    "preprocessor_config.json": "b10e27fd4542cf89ec7145942b87f3e65408d4e9f9d031a29acdd293c15fb3fc",
}
DONOR_SHA256 = "1104376db833f1e89c84834144ac3863340c2cd1ddaeddb39cb0247fb5c20c8d"
SOURCE_NAMES = (
    "configuration_qwen3_asr_encoder.py",
    "modeling_qwen3_asr_encoder.py",
    "processing.py",
)


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_sha(path: Path, expected: str) -> str:
    actual = sha_file(path)
    if actual != expected:
        raise ValueError(f"the SHA-256 for {path} differs from its pin")
    return actual


@dataclass(frozen=True)
class Recording:
    domain: str
    id_sha256: str
    audio_sha256: str
    audio: bytes
    format: str
    original_frames: int
    sample_rate: int


def pick_recordings(parquet: Path) -> list[tuple[Recording, int, np.ndarray, int, int]]:
    """Sample distinct audio, keeping only a bounded shortlist per domain and duration."""
    import soundfile as sf

    from training_suite.evals.mmau_mini import DOMAINS, iter_samples

    shortlists = {(domain, frames): [] for domain in DOMAINS for frames in DURATIONS}
    seen_audio = set()
    for sample in iter_samples(parquet):
        audio_sha = sha_bytes(sample.audio)
        if audio_sha in seen_audio:
            continue
        seen_audio.add(audio_sha)
        info = sf.info(io.BytesIO(sample.audio))
        available = info.frames * RATE // info.samplerate
        sample_hash = sha_bytes(sample.id.encode("ascii"))
        priority = sha_bytes(f"{SEED}:{sample_hash}".encode("ascii"))
        candidate = Recording(sample.domain, sample_hash, audio_sha, sample.audio, sample.audio_format,
                              info.frames, info.samplerate)
        for frames in DURATIONS:
            if available < frames * MEL_HOP:
                continue
            pool = shortlists[sample.domain, frames]
            pool.append((priority, candidate))
            pool.sort(key=lambda item: item[0])
            del pool[len(DURATIONS) * PER_CELL:]
    selected = []
    used = set()
    for domain in DOMAINS:
        for frames in reversed(DURATIONS):
            cell = []
            for _, recording in shortlists[domain, frames]:
                if recording.audio_sha256 in used:
                    continue
                crop = waveform_for(recording, frames)
                if crop is None:
                    continue
                cell.append((recording, frames, *crop))
                used.add(recording.audio_sha256)
                if len(cell) == PER_CELL:
                    break
            if len(cell) != PER_CELL:
                raise ValueError(f"not enough distinct {domain} recordings for {frames} mel frames")
            selected.extend(cell)
    return selected


def waveform_for(recording: Recording, frames: int) -> tuple[np.ndarray, int, int] | None:
    from scipy.signal import resample_poly
    import soundfile as sf

    audio, rate = sf.read(io.BytesIO(recording.audio), dtype="float32", always_2d=True)
    if rate != recording.sample_rate:
        raise RuntimeError("decoded sample rate differs from the selection metadata")
    mono = audio.mean(axis=1)
    if rate != RATE:
        divisor = gcd(rate, RATE)
        mono = resample_poly(mono, RATE // divisor, rate // divisor)
    length = frames * MEL_HOP
    if len(mono) < length:
        return None
    offset = (len(mono) - length) // 2
    waveform = np.asarray(mono[offset:offset + length], dtype="<f4")
    if not np.isfinite(waveform).all():
        raise ValueError("decoded audio is nonfinite")
    return waveform, offset, len(audio)


def pool_bins(features: np.ndarray, bins: int = BINS) -> np.ndarray:
    if features.ndim != 2 or features.shape[0] < bins or not np.isfinite(features).all():
        raise ValueError("expected a finite feature sequence with at least one frame per time bin")
    return np.stack([block.mean(axis=0, dtype=np.float64) for block in np.array_split(features, bins)])


def unit_gram(features: np.ndarray) -> np.ndarray:
    """Frobenius-normalized Gram matrix using feature centering over the observations."""
    centered = features.astype(np.float64) - features.mean(axis=0, dtype=np.float64)
    gram = centered @ centered.T
    norm = np.linalg.norm(gram)
    if not norm > 0 or not np.isfinite(norm):
        raise ValueError("centered linear CKA requires finite nonconstant representations")
    return gram / norm


def _cka(qwen_gram: np.ndarray, sophon_gram: np.ndarray) -> float:
    return float(np.einsum("ij,ij->", qwen_gram, sophon_gram))


def duration_permutation(groups: list[tuple[str, int]], rng: np.random.Generator) -> np.ndarray:
    blocks = {}
    for index, group in enumerate(groups):
        blocks.setdefault(group, []).append(index)
    out = np.arange(len(groups))
    for block in blocks.values():
        out[block] = rng.permutation(block)
    return out


def null_summary(observed: float, scores: list[float]) -> dict:
    reference = np.asarray(scores)
    distribution = np.quantile(reference, [0.025, 0.5, 0.975])
    return {
        "draws": len(reference), "p_upper_monte_carlo": float((1 + (reference >= observed).sum()) / (1 + len(reference))),
        "q025": float(distribution[0]), "median": float(distribution[1]), "q975": float(distribution[2]),
    }


def compare(qwen: np.ndarray, sophon: np.ndarray, groups: list[tuple[str, int]], draws: int = NULL_DRAWS) -> dict:
    if qwen.shape[:2] != sophon.shape[:2] or len(groups) != len(qwen) or draws < 1:
        raise ValueError("expected matching clip/time axes, one stratum per clip, and positive null draws")
    clip_count, bins, _ = qwen.shape
    rng = np.random.default_rng(SEED)
    time = np.arange(bins)
    indices = np.arange(clip_count)[:, None] * bins
    shuffled_clips = [duration_permutation(groups, rng) for _ in range(draws)]
    shuffled_times = [(indices + np.stack([rng.permutation(time) for _ in groups])).ravel() for _ in range(draws)]
    results = {}
    for key, x, y, clip_level in (
        ("clip_means", qwen.mean(1), sophon.mean(1), True),
        ("time_bins", qwen, sophon, False),
        ("clip_demeaned_time_bins", qwen - qwen.mean(1, keepdims=True),
         sophon - sophon.mean(1, keepdims=True), False),
    ):
        q, s = unit_gram(x.reshape(-1, x.shape[-1])), unit_gram(y.reshape(-1, y.shape[-1]))
        observed = _cka(q, s)
        null = {}
        permutations = shuffled_clips if clip_level else [(p[:, None] * bins + time).ravel() for p in shuffled_clips]
        scores = [_cka(q, s[np.ix_(p, p)]) for p in permutations]
        null["within_domain_exact_duration_clip_permutation"] = null_summary(observed, scores)
        if not clip_level:
            scores = [_cka(q, s[np.ix_(p, p)]) for p in shuffled_times]
            null["independent_within_clip_time_bin_permutation"] = null_summary(observed, scores)
        results[key] = {"observed": observed, "observations": len(q), "null": null}
    return results


def load_sophon(thinker: Path, source: Path, manifest: Path):
    import torch
    from safetensors import safe_open
    from transformers import WhisperFeatureExtractor

    git = ["git", "-C", str(source)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    swift_rel = Path("finetune/sophon_swift")
    if revision != SOPHON_SOURCE:
        raise ValueError("Sophon checkout differs from the pinned source")
    source_hashes = {}
    for name in (*SOURCE_NAMES, "__init__.py", "modeling_duplexjev.py"):
        relative = swift_rel / name
        source_hashes[name] = check_sha(
            source / relative, sha_bytes(subprocess.check_output([*git, "show", f"{revision}:{relative}"])),
        )
    sys.path.insert(0, str(source / "finetune"))
    from sophon_swift.configuration_qwen3_asr_encoder import Qwen3ASREncoderConfig
    from sophon_swift.modeling_qwen3_asr_encoder import Qwen3ASREncoder
    from sophon_swift.processing import SophonRealtimeProcessor

    model = json.loads(manifest.read_text())["hub"][SOPHON_CHECKPOINT]
    if model["revision"] != SOPHON_REVISION:
        raise ValueError("Sophon inventory differs from the pinned revision")
    inventory = model["sha256_inventory"]
    cfg_file = thinker / "config.json"
    index_file = thinker / "model.safetensors.index.json"
    config_sha = check_sha(cfg_file, inventory["thinker/config.json"]["sha256"])
    index_sha = check_sha(index_file, inventory["thinker/model.safetensors.index.json"]["sha256"])
    config = json.loads(cfg_file.read_text())
    audio_config = dict(config["audio_config"])
    audio_type = audio_config.pop("model_type")
    if audio_type != Qwen3ASREncoderConfig.model_type:
        raise ValueError("unexpected Sophon audio encoder architecture")
    mapping = {key: shard for key, shard in json.loads(index_file.read_text())["weight_map"].items()
               if key.startswith("audio_tower.")}
    if len(mapping) != 297:
        raise ValueError("expected exactly 297 original Sophon audio_tower tensors")
    state = {}
    fingerprint = hashlib.sha256()
    shards = {}
    dtype_counts = Counter()
    for shard in sorted(set(mapping.values())):
        path = thinker / shard
        record = inventory[f"thinker/{shard}"]
        if path.stat().st_size != record["size"]:
            raise ValueError(f"serialized shard size differs from the pinned inventory for {shard}")
        shards[shard] = {"size": record["size"], "checkpoint_inventory_sha256": record["sha256"]}
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in sorted(name for name, file in mapping.items() if file == shard):
                value = handle.get_tensor(key)
                dtype_counts[str(value.dtype)] += 1
                fingerprint.update(json.dumps([key, str(value.dtype), list(value.shape)]).encode())
                fingerprint.update(value.contiguous().view(torch.uint8).numpy())
                state[key.removeprefix("audio_tower.")] = value.to(torch.float32)
    with torch.device("meta"):
        encoder = Qwen3ASREncoder(Qwen3ASREncoderConfig(**audio_config))
    encoder.load_state_dict(state, strict=True, assign=True)
    encoder.requires_grad_(False).eval()
    feature_extractor = WhisperFeatureExtractor.from_pretrained(thinker, local_files_only=True)
    processor = SophonRealtimeProcessor(
        None, feature_extractor, stack_factor=config["stack_factor"], audio_token_index=config["audio_token_index"],
        encoder_ds_factor=encoder.config.encoder_ds_factor,
    )
    return processor, encoder, {
        "source_revision": revision, "source_files_sha256": source_hashes, "checkpoint_revision": SOPHON_REVISION,
        "config_sha256": config_sha, "weight_index_sha256": index_sha, "shards": shards,
        "shard_check": "pinned index and serialized shard size; extracted tensor bytes hashed",
        "raw_tensor_count": len(state), "raw_tensor_sha256": fingerprint.hexdigest(),
        "raw_dtypes": dict(dtype_counts), "feature_extractor_sha256": sha_file(thinker / "preprocessor_config.json"),
        "capture": "audio_tower last_hidden_state after ln_post, before stacking or projection",
    }


def load_qwen(snapshot: Path, projector: Path):
    import torch
    from transformers import AutoFeatureExtractor

    from training_suite.training.omni_encoder_bridge import load_omni_audio_encoder_from_gguf

    snapshot = snapshot.resolve(strict=True)
    if snapshot.name != QWEN_REVISION:
        raise ValueError("expected the pinned Qwen3-Omni model configuration")
    metadata = {key: check_sha(snapshot / key, value) for key, value in QWEN_META.items()}
    projector_sha = check_sha(projector, DONOR_SHA256)
    extractor = AutoFeatureExtractor.from_pretrained(snapshot, local_files_only=True)
    encoder, receipt = load_omni_audio_encoder_from_gguf(
        projector, omni_source=str(snapshot), dtype=torch.float32, device="cpu",
    )
    if receipt["mapped_parameter_tensors"] != 525:
        raise ValueError("expected all 525 mapped legacy Qwen audio tensors")
    return extractor, encoder, {
        **receipt, "checkpoint_revision": QWEN_REVISION, "metadata_sha256": metadata, "gguf_sha256": projector_sha,
        "capture": "post-ln_post immediately before pretrained proj1",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("parquet", "sophon-thinker", "sophon-source", "source-manifest", "qwen-snapshot", "qwen-gguf", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.threads <= 8:
        parser.error("threads must be in 1..8")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import torch

    from training_suite.evals.mmau_mini import DOMAINS, MMAU_TEST_MINI
    from training_suite.models.acoustic_input import encode_qwen_waveform

    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    print("Selecting pinned, distinct recordings", flush=True)
    samples = pick_recordings(args.parquet)
    print("Loading the original Sophon ASR tower", flush=True)
    sophon_processor, sophon, sophon_pin = load_sophon(args.sophon_thinker, args.sophon_source, args.source_manifest)
    print("Loading the pinned legacy Qwen audio tower", flush=True)
    qwen_extractor, qwen, qwen_pin = load_qwen(args.qwen_snapshot, args.qwen_gguf)
    rows, groups, qwen_pooled, sophon_pooled = [], [], [], []
    with torch.inference_mode():
        for number, (recording, frames, waveform, offset, decoded_frames) in enumerate(samples, 1):
            native = sophon_processor.audio_features([waveform])
            reference = qwen_extractor(
                [waveform], sampling_rate=RATE, return_tensors="pt", return_attention_mask=True,
                truncation=False, padding=True,
            )
            if tuple(native["audio_lens"].tolist()) != (frames,) or int(reference.attention_mask.sum()) != frames:
                raise ValueError("native processor mel length changed on an exactly aligned crop")
            if reference.input_features.shape != native["audio_values"].shape:
                raise ValueError("native processors disagree on packed mel shape")
            mel_delta = float((reference.input_features - native["audio_values"]).abs().max())
            q = encode_qwen_waveform(waveform, qwen_extractor, qwen, pre_proj1=True)
            s = sophon(native["audio_values"], audio_len=native["audio_lens"]).last_hidden_state[0]
            qwen_pooled.append(pool_bins(q.numpy()))
            sophon_pooled.append(pool_bins(s.numpy()))
            groups.append((recording.domain, frames))
            rows.append({
                "id_sha256": recording.id_sha256, "audio_sha256": recording.audio_sha256,
                "domain": recording.domain, "format": recording.format, "source_rate": recording.sample_rate,
                "source_declared_frames": recording.original_frames, "source_decoded_frames": decoded_frames,
                "start_sample": offset, "samples": len(waveform),
                "waveform_float32_sha256": sha_bytes(waveform.tobytes()),
                "mel_frames": frames, "mel_feature_max_abs_delta": mel_delta,
                "qwen_shape": list(q.shape), "sophon_shape": list(s.shape),
            })
            print(f"{number}/{len(samples)} {recording.domain} {frames} {tuple(q.shape)} {tuple(s.shape)}", flush=True)
    qwen_array, sophon_array = np.stack(qwen_pooled), np.stack(sophon_pooled)
    matrices = {
        domain: _cka(unit_gram(qwen_array[index].mean(1)), unit_gram(sophon_array[index].mean(1)))
        for domain in DOMAINS
        for index in [np.array([group[0] == domain for group in groups])]
    }
    report = {
        "schema": "robit.sophon.audio-representation-probe.v1",
        "probe_sha256": sha_file(Path(__file__)),
        "dataset": {"repository": MMAU_TEST_MINI.repo, "revision": MMAU_TEST_MINI.revision,
                    "sha256": MMAU_TEST_MINI.sha256, "use": "frozen inference only"},
        "execution": {"device": "cpu", "dtype": "float32", "threads": args.threads, "seed": SEED,
                      "packages": {p: version(p) for p in ("torch", "transformers", "gguf", "safetensors", "numpy",
                                                          "scipy", "soundfile", "pyarrow")}},
        "qwen": qwen_pin, "sophon": sophon_pin,
        "method": {"clips_per_domain_duration": PER_CELL, "mel_frames_by_duration": DURATIONS, "bins_per_clip": BINS,
                   "sample_rate": RATE, "crop": "centered, identical mono resampled float32 waveform",
                   "selection": "distinct recording bytes; SHA-seeded priority within domain and duration capacity",
                   "similarity": "centered linear CKA on clip means and normalized-time bin means"},
        "clips": rows, "metrics": compare(qwen_array, sophon_array, groups), "domain_clip_mean_cka": matrices,
        "limitations": [
            "Exploratory 36-clip benchmark subsample with center crops and no task prediction or fitting.",
            "GGUF donor quantization may contribute to differences from the stock Hugging Face Qwen tower.",
            "Time bins are correlated within clip and are not independent examples. Temporal nulls disrupt continuity.",
            "High-dimensional clip-mean CKA has a finite-sample baseline. The matched null controls domain and duration.",
            "Feature similarity can reflect shared audio front ends or low-level acoustics.",
        ],
    }
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, sort_keys=True)
        file.write("\n")


if __name__ == "__main__":
    main()
