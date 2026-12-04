"""Fit a frozen Sophon-to-Qwen pre-projector affine on a pinned LibriSpeech subset."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from probe_audio_representation import MEL_HOP, RATE, check_sha, load_qwen, load_sophon, sha_bytes, sha_file

MANIFEST_SHA = "8f4cb139e0477262918c64e0b211bc893e5af180a0f25ab0c3929b57bfe9eee3"
SEED = 20261204
DURATION_FRAMES = (320, 480, 640, 800)
PER_DURATION = {"train": 16, "validation": 4}
RIDGE_SCALE = 0.05
SHUFFLES = 4
COSINE_MARGIN = 0.05
MSE_REDUCTION = 0.10
SOURCE_WIDTH = 896
TARGET_WIDTH = 1280


@dataclass(frozen=True)
class Clip:
    id: str
    speaker: str
    path: Path
    sha256: str
    source_frames: int
    mel_frames: int


def select_clips(manifest: Path) -> dict[str, list[Clip]]:
    check_sha(manifest, MANIFEST_SHA)
    audio_dir = (manifest.parent / "audio").resolve(strict=True)
    splits = {split: [] for split in PER_DURATION}
    seen = set()
    speakers = {}
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            split, identifier, speaker, audio_hash = (row[key] for key in ("split", "id", "group_id", "sha256"))
            if row["source"] != "LibriSpeech train-clean-100" or not identifier.startswith(f"{speaker}-"):
                raise ValueError("manifest has an unexpected source or speaker ID")
            if audio_hash in seen or speakers.setdefault(speaker, split) != split:
                raise ValueError("duplicate recording or a speaker assigned to both splits")
            seen.add(audio_hash)
            splits[split].append(row)
    if {split: len(rows) for split, rows in splits.items()} != {"train": 5000, "validation": 512}:
        raise ValueError("unexpected split sizes in the pinned manifest")
    selection = {}
    for split, size in PER_DURATION.items():
        selected = []
        used_speakers = set()
        for frames in reversed(DURATION_FRAMES):
            ranked = sorted(
                (row for row in splits[split] if row["frames"] >= frames * MEL_HOP),
                key=lambda row: sha_bytes(f"{SEED}:{split}:{frames}:{row['id']}".encode("ascii")),
            )
            cell = []
            for row in ranked:
                if row["group_id"] in used_speakers:
                    continue
                path = Path(row["audio"]).resolve(strict=True)
                if path.parent != audio_dir or path.name != f"{row['id']}.flac":
                    raise ValueError("selected file is not in the manifest's pinned audio tree")
                cell.append(Clip(row["id"], row["group_id"], path, row["sha256"], row["frames"], frames))
                used_speakers.add(row["group_id"])
                if len(cell) == size:
                    break
            if len(cell) != size:
                raise ValueError(f"too few eligible {split} speakers for {frames} mel frames")
            selected.extend(cell)
        selection[split] = selected
    return selection


def _json_digest(value) -> str:
    return sha_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _array_digest(array: np.ndarray) -> str:
    return sha_bytes(np.asarray(array, dtype="<f4").tobytes(order="C"))


def extract_features(clips: list[Clip], sophon_processor, sophon, qwen_extractor, qwen):
    import soundfile as sf
    import torch

    from training_suite.models.acoustic_input import encode_qwen_waveform

    source, target, rows = [], [], []
    with torch.inference_mode():
        for clip in clips:
            check_sha(clip.path, clip.sha256)
            original, rate = sf.read(clip.path, dtype="float32")
            if rate != RATE or original.shape != (clip.source_frames,):
                raise ValueError("decoded audio differs from the pinned mono 16 kHz frame count")
            length = clip.mel_frames * MEL_HOP
            start = (len(original) - length) // 2
            waveform = original[start:start + length]
            if start < 0 or len(waveform) != length or not np.isfinite(waveform).all():
                raise ValueError("invalid matched center crop")
            native = sophon_processor.audio_features([waveform])
            if native["audio_lens"].tolist() != [clip.mel_frames]:
                raise ValueError("Sophon audio processor changed the intended crop length")
            s = sophon(native["audio_values"], audio_len=native["audio_lens"]).last_hidden_state[0].numpy()
            q = encode_qwen_waveform(waveform, qwen_extractor, qwen, pre_proj1=True).numpy()
            if s.shape != (len(q), SOURCE_WIDTH) or q.shape[1] != TARGET_WIDTH:
                raise ValueError("native paired frames or capture widths differ")
            if not np.isfinite(s).all() or not np.isfinite(q).all():
                raise ValueError("nonfinite frozen encoder features")
            source.append(s)
            target.append(q)
            rows.append({
                "id_sha256": sha_bytes(clip.id.encode("ascii")), "speaker_sha256": sha_bytes(clip.speaker.encode("ascii")),
                "audio_sha256": clip.sha256, "source_samples": clip.source_frames,
                "crop_offset_samples": start, "crop_samples": length, "crop_waveform_sha256": _array_digest(waveform),
                "mel_frames": clip.mel_frames, "paired_feature_frames": len(s),
                "sophon_feature_sha256": _array_digest(s), "qwen_feature_sha256": _array_digest(q),
            })
            if len(rows) % 4 == 0:
                print(f"Encoded {len(rows)}/{len(clips)} clips", flush=True)
    return source, target, rows


def duration_derangement(durations: list[int], rng: np.random.Generator) -> np.ndarray:
    """Swap entire training utterances only within equal-length strata."""
    assignment = np.arange(len(durations))
    for duration in sorted(set(durations)):
        block = np.flatnonzero(np.asarray(durations) == duration)
        if len(block) < 2:
            raise ValueError("each training duration needs multiple waveform groups")
        shuffled = rng.permutation(block)
        while np.any(shuffled == block):
            shuffled = rng.permutation(block)
        assignment[block] = shuffled
    return assignment


def fit_maps(source: list[np.ndarray], target: list[np.ndarray], durations: list[int]):
    if len(source) != len(target) or len(source) != len(durations):
        raise ValueError("paired inputs require one duration per clip")
    if any(len(x) != len(y) for x, y in zip(source, target, strict=True)):
        raise ValueError("the training encoders emitted different frame counts")
    x, y = np.concatenate(source).astype(np.float64), np.concatenate(target).astype(np.float64)
    x_mean, y_mean = x.mean(0), y.mean(0)
    x -= x_mean
    gram = x.T @ x
    alpha = float(RIDGE_SCALE * np.trace(gram) / len(x_mean))
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("regularized fit requires nonconstant finite training features")
    gram.flat[:: len(x_mean) + 1] += alpha
    factor = cho_factor(gram, check_finite=True)
    rng = np.random.default_rng(SEED)
    identity = np.arange(len(source))

    def solve(expected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # All assignments use the same target frame multiset and therefore the same train mean.
        weight = cho_solve(factor, x.T @ (expected - y_mean))
        bias = y_mean - x_mean @ weight
        return weight.T.astype(np.float32, order="C"), bias.astype(np.float32)

    affine = solve(y)
    controls = []
    assignments = []
    for _ in range(SHUFFLES):
        permutation = duration_derangement(durations, rng)
        if any(len(source[i]) != len(target[j]) for i, j in zip(identity, permutation, strict=True)):
            raise ValueError("within-duration shuffle moved an utterance with incompatible frame count")
        controls.append(solve(np.concatenate([target[j] for j in permutation]).astype(np.float64)))
        assignments.append(permutation.tolist())
    return affine, controls, y_mean.astype(np.float32), alpha, assignments


def validation_metrics(source: list[np.ndarray], targets: list[np.ndarray], weight: np.ndarray, bias: np.ndarray):
    rows = []
    for features, target in zip(source, targets, strict=True):
        prediction = (features @ weight.T + bias).astype(np.float64)
        target = target.astype(np.float64)
        denominator = np.linalg.norm(prediction, axis=1) * np.linalg.norm(target, axis=1)
        if np.any(denominator == 0):
            raise ValueError("validation cosine is undefined for zero-norm frames")
        rows.append({
            "cosine": float((np.einsum("ij,ij->i", prediction, target) / denominator).mean()),
            "mse": float(np.square(prediction - target).mean()),
            "target_mean_square": float(np.square(target).mean()),
            "frames": len(target),
        })
    macro = {key: float(np.mean([row[key] for row in rows])) for key in ("cosine", "mse", "target_mean_square")}
    macro["rmse"] = macro["mse"] ** 0.5
    macro["relative_rmse"] = (macro["mse"] / macro["target_mean_square"]) ** 0.5
    return {"clip_macro": macro, "per_clip": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "sophon-thinker", "sophon-source", "source-manifest", "qwen-snapshot", "qwen-gguf", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.threads <= 8:
        parser.error("threads must be in 1..8")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import torch
    from safetensors.numpy import load_file, save_file

    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    print("Verifying LibriSpeech split provenance", flush=True)
    clips = select_clips(args.manifest)
    print("Loading the original Sophon and Qwen towers", flush=True)
    processor, sophon, sophon_pin = load_sophon(args.sophon_thinker, args.sophon_source, args.source_manifest)
    extractor, qwen, qwen_pin = load_qwen(args.qwen_snapshot, args.qwen_gguf)
    features = {}
    for split, selected in clips.items():
        print(f"Encoding {split}", flush=True)
        features[split] = extract_features(selected, processor, sophon, extractor, qwen)
    x, y, train_receipt = features["train"]
    xv, yv, validation_receipt = features["validation"]
    print("Fitting real and duration-matched shuffled affines", flush=True)
    affine, controls, mean, alpha, assignments = fit_maps(x, y, [clip.mel_frames for clip in clips["train"]])
    data = {"train": train_receipt, "validation": validation_receipt}
    handle = args.out / "affine.safetensors"
    lineage = {
        "schema": "robit.sophon-to-qwen-preprojector-affine.v1",
        "formula": "torch.nn.functional.linear(sophon_post_ln_post_frames, weight, bias)",
        "input_width": SOURCE_WIDTH, "output_width": TARGET_WIDTH,
        "input_stage": sophon_pin["capture"], "output_stage": qwen_pin["capture"],
        "dtype": "float32", "sample_rate_hz": RATE,
        "seed": SEED, "fit": {"ridge_scale": RIDGE_SCALE, "alpha": alpha, "intercept_penalized": False},
        "source_manifest_sha256": MANIFEST_SHA,
        "training_data_sha256": _json_digest(train_receipt),
        "validation_data_sha256": _json_digest(validation_receipt),
        "models": {"sophon": sophon_pin, "qwen": qwen_pin},
        "code": {"probe_sha256": sha_file(Path(__file__)),
                 "frozen_encoder_probe_sha256": sha_file(Path(__file__).with_name("probe_audio_representation.py"))},
    }
    lineage_sha = _json_digest(lineage)
    save_file({"weight": affine[0], "bias": affine[1]}, str(handle), metadata={
        "schema": lineage["schema"], "lineage_sha256": lineage_sha, "training_data_sha256": lineage["training_data_sha256"],
    })
    loaded = load_file(str(handle))
    if not np.array_equal(loaded["weight"], affine[0]) or not np.array_equal(loaded["bias"], affine[1]):
        raise ValueError("serialized affine differs from the fitted tensors")
    mapping_sha = sha_file(handle)
    config = {**lineage, "lineage_sha256": lineage_sha, "mapping_sha256": mapping_sha}
    (args.out / "affine_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    results = {
        "affine": validation_metrics(xv, yv, loaded["weight"], loaded["bias"]),
        "training_target_mean": validation_metrics(xv, yv, np.zeros_like(loaded["weight"]), mean),
        "within_duration_utterance_shuffle": [validation_metrics(xv, yv, *control) for control in controls],
    }
    reference = [results["training_target_mean"]["clip_macro"],
                 *(control["clip_macro"] for control in results["within_duration_utterance_shuffle"])]
    actual = results["affine"]["clip_macro"]
    delta = actual["cosine"] - max(item["cosine"] for item in reference)
    reduction = 1 - actual["mse"] / min(item["mse"] for item in reference)
    receipt = {
        "schema": "robit.sophon-to-qwen-preprojector-affine-fit.v1",
        "mapping_sha256": mapping_sha, "lineage_sha256": lineage_sha,
        "device": "cpu", "threads": args.threads, "data": data,
        "packages": {p: version(p) for p in ("torch", "transformers", "gguf", "safetensors", "numpy",
                                           "scipy", "soundfile")},
        "selection": {"seed": SEED, "waveforms_per_duration": PER_DURATION, "exact_mel_frame_durations": DURATION_FRAMES,
                      "policy": "one recording per speaker; seeded rank, longest duration first; pinned original split",
                      "frame_counts": {split: sum(row["paired_feature_frames"] for row in rows)
                                       for split, rows in data.items()},
                      "speaker_counts": {split: len({row["speaker_sha256"] for row in rows})
                                         for split, rows in data.items()}},
        "controls": {"shuffle_group_index_assignments": assignments,
                     "paired_frames": "duration-stratified whole utterance swaps with no unchanged pair",
                     "mean": "mean of Qwen training frames"},
        "validation": results,
        "probe_threshold": {"cosine_margin_minimum": COSINE_MARGIN, "mse_reduction_minimum": MSE_REDUCTION,
                            "basis": "versus strongest control per metric on clip-macro validation metrics",
                            "observed_cosine_margin": delta, "observed_mse_reduction": reduction,
                            "met": delta >= COSINE_MARGIN and reduction >= MSE_REDUCTION},
        "limitations": "Single LibriSpeech source and small fixed sample. Pre-projector agreement only; no ASR or MMAU evaluation.",
    }
    if any(len(set(Counter(row["mel_frames"] for row in rows).values())) != 1 for rows in data.values()):
        raise ValueError("validation receipt unexpectedly lost duration balance")
    (args.out / "fit.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"artifacts": str(args.out), "validation": actual, "probe_threshold": receipt["probe_threshold"]}))


if __name__ == "__main__":
    main()
