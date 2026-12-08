"""Compare a strictly causal pretrained speech frontend with the ICSI floor control."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from safetensors import safe_open
from transformers import Wav2Vec2Config
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2FeatureEncoder

from fit_icsi_dense_floor import CANDIDATE, EVENT_WINDOW_MS, LOOKBACK_MS, assess, decision_windows, evaluate, train
from fit_icsi_floor_proposers import stream_proposals, temporal_prefix
from fit_icsi_stream_floor import FRAME, LEAD, RATE, SileroSpeechProbability, annotated_clips, partitions, series, verified_assets
from tool_horizon_recording import file_sha, write_json


HISTORY_FRAMES = 4
PROJECTED_CHANNELS = 32
SEED = 20261207


def input_width(kernels, strides):
    width, step = 1, 1
    for kernel, stride in zip(kernels, strides, strict=True):
        width += (kernel - 1) * step
        step *= stride
    return width, step


def causal_windows(audio, stops, width):
    """Every convolution is limited to samples available at its own endpoint."""
    samples = np.frombuffer(audio, dtype="<i2")
    ends = stops * FRAME
    if np.any(ends < width) or np.any(ends > len(samples)):
        raise ValueError("pretrained feature window falls outside the completed audio prefix")
    data = samples[ends[:, None] - width + np.arange(width)].astype(np.float32) / 32768
    return (data - data.mean(axis=1, keepdims=True)) / np.sqrt(data.var(axis=1, keepdims=True) + 1e-7)


def load_frontend(weights, config_hash, weights_hash):
    config_path = weights / "config.json"
    tensor_path = weights / "model.safetensors"
    if file_sha(config_path) != config_hash or file_sha(tensor_path) != weights_hash:
        raise ValueError("pretrained acoustic frontend pins differ")
    config = Wav2Vec2Config.from_json_file(str(config_path))
    width, shift = input_width(config.conv_kernel, config.conv_stride)
    if shift != FRAME:
        raise ValueError("pretrained frontend stride differs from the pinned detector frame")
    encoder = Wav2Vec2FeatureEncoder(config).eval()
    prefix = "wav2vec2.feature_extractor."
    with safe_open(tensor_path, framework="pt", device="cpu") as source:
        tensors = {key.removeprefix(prefix): source.get_tensor(key) for key in source.keys() if key.startswith(prefix)}
    encoder.load_state_dict(tensors, strict=True)
    projection = np.random.default_rng(SEED).standard_normal((config.conv_dim[-1], PROJECTED_CHANNELS), dtype=np.float32)
    projection /= np.linalg.norm(projection, axis=0)
    return encoder, width, torch.from_numpy(projection)


def matched_features(args, archived, encoder, width, projection):
    acts, assignment = partitions(args.index, args.split)
    assets = verified_assets(args.index, args.inventory)
    reference = {row["id"]: row for row in archived["rows"]}
    rows, base, acoustic, owners, times = [], [], [], [], []
    removed = Counter()
    vad = SileroSpeechProbability(args.vad)
    for number, (source, caller, partner, end) in enumerate(annotated_clips(acts, assignment, assets, removed), 1):
        old = reference[source["act_id"]]
        truth = (
            sha256(caller).hexdigest(), sha256(partner).hexdigest(), assignment[source["meeting"]],
            source["label"] == "floor_grab", (end - LEAD) * 1000 / RATE,
        )
        if truth != tuple(old[key] for key in ("caller_pcm_sha256", "floor_pcm_sha256", "split", "target", "annotation_end_ms")):
            raise ValueError(f"the frozen audio, timing or speaker split changed for {source['act_id']}")
        vad.reset()
        _, activity = stream_proposals(caller, vad)
        original = np.column_stack((series(caller), activity))
        positions = [(frame, onset, (frame * FRAME - LEAD) * 1000 / RATE)
                     for frame, onset in decision_windows(original, None)
                     if -LOOKBACK_MS <= (frame * FRAME - LEAD) * 1000 / RATE <= EVENT_WINDOW_MS]
        if [time for _, _, time in positions] != [time for time, _ in old["logits"][CANDIDATE]]:
            raise ValueError(f"the pretrained probe changes the registered decision clocks for {old['id']}")
        if positions:
            final_frames = np.asarray([frame for frame, _, _ in positions])
            history = final_frames[:, None] - np.arange(HISTORY_FRAMES - 1, -1, -1)
            endpoints, inverse = np.unique(history, return_inverse=True)
            short_pcm = causal_windows(caller, endpoints, width)
            with torch.inference_mode():
                features = encoder(torch.from_numpy(short_pcm))
                if features.shape[-1] != 1:
                    raise ValueError("each independently normalized window must contain exactly one complete encoder frame")
                features = (features[:, :, 0] @ projection).numpy()
            history_features = features[inverse].reshape(len(positions), -1)
            base.extend(temporal_prefix(original, frame, onset) for frame, onset, _ in positions)
            acoustic.extend(history_features)
            owners.extend([len(rows)] * len(positions))
            times.extend(time for _, _, time in positions)
        rows.append(old)
        if number % 250 == 0:
            print(f"{number}/{len(reference)} complete events", flush=True)
    if len(rows) != len(reference) or {row["id"] for row in rows} != reference.keys() or dict(removed) != archived["excluded"]:
        raise ValueError("the pretrained probe changed the archived event inventory")
    return rows, np.asarray(base), np.asarray(acoustic), np.asarray(owners), np.asarray(times)


def run(args):
    for path, expected in ((args.archived, args.archived_sha256), (args.control, args.control_sha256)):
        if file_sha(path) != expected:
            raise ValueError(f"the archived dense comparator changed: {path}")
    archived = json.loads(args.archived.read_text())
    control = joblib.load(args.control)["model"]
    if not callable(getattr(control, "decision_function", None)):
        raise ValueError("the archived checkpoint lacks its fitted floor classifier")
    pins = {name: file_sha(getattr(args, name)) for name in ("index", "split", "inventory", "vad")}
    if pins != archived["inputs"]:
        raise ValueError("use the frozen ICSI inventory, label split and detector")
    encoder, width, projection = load_frontend(args.weights, args.config_sha256, args.weights_sha256)
    identity = {"inputs": pins, "archived_sha256": args.archived_sha256, "control_sha256": args.control_sha256,
                "feature_code_sha256": file_sha(Path(__file__)), "weights_sha256": args.weights_sha256,
                "config_sha256": args.config_sha256}
    args.out.mkdir(mode=0o700, exist_ok=args.resume)
    if (args.out / "result.json").exists():
        raise FileExistsError("the completed floor comparator output already exists")
    identity_file = args.out / "feature-recipe.json"
    if identity_file.exists():
        if not args.resume or json.loads(identity_file.read_text()) != identity:
            raise ValueError("extraction inputs changed since the previous attempt")
    else:
        write_json(identity_file, identity)
    archive = args.out / "causal-features.npz"
    digest_file = args.out / "causal-features.sha256"
    rows = archived["rows"]
    if archive.is_file() and digest_file.is_file():
        if file_sha(archive) != digest_file.read_text().strip():
            raise ValueError("saved causal features failed their digest check")
        with np.load(archive, allow_pickle=False) as saved:
            base, extra, owners, times = (saved[key] for key in ("base", "extra", "owners", "times"))
    else:
        extracted, base, extra, owners, times = matched_features(args, archived, encoder, width, projection)
        if [row["id"] for row in extracted] != [row["id"] for row in rows]:
            raise ValueError("the archived event order differs from the extracted features")
        partial = archive.with_suffix(".tmp")
        with partial.open("wb") as destination:
            np.savez(destination, base=base, extra=extra, owners=owners, times=times)
        partial.replace(archive)
        digest_file.write_text(file_sha(archive) + "\n")
    reference, ref_start, ref_logits = evaluate(rows, (base, owners, times), control)
    if not np.allclose([logit for _, _, logit in ref_logits],
                       [logit for row in rows for _, logit in row["logits"][CANDIDATE]], rtol=0, atol=1e-10):
        raise ValueError("archived control logits did not reproduce on the matched inputs")
    extended = np.column_stack((base, extra))
    model, training = train(rows, (extended, owners, times))
    cutoff, start, _ = evaluate(rows, (extended, owners, times), model)
    joblib.dump({"classifier": model, "projection": projection.numpy(), "frontend_width": width,
                 "frontend_sha256": args.weights_sha256, "cutoff": cutoff, "history_frames": HISTORY_FRAMES},
                args.out / "causal-pretrained-floor.joblib")
    for row, old, result in zip(rows, ref_start, start, strict=True):
        row["decision_ms"]["archived_every_frame"] = float(old) if np.isfinite(old) else None
        row["decision_ms"][CANDIDATE] = float(result) if np.isfinite(result) else None
    splits = {}
    for split in ("calibration", "test"):
        selected = [row for row in rows if row["split"] == split]
        splits[split] = {
            "pretrained_plus_archived_features": assess(selected),
            "archived_every_frame": archived["results"][split],
        }
    write_json(args.out / "result.json", {
        "scope": "Offline ICSI speaker-disjoint development using the previously evaluated split. "
                 "Each Wav2Vec2 convolution uses only its own fully received PCM window.",
        "inputs": pins, "archived_report_sha256": args.archived_sha256, "archived_control_sha256": args.control_sha256,
        "frontend_config_sha256": args.config_sha256, "frontend_weights_sha256": args.weights_sha256,
        "frontend_window_samples": width, "history_frames": HISTORY_FRAMES,
        "windows": len(owners), "training": training, "archived_cutoff": reference, "calibration_cutoff": cutoff,
        "results": splits, "rows": [{key: value for key, value in row.items() if key != "logits"} for row in rows],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "split", "inventory", "vad", "archived", "control", "weights", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("archived", "control", "config", "weights"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--resume", action="store_true", help="Reuse a matching completed feature extraction")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args)


if __name__ == "__main__":
    main()
