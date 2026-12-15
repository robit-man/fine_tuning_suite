"""Fit a causal spectral residual from pairs of plain and laughed readings."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np
import torch

from admit_whisper_word_pairs import supported_words
from audit_chunk_seams import SAMPLE_RATE, pcm16
from audit_opening_breath import digest, read_pinned, words, write_json


HOP = 480
GROUPS = 8
MEL_BINS = 80
DB_PER_LOG_AMPLITUDE = 20 / np.log(10)
MAX_DB = 1.5
RIDGE = 0.3


@dataclass
class WordTarget:
    pair: dict
    index: int
    features: np.ndarray
    target: np.ndarray
    emitted: np.ndarray
    interval: np.ndarray


def band_shape(mel):
    bands = mel.T.reshape(-1, GROUPS, MEL_BINS // GROUPS).mean(axis=2)
    return bands - bands.mean(axis=1, keepdims=True)


def waveform_mel(path, checksum):
    from vllm_omni.model_executor.models.cosyvoice3.utils import mel_spectrogram

    pcm = pcm16(path, checksum)
    audio = torch.from_numpy(pcm).float()[None]
    return mel_spectrogram(
        audio, n_fft=1920, num_mels=MEL_BINS, sampling_rate=SAMPLE_RATE, hop_size=HOP,
        win_size=1920, fmin=0, fmax=None, center=False,
    )[0].numpy()


def feature_grid(mel, level_floor):
    shape = band_shape(mel)
    previous = np.vstack((shape[0], shape[:-1]))
    level = mel.mean(axis=0)
    activity = np.clip((level - level_floor) / 1.5, 0, 1)
    features = np.column_stack((np.ones(len(shape)), shape, shape - previous))
    return features, activity


def weights_for(actors, identifiers):
    words_per_script = Counter(identifiers)
    scripts_per_actor = Counter(dict(zip(identifiers, actors, strict=True)).values())
    weight = np.array([
        1 / (words_per_script[script] * scripts_per_actor[actor])
        for script, actor in zip(identifiers, actors, strict=True)
    ])
    return weight / weight.sum()


def estimate(x, y, weight):
    penalty = np.eye(x.shape[1]) * RIDGE
    penalty[0, 0] = 0.01
    return np.linalg.solve(x.T @ (weight[:, None] * x) + penalty, x.T @ (weight[:, None] * y))


def residual_bins(mel, checkpoint, strength):
    """Use only the current and prior native mel frame at any render position."""
    if not 0 <= strength <= 1:
        raise ValueError("Strength must be between zero and one")
    if strength == 0:
        return np.zeros_like(mel)
    features, activity = feature_grid(mel, checkpoint["native_log_amplitude_floor"])
    bands = features @ np.asarray(checkpoint["coefficients"])
    centers = (np.arange(GROUPS) + .5) * (MEL_BINS / GROUPS) - .5
    bins = np.stack([np.interp(np.arange(MEL_BINS), centers, row) for row in bands])
    bins -= bins.mean(axis=1, keepdims=True)
    cap = MAX_DB / DB_PER_LOG_AMPLITUDE
    return (strength * np.clip(bins, -cap, cap) * activity[:, None]).T.astype(mel.dtype)


def read_clocks(folder, pins, domain):
    ctc = read_pinned(folder / "ctc/summary.json", pins[f"{domain}_ctc"])
    whisper = read_pinned(folder / "whisper.json", pins[f"{domain}_whisper"])
    if (
        [ctc["device"], whisper["device"]] != ["cpu", "cpu"]
        or ctc["input_sha256"] != digest(folder / "ctc-input.json")
        or whisper["catalog_sha256"] != digest(folder / "whisper-input.json")
    ):
        raise ValueError(f"Expected independent CPU word timings for {domain}")
    return {row["parent"]: row for row in ctc["rows"]}, {row["id"]: row for row in whisper["rows"]}


def interior(interval, n):
    left, right = interval["start_s"], interval["end_s"]
    trim = min(.025, (right - left) / 5)
    times = (np.arange(n) + .5) * HOP / SAMPLE_RATE
    return (times >= left + trim) & (times <= right - trim)


def pairs_for(root, pins):
    plan = read_pinned(root / "plan.json", pins["plan"])
    mel_archive = read_pinned(root / "mels/summary.json", pins["mels"])
    mels = {row["id"]: row for row in mel_archive["rows"]}
    clocks = {
        domain: read_clocks(root / folder, pins, domain)
        for domain, folder in (("human", "human"), ("native", "native-audit"))
    }
    registered = plan["rows"]
    if {pair["split"] for pair in registered} != {"train", "dev"}:
        raise ValueError("Fit requires a registered held-out validation cohort")
    for field in ("speaker", "text"):
        train = {pair[field] for pair in registered if pair["split"] == "train"}
        dev = {pair[field] for pair in registered if pair["split"] == "dev"}
        if train & dev:
            raise ValueError(f"Train and validation share a {field}")
    for number, pair in enumerate(registered, 1):
        arrays, anchors = {}, {}
        emitted = None
        for domain, (ctc, whisper) in clocks.items():
            for role in ("neutral", "directed"):
                take_id = f'{pair["id"]}-{role}' if domain == "human" else pair["native"][role]
                if domain == "human":
                    file, checksum = (pair[domain][role][key] for key in ("file", "sha256"))
                    path = Path(file)
                else:
                    path = root / "capture" / f"{take_id}.wav"
                    checksum = mels[take_id]["waveform_sha256"]
                    if role == "directed":
                        mel_path = root / "mels" / f"{take_id}.npy"
                        if digest(mel_path) != mels[take_id]["mel_sha256"]:
                            raise ValueError(f"Native mel digest changed for {take_id}")
                        emitted = np.load(mel_path, allow_pickle=False)
                        if (*emitted.shape, emitted.shape[1] * HOP) != (
                            *mels[take_id]["mel_shape"], mels[take_id]["pcm_samples"]
                        ) or emitted.shape[0] != MEL_BINS or not np.isfinite(emitted).all():
                            raise ValueError(f"Invalid native mel and PCM clock for {take_id}")
                if checksum != ctc[take_id]["hash"] or checksum != whisper[take_id]["input_sha256"]:
                    raise ValueError(f"Independent clocks did not measure the pinned WAV for {take_id}")
                key = domain, role
                arrays[key] = band_shape(waveform_mel(path, checksum))
                anchors[key] = supported_words(pair["text"], ctc[take_id], whisper[take_id])
        print(f"{number}/{len(registered)} {pair['id']} verified", flush=True)
        yield pair, arrays, anchors, emitted


def word_rows(pairs, floor):
    result, coverage = [], []
    for pair, arrays, anchors, emitted in pairs:
        features, activity = feature_grid(emitted, floor)
        start, end = pair["scope"]
        common = sorted(set(range(start, end)).intersection(*anchors.values()))
        used = 0
        for index in common:
            spans = {key: interior(item[index], len(arrays[key])) for key, item in anchors.items()}
            where = interior(anchors[("native", "directed")][index], len(features))
            if not where.any() or any(not mask.any() for mask in spans.values()):
                continue
            shape = {key: arrays[key][mask].mean(axis=0) for key, mask in spans.items()}
            target = shape[("human", "directed")] - shape[("human", "neutral")]
            observed = shape[("native", "directed")] - shape[("native", "neutral")]
            result.append(WordTarget(
                pair, index, (features[where] * activity[where, None]).mean(axis=0),
                target - observed, emitted, where,
            ))
            used += 1
        coverage.append({
            "id": pair["id"], "speaker": pair["speaker"], "split": pair["split"],
            "words_in_span": end - start, "common_words": used,
        })
    return result, coverage


def compare(rows, checkpoint, constant):
    result = []
    by_take = {}
    for row in rows:
        pair, index = row.pair, row.index
        if pair["id"] not in by_take:
            variants = (
                ("half", checkpoint, .5), ("full", checkpoint, 1.), ("constant", constant, 1.)
            )
            by_take[pair["id"]] = {
                name: band_shape(residual_bins(row.emitted, model, strength))
                for name, model, strength in variants
            }
        result.append({
            "id": pair["id"], "speaker": pair["speaker"], "index": index,
            "word": words(pair["text"])[index],
            "stock_mae_db": float(np.mean(abs(row.target)) * DB_PER_LOG_AMPLITUDE),
            **{
                f"{name}_mae_db": float(np.mean(abs(row.target - delta[row.interval].mean(axis=0)))
                                        * DB_PER_LOG_AMPLITUDE)
                for name, delta in by_take[pair["id"]].items()
            },
        })
    return result


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Word-aligned fitting uses an explicit CPU scope")
    torch.set_num_threads(1)
    pins = read_pinned(args.pins, args.pins_sha256)
    pairs = list(pairs_for(args.root, pins))
    train_levels = np.concatenate([
        emitted.mean(axis=0) for pair, _, _, emitted in pairs if pair["split"] == "train"
    ])
    floor = float(np.quantile(train_levels, .1))
    rows, coverage = word_rows(pairs, floor)
    train = [row for row in rows if row.pair["split"] == "train"]
    dev = [row for row in rows if row.pair["split"] == "dev"]
    if len(train) < GROUPS or not dev:
        raise ValueError("Insufficient independent word matches for the spectral fit")
    weight = weights_for([row.pair["speaker"] for row in train], [row.pair["id"] for row in train])
    x = np.stack([row.features for row in train])
    y = np.stack([row.target for row in train])
    coefficients = estimate(x, y, weight)
    intercept = np.zeros_like(coefficients)
    intercept[0] = estimate(x[:, :1], y, weight)[0]
    checkpoint = {
        "schema": "phosphor-laugh-word-mel-ridge-v1", "pins_sha256": args.pins_sha256,
        "source_sha256": digest(Path(__file__)), "native_log_amplitude_floor": floor,
        "coefficients": coefficients.tolist(), "ridge": RIDGE, "limit_db": MAX_DB,
    }
    args.out.mkdir(mode=0o700)
    write_json(args.out / "weights.json", checkpoint)
    write_json(args.out / "comparison.json", {
        "scope": "Predicted held-out word spectral changes before original HiFT and recognition",
        "weights_sha256": digest(args.out / "weights.json"),
        "coverage": coverage,
        "train": compare(train, checkpoint, {**checkpoint, "coefficients": intercept}),
        "dev": compare(dev, checkpoint, {**checkpoint, "coefficients": intercept}),
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "pins", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--pins-sha256", required=True)
    run(parser.parse_args())
