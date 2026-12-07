"""Train and compare offline breath readouts on timed human audio and native replies."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median
import tarfile

import joblib
import numpy as np
from scipy.signal import resample_poly
from sklearn.ensemble import HistGradientBoostingClassifier
import soundfile
import torch

from audit_opening_breath import digest, read_pinned, write_json


RATE = 24_000
HOP = RATE // 100
FRAMES_PER_SECOND = RATE // HOP
MIN_EVENT_FRAMES = 8
CALIBRATION_FALSE_LIMIT = .05
UPSTREAM_THRESHOLD = .064
UPSTREAM_MIN_EVENT_FRAMES = 21
OPENING_FRAMES = 150
PROTECTED_WORD_MARGIN = 12


def waveform(source):
    audio, rate = soundfile.read(source, dtype="float32")
    if rate != RATE or audio.ndim != 1 or len(audio) < HOP or not np.isfinite(audio).all():
        raise ValueError("expected finite 24 kHz mono speech")
    return audio


def reference_rows(archive, annotations):
    with annotations.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = {row["path"]: json.loads(row["breath"]) for row in rows}
    if not labels or len(labels) != len(rows):
        raise ValueError("the publisher annotations need unique recording IDs")
    remaining = set(labels)
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            path = Path(member.name)
            if not member.isfile() or path.suffix != ".wav" or path.stem not in labels:
                continue
            if path.stem not in remaining:
                raise ValueError(f"duplicate publisher waveform {path.stem}")
            parts = path.stem.split("_")
            if len(parts) != 4 or tuple(path.parts[-3:-1]) != tuple(parts[:2]):
                raise ValueError(f"waveform identity does not match archive path: {path}")
            remaining.remove(path.stem)
            with source.extractfile(member) as stream:
                wav = stream.read()
            audio = waveform(io.BytesIO(wav))
            clock = [(round(start * FRAMES_PER_SECOND), round(end * FRAMES_PER_SECOND))
                     for start, end in labels[path.stem]]
            previous_end = 0
            for start, end in clock:
                if not previous_end <= start < end <= len(audio) // HOP:
                    raise ValueError(f"invalid or overlapping manual annotation for {path.stem}")
                previous_end = end
            yield path.stem, parts[0], audio, sha256(wav).hexdigest(), clock
    if remaining:
        raise ValueError(f"publisher audio missing for {len(remaining)} labels")


def causal_features(audio):
    """Frame i uses only complete PCM through (i + 1) * HOP."""
    width = HOP * 4
    padded = np.pad(audio, (width - HOP, 0), mode="edge")
    current = np.lib.stride_tricks.sliding_window_view(padded, width)[::HOP]
    current = current - current.mean(axis=1, keepdims=True)
    spectrum = np.abs(np.fft.rfft(current * np.hanning(width), axis=1)) ** 2 + 1e-12
    power = spectrum.sum(axis=1)
    bins = np.fft.rfftfreq(width, 1 / RATE)
    boundaries = (0, 250, 600, 1200, 2400, 4000, 6500, 9000, 12001)
    tonal = np.fft.irfft(spectrum, axis=1)
    energy = np.log10(np.mean(current ** 2, axis=1) + 1e-12)
    energy_history = np.lib.stride_tricks.sliding_window_view(np.pad(energy, (49, 0), mode="edge"), 50)
    local = np.column_stack((
        energy, energy - energy_history.max(axis=1), energy_history.mean(axis=1),
        np.mean(np.signbit(current[:, 1:]) != np.signbit(current[:, :-1]), axis=1),
        np.exp(np.log(spectrum).mean(axis=1)) / spectrum.mean(axis=1),
        np.max(tonal[:, 48:321], axis=1) / tonal[:, 0],
        *(np.log(spectrum[:, (bins >= low) & (bins < high)].sum(axis=1) / power)
          for low, high in zip(boundaries[:-1], boundaries[1:], strict=True)),
    ))
    history = np.maximum(0, np.arange(len(local))[:, None] - np.array([0, 4, 12]))
    return local[history].reshape(len(local), -1).astype(np.float32)


class PublishedDetector:
    def __init__(self, weights):
        import librosa
        import torchaudio
        from modules import DetectionNet, feature_extractor

        self.model = DetectionNet().eval().cpu()
        state = torch.load(weights, weights_only=True, map_location="cpu")
        self.model.load_state_dict(state["model"], strict=True)
        self.extract = feature_extractor
        self.versions = {"torch": torch.__version__, "torchaudio": torchaudio.__version__,
                         "librosa": librosa.__version__}

    @torch.inference_mode()
    def __call__(self, audio):
        signal = resample_poly(audio, 2, 3)
        features, lengths = self.extract(signal)
        scores = self.model(features, lengths)[0].numpy()
        if len(scores) < len(audio) // HOP or not np.isfinite(scores).all():
            raise ValueError("published detector returned an incomplete score clock")
        return scores[:len(audio) // HOP]


def intervals(scores, threshold, minimum=MIN_EVENT_FRAMES):
    edges = np.flatnonzero(np.diff(np.r_[False, scores >= threshold, False]))
    return [(int(start), int(end)) for start, end in edges.reshape(-1, 2) if end - start >= minimum]


def matches(expected, predicted):
    candidates = []
    for i, (start, end) in enumerate(expected):
        for j, (left, right) in enumerate(predicted):
            overlap = min(end, right) - max(start, left)
            if overlap > 0:
                jaccard = overlap / (max(end, right) - min(start, left))
                if jaccard >= .5:
                    candidates.append((jaccard, i, j))
    source, detections, errors = set(), set(), []
    for _, i, j in sorted(candidates, reverse=True):
        if i in source or j in detections:
            continue
        source.add(i)
        detections.add(j)
        errors.append(abs(expected[i][0] - predicted[j][0]) * 10)
    return errors


def metrics(rows, score, threshold, minimum=MIN_EVENT_FRAMES):
    totals = Counter(breath_events=0, detections=0, matches=0, no_breath_clips=0, false_no_breath_clips=0)
    errors = []
    for row in rows:
        expect = row["events"]
        found = intervals(row[score], threshold, minimum)
        event_errors = matches(expect, found)
        totals["breath_events"] += len(expect)
        totals["detections"] += len(found)
        totals["matches"] += len(event_errors)
        totals["no_breath_clips"] += not expect
        totals["false_no_breath_clips"] += not expect and bool(found)
        errors.extend(event_errors)
    return {**totals, "median_matched_onset_error_ms": median(errors) if errors else None}


def choose_threshold(development):
    arms = [(step / 100, metrics(development, "causal", step / 100)) for step in range(2, 101, 2)]
    eligible = [(threshold, result) for threshold, result in arms
                if result["false_no_breath_clips"] <= CALIBRATION_FALSE_LIMIT * result["no_breath_clips"]]
    return max(eligible, key=lambda arm: (arm[1]["matches"], -arm[1]["detections"], arm[0]))


def derive_native_pins(args, pins):
    timing = read_pinned(args.icsi / "timing.json", pins["icsi_timing"]["sha256"])
    catalog = read_pinned(args.icsi / "manifest.json", timing["manifest_sha256"])
    selected = {row["id"]: row for row in catalog["samples"] if row["split"] == "test"}
    for row in timing["rows"]:
        if row["split"] != "test":
            continue
        sample = selected.pop(row["id"])
        if (sample["speaker_id"], sample["session_id"]) != (row["speaker"], row["meeting"]):
            raise ValueError("the ICSI speaker and meeting split changed")
        asset = sample["audio"]
        yield {
            "source": "icsi", "id": row["id"], "role": row["role"], "path": args.icsi / asset["path"],
            "sha256": asset["sha256"], "word_frame": row["first_word_onset_sample_24k"] // HOP,
        }
    if selected:
        raise ValueError("ICSI words did not cover the test subset")
    root = Path(pins["generated"]["path"])
    report = read_pinned(root, pins["generated"]["sha256"])
    for row in report["rows"]:
        stock = row["arms"]["stock"]
        yield {
            "source": "native", "id": row["id"], "role": row["role"], "path": root.parent / stock["file"],
            "sha256": stock["sha256"], "reference": row["reference"], "both_first": stock["both_first"],
            "both_unrecoverable_first": stock["both_unrecoverable_first"],
        }


def transfer(args, pins, published, model, threshold):
    results = []
    for row in derive_native_pins(args, pins):
        path = row.pop("path")
        if digest(path) != row["sha256"]:
            raise ValueError(f"changed transfer recording: {path.name}")
        audio = waveform(path)[:OPENING_FRAMES * HOP]
        bounds = {
            "causal": intervals(model.predict_proba(causal_features(audio))[:, 1], threshold),
            "published_prefix": intervals(published(audio), UPSTREAM_THRESHOLD),
        }
        counts = {}
        if "word_frame" in row and row["word_frame"] < len(audio) // HOP:
            word = row["word_frame"]
            counts = {name: {"preword_candidate": any(end <= word - PROTECTED_WORD_MARGIN for _, end in events),
                             "crosses_protected_word": any(end > word - PROTECTED_WORD_MARGIN for _, end in events)}
                      for name, events in bounds.items()}
        results.append({**row, "intervals_10ms": bounds, "icsi_timing_diagnostic": counts})
    return results


def run(args):
    import sklearn

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    pins = read_pinned(args.pins, args.pins_sha256)
    for asset in pins.values():
        if digest(Path(asset["path"])) != asset["sha256"]:
            raise ValueError(f"source changed at {asset['path']}")
    from modules import __file__ as upstream_source

    if Path(upstream_source).resolve() != Path(pins["published_source"]["path"]).resolve():
        raise ValueError("use the registered upstream implementation")
    args.out.mkdir(mode=0o700)
    published = PublishedDetector(pins["published_weights"]["path"])
    train_data, train_labels, dev, heldout = [], [], [], []
    speaker_owners = {}
    for source, rows in (("dev", dev), ("test", heldout)):
        annotation = Path(pins[f"{source}_annotation"]["path"])
        with annotation.open(newline="") as stream:
            speakers = {row["path"].split("_")[0] for row in csv.DictReader(stream)}
        validation = set(sorted(speakers, key=lambda x: sha256(("breath-calibration:" + x).encode()).digest())[:10])
        for index, (identifier, speaker, audio, wav_sha, events) in enumerate(
                reference_rows(pins[f"{source}_audio"]["path"], annotation), 1):
            if speaker_owners.setdefault(speaker, source) != source:
                raise ValueError("published annotation splits share a speaker")
            features = causal_features(audio)
            if source == "dev" and speaker not in validation:
                targets = np.zeros(len(features), dtype=bool)
                for start, end in events:
                    targets[start:end] = True
                selected = targets | (np.arange(len(targets)) % 4 == index % 4)
                train_data.append(features[selected])
                train_labels.append(targets[selected])
            rows.append({"id": identifier, "speaker": speaker, "sha256": wav_sha, "events": events,
                         "published": published(audio), "features": features,
                         "partition": "fit" if source == "dev" and speaker not in validation else source})
            if index % 100 == 0:
                print(f"{source} {index} recordings verified and scored", flush=True)
    model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=30,
                                           l2_regularization=2, random_state=20261207)
    train_x, train_y = np.concatenate(train_data), np.concatenate(train_labels)
    model.fit(train_x, train_y)
    validation = [row for row in dev if row["partition"] == "dev"]
    for row in dev + heldout:
        row["causal"] = model.predict_proba(row.pop("features"))[:, 1]
    threshold, dev_scores = choose_threshold(validation)
    joined = transfer(args, pins, published, model, threshold)
    joblib.dump({"model": model, "threshold": threshold, "minimum_event_frames": MIN_EVENT_FRAMES,
                 "input_rate_hz": RATE, "hop_samples": HOP}, args.out / "causal-breath.joblib")
    result = {
        "scope": "Offline human breath annotation and transfer to archived original Talker replies. Published Respiro uses full context.",
        "input_sha256": args.pins_sha256, "versions": {**published.versions, "scikit_learn": sklearn.__version__},
        "train_rows": int(len(train_y)), "train_positive_rows": int(train_y.sum()), "threshold": threshold,
        "published_threshold": UPSTREAM_THRESHOLD, "published_same_minimum_frames": MIN_EVENT_FRAMES,
        "dev_causal": dev_scores, "dev_published": metrics(validation, "published", UPSTREAM_THRESHOLD),
        "test_causal": metrics(heldout, "causal", threshold),
        "test_published": metrics(heldout, "published", UPSTREAM_THRESHOLD),
        "test_published_sample_recipe": metrics(heldout, "published", UPSTREAM_THRESHOLD, UPSTREAM_MIN_EVENT_FRAMES),
        "rows": [{**{k: v for k, v in row.items() if k not in {"causal", "published"}},
                  "published_events": intervals(row["published"], UPSTREAM_THRESHOLD),
                  "causal_events": intervals(row["causal"], threshold)} for row in dev + heldout],
        "transfer": joined,
    }
    write_json(args.out / "result.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pins", required=True, type=Path)
    parser.add_argument("--pins-sha256", required=True)
    parser.add_argument("--icsi", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args())
