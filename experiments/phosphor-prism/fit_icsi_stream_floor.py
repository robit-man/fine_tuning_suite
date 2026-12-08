"""Fit floor control on speaker-disjoint MRDA audio using streaming VAD triggers."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import wave

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit_ami_backchannels import FRAME, LEAD, RATE, TAIL, TOLERANCE, digest
from audit_icsi_floor_audio import verified_assets
from probe_recorded_floor_context import FALSE_CUT_LIMIT, FILTERS, threshold
from training_suite.sophon_vad import SileroSpeechProbability, SophonVoiceBoundaries


WAIT_MS = (0, 80, 160)
CAUSAL_FRAME_MS = FRAME * 1_000 // RATE
WINDOW = np.hanning(FRAME)


def partitions(index, split_file):
    spec = json.loads(split_file.read_text())
    if spec["annotation_index_sha256"] != digest(index):
        raise ValueError("split does not describe this pinned ICSI annotation index")
    source = json.loads(index.read_text())
    assignments = {}
    participants = {}
    if spec["splits"].keys() != {"train", "calibration", "test"}:
        raise ValueError("expected separate train, calibration, and test groups")
    for name, split in spec["splits"].items():
        participants[name] = {speaker for meeting in split["meetings"]
                              for speaker in source["meetings"][meeting]["speaker_ids"]}
        if participants[name] != set(split["speakers"]):
            raise ValueError("a meeting speaker inventory differs from the split receipt")
        for meeting in split["meetings"]:
            if meeting in assignments:
                raise ValueError("a meeting belongs to multiple partitions")
            assignments[meeting] = name
    if any(participants[left] & participants[right] for left, right in combinations(participants, 2)):
        raise ValueError("speaker IDs overlap between floor control partitions")
    return source["rows"], assignments


def read_clip(asset, first, samples):
    path, total = asset
    if first < 0 or first + samples > total:
        return None
    with wave.open(str(path), "rb") as stream:
        if stream.getparams()[:3] != (1, 2, RATE) or stream.getnframes() != total:
            raise ValueError(f"headset format differs from inventory: {path.name}")
        stream.setpos(first)
        audio = stream.readframes(samples)
    if len(audio) != 2 * samples:
        raise ValueError(f"truncated headset: {path.name}")
    return audio


def vad_triggers(audio, model):
    vad = SileroSpeechProbability(model)
    gates = {ms: SophonVoiceBoundaries(lambda _: predictions, start_ms=ms) for ms in (64, 128)}
    starts = {ms: [] for ms in gates}
    activity = []
    probability = 0.0
    for seq, start in enumerate(range(0, len(audio), 2 * FRAME)):
        pcm = audio[start:start + 2 * FRAME]
        predictions = vad(pcm)
        if predictions:
            probability = predictions[-1]
        activity.append(probability)
        for ms, gate in gates.items():
            starts[ms].extend(event.detected_at_seq + 1 for event in gate.feed(seq, pcm)
                              if event.kind == "speech_started")
    return starts, np.asarray(activity)


def series(audio):
    frames = np.frombuffer(audio, dtype="<i2").astype(np.float32).reshape(-1, FRAME) / 32768
    power = np.abs(np.fft.rfft(frames * WINDOW, n=512)) ** 2
    bands = [np.log1p(power[:, mask].sum(axis=1)) for mask in FILTERS]
    return np.column_stack([*bands, np.log1p(np.linalg.norm(frames, axis=1))])


def describe(frames, stop):
    recent = frames[stop - 8:stop]
    previous = frames[stop - 16:stop - 8]
    change = recent.mean(axis=0) - previous.mean(axis=0)
    return np.concatenate((recent.mean(axis=0), recent.std(axis=0), recent.max(axis=0), change))


def annotated_clips(rows, assignments, assets, excluded):
    for row in rows:
        meeting = row["meeting"]
        if meeting not in assignments:
            continue
        if len(row["other_channels"]) != 1:
            excluded["not_one_current_partner"] += 1
            continue
        actor_key = meeting, row["channel"]
        floor_key = meeting, row["other_channels"][0]
        if actor_key not in assets or floor_key not in assets:
            excluded["missing_publisher_channel"] += 1
            continue
        origin = round(row["start_s"] * RATE) - LEAD
        actor = read_clip(assets[actor_key], origin, LEAD + TAIL)
        floor = read_clip(assets[floor_key], origin, LEAD + TAIL)
        if actor is None or floor is None:
            excluded["outside_headset_window"] += 1
            continue
        yield row, actor, floor, round(row["end_s"] * RATE) - origin


def collect(rows, assignments, assets, vad, *, caller_prefix=None):
    examples, excluded = [], Counter()
    actor_features, floor_features, owners, times = [], [], [], []
    for row, actor, floor, end in annotated_clips(rows, assignments, assets, excluded):
        meeting = row["meeting"]
        starts, activity = vad_triggers(actor, vad)
        # The annotations associate emitted VAD starts with the labeled event for scoring.
        # The delay schedule, acoustic features, and model do not receive the annotation clock.
        first = {ms: next((step for step in seq if LEAD - TOLERANCE <= step * FRAME <= end + TOLERANCE), None)
                 for ms, seq in starts.items()}
        actor_window = np.column_stack((series(actor), activity))
        floor_window = series(floor)
        for wait in WAIT_MS:
            if first[64] is None:
                break
            stop = first[64] + wait // CAUSAL_FRAME_MS
            if stop > len(actor_window):
                continue
            features = (describe(actor_window, stop) if caller_prefix is None
                        else caller_prefix(actor_window, stop, first[64]))
            actor_features.append(features.ravel())
            floor_features.append(describe(floor_window, stop))
            owners.append(len(examples))
            times.append((stop * FRAME - LEAD) * 1_000 / RATE)
        examples.append({"id": row["act_id"], "meeting": meeting, "split": assignments[meeting],
                         "target": row["label"] == "floor_grab",
                         "early_before_annotation": {ms: any(seq * FRAME < LEAD - TOLERANCE for seq in steps)
                                                     for ms, steps in starts.items()},
                         "stock_128ms_ms": (first[128] * FRAME - LEAD) * 1_000 / RATE if first[128] is not None else None,
                         "actor_pcm_sha256": sha256(actor).hexdigest(), "floor_pcm_sha256": sha256(floor).hexdigest()})
    own = np.asarray(actor_features)
    return examples, own, np.column_stack((own, floor_features)), np.asarray(owners), np.asarray(times), excluded


def counts(outcomes, truth):
    triggered = np.isfinite(outcomes)
    correct = outcomes[triggered & truth]
    return {"floor_grabs": int(truth.sum()), "backchannels": int((~truth).sum()),
            "retained": int((triggered & truth).sum()), "false_cuts": int((triggered & ~truth).sum()),
            "retained_by_150_ms": int((truth & (outcomes <= 150)).sum()),
            "retained_by_320_ms": int((truth & (outcomes <= 320)).sum()),
            "matched_detection_median_ms": float(np.median(correct)) if correct.size else None}


def fit(examples, actors, paired, owners, times):
    group = np.asarray([row["split"] for row in examples])
    truth = np.asarray([row["target"] for row in examples])
    test, calibration = group == "test", group == "calibration"
    train = group[owners] == "train"
    stock = np.asarray([np.inf if row["stock_128ms_ms"] is None else row["stock_128ms_ms"] for row in examples])
    decisions = {"stock_128ms": stock}
    thresholds = {}
    for name, samples in (("actor", actors), ("actor_and_floor_reference", paired)):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
        model.fit(samples[train], truth[owners[train]])
        scores = model.decision_function(samples)
        peak = np.full(len(group), -np.inf)
        np.maximum.at(peak, owners, scores)
        cutoff = threshold(peak[calibration], truth[calibration])
        thresholds[name] = cutoff
        accepted = scores >= cutoff
        first = np.full(len(group), np.inf)
        np.minimum.at(first, owners[accepted], times[accepted])
        decisions[name] = first
    for name, outcome in decisions.items():
        for row, latency in zip(examples, outcome, strict=True):
            row.setdefault("decisions_ms", {})[name] = float(latency) if np.isfinite(latency) else None
    return {"calibration_false_cut_limit": FALSE_CUT_LIMIT, "cutoffs": thresholds,
            "calibration": {name: counts(outcome[calibration], truth[calibration]) for name, outcome in decisions.items()},
            "test": {name: counts(outcome[test], truth[test]) for name, outcome in decisions.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "split", "inventory", "vad", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    rows, assignments = partitions(args.index, args.split)
    assets = verified_assets(args.index, args.inventory)
    cohort, actor, paired, owners, times, excluded = collect(rows, assignments, assets, args.vad)
    report = {"scope": "Offline causal headset replay. The 64 ms streaming VAD proposes an onset; the policy "
                       "can act immediately or on two bounded follow-ups. Human labels associate events with detections. "
                       "Clean floor reference audio and annotation-local clips do not establish continuous live behavior.",
              "inputs": {name: digest(getattr(args, name)) for name in ("index", "split", "inventory", "vad")},
              "wait_ms": WAIT_MS, "excluded": excluded,
              "counts": dict(Counter(f"{row['split']}/{row['target']}" for row in cohort)),
              "results": fit(cohort, actor, paired, owners, times), "rows": cohort}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["results"], indent=2))


if __name__ == "__main__":
    main()
