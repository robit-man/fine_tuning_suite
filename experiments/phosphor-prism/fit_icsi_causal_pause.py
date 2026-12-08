"""Train a causal turn-release control on timed ICSI words and speaker handoffs."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from audit_icsi_floor_audio import verified_assets
from fit_icsi_stream_floor import describe, partitions, read_clip, series
from inventory_icsi_floor_acts import category, digest, intake
from training_suite.sophon_vad import SileroSpeechProbability, SophonVoiceBoundaries


RATE = 16_000
FRAME_BYTES = 640
HISTORY = 32
LEAD = 2 * RATE
TAIL = RATE // 2
FIXED_FAST = 512
FIXED_HOLD = 1280
FALSE_RELEASE_LIMIT = .025
KINDS = ("within_act_pause", "speaker_handoff")
MODELS = ("activity", "acoustic", "prosody")
PINNED_ANNOTATION = "cf4860245b9ca9c9ed11a66e5a74cfea2a99a686a52f7580aa0a6bc2225895a9"


def timed_words(archive, meetings):
    words = {}
    with ZipFile(archive) as source:
        for name in source.namelist():
            if not name.startswith("ICSI/Words/") or not name.endswith(".words.xml"):
                continue
            speaker = Path(name).name.removesuffix(".words.xml")
            if speaker.split(".")[0] not in meetings:
                continue
            spans = []
            for node in ET.fromstring(source.read(name)).findall("w"):
                try:
                    begin, end = float(node.attrib["starttime"]), float(node.attrib["endtime"])
                except (KeyError, ValueError):
                    continue
                if 0 <= begin < end < 100_000:
                    spans.append((begin, end))
            words[speaker] = sorted(spans)
    return words


def select_labels(archive, index, split, assets, quota):
    """Select same-act gaps and clear changes of speaker before inspecting audio features."""
    index_data = json.loads(index.read_text())
    if digest(archive) != PINNED_ANNOTATION or index_data["archive_sha256"] != PINNED_ANNOTATION:
        raise ValueError("the manual word annotation archive differs from the pinned floor split")
    _, assigned = partitions(index, split)
    meetings, _ = intake(archive)
    words = timed_words(archive, assigned)
    examples = []
    for meeting, partition in sorted(assigned.items()):
        acts = sorted(row for row in meetings[meeting] if category(row[4]) is None and row[4] not in {"x", "%", "z"})
        starts = [row[0] for row in acts]
        speaker_starts = defaultdict(list)
        for start, _, speaker, _, _, _ in acts:
            speaker_starts[speaker].append(start)
        selectable = defaultdict(list)
        for start, end, speaker, channel, _, act in acts:
            if (meeting, channel) not in assets:
                continue
            voice = words.get(act.rsplit(".dialogueact", 1)[0], [])
            first = bisect_left(voice, (start - .025,))
            last = bisect_left(voice, (end,))
            inside = [span for span in voice[first:last] if span[1] <= end + .025]
            for (_, left), (right, _) in zip(inside, inside[1:]):
                if .64 <= right - left <= 1.6:
                    selectable[KINDS[0]].append((left, right, speaker, channel, act))
            next_start = bisect_left(starts, end)
            if next_start == len(acts) or not inside or abs(end - inside[-1][1]) > .035:
                continue
            follow = acts[next_start]
            if follow[2] == speaker or not .64 <= follow[0] - end <= 1.6:
                continue
            own = speaker_starts[speaker]
            next_own = bisect_left(own, end)
            if next_own < len(own) and own[next_own] < end + 1.6:
                continue
            if any(other[2] != speaker and other[1] > end for other in acts[:next_start]):
                continue
            selectable[KINDS[1]].append((end, follow[0], speaker, channel, act))
        kept = min(quota, *(len(selectable[kind]) for kind in KINDS))
        for kind in KINDS:
            ranked = sorted(selectable[kind], key=lambda row: sha256(repr(row).encode()).digest())
            examples.extend({"meeting": meeting, "split": partition, "kind": kind,
                             "boundary_s": end, "next_speech_s": resume, "speaker": speaker,
                             "channel": channel, "act_id": act}
                            for end, resume, speaker, channel, act in ranked[:kept])
    return examples


def pitch_shape(pcm):
    """Track relative pitch and regular voicing within a causal microphone window."""
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    windows = np.lib.stride_tricks.sliding_window_view(samples, 640)[::320].copy()
    windows -= windows.mean(axis=1, keepdims=True)
    minimum_lag, maximum_lag = 40, 228
    energy = np.column_stack((np.zeros(len(windows)), np.cumsum(windows ** 2, axis=1)))
    lag = np.arange(minimum_lag - 1, maximum_lag + 2)
    denominator = np.sqrt(energy[:, 640 - lag] * (energy[:, -1, None] - energy[:, lag]))
    spectrum = np.fft.rfft(windows, 2048, axis=1)
    correlations = np.fft.irfft(abs(spectrum) ** 2, 2048, axis=1)[:, lag]
    normalized = np.divide(correlations, denominator, out=np.zeros_like(correlations), where=denominator > 0)
    contour, indices, periodicity = [], [], []
    for index, row in enumerate(normalized):
        peaks = np.flatnonzero((row[1:-1] >= row[:-2]) & (row[1:-1] > row[2:])) + 1
        if not peaks.size or (best := row[peaks].max()) < .55:
            continue
        peak = peaks[np.flatnonzero(row[peaks] >= .90 * best)[0]]
        contour.append(np.log2(RATE / lag[peak]))
        indices.append(index)
        periodicity.append(row[peak])
    if not contour:
        return np.zeros(6)
    early = np.median(contour[:4])
    recent = np.median(contour[-4:])
    span = np.ptp(contour)
    return np.asarray([len(contour) / len(windows), recent - early, contour[-1] - recent,
                       span, np.median(periodicity), (len(windows) - 1 - indices[-1]) / len(windows)])


def pause_features(frames, activity):
    pcm = b"".join(frames)
    vector = series(pcm)
    half = len(vector) // 2
    acoustic = np.concatenate((activity, describe(vector, half), describe(vector, len(vector))))
    return {"activity": np.asarray(activity), "acoustic": acoustic,
            "prosody": np.concatenate((acoustic, pitch_shape(pcm)))}


def sections(pcm):
    padding = (-len(pcm)) % FRAME_BYTES
    audio = pcm + bytes(padding)
    return (audio[offset:offset + FRAME_BYTES] for offset in range(0, len(audio), FRAME_BYTES))


def decision_examples(examples, assets, vad):
    feature_rows, owners, unavailable = [], [], Counter()
    for index, row in enumerate(examples):
        leading = round(row["boundary_s"] * RATE) - LEAD
        audio = read_clip(assets[row["meeting"], row["channel"]], leading, LEAD + TAIL)
        if audio is None:
            unavailable["outside_recording"] += 1
            continue
        row["headset_slice_sha256"] = sha256(audio).hexdigest()
        history = deque(maxlen=HISTORY)
        captures = {}
        frame_no = 0

        def defer(activity):
            if len(history) == HISTORY:
                captures[frame_no] = pause_features(history, activity)
            return True

        detector = SophonVoiceBoundaries(SileroSpeechProbability(vad), hold_decision=defer)
        for frame_no, frame in enumerate(sections(audio)):
            history.append(frame)
            for event in detector.feed(frame_no, frame):
                if (event.kind == "draft" and frame_no in captures and event.through_seq is not None
                        and -.16 <= (event.through_seq + 1) * .02 - LEAD / RATE <= .28):
                    row["draft_delay_s"] = (event.detected_at_seq + 1) * .02 - LEAD / RATE
                    row["draft_boundary_error_s"] = (event.through_seq + 1) * .02 - LEAD / RATE
                    feature_rows.append(captures[frame_no])
                    owners.append(index)
                    break
            else:
                continue
            break
        if "draft_delay_s" not in row:
            unavailable["missing_aligned_causal_draft"] += 1
    return feature_rows, np.asarray(owners, dtype=int), unavailable


def fit(examples, features, owners):
    labels = np.asarray([row["kind"] == KINDS[1] for row in examples])
    split = np.asarray([row["split"] for row in examples])
    train = split[owners] == "train"
    calibration_holds = (split == "calibration") & ~labels
    models = {}
    for kind in MODELS:
        matrix = np.asarray([row[kind] for row in features])
        scale = StandardScaler().fit(matrix[train])
        transformed = scale.transform(matrix)
        classifier = LogisticRegression(class_weight="balanced", max_iter=500).fit(transformed[train], labels[owners[train]])
        scores = np.full(len(examples), -np.inf)
        scores[owners] = classifier.decision_function(transformed)
        negatives = np.sort(scores[calibration_holds])
        allowed = int(len(negatives) * FALSE_RELEASE_LIMIT)
        # Missing drafts default to the long hold, including when calibration has very few proposed releases.
        cutoff = float(np.nextafter(negatives[-allowed - 1], np.inf))
        accepted = scores >= cutoff
        outcome = {}
        for part in ("train", "calibration", "test"):
            outcome[part] = {name: {"attempts": int(mask.sum()), "aligned_drafts": int(np.isfinite(scores[mask]).sum()),
                                    "fast_releases": int(accepted[mask].sum())}
                             for name, label in zip(KINDS, (False, True), strict=True)
                             if (mask := ((split == part) & (labels == label))).any()}
        for position, value in enumerate(scores):
            examples[position].setdefault("release_logits", {})[kind] = float(value) if np.isfinite(value) else None
        models[kind] = {"mean": scale.mean_.tolist(), "scale": scale.scale_.tolist(),
                        "weights": classifier.coef_[0].tolist(), "intercept": float(classifier.intercept_[0]),
                        "cutoff": cutoff, "outcomes": outcome}
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "index", "inventory", "split", "vad", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--quota-per-meeting-per-kind", type=int, default=72)
    args = parser.parse_args()
    if args.quota_per_meeting_per_kind < 1:
        parser.error("the meeting quota must be positive")
    assets = verified_assets(args.index, args.inventory)
    examples = select_labels(args.archive, args.index, args.split, assets, args.quota_per_meeting_per_kind)
    counts = {split: dict(Counter(row["kind"] for row in examples if row["split"] == split))
              for split in ("train", "calibration", "test")}
    print(json.dumps({"sealed_label_counts": counts}), flush=True)
    features, owners, unavailable = decision_examples(examples, assets, args.vad)
    models = fit(examples, features, owners)
    report = {"schema": "phosphor-icsi-causal-pause-v1", "inputs": {name: digest(getattr(args, name)) for name in (
        "archive", "index", "inventory", "split", "vad")}, "quota_per_meeting_per_kind": args.quota_per_meeting_per_kind,
        "false_fast_release_calibration_limit": FALSE_RELEASE_LIMIT, "fast_commit_ms": FIXED_FAST,
        "hold_commit_ms": FIXED_HOLD, "label_counts": counts, "unavailable_features": unavailable,
        "models": models, "examples": examples}
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({kind: data["outcomes"] for kind, data in models.items()}), flush=True)


if __name__ == "__main__":
    main()
