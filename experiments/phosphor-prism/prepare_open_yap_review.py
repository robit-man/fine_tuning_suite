"""Prepare private stereo review windows with speaker-disjoint partitions."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tarfile

from verify_open_yap_archive import load_verified_archives, sha, speaker_groups


LABELS = ("laughter", "speech_laugh", "backchannel", "floor_claim", "overlap", "handoff", "continuation",
          "channel_bleed", "other_sound", "no_event", "uncertain")
WINDOW_SECONDS = 8
PROPOSALS = ("overlapping_words", "short_listener_speech", "untranscribed_listener_energy", "speaker_change_gap",
             "same_speaker_gap")


def activity(entries):
    runs = []
    for row in sorted(entries, key=lambda item: item["start"]):
        start, end = row["start"], row["end"]
        if end <= start:
            continue
        if runs and start <= runs[-1][1] + 0.35:
            runs[-1] = (runs[-1][0], max(end, runs[-1][1]))
        else:
            runs.append((start, end))
    return runs


def evenly(items, limit):
    if len(items) <= limit:
        return items
    return [items[len(items) * (2 * index + 1) // (2 * limit)] for index in range(limit)]


def proposal_windows(record, streams, rate):
    import numpy as np

    speech = {side: activity(row["words"]) for side, row in record["transcripts"].items()}
    hits = defaultdict(list)
    for side, own in speech.items():
        other_side = "b" if side == "a" else "a"
        other = speech[other_side]
        holds = []
        for start, end in own:
            for first, last in other:
                if last < start - 1.0:
                    continue
                if first > end + 1.0:
                    break
                left, right = max(start, first), min(end, last)
                if right - left >= 0.22 and side == "a":
                    hits["overlapping_words"].append(((left + right) / 2, None))
                if 0.15 <= end - start <= 0.9 and last >= end + 0.25 and first <= start + 0.35:
                    hits["short_listener_speech"].append(((start + end) / 2, side))
                if 0.12 <= first - end <= 0.95 and end - start >= 0.6 and last - first >= 0.6:
                    hits["speaker_change_gap"].append(((end + first) / 2, other_side))
            if end - start >= 1.5:
                for point in (start + 0.6, (start + end) / 2, end - 0.6):
                    if not any(first < point + 0.55 and last > point - 0.55 for first, last in other):
                        holds.append(point)
        for (start, end), (following, last) in zip(own, own[1:]):
            if (0.35 < following - end <= 0.95 and end - start >= 0.4 and last - following >= 0.4
                    and not any(first < following and final > end for first, final in other)):
                hits["same_speaker_gap"].append(((end + following) / 2, side))
        for point in evenly(holds, 24):
            stream = streams[other_side]
            stream.seek(round((point - 0.45) * rate))
            segment = stream.read(round(0.9 * rate), dtype="float32")
            if segment.size and float(np.mean(segment ** 2)) >= 0.005**2:
                hits["untranscribed_listener_energy"].append((point, other_side))
    return hits


def partition(records, clocks):
    groups = speaker_groups(records)
    if len(groups) < 3:
        raise ValueError("review partitions need at least three independent speaker groups")
    groups.sort(key=lambda group: (-sum(clocks[key]["a"][0] / clocks[key]["a"][1] for key in group), group))
    assignments = {}
    for index, group in enumerate(groups):
        split = {len(groups) - 2: "calibration", len(groups) - 1: "evaluation"}.get(index, "train")
        digest = hashlib.sha256("\n".join(group).encode()).hexdigest()
        for key in group:
            assignments[key] = (split, digest)
    return assignments


def render_windows(records, clocks, locations, pins, index, out, limit):
    import numpy as np
    import soundfile

    rows, evidence = [], []
    assignments = partition(records, clocks)
    with ExitStack() as stack:
        archives = {path: stack.enter_context(tarfile.open(path, "r:")) for path in sorted(set(locations.values()))}
        for key in sorted(records):
            archive = archives[locations[key]]
            fields = {side: f"{key}.{side}.flac" for side in ("a", "b")}
            with ExitStack() as audio_stack:
                streams = {side: audio_stack.enter_context(soundfile.SoundFile(
                    audio_stack.enter_context(archive.extractfile(name)))) for side, name in fields.items()}
                frames, rate, _ = clocks[key]["a"]
                if streams["a"].subtype != streams["b"].subtype or streams["a"].subtype not in {"PCM_16", "PCM_24"}:
                    raise ValueError("review windows require a common native integer PCM format")
                length = WINDOW_SECONDS * rate
                if frames < length:
                    raise ValueError("a source call is shorter than a review window")
                proposals = proposal_windows(records[key], streams, rate)
                selected = []
                for reason in PROPOSALS:
                    options = sorted(proposals[reason], key=lambda pair: pair[0])
                    emitted = 0
                    for moment, side in evenly(options, 4 * limit):
                        sample = round(moment * rate)
                        start = max(0, min(sample - length // 2, frames - length))
                        if any(abs(start - prior) < length for prior in selected):
                            continue
                        selected.append(start)
                        clips = []
                        for stream in streams.values():
                            stream.seek(start)
                            clips.append(stream.read(length, dtype="int32"))
                        pair = np.column_stack(clips)
                        if pair.shape != (length, 2):
                            raise ValueError("source audio was truncated while extracting a window")
                        origin = f"{pins['revision']}\n{key}\n{start}\n{length}"
                        identity = hashlib.sha256(origin.encode()).hexdigest()[:24]
                        filename = f"{identity}.flac"
                        path = out / "clips" / filename
                        soundfile.write(path, pair, rate, subtype=streams["a"].subtype)
                        with soundfile.SoundFile(path) as check:
                            if check.samplerate != rate or not np.array_equal(pair, check.read(dtype="int32")):
                                raise ValueError("export changed the paired PCM samples")
                        rows.append({"id": identity, "audio": f"clips/{filename}", "audio_sha256": sha(path),
                                     "sample_rate": rate, "samples": length, "channels": ["a", "b"], "annotations": None})
                        split, group = assignments[key]
                        evidence.append({"id": identity, "split": split, "speaker_group_sha256": group,
                                         "source_key": key, "source_start_sample": start, "source_stop_sample": start + length,
                                         "source_track_sha256": {side: index[name]["sha256"] for side, name in fields.items()},
                                         "weak_proposal": reason, "weak_proposal_sample_in_clip": sample - start,
                                         "weak_proposal_channel": side})
                        emitted += 1
                        if emitted == limit:
                            break
    return rows, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--archive", action="append", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-per-kind-per-call", type=int, default=2, choices=range(1, 9))
    args = parser.parse_args()
    pins, clocks, records, locations = load_verified_archives(args.inventory, args.archive)
    index = json.loads((args.inventory / "verification.json").read_text())["archive_members"]
    args.out.mkdir(mode=0o700)
    (args.out / "clips").mkdir()
    rows, evidence = render_windows(records, clocks, locations, pins, index, args.out, args.max_per_kind_per_call)
    for name, data in (("review.jsonl", rows), ("source-trace.jsonl", evidence)):
        with (args.out / name).open("x") as stream:
            for row in sorted(data, key=lambda item: item["id"]):
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    summary = {"scope": "private blind review windows with weak acoustic proposals", "source": pins["source"],
               "source_revision": pins["revision"], "source_archives": pins["archives"],
               "review_windows": len(rows), "review_audio_seconds": len(rows) * WINDOW_SECONDS,
               "partition_counts": dict(Counter(row["split"] for row in evidence)),
               "proposals_by_kind": dict(Counter(row["weak_proposal"] for row in evidence)),
               "candidate_review_labels": LABELS, "human_reviewed_windows": 0,
               "review_sha256": sha(args.out / "review.jsonl"), "source_trace_sha256": sha(args.out / "source-trace.jsonl")}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
