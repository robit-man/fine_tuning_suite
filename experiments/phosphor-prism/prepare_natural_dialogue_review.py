"""Index speaker-disjoint conversation windows for private listening review."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def partition(calls):
    components, owners = {}, {}
    for index, call in enumerate(calls):
        speakers = {entry["speaker_id"] for entry in call["speakers"]}
        if len(speakers) != 2 or not all(isinstance(speaker, str) and speaker for speaker in speakers):
            raise ValueError("two distinct publisher speaker identifiers are required")
        related = {owners[speaker] for speaker in speakers if speaker in owners}
        indices = {index}
        for key in related:
            members, recorded = components.pop(key)
            speakers.update(members)
            indices.update(recorded)
        components[index] = (speakers, indices)
        owners.update((speaker, index) for speaker in speakers)

    goals = {"train": .70, "calibration": .15, "holdout": .15}
    duration = sum(call["duration_seconds"] for call in calls)
    seconds = dict.fromkeys(goals, 0.0)
    groups = []
    for members, indices in components.values():
        total = sum(calls[index]["duration_seconds"] for index in indices)
        groups.append((total, tuple(sorted(indices)), members))
    splits = {}
    speaker_splits = {}
    for total, indices, members in sorted(groups, key=lambda group: (-group[0], group[1])):
        split = max(goals, key=lambda name: goals[name] * duration - seconds[name])
        seconds[split] += total
        splits.update((index, split) for index in indices)
        speaker_splits.update((speaker, split) for speaker in members)
    if set(splits.values()) != goals.keys():
        raise ValueError("the recording graph cannot produce all three speaker-disjoint partitions")
    return splits, seconds, Counter(speaker_splits.values())


def candidate_windows(call, maximum_per_kind):
    duration = call["duration_seconds"]
    turns = sorted((row for row in call["transcript"] if row["channel"] in (0, 1)
                    and all(isinstance(row[key], (int, float)) and math.isfinite(row[key]) for key in ("start", "end"))
                    and 0 <= row["start"] < row["end"] <= duration + .2), key=lambda row: row["start"])
    matches = defaultdict(list)
    for prev, turn in zip(turns, turns[1:]):
        start, stop = turn["start"], turn["end"]
        if prev["channel"] == turn["channel"] or start < 9 or not .3 <= stop - start <= 12:
            continue
        gap = start - prev["end"]
        if not -2 <= gap <= 3 or any(
            item.get("word_start") is not None and start - 9 <= item["word_start"] <= stop
            for item in call.get("pii_words", ())
        ):
            continue
        kind = "overlap_candidate" if gap < 0 else "handoff_candidate"
        matches[kind].append({"kind": kind, "context_start_seconds": round(start - 9, 3),
                              "response_start_seconds": start, "response_end_seconds": stop,
                              "response_channel": turn["channel"], "estimated_gap_seconds": round(gap, 3)})
    for windows in matches.values():
        count = min(len(windows), maximum_per_kind)
        for index in range(count):
            yield windows[(2 * index + 1) * len(windows) // (2 * count)]


def prepare(intake_path, metadata_path, output, maximum_per_kind):
    intake = json.loads(intake_path.read_text())
    calls = sorted((json.loads(line) for line in metadata_path.read_text().splitlines()), key=lambda row: row["file_name"])
    by_name = {Path(row["file"]).name: row for row in intake["files"]}
    if len(calls) != len(by_name) or {call["file_name"] for call in calls} != by_name.keys():
        raise ValueError("publisher metadata does not match the verified recording inventory")
    splits, seconds, speakers = partition(calls)
    distribution = Counter()
    output.mkdir(mode=0o700)
    with (output / "windows.jsonl").open("x") as stream:
        for idx, call in enumerate(calls):
            recording = by_name[call["file_name"]]
            if sha(intake_path.parent / recording["file"]) != recording["sha256"]:
                raise ValueError("verified audio changed")
            for window in candidate_windows(call, maximum_per_kind):
                distribution[(splits[idx], window["kind"])] += 1
                stream.write(json.dumps({"recording_id": recording["recording_id"], "split": splits[idx],
                                         "source_audio_sha256": recording["sha256"],
                                         "review_status": "unreviewed", **window}) + "\n")
    summary = {"source": intake["repo"], "source_revision": intake["revision"], "license": intake["license"],
               "source_inventory_sha256": sha(intake_path), "metadata_sha256": sha(metadata_path),
               "recordings_by_split": dict(Counter(splits.values())), "speakers_by_split": dict(speakers),
               "seconds_by_split": seconds, "candidate_windows": sum(distribution.values()),
               "window_counts": {f"{split}/{kind}": count for (split, kind), count in sorted(distribution.items())},
               "review_status": "publisher transcript timing proposes candidates; no human preference labels yet"}
    (output / "MANIFEST.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("intake", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--per-recording-per-kind", type=int, default=4)
    args = parser.parse_args()
    if args.per_recording_per_kind < 1:
        parser.error("select at least one window per kind")
    print(json.dumps(prepare(args.intake, args.metadata, args.out, args.per_recording_per_kind), indent=2))
