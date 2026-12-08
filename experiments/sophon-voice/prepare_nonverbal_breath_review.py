"""Verify NonverbalTTS and prepare original audio for word and breath review."""

import argparse
from collections import Counter, defaultdict, deque
import csv
from hashlib import file_digest, sha256
from html import escape
from io import BytesIO
import json
from pathlib import Path
from random import Random

import pyarrow.parquet as pq
import soundfile


REPOSITORY = "deepvk/NonverbalTTS"
BREATH = "🌬"
METADATA_COLUMNS = ["index", "speaker_id", "data_name", "Emotion", "Result", "duration"]


def verify_snapshot(root, info):
    if not info.get("revision") or not info.get("files"):
        raise ValueError("expected a pinned dataset inventory")
    for item in info["files"]:
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("a snapshot entry escapes its input directory")
        path = root / relative
        size = path.stat().st_size
        if size != item["size"]:
            raise ValueError(f"snapshot size differs for {relative}")
        with path.open("rb") as source:
            if item["sha256"]:
                equal = file_digest(source, "sha256").hexdigest() == item["sha256"]
            else:
                blob = f"blob {size}\0".encode() + source.read()
                equal = file_digest(BytesIO(blob), "sha1").hexdigest() == item["git_blob_oid"]
        if not equal:
            raise ValueError(f"snapshot hash differs for {relative}")


def anchor_positions(text):
    offsets = []
    for index, symbol in enumerate(text):
        if symbol != BREATH:
            continue
        before = any(char.isalnum() for char in text[:index])
        after = any(char.isalnum() for char in text[index + 1:])
        if after:
            position = "internal" if before else "opening"
        else:
            position = "terminal" if before else "isolated"
        offsets.append({"transcript_offset": index, "position": position, "start_s": None, "end_s": None})
    return offsets


def parent_recording(source, speaker, identity):
    if source == "Expresso":
        # CSS derivatives carry the original dialogue ID before the channel-specific suffix.
        return identity.rsplit(f"-{speaker}_", 1)[0]
    if source == "VoxCeleb":
        return identity.rsplit("/", 1)[0]
    raise ValueError(f"unrecognized upstream source {source}")


def inventory(root, files):
    speakers = defaultdict(set)
    recordings = defaultdict(set)
    cases = []
    for relative in sorted(Path(f["path"]) for f in files if f["path"].endswith(".parquet")):
        reader = pq.ParquetFile(root / relative)
        split = relative.parent.name
        for group in range(reader.num_row_groups):
            table = reader.read_row_group(group, columns=METADATA_COLUMNS)
            for index, row in enumerate(table.to_pylist()):
                source, speaker, identity = (row[key] for key in ("data_name", "speaker_id", "index"))
                parent = parent_recording(source, speaker, identity)
                speakers[source, speaker].add(split)
                recordings[source, parent].add(split)
                text = row["Result"] or ""
                cases.append({"source": source, "speaker": speaker, "source_clip": identity, "parent": parent,
                              "provider_split": split, "annotation": text, "emotion": row["Emotion"],
                              "metadata_duration_s": row["duration"], "anchors": anchor_positions(text),
                              "location": {"shard": str(relative), "row_group": group, "row": index}})
    return cases, speakers, recordings


def pick_clips(cases, per_group, seed):
    groups = defaultdict(lambda: defaultdict(list))
    for row in cases:
        if row["source"] != "Expresso" or not 1 <= row["metadata_duration_s"] <= 10:
            continue
        positions = {anchor["position"] for anchor in row["anchors"]}
        if "opening" in positions:
            placement = "opening"
        elif "internal" in positions:
            placement = "internal"
        elif not positions:
            placement = "unmarked"
        else:
            continue
        if any(char.isalnum() for char in row["annotation"]):
            groups[placement][row["speaker"]].append(row)
    rng = Random(seed)
    chosen, parents = [], set()
    for placement in ("opening", "internal", "unmarked"):
        speakers = deque()
        for items in groups[placement].values():
            rng.shuffle(items)
            speakers.append(items)
        count = 0
        while speakers and count < per_group:
            items = speakers.popleft()
            row = items.pop()
            if items:
                speakers.append(items)
            if row["parent"] in parents:
                continue
            parents.add(row["parent"])
            chosen.append(row | {"review_stratum": placement})
            count += 1
        if count < per_group:
            raise ValueError(f"only {count} independent {placement} recordings found")
    return chosen


def write_session(root, out, chosen):
    wanted = defaultdict(list)
    for index, row in enumerate(chosen, 1):
        location = row["location"]
        wanted[location["shard"], location["row_group"]].append((index, row))
    for (shard, group), entries in wanted.items():
        audio = pq.ParquetFile(root / shard).read_row_group(group, columns=["audio"])["audio"]
        for index, row in entries:
            data = audio[row["location"]["row"]].as_py()["bytes"]
            signal = soundfile.info(BytesIO(data))
            extension = {"WAV": "wav", "FLAC": "flac"}[signal.format]
            filename = f"{index:02}.{extension}"
            (out / "audio" / filename).write_bytes(data)
            row["playback"] = {"file": f"audio/{filename}", "sha256": sha256(data).hexdigest(),
                               "sample_rate_hz": signal.samplerate, "channels": signal.channels,
                               "frames": signal.frames, "seconds": signal.duration}
    columns = ["clip", "reviewer", "breath_start_s", "breath_end_s", "first_word_onset_s",
               "first_word_audible", "breath_strength_0_to_1", "voice_quality", "notes"]
    with (out / "review.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in chosen:
            writer.writerow({"clip": row["playback"]["file"]})
    lines = ['<!doctype html><meta charset="utf-8"><title>Breath and first-word references</title>',
             '<style>body{font:1rem system-ui;margin:2rem auto;max-width:46rem;padding:0 1rem}'
             'audio{width:100%;display:block;margin-bottom:1.2rem}</style>',
             '<h1>Breath and first-word references</h1>',
             '<p>Listen before opening the reference transcript. Record the inhale, the first word and '
             'how strongly the breath comes through in <a href="review.csv">the worksheet</a>.</p>']
    for row in chosen:
        name = row["playback"]["file"]
        transcript = escape(row["annotation"])
        lines.append(f'<h2>Clip {Path(name).stem}</h2><audio controls preload="none" src="{name}"></audio>'
                     f'<details><summary>Reference transcript</summary><p>{transcript}</p></details>')
    (out / "review.html").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    if not 1 <= args.per_group <= 24:
        parser.error("expected 1 to 24 clips per review stratum")
    snapshot_bytes = args.snapshot.read_bytes()
    snapshot = json.loads(snapshot_bytes)["nonverbaltts"]
    if snapshot.get("repository") != REPOSITORY:
        raise ValueError("expected the pinned NonverbalTTS inventory")
    verify_snapshot(args.dataset, snapshot)
    rows, speakers, recordings = inventory(args.dataset, snapshot["files"])
    chosen = pick_clips(rows, args.per_group, args.seed)
    Random(args.seed).shuffle(chosen)
    args.out.mkdir(mode=0o700)
    (args.out / "audio").mkdir()
    write_session(args.dataset, args.out, chosen)
    result = {"scope": "Local research listening review of original Expresso audio with NonverbalTTS text anchors",
              "source_revision": snapshot["revision"], "snapshot_sha256": sha256(snapshot_bytes).hexdigest(),
              "seed": args.seed, "rows": len(rows), "sources": dict(Counter(r["source"] for r in rows)),
              "provider_breaths_by_position": dict(Counter(a["position"] for r in rows for a in r["anchors"])),
              "speaker_groups_crossing_provider_splits": sum(len(v) > 1 for v in speakers.values()),
              "recording_groups_crossing_provider_splits": sum(len(v) > 1 for v in recordings.values()),
              "review_counts": dict(Counter(r["review_stratum"] for r in chosen)), "review": chosen,
              "event_label_status": "Fused transcript positions. Audio endpoints and breath intensity await listening review.",
              "admitted_training_hours": 0.0}
    (args.out / "manifest.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
