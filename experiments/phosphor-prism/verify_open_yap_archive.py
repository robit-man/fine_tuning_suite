"""Verify pinned public Open Yap sample shards and audit their conversation clocks."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import tarfile


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def speaker_groups(records):
    """Return disjoint conversation components connected by provider speaker IDs."""
    speakers = {key: {speaker["speaker_id"] for speaker in row["speakers"].values()} for key, row in records.items()}
    sessions = defaultdict(set)
    for key, participants in speakers.items():
        for participant in participants:
            sessions[participant].add(key)
    seen = set()
    visited_speakers = set()
    groups = []
    for key in sorted(speakers):
        if key in seen:
            continue
        group = []
        pending = [key]
        seen.add(key)
        while pending:
            current = pending.pop()
            group.append(current)
            new_speakers = speakers[current] - visited_speakers
            visited_speakers.update(new_speakers)
            neighbors = set().union(*(sessions[person] for person in new_speakers)) - seen
            seen.update(neighbors)
            pending.extend(neighbors)
        groups.append(tuple(sorted(group)))
    return groups


def audit_timelines(records, tracks):
    if records.keys() != tracks.keys():
        raise ValueError("each synchronized conversation needs exactly one metadata record")
    labels = Counter()
    overlaps = 0
    invalid_spans = 0
    occurrences = Counter()
    for key, record in records.items():
        samples, sample_rate, _ = tracks[key]["a"]
        duration = samples / sample_rate
        speakers, transcripts = record["speakers"], record["transcripts"]
        if (record["conversation_id"] != key or record["sample_rate"] != sample_rate
                or speakers.keys() != {"a", "b"} or transcripts.keys() != {"a", "b"}):
            raise ValueError("conversation metadata disagrees with its verified track pair")
        participant_ids = {speaker["speaker_id"] for speaker in speakers.values()}
        if len(participant_ids) != 2 or not all(participant_ids):
            raise ValueError("a paired conversation must distinguish both source speaker IDs")
        occurrences.update(participant_ids)
        for side, transcript in transcripts.items():
            if transcript["conversation_id"] != key or transcript["speaker_index"] != side:
                raise ValueError("transcript metadata disagrees with its track")
            previous_end = 0.0
            for entry in transcript["words"]:
                start, end = entry["start"], entry["end"]
                labels[entry["type"]] += 1
                if not 0 <= start <= end <= duration:
                    invalid_spans += 1
                if start < previous_end:
                    overlaps += 1
                previous_end = end
    return {"provider_span_labels": dict(labels), "out_of_range_or_reversed_spans": invalid_spans,
            "adjacent_overlapping_spans": overlaps, "distinct_provider_speaker_ids": len(occurrences),
            "recurring_provider_speaker_ids": sum(count > 1 for count in occurrences.values()),
            "speaker_connected_groups": len(speaker_groups(records))}


def read_archive(archive, index, seen):
    import soundfile

    tracks = defaultdict(dict)
    records = {}
    previews = 0
    with tarfile.open(archive, "r:") as container:
        for member in container:
            if not member.isfile() or Path(member.name).name != member.name or member.name in seen:
                raise ValueError(f"invalid or duplicate archive member: {member.name}")
            seen.add(member.name)
            expected = index[member.name]
            with container.extractfile(member) as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if member.size != expected["byteLength"] or actual != expected["sha256"]:
                    raise ValueError(f"member verification failed: {member.name}")
                if member.name.endswith(".preview.mp3"):
                    previews += 1
                if member.name.endswith(".json"):
                    stream.seek(0)
                    records[Path(member.name).stem] = json.load(stream)
                if not member.name.endswith(".flac"):
                    continue
                stream.seek(0)
                audio = expected["audio"]
                info = soundfile.info(stream)
                if (info.format != "FLAC" or info.samplerate != audio["sampleRateHz"] or info.channels != audio["channels"]
                        or info.frames != audio["samples"] or info.subtype != f"PCM_{audio['bitDepth']}"):
                    raise ValueError(f"decoded audio clock or channel disagrees with the manifest: {member.name}")
                conversation, side, _ = member.name.rsplit(".", 2)
                tracks[conversation][side] = (info.frames, info.samplerate, info.channels)
    if not tracks or any(set(pair) != {"a", "b"} or pair["a"] != pair["b"] or pair["a"][2] != 1 for pair in tracks.values()):
        raise ValueError("the verified sample shard does not contain matched mono speaker clocks")
    return tracks, records, previews


def load_verified_archives(inventory, archives):
    pins = json.loads((inventory / "summary.json").read_text())
    verify = inventory / "verification.json"
    if sha(verify) != pins["files"][verify.name]["sha256"]:
        raise ValueError("the Open Yap verification index differs from its pinned digest")
    index = json.loads(verify.read_text())["archive_members"]
    seen = set()
    tracks, records, archive_receipts = {}, {}, []
    locations = {}
    previews = 0
    for archive in archives:
        pin = pins["archives"][archive.name]
        if archive.stat().st_size != pin["bytes"] or sha(archive) != pin["lfs_sha256"]:
            raise ValueError(f"the Open Yap archive does not match its repository pin: {archive.name}")
        shard_tracks, shard_records, shard_previews = read_archive(archive, index, seen)
        tracks.update(shard_tracks)
        records.update(shard_records)
        locations.update({key: archive for key in shard_tracks})
        previews += shard_previews
        archive_receipts.append({"name": archive.name, "sha256": pin["lfs_sha256"], "bytes": pin["bytes"]})
    summary = {"scope": "public sample archive verification; no extracted audio or training export",
            "source": pins["repo"], "revision": pins["revision"], "license": pins["license"],
            "archives": archive_receipts, "verified_members": len(seen), "synchronized_pairs": len(tracks),
            "speaker_tracks": 2 * len(tracks), "expected_sample_pairs": pins["metadata_rows"],
            "conversation_hours": sum(pair["a"][0] / pair["a"][1] for pair in tracks.values()) / 3600,
            "preview_files_excluded_from_tracks": previews, "transcript_timeline": audit_timelines(records, tracks)}
    return summary, tracks, records, locations


def audit(inventory, archives):
    return load_verified_archives(inventory, archives)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--archive", action="append", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit(args.inventory, args.archive), indent=2) + "\n")


if __name__ == "__main__":
    main()
