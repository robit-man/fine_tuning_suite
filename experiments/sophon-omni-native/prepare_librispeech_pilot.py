"""Expand the frozen Qwen acoustic split using the cached LibriSpeech corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict, deque
from pathlib import Path

import soundfile as sf

from training_suite.training.audio_bridge_data import _librispeech_utterances


def select(source: list[dict], split: dict[str, str], counts: dict[str, int], seed: int, max_seconds: float):
    groups = defaultdict(list)
    for row in source:
        if row["speaker"] in split:
            groups[row["speaker"]].append(row)
    rng = random.Random(seed)
    speakers = sorted(groups)
    rng.shuffle(speakers)
    for rows in groups.values():
        rng.shuffle(rows)
    hashes: set[str] = set()
    seen_text: set[str] = set()
    for part, count in counts.items():
        pending = deque((speaker, deque(groups[speaker])) for speaker in speakers if split[speaker] == part)
        for _ in range(count):
            while pending:
                speaker, candidates = pending.popleft()
                row = candidates.popleft()
                if candidates:
                    pending.append((speaker, candidates))
                path = Path(row["audio_path"])
                info = sf.info(path)
                if info.samplerate != 16_000 or info.channels != 1 or not 0 < info.duration <= max_seconds:
                    continue
                transcript = row["transcript"]
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest not in hashes and transcript not in seen_text:
                    hashes.add(digest)
                    seen_text.add(transcript)
                    yield {
                        "id": row["id"], "audio": str(path), "split": part, "group_id": speaker,
                        "transcript": transcript, "sha256": digest, "frames": info.frames,
                        "source": "LibriSpeech train-clean-100", "license": "CC BY 4.0",
                    }
                    break
            else:
                raise ValueError(f"insufficient unique eligible records in the frozen {part} speakers")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--librispeech", type=Path, required=True)
    parser.add_argument("--speaker-split-manifest", type=Path, required=True)
    parser.add_argument("--train-examples", type=int, default=5000)
    parser.add_argument("--validation-examples", type=int, default=512)
    parser.add_argument("--max-seconds", type=float, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.train_examples, args.validation_examples, args.max_seconds) <= 0:
        parser.error("clip counts and maximum duration must be positive")
    if args.out.exists():
        parser.error("pilot output directory already exists")
    frozen = args.speaker_split_manifest.read_bytes()
    speaker_split = {}
    for line in frozen.splitlines():
        row = json.loads(line)
        speaker, split = row["group_id"], row["split"]
        if speaker_split.setdefault(speaker, split) != split:
            raise ValueError(f"speaker {speaker} crosses frozen splits")
    counts = {"train": args.train_examples, "validation": args.validation_examples}
    rows = list(select(_librispeech_utterances(args.librispeech), speaker_split, counts, args.seed, args.max_seconds))
    groups = {split: len({row["group_id"] for row in rows if row["split"] == split}) for split in counts}
    output = b"".join(json.dumps(row, sort_keys=True).encode() + b"\n" for row in rows)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.out / "manifest.jsonl").write_bytes(output)
    report = {
        "schema": "robit.sophon-librispeech-pilot.v1", "sample_rate_hz": 16_000,
        "manifest_sha256": hashlib.sha256(output).hexdigest(),
        "parent_split_sha256": hashlib.sha256(frozen).hexdigest(),
        "split_counts": dict(Counter(row["split"] for row in rows)), "speaker_counts": groups,
        "duration_hours": sum(row["frames"] for row in rows) / 16_000 / 3600,
        "seed": args.seed, "maximum_duration_s": args.max_seconds,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
