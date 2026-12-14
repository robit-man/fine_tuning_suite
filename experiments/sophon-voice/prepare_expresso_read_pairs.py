"""Prepare verified same-speaker delivery contrasts for native voice training."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from math import gcd
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly
import soundfile as sf

from training_suite.sophon_speech import validate_speech_text
from training_suite.training.sophon_voice.data import (
    MANIFEST_SCHEMA,
    SAMPLE_RATE,
    inspect_model_audio,
    sha256_file,
    transcript_digest,
    validate_manifest,
)


STYLES = ("default", "confused", "enunciated", "happy", "laughing", "sad", "whisper")
SPEAKER_FOLDS = {"ex01": "train", "ex02": "train", "ex03": "dev", "ex04": "dev"}


def verify_shards(source, snapshot):
    if (source / "REVISION").read_text().strip() != snapshot["revision"]:
        raise ValueError("Expresso snapshot revision does not match the local mirror")
    shards = {}
    for entry in snapshot["files"]:
        name = entry["path"]
        if not name.startswith("read/") or not name.endswith(".parquet"):
            continue
        path = source / name
        if path.stat().st_size != entry["size"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Expresso shard hash or length differs from the pinned snapshot: {name}")
        shards[path] = entry["sha256"]
    if not shards:
        raise ValueError("the pinned snapshot has no read-speech shards")
    return shards


def directed_take(row, control):
    text = row["text"].strip() if row["text"] else ""
    if control == "delivery":
        if row["style"] not in STYLES:
            return None
        return row["style"], {**row, "text": text}
    if row["style"] != "emphasis":
        return None
    spans = list(re.finditer(r"\*([^*]+)\*", text))
    if not spans and "*" not in text:
        return "default", {**row, "text": text, "style": "default"}
    if len(spans) != 1 or text.count("*") != 2:
        return None
    match = spans[0]
    start, end = match.start(), match.start() + len(match[1])
    spoken = text[:match.start()] + match[1] + text[match.end():]
    return f"{start}:{end}", {**row, "text": spoken, "emphasis_span": [start, end]}


def choose_groups(shards, excluded, groups_per_fold, control, delivery_style=None):
    variants = defaultdict(dict)
    for shard in sorted(shards):
        records = pq.read_table(shard, columns=["id", "text", "speaker_id", "style"]).to_pylist()
        for index, row in enumerate(records):
            if row["speaker_id"] not in SPEAKER_FOLDS or not row["text"]:
                continue
            take = directed_take(row, control)
            if take is None:
                continue
            direction, row = take
            try:
                validate_speech_text(row["text"].strip())
                key = transcript_digest(row["text"])
            except ValueError:
                continue
            if key not in excluded:
                group = variants[row["speaker_id"], key]
                # Retain the earliest source take for each actor, script and direction.
                group.setdefault(direction, (shard, index, row))

    selected = []
    counts = Counter()
    # Partition by script as well as speaker. A repeated sentence has one fold.
    for (speaker, key), group in sorted(variants.items(), key=lambda item: (item[0][1], item[0][0])):
        fold = SPEAKER_FOLDS[speaker]
        text_fold = "dev" if int(key[:8], 16) % 4 == 0 else "train"
        if fold != text_fold or fold not in groups_per_fold or counts[speaker] >= groups_per_fold[fold]:
            continue
        if delivery_style:
            group = {name: take for name, take in group.items() if name in ("default", delivery_style)}
        if "default" in group and len(group) >= 2:
            selected.append((speaker, key, group))
            counts[speaker] += 1
    return selected


def load_waveforms(shards, groups):
    wanted = defaultdict(set)
    for _, _, group in groups:
        for shard, offset, _ in group.values():
            wanted[shard].add(offset)
    audio = {}
    for shard in sorted(shards):
        indices = wanted[shard]
        if not indices:
            continue
        offset = 0
        for batch in pq.ParquetFile(shard).iter_batches(columns=["audio"], batch_size=32):
            for index in sorted(i for i in indices if offset <= i < offset + len(batch)):
                payload = batch.column(0)[index - offset].as_py()
                if not payload["bytes"]:
                    raise ValueError(f"source audio is not embedded in its pinned shard: {shard.name}:{index}")
                audio[shard, index] = payload["bytes"]
            offset += len(batch)
            if offset > max(indices):
                break
        print(f"{len(audio)} raw takes read from verified shards", flush=True)
    return audio


def to_model_wav(raw, min_seconds=2., max_seconds=12.):
    signal, rate = sf.read(io.BytesIO(raw), dtype="float32")
    if signal.ndim != 1 or rate <= 0 or not np.isfinite(signal).all():
        return None
    if not min_seconds * rate <= len(signal) <= max_seconds * rate or not np.any(signal):
        return None
    if rate != SAMPLE_RATE:
        factor = gcd(rate, SAMPLE_RATE)
        signal = resample_poly(signal, SAMPLE_RATE // factor, rate // factor)
    stream = io.BytesIO()
    sf.write(stream, signal, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return stream.getvalue()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def prepare(args):
    snapshot = json.loads(args.snapshot.read_text())
    holdouts = json.loads(args.holdout.read_text())
    shards = verify_shards(args.source, snapshot)
    group_limit = {}
    if not args.development_only:
        group_limit["train"] = args.train_groups_per_speaker
    if not args.training_only:
        group_limit["dev"] = args.dev_groups_per_speaker
    groups = choose_groups(shards, set(holdouts["text_sha256"]), group_limit, args.control, args.delivery_style)
    raw = load_waveforms(shards, groups)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".expresso-") as scratch:
        root = Path(scratch) / "corpus"
        (root / "audio").mkdir(parents=True)
        (root / "source").mkdir()
        terms = root / "source" / args.terms.name
        shutil.copyfile(args.terms, terms)
        blocked_audio = set(holdouts["audio_sha256"])
        blocked_pcm = set(holdouts["pcm_sha256"])
        samples, pairs = [], []
        used_shards = set()
        excluded_duration = 0
        for speaker, key, group in groups:
            takes = {}
            group_audio = set()
            group_pcm = set()
            for direction in sorted(group, key=lambda name: (name != "default", name)):
                shard, index, row = group[direction]
                wav = to_model_wav(raw[shard, index], args.min_seconds)
                if wav is None:
                    excluded_duration += 1
                    continue
                take_id = hashlib.sha256(row["id"].encode()).hexdigest()
                path = f"audio/{take_id}.wav"
                digest = hashlib.sha256(wav).hexdigest()
                (root / path).write_bytes(wav)
                frames, pcm = inspect_model_audio(root / path)
                if digest in blocked_audio or pcm in blocked_pcm or digest in group_audio or pcm in group_pcm:
                    (root / path).unlink()
                    continue
                group_audio.add(digest)
                group_pcm.add(pcm)
                takes[direction] = {"id": row["id"], "speaker_id": speaker,
                                "session_id": f"{speaker}-read", "style": row["style"],
                                "source": "expresso-read", "language": "en", "split": SPEAKER_FOLDS[speaker],
                                "text_verbatim": row["text"].strip(), "transform": "mono-pcm16-24000",
                                "origin": {"artifact": f"source/{shard.name}", "recording_key": row["id"]},
                                "audio": {"path": path, "frames": frames, "sha256": digest, "pcm_sha256": pcm}}
                if "emphasis_span" in row:
                    takes[direction]["emphasis_span"] = row["emphasis_span"]
            if "default" not in takes or len(takes) < 2:
                for take in takes.values():
                    (root / take["audio"]["path"]).unlink()
                continue
            for take in takes.values():
                blocked_audio.add(take["audio"]["sha256"])
                blocked_pcm.add(take["audio"]["pcm_sha256"])
                used_shards.add(take["origin"]["artifact"])
                samples.append(take)
            for direction, take in takes.items():
                if direction == "default":
                    continue
                contrast = {"neutral": takes["default"]["id"], "directed": take["id"], "style": take["style"],
                            "speaker_id": speaker, "split": take["split"], "text_sha256": key}
                if "emphasis_span" in take:
                    contrast["emphasis_span"] = take["emphasis_span"]
                pairs.append(contrast)
        if {row["split"] for row in pairs} != set(group_limit):
            raise ValueError("each requested split needs usable matched contrasts")
        source_records = []
        for shard, digest in shards.items():
            dest = f"source/{shard.name}"
            if dest in used_shards:
                os.link(shard, root / dest)
                source_records.append({"path": dest, "sha256": digest})
        manifest = {"schema": MANIFEST_SCHEMA, "lane": "research-only", "voice_mode": "multi-speaker",
                    "sources": {"expresso-read": {"dataset_family": snapshot["repository"],
                        "revision": snapshot["revision"], "artifacts": source_records,
                        "license": {"id": "CC-BY-NC-4.0", "lane": "research-only", "evaluation_only": False,
                                    "terms": {"path": f"source/{terms.name}", "sha256": sha256_file(terms)}}}},
                    "transforms": {"mono-pcm16-24000": {"version": "1",
                        "method": "Mono source, rational polyphase resample to 24 kHz, PCM16 without normalization"}},
                    "samples": samples}
        write_json(root / "manifest.json", manifest)
        write_json(root / "pairs.json", pairs)
        verified = validate_manifest(root / "manifest.json", lane="research-only", held_out=args.holdout)
        summary = {"scope": "Publisher-directed matched speech with speaker and transcript-disjoint folds",
                   "control": args.control,
                   "pairs_by_split": Counter(row["split"] for row in pairs),
                   "pairs_by_style": Counter(row["style"] for row in pairs),
                   "minimum_duration_s": args.min_seconds,
                   "excluded_duration_or_signal": excluded_duration,
                   "holdout_sha256": sha256_file(args.holdout), "pairs_sha256": sha256_file(root / "pairs.json"),
                   "verification": verified}
        write_json(root / "summary.json", summary)
        root.rename(args.out)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "snapshot", "terms", "holdout", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--train-groups-per-speaker", type=int, default=64)
    parser.add_argument("--dev-groups-per-speaker", type=int, default=24)
    fold = parser.add_mutually_exclusive_group()
    fold.add_argument("--training-only", action="store_true", help="Extract only the established training fold")
    fold.add_argument("--development-only", action="store_true", help="Extract only the speaker-disjoint development fold")
    parser.add_argument("--min-seconds", type=float, default=2., help="Minimum recording duration for this cohort")
    parser.add_argument("--control", choices=("delivery", "emphasis"), default="delivery")
    parser.add_argument("--delivery-style", choices=STYLES[1:], help="Extract only neutral and the selected direction")
    args = parser.parse_args()
    if min(args.train_groups_per_speaker, args.dev_groups_per_speaker) < 1 or args.out.exists():
        parser.error("choose positive group limits and a new output directory")
    if not 0 < args.min_seconds <= 12:
        parser.error("minimum duration must be greater than zero and at most 12 seconds")
    if args.delivery_style and args.control != "delivery":
        parser.error("a delivery style requires the delivery control")
    prepare(args)


if __name__ == "__main__":
    main()
