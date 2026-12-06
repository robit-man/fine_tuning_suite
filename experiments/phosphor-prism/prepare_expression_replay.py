"""Verify and group the synthetic Sophon expressive replay curriculum."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import wave
from collections import Counter
from pathlib import Path

from training_suite.sophon_speech import MARKUP, POINT_TAGS, SPAN_TAGS, validate_speech_text

REVISION = "9abbdd0191c76f8c2299f9042644ada278780a36"
SOURCE = "https://www.modelscope.cn/datasets/AdventistsAI/Sophon-Realtime-tag-replay"
POINT_OR_OPEN_TAGS = POINT_TAGS | {f"<{tag}>" for tag in SPAN_TAGS}


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def checked_content(path, digest):
    data = path.read_bytes()
    if sha256(data) != digest:
        raise ValueError(f"contents do not match the pinned LFS object: {path}")
    return data


def inspect_audio(data):
    with wave.open(io.BytesIO(data), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (24_000, 1, 2):
            raise ValueError("expected 24 kHz mono 16-bit PCM")
        frames = wav.getnframes()
        pcm = wav.readframes(frames)
    if not frames or len(pcm) != 2 * frames:
        raise ValueError("empty or truncated WAV audio")
    return {"sample_rate_hz": 24_000, "samples": frames, "pcm_sha256": sha256(pcm)}


def prepare(args):
    source = args.source.resolve(strict=True)
    if git(source, "rev-parse", "HEAD").decode().strip() != REVISION:
        raise ValueError(f"expected source revision {REVISION}")
    card = git(source, "show", f"{REVISION}:README.md")
    if b"license: apache-2.0" not in card.split(b"---", 2)[1].splitlines():
        raise ValueError("source card has no Apache-2.0 declaration")
    lfs_objects = Path(git(source, "rev-parse", "--path-format=absolute", "--git-path",
                           "lfs/objects").decode().strip())
    objects = {}
    for entry in git(source, "lfs", "ls-files", "--long", REVISION).decode().splitlines():
        digest, _, path = entry.split(maxsplit=2)
        objects[path] = digest
    records = {}
    waveforms = {}
    split_by_pcm = {}
    summary = {"source": SOURCE, "revision": REVISION, "license": "Apache-2.0",
               "annotation_origin": "authored synthetic replies",
               "split_policy": "original split with exact decoded PCM overlap check",
               "speaker_and_session_ids_available": False, "splits": {}}
    for split in ("train", "eval"):
        manifest_name = f"{split}.jsonl"
        digest = objects[manifest_name]
        data = checked_content(args.metadata_root / manifest_name, digest)
        counts = Counter()
        tags = Counter()
        rows = []
        for line in data.splitlines():
            source_row = json.loads(line)
            recording, = source_row["audios"]
            relative_path = recording.removeprefix("tag_replay/")
            audio_digest = objects[relative_path]
            if audio_digest not in waveforms:
                path = lfs_objects / audio_digest[:2] / audio_digest[2:4] / audio_digest
                waveforms[audio_digest] = {
                    "path": str(path), "sha256": audio_digest,
                    **inspect_audio(checked_content(path, audio_digest)),
                }
            audio = waveforms[audio_digest]
            group = audio["pcm_sha256"]
            if split_by_pcm.setdefault(group, split) != split:
                raise ValueError(f"audio group overlaps train and eval: {group}")
            _, user, assistant = source_row["messages"]
            if user != {"role": "user", "content": "<audio>"} or assistant["role"] != "assistant":
                raise ValueError("unexpected conversation layout")
            text = assistant["content"]
            authored_tags = sorted(POINT_OR_OPEN_TAGS.intersection(MARKUP.findall(text)))
            try:
                validate_speech_text(text)
                speech_eligible = True
                counts["tagged" if authored_tags else "unmarked"] += 1
                tags.update(authored_tags)
            except ValueError:
                speech_eligible = False
                counts["unsupported_markup"] += 1
            rows.append({"source_row_sha256": sha256(line), "source_recording": recording,
                         "recording_group": group, "audio": audio,
                         "messages": [user, assistant], "authored_tags": authored_tags,
                         "speech_supervision_eligible": speech_eligible})
        records[split] = rows
        summary["splits"][split] = {
            "rows": len(rows), "manifest_sha256": digest,
            "unique_recording_groups": len({row["recording_group"] for row in rows}),
            "record_counts": dict(counts), "authored_tags": dict(tags),
        }
    args.out.mkdir(mode=0o700)
    for split, rows in records.items():
        with (args.out / f"{split}.jsonl").open("w") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--metadata-root", type=Path, required=True,
                        help="directory with materialized train.jsonl and eval.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
