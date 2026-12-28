"""Make independent, blind listening packets from verified two-channel prefixes.

The two channels contain the caller and the listener's history up to a
frame boundary. The continuation is never opened. The private key maps
the random worksheet IDs to sources and absolute sample times.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import secrets
import wave

from prepare_duplex_episodes import FRAME, RATE, SOURCES, digest, read_rows, write_json, write_rows

REGISTERED = "27dbc38c9ca3bca6176a302632dbde23103642d55f3f856c7dc0849081305bb8"
ICSI_SPLIT = "0726a5e91b091ab7f7e305545b59924662b0cc4270a7ccccd5df066ca526b795"
CUTOFF_FRAMES = (0, 16, 48)
FIELDS = ("clip", "floor", "supported_words", "revision_needed", "action_intent",
          "earliest_commit_frame", "evidence", "uncertain")


def check_icsi(path, root):
    if digest(path) != ICSI_SPLIT:
        raise ValueError("unregistered ICSI split")
    splits = json.loads(path.read_text())["splits"]
    assignments = {}
    for field in ("meetings", "speakers"):
        groups = {}
        for split, info in splits.items():
            for key in info[field]:
                if groups.setdefault(key, split) != split:
                    raise ValueError(f"cross-split ICSI {field} {key}")
        if field == "meetings":
            assignments = groups
    counts = {key: 0 for key in splits}
    for row in read_rows(root / "floor.jsonl"):
        split = assignments.get(row["group"])
        if split is None:
            continue
        if row["split"] != ("validation" if split == "calibration" else split) or split == "test":
            raise ValueError("reserved ICSI example in fitting")
        counts[split] += 1
    return {"split_sha256": digest(path), "matched_floor_rows": counts, "cross_split_speakers": 0}


def channel(root, item, samples):
    raw = (root / item["pcm"]).read_bytes()
    if item["samples"] != samples or len(raw) != samples * 2 or sha256(raw).hexdigest() != item["sha256"]:
        raise ValueError("prefix no longer matches the original source")
    return raw


def clips(root, row, actors):
    samples = row["end_sample"] - row["start_sample"]
    if row["split"] not in ("train", "calibration") or row["review_status"] != "pending":
        raise ValueError("unregistered review split")
    caller = channel(root, row["caller"], samples)
    listener = channel(root, row["prior_listener_audio"], samples)
    for offset in CUTOFF_FRAMES:
        count = (samples // FRAME - offset) * FRAME
        if count <= 0:
            continue
        # Interleave only complete frames and discard samples beyond the cutoff.
        left, right = caller[:2 * count], listener[:2 * count]
        pcm = bytearray(count * 4)
        pcm[0::4], pcm[1::4] = left[::2], left[1::2]
        pcm[2::4], pcm[3::4] = right[::2], right[1::2]
        yield {"id": row["id"], "split": row["split"], "group": row["group"],
               "caller_speaker": actors[row["caller_channel"]], "listener_speaker": actors[row["listener_channel"]],
               "source_sha256": row["source_sha256"], "start_sample": row["start_sample"],
               "end_sample": row["start_sample"] + count, "last_input_frame": count // FRAME - 1,
               "pcm_sha256": sha256(pcm).hexdigest()}, pcm


def build(args):
    root, out = args.episodes, args.out
    if digest(root / "registration.json") != REGISTERED:
        raise ValueError("unregistered episode revision")
    registration = json.loads((root / "registration.json").read_text())
    for name in ("floor.jsonl", "review-inputs.jsonl"):
        if digest(root / name) != registration["files"][name]:
            raise ValueError(f"changed review source {name}")
    source = "snapshot/preview/metadata.jsonl"
    if digest(args.source / source) != SOURCES[source]:
        raise ValueError("unregistered speaker metadata")
    actors = {Path(r["file_name"]).stem: {a["channel"]: a["speaker_id"] for a in r["speakers"]}
              for r in read_rows(args.source / source)}
    audit = check_icsi(args.icsi_split, root)
    out.mkdir(mode=0o700)
    key = []
    for index, row in enumerate(read_rows(root / "review-inputs.jsonl"), 1):
        for info, pcm in clips(root, row, actors[row["group"]]):
            clip = secrets.token_hex(16)
            key.append({"clip": clip, **info})
            for reviewer in ("a", "b"):
                folder = out / reviewer
                folder.mkdir(mode=0o700, exist_ok=True)
                with wave.open(str(folder / (clip + ".wav")), "wb") as stream:
                    stream.setparams((2, 2, RATE, 0, "NONE", ""))
                    stream.writeframes(pcm)
        print(json.dumps({"done": index, "prefix": row["id"]}), flush=True)
    write_rows(out / "private-key.jsonl", key)
    for reviewer in ("a", "b"):
        folder = out / reviewer
        ordered = [r["clip"] for r in key]
        secrets.SystemRandom().shuffle(ordered)
        with (folder / "worksheet.tsv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, delimiter="\t", fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows({"clip": clip} for clip in ordered)
        (folder / "instructions.txt").write_text(
            "Listen to the original stereo clip. The caller is left and the listener is right.\n"
            "Judge only the samples you hear. Do not consult later turns or other reviewers.\n"
            "Choose finished, continuing, waiting or backchannel. Mark uncertainty and continue listening when unclear.\n"
            "Record words supported by the audio, any necessary revision and the caller's action intent.\n"
            "Use zero-based 20 ms frames for the earliest permissible commit. Leave it blank if unknown.\n"
            "Record the evidence for each answer. Use a separate worksheet copy for each reviewer.\n")
    summary = {"episode_registration": REGISTERED, "clips": len(key), "prefixes": index,
               "train": sum(r["split"] == "train" for r in key),
               "calibration": sum(r["split"] == "calibration" for r in key),
               "reviewed": 0, "key_sha256": digest(out / "private-key.jsonl"), "icsi": audit}
    write_json(out / "registration.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("episodes", "source", "icsi-split", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    build(parser.parse_args())
