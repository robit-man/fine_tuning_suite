"""Build a private, deterministic review queue for the conversational-style pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import io
import json
import os
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from training_suite.datasets.sophon_tool_trajectories import json_bytes, sha256


SPLITS = ("train", "valid", "test")
TARGETS = {
    "candor": 12_000, "msc": 10_000, "empathetic": 6_000, "switchboard": 4_000,
    "santa_barbara": 1_000, "soda": 5_000, "taskmaster": 7_000, "tools": 5_000,
}
SOURCE_PINS = Path(__file__).with_name("CONVERSATION_PILOT_SOURCES.json")
RAW_INPUTS = (
    "msc.tar.gz", "empathetic-dialogues.tar.gz", "switchboard.zip", "santa-barbara.zip",
    "train.parquet", "valid.parquet", "test.parquet", "tm1-woz-dialogs.json",
)


def row(source, group, item, split, stratum, turns, index, **extra):
    if not index or turns[index - 1][0] == turns[index][0] or not turns[index][1].strip():
        return None
    return {
        "id": sha256(json_bytes([source, group, item, index])),
        "source": source, "group": group, "item": item, "split": split, "stratum": stratum,
        "context": turns[:index], "reply": turns[index], "review_status": "pending", **extra,
    }


def turns_by_split(key):
    bucket = int(sha256(key.encode())[:8], 16) % 20
    return SPLITS[0 if bucket < 18 else bucket - 17]


def multi_session_chat(path):
    with tarfile.open(path) as archive:
        files = {member.name: member for member in archive.getmembers() if member.isfile()}
        for number in (2, 3, 4, 5):
            for split in SPLITS:
                name = f"msc/msc_dialogue/session_{number}/{split}.txt"
                if name not in files:
                    continue
                with archive.extractfile(files[name]) as stream:
                    for record in map(json.loads, stream):
                        group = record["metadata"]["initial_data_id"]
                        if not group:
                            raise ValueError("missing stable MSC partner/session group")
                        turns = [(line["id"], line["text"]) for line in record["dialog"]]
                        previous = [[line["text"] for line in session["dialog"]]
                                    for session in record["previous_dialogs"]]
                        for index in range(1, len(turns)):
                            yield row("msc", group, str(number), split, f"session_{number}",
                                      turns, index, previous_sessions=previous)


def empathetic_dialogues(path):
    with tarfile.open(path) as archive:
        for split in SPLITS:
            with archive.extractfile(f"empatheticdialogues/{split}.csv") as stream:
                records = defaultdict(list)
                for field in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8")):
                    records[field["conv_id"]].append(field)
                for group, fields in records.items():
                    ordered = sorted(fields, key=lambda value: int(value["utterance_idx"]))
                    turns = [(field["speaker_idx"], field["utterance"].replace("_comma_", ","))
                             for field in ordered]
                    if len({speaker for speaker, _ in turns}) != 2:
                        continue
                    for index, (speaker, _) in enumerate(turns[1:], 1):
                        if speaker != turns[0][0]:
                            yield row("empathetic", group, group, split, ordered[0]["context"],
                                      turns, index)


def taskmaster(path):
    seen = set()
    for dialog in json.loads(path.read_text()):
        group = dialog["conversation_id"]
        split = turns_by_split(group)
        utterances = [item for item in dialog["utterances"] if item["speaker"] in {"USER", "ASSISTANT"}]
        turns = [(item["speaker"], item["text"]) for item in utterances]
        identity = sha256(json_bytes([group, turns]))
        if identity in seen:
            continue
        seen.add(identity)
        for index in range(1, len(turns)):
            if turns[index][0] != "ASSISTANT":
                continue
            labels = [item["annotations"] for item in utterances[index - 1].get("segments", [])]
            yield row("taskmaster", group, identity, split, dialog["instruction_id"], turns, index,
                      caller_slot_annotations=labels, collection="two_person_wizard_of_oz")


def soda(path, rejected):
    from pyarrow.parquet import ParquetFile

    seen = set()
    for split in SPLITS:
        parquet = ParquetFile(path / f"{split}.parquet")
        columns = ("head", "relation", "original_index", "dialogue", "speakers")
        for batch in parquet.iter_batches(batch_size=1024, columns=columns):
            for record in batch.to_pylist():
                group = " ".join(record["head"].casefold().split())
                if turns_by_split(group) != split:
                    continue
                speakers, dialogue = record["speakers"], record["dialogue"]
                if len(speakers) != len(dialogue):
                    rejected["soda_speaker_turn_count_mismatch"] += 1
                    continue
                turns = list(zip(speakers, dialogue, strict=True))
                dialogue_hash = sha256(json_bytes(turns))
                if dialogue_hash in seen:
                    rejected["soda_duplicate_dialogue"] += 1
                    continue
                seen.add(dialogue_hash)
                identity = f"{record['original_index']}:{dialogue_hash}"
                # One target per generated dialogue. Strata balance scenario relations.
                choices = [i for i in range(1, len(turns)) if turns[i][0] != turns[i-1][0]]
                if choices:
                    index = choices[int(sha256(identity.encode())[:8], 16) % len(choices)]
                    yield row("soda", group, identity, split, record["relation"], turns, index,
                              collection="synthetic")


SWITCHBOARD_ACTS = {
    "b": "acknowledgment", "bk": "acknowledgment", "aa": "agreement", "aap": "agreement",
    "qy": "question", "qw": "question", "qo": "question", "qrr": "question", "fc": "closing",
}


def switchboard(path):
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.startswith("swda/") or not name.endswith(".utt.csv"):
                continue
            with archive.open(name) as stream:
                records = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8", errors="replace")))
            if not records:
                continue
            turns = [(item["caller"], item["text"]) for item in records]
            group = records[0]["conversation_no"]
            # Transcription marks and acts stay verbatim for review.
            for index, item in enumerate(records[1:], 1):
                act = item["act_tag"]
                label = SWITCHBOARD_ACTS.get(act)
                if label:
                    yield row("switchboard", group, group, turns_by_split(group), label, turns, index,
                              dialogue_act=act)


def santa_barbara(path):
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.startswith("TRN/") or not name.endswith(".trn"):
                continue
            group = Path(name).stem
            turns, timestamps = [], []
            speaker = None
            with archive.open(name) as stream:
                for line in io.TextIOWrapper(stream, encoding="latin-1"):
                    first, *fields = line.rstrip("\r\n").split("\t")
                    times = first.split()
                    if len(times) == 1 and len(fields) >= 3:
                        times.append(fields.pop(0).strip())
                    if len(times) != 2 or len(fields) < 2:
                        continue
                    try:
                        start, end = map(float, times)
                    except ValueError:
                        continue
                    label = fields[0].strip()
                    if label.startswith(">"):
                        continue
                    speaker = label.rstrip(":") if label.endswith(":") else speaker
                    speech = "\t".join(fields[1:]).strip()
                    if speaker and speech:
                        turns.append((speaker, speech))
                        timestamps.append((start, end))
            if len({speaker for speaker, _ in turns}) < 2:
                continue
            for index in range(1, len(turns)):
                yield row("santa_barbara", group, group, turns_by_split(group), "spoken_exchange",
                          turns, index, target_seconds=timestamps[index])


def choose(records, target):
    ownership = {}
    queues = defaultdict(list)
    # Keep enough candidates for rare strata and never fill their quotas with another split.
    quotas = dict(zip(SPLITS, (target - 2 * (target // 20), target // 20, target // 20)))
    for record in records:
        if record is None or not record["stratum"]:
            continue
        group = record["group"]
        split = record["split"]
        if ownership.setdefault(group, split) != split:
            raise ValueError(f"group leakage in {record['source']}")
        key = split, record["stratum"]
        rank = int(record["id"], 16)
        entry = (-rank, record)
        queue = queues[key]
        # A source must supply stable and unique target identities before ranking.
        if quotas[split] == 0:
            continue
        if len(queue) < quotas[split]:
            heapq.heappush(queue, entry)
        elif rank < -queue[0][0]:
            heapq.heapreplace(queue, entry)

    for split in SPLITS:
        strata = [iter(entry[1] for entry in sorted(queue, key=lambda entry: entry[0], reverse=True))
                  for (partition, _), queue in sorted(queues.items()) if partition == split]
        count = 0
        while strata and count < quotas[split]:
            active = []
            for iterator in strata:
                candidate = next(iterator, None)
                if candidate is not None:
                    yield candidate
                    count += 1
                    if count == quotas[split]:
                        break
                    active.append(iterator)
            strata = active


def read_tool_rows(input_path, expected_sha256):
    from jsonschema import Draft202012Validator
    from training_suite.training.tool_acoustic_supervision import acoustic_tool_examples

    with input_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError("tool trajectory receipt digest changed")
        stream.seek(0)
        for original in map(json.loads, stream):
            if original["split"] != "train":
                raise ValueError("pilot tool replay requires pinned train-only receipts")
            calls = [call for message in original["messages"] for call in message.get("tool_calls", [])]
            if not calls:
                continue
            acoustic_tool_examples(original, features=None)
            schemas = {tool["name"]: tool["parameters"] for tool in original["tools"]}
            for call in calls:
                Draft202012Validator(schemas[call["name"]]).validate(call["arguments"])
            yield {
                "id": original["id"], "group": original["group_id"], "source": "tools",
                "item": original["id"], "split": "train", "stratum": "multi_call" if len(calls) > 1 else "single_call",
                "trajectory": original, "review_status": "pinned_local_receipt", "input_sha256": expected_sha256,
            }


def build(raw, out, tool_sources, source_pins):
    os.umask(0o077)
    pin_data = source_pins.read_bytes()
    pins = json.loads(pin_data)["files"]
    for name in RAW_INPUTS:
        with (raw / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != pins[name]["sha256"]:
                raise ValueError(f"source archive digest changed: {name}")
    out.mkdir(mode=0o700)
    rejected = Counter()
    available = {
        "msc": (multi_session_chat, raw / "msc.tar.gz"),
        "empathetic": (empathetic_dialogues, raw / "empathetic-dialogues.tar.gz"),
        "switchboard": (switchboard, raw / "switchboard.zip"),
        "santa_barbara": (santa_barbara, raw / "santa-barbara.zip"),
        "taskmaster": (taskmaster, raw / "tm1-woz-dialogs.json"),
    }
    counts = {}
    for source in TARGETS:
        path = out / f"{source}.jsonl"
        if source in available:
            reader, input_path = available[source]
            records = choose(reader(input_path), TARGETS[source])
        elif source == "soda":
            records = choose(soda(raw, rejected), TARGETS[source])
        elif source == "tools" and tool_sources:
            records = (record for path, digest in tool_sources for record in read_tool_rows(Path(path), digest))
        else:
            continue
        splits = Counter()
        seen = set()
        with path.open("xb") as stream:
            for record in records:
                identity = record["id"]
                if identity in seen:
                    raise ValueError(f"duplicate target in {source}")
                seen.add(identity)
                if len(seen) > TARGETS[source]:
                    raise ValueError(f"too many {source} records for the pilot")
                stream.write(json_bytes(record) + b"\n")
                splits[record["split"]] += 1
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        counts[source] = {"splits": dict(splits), "rows": sum(splits.values()), "sha256": digest}
    summary = {"targets": TARGETS, "counts": counts, "row_status": "private_review_queue",
               "rejected": dict(rejected), "source_manifest_sha256": sha256(pin_data),
               "unfilled": {source: target - counts.get(source, {}).get("rows", 0)
                            for source, target in TARGETS.items()}}
    (out / "MANIFEST.json").write_bytes(json_bytes(summary) + b"\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source-pins", type=Path, default=SOURCE_PINS)
    parser.add_argument("--tool-receipt", action="append", nargs=2, default=[], metavar=("PATH", "SHA256"))
    args = parser.parse_args()
    print(json.dumps(build(args.raw, args.out, args.tool_receipt, args.source_pins), indent=2))
