"""Freeze causal speech evidence and a speaker-disjoint matched replay panel.

The DataHive transcript supplies proposed times. A future response, a publisher
timestamp, or a teacher prediction cannot establish an independently reviewed
turn label. Keep review packets, supervision and replay inputs distinct.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
import wave

from qualify_original_semantic_floor import checked, icsi_inputs

RATE = 16000
FRAME = 320
SOURCES = {
    "INTAKE.json": "578ff454c8daccecdba5eca25083d85c9ef3008ea0e3c7369616dba035946807",
    "snapshot/preview/metadata.jsonl": "3af7a80fb4a4441918285d75f684fa399aeca969846c2fcfd122960596b9ce32",
    "review/windows.jsonl": "c79b68ca4964a486bb683fb5e24400d1e4f4de4017f1e12e5d1b226740a1ca2d",
    "review/MANIFEST.json": "551f98b2936b8876c12c99a2eb6864668b83aba6e8000e1fa0cbb806d46679e1",
}
NATIVE_SHA = "f48832c2d1d319325bf33b8e685cd6335a72c6ff490a19c1416883c08491d6b3"
# One self-contained conversational turn per previously reserved recording.
# Indices refer to the pinned publisher transcript, never a model's output.
HELD = {
    "en_000006": 15, "en_000013": 2, "en_000014": 55, "en_000016": 2,
    "en_000019": 10, "en_000020": 18, "en_000027": 16, "en_000029": 15,
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")


def write_rows(path, rows):
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def materialize(root, raw):
    if not raw or len(raw) % 2:
        raise ValueError("empty or unaligned mono PCM")
    identity = sha256(raw).hexdigest()
    target = root / "pcm" / (identity + ".pcm")
    if not target.exists():
        target.write_bytes(raw)
    return {"pcm": str(target.relative_to(root)), "sha256": identity, "samples": len(raw) // 2}


def source_splits(root):
    for path, expected in SOURCES.items():
        if digest(root / path) != expected:
            raise ValueError(f"unverified source {path}")
    inventory = json.loads((root / "INTAKE.json").read_text())
    files = {row["recording_id"]: row for row in inventory["files"]}
    metadata = {Path(row["file_name"]).stem: row for row in read_rows(root / "snapshot/preview/metadata.jsonl")}
    splits, speakers, windows = {}, {}, defaultdict(list)
    for row in read_rows(root / "review/windows.jsonl"):
        key = row["recording_id"]
        if splits.setdefault(key, row["split"]) != row["split"] or row["source_audio_sha256"] != files[key]["sha256"]:
            raise ValueError(f"inconsistent recording assignment {key}")
        windows[key].append(row)
    if len(files) != len(inventory["files"]) or files.keys() != metadata.keys() or files.keys() != splits.keys():
        raise ValueError("missing recording metadata or split")
    for key, row in metadata.items():
        for actor in row["speakers"]:
            if speakers.setdefault(actor["speaker_id"], splits[key]) != splits[key]:
                raise ValueError("a speaker crosses partitions")
    if {key for key, split in splits.items() if split == "holdout"} != HELD.keys():
        raise ValueError("the reserved speaker cohort changed")
    return files, metadata, splits, windows


def stereo(path):
    import numpy as np
    decoded = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-ar", str(RATE),
                                        "-ac", "2", "-f", "s16le", "pipe:1"])
    return np.frombuffer(decoded, dtype="<i2").reshape(-1, 2)


def sample(seconds):
    return round(seconds * RATE)


def review_prefix(root, audio, row, take, split):
    # A transcript proposes the cutoff. Only PCM up to that cutoff goes to
    # reviewers. The paired continuation lives in the separate source index.
    end = sample(row["response_start_seconds"])
    start = sample(row["context_start_seconds"])
    if not 0 <= start < end <= len(audio):
        raise ValueError("invalid dual-channel source interval")
    listener = row["response_channel"]
    if listener not in (0, 1):
        raise ValueError("invalid channel assignment")
    identity = f"{row['recording_id']}-{take:03d}"
    channels = [materialize(root, audio[start:end, ch].tobytes()) for ch in (1 - listener, listener)]
    return {"id": identity, "split": split, "group": row["recording_id"], "source_sha256": row["source_audio_sha256"],
            "start_sample": start, "end_sample": end, "caller_channel": 1 - listener, "listener_channel": listener,
            "caller": channels[0], "prior_listener_audio": channels[1], "review_status": "pending",
            "input_end_frame": (end - start + FRAME - 1) // FRAME - 1}


def holdout_turn(root, audio, key, row, source):
    turn = row["transcript"][HELD[key]]
    channel = turn["channel"]
    left, right = sample(turn["start"]), sample(turn["end"])
    if not 0 <= left < right <= len(audio):
        raise ValueError("evaluation interval outside recording")
    # Keep the original sample level. Do not include the other side's reply.
    return {"id": f"human-{key}", "group": key, "kind": "conversation", "speaker_id": next(
        entry["speaker_id"] for entry in row["speakers"] if entry["channel"] == channel),
        "source_sha256": source["sha256"], "source_channel": channel, "transcript_index": HELD[key],
        "start_sample": left, "end_sample": right, "transcript": turn["text"],
        "overlap_eligibility": "pending_independent_prefix_review", **materialize(root, audio[left:right, channel].tobytes())}


def reserved_inputs(args, rows, groups):
    _, held = icsi_inputs(args.inventory, args.teacher, set(groups))
    reserved = {r["pcm_sha256"] for r in held}
    component = [r for r in rows if r["split"] == "test"]
    if len(component) != 120:
        raise ValueError("component holdout changed")
    for row in component:
        reserved.update((row["audio_sha256"], sha256(waveform(row)).hexdigest()))
    candor = json.loads(checked(args.candor))["cases"]
    if len(candor) != 335:
        raise ValueError("CANDOR holdout changed")
    reserved.update(r["input_sha256"] for r in candor)
    panel = args.sealed / "panel"
    registration = panel / "registration.json"
    cases = panel / "cases.json"
    if digest(registration) != "1e359000e9dbde1517711094c3a5319a65394d98e35884dcf033733a41966534":
        raise ValueError("sealed panel changed")
    if digest(cases) != json.loads(registration.read_text())["cases_sha256"]:
        raise ValueError("sealed cases changed")
    sealed = json.loads(cases.read_text())
    for case in sealed:
        reserved.add(case["initial_id"])
        if "followup_id" in case:
            reserved.add(case["followup_id"])
        elif "duration_ms" not in case:
            raise ValueError("unregistered sealed follow-up")
    if digest(args.reference) != "553ec41969683addc857c87ad0f0db5153466aee4de584b14ee94f8cd7c2c97a":
        raise ValueError("matched reference panel changed")
    for case in json.loads(args.reference.read_text()):
        reserved.add(case.get("initial", case)["sha256"])
        if "followup" in case:
            reserved.add(case["followup"]["sha256"])
    return reserved, {"held_icsi": len(held), "held_component": len(component), "held_candor": len(candor),
                      "held_sealed": len(sealed), "reference_sha256": digest(args.reference),
                      "sealed_sha256": digest(registration), "candor_sha256": digest(args.candor)}


def waveform(row):
    path = Path(row["audio"])
    if digest(path) != row["audio_sha256"]:
        raise ValueError(f"changed native waveform {row['id']}")
    with wave.open(str(path)) as wav:
        if wav.getparams()[:3] != (1, 2, RATE) or not wav.getnframes():
            raise ValueError("unexpected waveform format")
        return wav.readframes(wav.getnframes())


def complete_turn(row, pcm):
    # Complete-turn labels cannot supervise a prefix. The reader sees only
    # captured audio and the tool definitions available before the turn.
    inputs = {"id": row["id"], "split": row["split"], "group": row.get("group"),
              "source": row["source"], "audio": row["audio"], "audio_sha256": row["audio_sha256"],
              "pcm_sha256": sha256(pcm).hexdigest(), "start_sample": 0, "end_sample": len(pcm) // 2,
              "objective": row["objective"], "tools": row.get("tools", []),
              "input_end_frame": (len(pcm) // 2 - 1) // FRAME}
    target = {"id": row["id"], "decision": row.get("decision"), "assistant_target": row["assistant_target"],
              "native_tool_calls": row.get("native_tool_calls", []), "evaluation_kind": row.get("evaluation_kind"),
              "supervision": "complete_turn_only"}
    if row["objective"] == "native_acoustic_turn":
        from prepare_native_acoustic_turns import admissible
        if not admissible(target["native_tool_calls"], inputs["tools"]):
            raise ValueError("invalid registered native call")
        if not target["assistant_target"] and not target["native_tool_calls"]:
            raise ValueError("empty native target")
    return inputs, target


def inherit_native(args, root, splits):
    if digest(args.native) != NATIVE_SHA:
        raise ValueError("the screened native corpus changed")
    rows = read_rows(args.native)
    groups, audio_groups, supervised = {}, {}, []
    inputs, targets, derivatives, pcm_groups = [], [], {}, {}
    if len(rows) != len({r["id"] for r in rows}):
        raise ValueError("duplicate native IDs")
    for r in rows:
        split = r["split"]
        if split not in ("train", "validation", "test"):
            raise ValueError("unknown partition")
        group = r.get("group")
        parent = r.get("rebalance_parent_id", r["id"])
        if derivatives.setdefault(parent, split) != split:
            raise ValueError("derivative crosses partitions")
        if group and groups.setdefault(group, split) != split:
            raise ValueError(f"cross-split group {group}")
        if audio_groups.setdefault(r["audio_sha256"], split) != split:
            raise ValueError("duplicate waveform across partitions")
        if group in splits and (splits[group], split) != ("train", "train"):
            raise ValueError("reserved natural dialogue in inherited corpus")
    reserved, audit = reserved_inputs(args, rows, groups)
    for r in rows:
        if r["split"] == "test":
            continue
        path = Path(r["audio"])
        pcm = waveform(r)
        key = sha256(pcm).hexdigest()
        if key in reserved or r["audio_sha256"] in reserved:
            raise ValueError(f"reserved audio in fit corpus {r['id']}")
        if pcm_groups.setdefault(key, r["split"]) != r["split"]:
            raise ValueError("same PCM crosses partitions")
        if r["objective"] != "native_floor_decision":
            input_row, target_row = complete_turn(r, pcm)
            inputs.append(input_row)
            targets.append(target_row)
            continue
        if key != r["source_pcm_sha256"] or key in reserved:
            raise ValueError("invalid or held-out floor waveform")
        values = r["teacher_probabilities"]
        if set(values) != {"finished", "continuing", "waiting", "backchannel"} or any(
                not 0 <= p <= 1 for p in values.values()) or abs(sum(values.values()) - 1) > 1e-5:
            raise ValueError("invalid original teacher distribution")
        supervised.append({"id": r["id"], "group": r["group"], "split": r["split"],
                           "audio": str(path), "audio_sha256": r["audio_sha256"], "pcm_sha256": key,
                           "start_sample": 0, "end_sample": len(pcm) // 2, "checkpoint_delay_ms": r["checkpoint_delay_ms"],
                           "source_event": r["floor_event_id"], "teacher_receipt_sha256": r["teacher_receipt_sha256"],
                           "teacher_probabilities": r["teacher_probabilities"],
                           "manual_label": None if r["floor_label"] == "teacher_only" else r["floor_label"]})
    write_rows(root / "floor.jsonl", supervised)
    write_rows(root / "turn-inputs.jsonl", inputs)
    write_rows(root / "turn-targets.jsonl", targets)
    counts = Counter(r["split"] + "/" + r["objective"] for r in inputs)
    return {"floor_rows": len(supervised), "source_partitions": dict(Counter(r["split"] for r in rows)),
            "floor_labels": dict(Counter(r["manual_label"] or "teacher_only" for r in supervised)),
            "completed_turns": dict(counts), "source_groups": len(groups), "verified_fit_pcm": len(pcm_groups),
            "cross_split_pcm": 0, "reserved_hash_matches": 0, **audit}


def build(args):
    files, metadata, splits, windows = source_splits(args.source)
    root = args.out
    root.mkdir(mode=0o700)
    (root / "pcm").mkdir()
    inherited = inherit_native(args, root, splits)
    examples, targets, held = [], [], []
    for index, (key, file) in enumerate(sorted(files.items()), 1):
        path = args.source / file["file"]
        if digest(path) != file["sha256"]:
            raise ValueError("source audio changed")
        audio = stereo(path)
        if splits[key] == "holdout":
            held.append(holdout_turn(root, audio, key, metadata[key], file))
        else:
            for i, row in enumerate(windows[key]):
                prefix = review_prefix(root, audio, row, i, splits[key])
                examples.append(prefix)
                targets.append({"id": prefix["id"], "kind": row["kind"], "proposed_gap_s": row["estimated_gap_seconds"],
                                "response_end_sample": sample(row["response_end_seconds"]),
                                "source": str(path), "status": "unreviewed"})
        print(json.dumps({"done": index,
                          "recording": key, "split": splits[key]}), flush=True)
    write_rows(root / "review-inputs.jsonl", examples)
    write_rows(root / "continuations.jsonl", targets)
    write_json(root / "panel.json", held)
    summary = {"sources": SOURCES, "native_sha256": NATIVE_SHA, "recordings": dict(Counter(splits.values())),
               "review_only": dict(Counter(r["split"] for r in examples)), "held": len(held), "inherited": inherited,
               "input_rate_hz": RATE, "frame_samples": FRAME, "speaker_overlap": 0,
               "eligible_for_training": "train floor and complete-turn rows only", "independent_reviews_added": 0,
               "files": {f.name: digest(f) for f in sorted(root.glob("*.json*"))}}
    write_json(root / "registration.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "native", "inventory", "teacher", "candor", "sealed", "reference", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    build(parser.parse_args())
