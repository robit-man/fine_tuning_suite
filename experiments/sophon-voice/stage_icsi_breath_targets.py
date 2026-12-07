"""Stage ICSI inhale brackets and linked lexical spans for native voice research."""

import argparse
from collections import Counter
from itertools import pairwise
import json
from math import isfinite
from pathlib import Path
from random import Random
import wave
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import scipy
from scipy.signal import resample_poly

from audit_opening_breath import digest, read_pinned, write_json
from training_suite.training.sophon_voice.data import MANIFEST_SCHEMA, inspect_model_audio, transcript_digest


NITE_ID = "{http://nite.sourceforge.net/}id"
SOURCE_RATE = 16_000
OUTPUT_RATE = 24_000
SPLITS = {"train": "train", "calibration": "dev", "test": "test"}


def node_clock(node):
    try:
        start, end = (float(node.get(field, "")) for field in ("starttime", "endtime"))
    except ValueError:
        return None
    return (start, end) if isfinite(start) and isfinite(end) and 0 <= start < end else None


def lexical_word(node):
    text = (node.text or "").strip()
    clock = node_clock(node) if node.tag == "w" and any(ch.isalnum() for ch in text) else None
    return {"text": text, "clock": clock, "id": node.attrib[NITE_ID]} if clock else None


def read_link(child, words_file, positions):
    file_name, sep, target = child.get("href", "").partition("#")
    if not sep or file_name != words_file:
        return None
    bounds = target.split("..")
    if not 1 <= len(bounds) <= 2 or any(not (key.startswith("id(") and key.endswith(")")) for key in bounds):
        return None
    indices = [positions.get(key[3:-1]) for key in bounds]
    if None in indices or indices[0] > indices[-1]:
        return None
    return range(indices[0], indices[-1] + 1)


def candidates(archive, act_member):
    acts = ET.fromstring(archive.read(act_member)).findall("dialogueact")
    identities = {(node.get("participant"), node.get("channel")) for node in acts if node_clock(node)}
    if len(identities) != 1:
        return None, []
    identity = next(iter(identities))
    words_file = Path(act_member).name.replace(".dialogue-acts.xml", ".words.xml")
    words_member = f"ICSI/Words/{words_file}"
    nodes = list(ET.fromstring(archive.read(words_member)))
    positions = {node.attrib[NITE_ID]: index for index, node in enumerate(nodes) if NITE_ID in node.attrib}
    words = [lexical_word(node) for node in nodes]
    previous = {}
    last = None
    for index, word in enumerate(words):
        if word:
            previous[index] = last
            last = index

    records = []
    for act in acts:
        clock = node_clock(act)
        children = [link for child in act if (link := read_link(child, words_file, positions)) is not None]
        if not clock or len(children) != 1:
            continue
        sequence = children[0]
        first = next((index for index in sequence if words[index]), None)
        if first is None or previous[first] is None:
            continue
        before = previous[first]
        _, left = words[before]["clock"]
        onset = words[first]["clock"][0]
        if abs(clock[0] - onset) > .06 or not .18 <= onset - left <= 1.2:
            continue
        gap = nodes[before + 1:first]
        markers = [node for node in gap if node.tag in {"vocalsound", "nonvocalsound"}]
        if not markers:
            role, marker = "unmarked-gap", None
        elif len(markers) == 1 and markers[0].tag == "vocalsound" and markers[0].get("description") in {"breath", "inbreath"}:
            role, marker = "marked-inhale", markers[0]
        else:
            continue
        start = round((left + .02) * SOURCE_RATE)
        spoken = []
        for index in range(first, sequence.stop):
            node, word = nodes[index], words[index]
            if node.tag in {"vocalsound", "nonvocalsound"}:
                break
            if word:
                if word["clock"][1] - start / SOURCE_RATE > 6:
                    break
                spoken.append(word)
        if len(spoken) < 3 or any(a["clock"][1] > b["clock"][0] for a, b in pairwise(spoken)):
            continue
        end = round(spoken[-1]["clock"][1] * SOURCE_RATE)
        if end - start < 2 * SOURCE_RATE:
            continue
        records.append({
            "annotation": words_member, "act_id": act.attrib[NITE_ID], "role": role,
            "marker_id": marker.attrib[NITE_ID] if marker is not None else None,
            "marker_type": marker.get("description") if marker is not None else None,
            "event_clock_s": node_clock(marker) if marker is not None else None,
            "adjacent_word_bracket_s": (left, onset), "source_samples": (start, end), "words": spoken,
            "text_verbatim": " ".join(word["text"] for word in spoken),
        })
    return identity, records


def pair_track(records, quota, seed):
    rng = Random(seed)
    opening = [row for row in records if row["role"] == "marked-inhale"]
    controls = [row for row in records if row["role"] == "unmarked-gap"]
    rng.shuffle(opening)
    rng.shuffle(controls)
    used = []

    def separated(row):
        start, end = row["source_samples"]
        return all(end <= a or start >= b for a, b in used)

    paired = []
    for row in opening:
        if not separated(row):
            continue
        used.append(row["source_samples"])
        span = np.diff(row["adjacent_word_bracket_s"])[0]
        match = min((item for item in controls if separated(item)),
                    key=lambda item: abs(np.diff(item["adjacent_word_bracket_s"])[0] - span), default=None)
        if match is None or abs(np.diff(match["adjacent_word_bracket_s"])[0] - span) > .20:
            used.pop()
            continue
        used.append(match["source_samples"])
        paired.append((row, match))
        if len(paired) == quota:
            break
    return paired


def clip_audio(stream, row, output):
    start, end = row["source_samples"]
    stream.setpos(start)
    signal = np.frombuffer(stream.readframes(end - start), dtype="<i2")
    if len(signal) != end - start:
        raise ValueError("annotated excerpt extends beyond source PCM")
    samples = np.rint(resample_poly(signal.astype(np.float64), 3, 2)).clip(-32768, 32767).astype("<i2")
    with wave.open(str(output), "wb") as writer:
        writer.setparams((1, 2, OUTPUT_RATE, 0, "NONE", "not compressed"))
        writer.writeframes(samples.tobytes())
    frames, pcm = inspect_model_audio(output)
    return {"sha256": digest(output), "pcm_sha256": pcm, "frames": frames}


def run(args):
    index = read_pinned(args.inventory, args.inventory_sha256)
    split_receipt = read_pinned(args.split, args.split_sha256)
    split = split_receipt["splits"]
    annotation_index = read_pinned(args.annotation_index, index["annotations_sha256"])
    reserve = read_pinned(args.reserve, args.reserve_sha256)["review"]
    reserve_speakers = {row["speaker"] for row in reserve}
    track_map = {(track["meeting"], track["channel"]): track for track in index["tracks"]}
    if (digest(args.annotations) != annotation_index["archive_sha256"]
            or split_receipt["annotation_index_sha256"] != index["annotations_sha256"] or index["license"] != "CC-BY-4.0"
            or len(track_map) != len(index["tracks"])):
        raise ValueError("headset inventory does not match the core archive or announced license")
    meeting_split = {m: SPLITS[fold] for fold, values in split.items() for m in values["meetings"]}
    if len(meeting_split) != sum(len(fold["meetings"]) for fold in split.values()):
        raise ValueError("the pinned source meeting splits overlap")
    speaker_split = {m: SPLITS[fold] for fold, values in split.items() for m in values["speakers"]}
    if len(speaker_split) != sum(len(fold["speakers"]) for fold in split.values()):
        raise ValueError("the pinned source speaker splits overlap")

    args.out.mkdir(mode=0o700)
    source_dir = args.out / "source"
    source_dir.mkdir()
    audio_dir = args.out / "audio"
    audio_dir.mkdir()
    artifacts = {}

    def link(path, name):
        if name not in artifacts:
            (args.out / name).hardlink_to(path)
            artifacts[name] = {"path": name, "sha256": digest(path)}
        return artifacts[name]["sha256"]

    link(args.inventory, "source/headset-inventory.json")
    link(args.annotation_index, "source/annotation-index.json")
    link(args.split, "source/split.json")
    link(args.reserve, "source/previous-clock-holdout.json")
    link(args.annotations, "source/ICSI_core_NXT.zip")
    samples, timing = [], []
    rejected = Counter()
    counts = Counter()
    texts = set()
    with ZipFile(args.annotations) as archive:
        terms = source_dir / "LICENCE.txt"
        terms.write_bytes(archive.read("ICSI/LICENCE.txt"))
        for member in sorted(archive.namelist()):
            if not member.startswith("ICSI/DialogueActs/") or not member.endswith(".dialogue-acts.xml"):
                continue
            meeting = Path(member).name.split(".")[0]
            fold = meeting_split.get(meeting)
            if fold is None:
                continue
            identity, records = candidates(archive, member)
            if identity is None:
                rejected["ambiguous_source_channel"] += 1
                continue
            speaker, channel = identity
            track = track_map.get((meeting, channel))
            if not track or speaker_split.get(speaker) != fold or speaker in reserve_speakers:
                rejected["unavailable_or_reserved_source_channel"] += 1
                continue
            pairs = pair_track(records, args.per_track, args.seed + len(samples))
            if not pairs:
                continue
            track_path = args.inventory.parent / track["path"]
            track_name = f"source/{meeting}-{channel}.wav"
            if link(track_path, track_name) != track["sha256"]:
                raise ValueError(f"published track replay differs from inventory: {track_path}")
            with wave.open(str(track_path), "rb") as stream:
                if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes()) != (
                    1, 2, SOURCE_RATE, track["frames"],
                ):
                    raise ValueError(f"unexpected headset file layout: {track_path}")
                for pair in pairs:
                    checks = {transcript_digest(row["text_verbatim"]) for row in pair}
                    if len(checks) != 2 or texts.intersection(checks):
                        rejected["duplicated_transcript_pair"] += 1
                        continue
                    texts.update(checks)
                    pair_id = f"icsi-{meeting.lower()}-{channel}-{len(samples) // 2:04d}"
                    for row in pair:
                        identifier = f"{pair_id}-{row['role']}"
                        name = f"audio/{identifier}.wav"
                        result = clip_audio(stream, row, args.out / name)
                        left = row["source_samples"][0] / SOURCE_RATE
                        samples.append({
                            "id": identifier, "source": "icsi-core-and-headsets", "split": fold,
                            "speaker_id": speaker, "session_id": meeting, "text_verbatim": row["text_verbatim"],
                            "style": row["role"], "language": "en", "transform": "headset-24k",
                            "audio": {"path": name, **result},
                            "origin": {"artifact": track_name, "recording_key": row["act_id"]},
                        })
                        timing.append({"id": identifier, "pair_id": pair_id, "split": fold, "speaker": speaker,
                                       "meeting": meeting, "source_track_sha256": track["sha256"], **row,
                                       "first_word_onset_sample_24k": round((row["words"][0]["clock"][0] - left) * OUTPUT_RATE)})
                        counts[fold] += 1
            print(f"{meeting} {speaker} {channel} {dict(counts)}", flush=True)
    if set(counts) != set(SPLITS.values()):
        raise ValueError(f"the frozen data cannot support every split: {counts}")
    manifest = args.out / "manifest.json"
    write_json(manifest, {"schema": MANIFEST_SCHEMA, "lane": "research-only", "voice_mode": "multi-speaker",
                         "transforms": {"headset-24k": {"version": f"scipy-{scipy.__version__}",
                                                        "method": "source slice then resample_poly(up=3, down=2)"}},
                         "sources": {"icsi-core-and-headsets": {
                             "dataset_family": "ICSI Meeting Corpus",
                             "revision": "ICSI core NXT v1.0 and publisher headset signals",
                             "license": {"id": "CC-BY-4.0", "lane": "research-only", "evaluation_only": False,
                                         "terms": {"path": "source/LICENCE.txt", "sha256": digest(terms)}},
                             "artifacts": list(artifacts.values()),
                         }}, "samples": samples})
    write_json(args.out / "timing.json", {
        "source": "https://groups.inf.ed.ac.uk/ami/icsi/download/",
        "manifest_sha256": digest(manifest), "source_rate_hz": SOURCE_RATE, "output_rate_hz": OUTPUT_RATE,
        "held_out_speakers": sorted(reserve_speakers), "counts": counts, "exclusions": rejected, "rows": timing,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("annotations", "annotation-index", "inventory", "split", "reserve", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("inventory", "split", "reserve"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--per-track", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()
    if args.per_track < 1:
        parser.error("per-track pair count must be positive")
    run(args)
