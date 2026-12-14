"""Screen mirrored MEAD audio for complete, transcript-matched acted grades."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
from tarfile import open as tar_open

import soundfile

from audit_opening_breath import digest, read_pinned, words, write_json
from training_suite.training.sophon_voice.data import transcript_digest


STYLES = {"neutral": "neutral", "angry": "anger", "happy": "happiness", "sad": "sadness", "surprised": "surprise"}
NAME = re.compile(
    r"(?P<actor>[MW]\d{3})_(?P<style>[a-z]+)_level_(?P<grade>[123])_"
    r"(?:(?P=actor)_(?P=style)_level_(?P=grade)_)*(?P<utterance>\d{3})\.wav"
)


def stage(args):
    if digest(args.archive) != args.archive_sha256 or digest(args.labels) != args.labels_sha256:
        raise ValueError("The mirror archive or grade index differs from the pinned publisher inventory")
    exclude = read_pinned(args.exclude, args.exclude_sha256)
    excluded_actors = {row["actor"] for row in exclude["pairs"]}
    index = defaultdict(list)
    with args.labels.open(newline="") as source:
        for row in csv.DictReader(source):
            name = row["filename"]
            match = NAME.fullmatch(name)
            if match is None or match["style"] not in STYLES or match["actor"] in excluded_actors:
                continue
            actor, style, grade, utterance = match.group("actor", "style", "grade", "utterance")
            first_generic = 31 if style == "neutral" else 21
            number = int(utterance)
            if args.remaining_generic:
                selected = first_generic + 3 <= number < first_generic + 10
            else:
                selected = 1 <= number <= 3 or first_generic <= number < first_generic + 3
            if selected and (style != "neutral" or grade == "1"):
                index[actor, style, int(grade), int(utterance)].append(name)
    if not index:
        raise ValueError("No eligible new actor and grade slots in the frozen source window")

    chosen = {names[0]: key for key, names in index.items() if len(names) == 1}
    root = args.out
    (root / "audio").mkdir(parents=True)
    ctc, whisper, takes, found = [], [], [], set()
    with tar_open(args.archive, "r|gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name).name
            if name not in chosen:
                continue
            if not member.isfile() or name in found or not 0 < member.size <= 12_000_000:
                raise ValueError(f"Unexpected or duplicate selected recording: {name}")
            found.add(name)
            actor, style, grade, utterance = chosen[name]
            identity = f"{actor}_{style}_{grade}_{utterance:03d}"
            relative = f"audio/{identity}.wav"
            path = root / relative
            with archive.extractfile(member) as stream:
                audio = stream.read()
            info = soundfile.info(BytesIO(audio))
            if info.format not in ("WAV", "WAVEX") or info.frames <= 0 or info.samplerate <= 0:
                raise ValueError(f"Expected a usable mirror WAV for {identity}")
            with path.open("xb") as stream:
                stream.write(audio)
            pin = digest(path)
            takes.append({"id": identity, "actor": actor, "style": STYLES[style], "publisher_grade": grade,
                          "index": utterance, "archive_member": member.name, "file": relative, "sha256": pin,
                          "sample_rate_hz": info.samplerate, "samples": info.frames})
            ctc.append({"parent": identity, "speaker": actor, "annotation": "", "review_stratum": STYLES[style],
                        "playback": {"file": relative, "sha256": pin}})
            whisper.append({"id": identity, "file": relative, "text": "", "waveform_sha256": pin, "samples": info.frames,
                            "sample_rate_hz": info.samplerate, "language": "en", "max_arrival_gap_ms": None})
    if not takes:
        raise ValueError("The archive had no candidate recordings at the preregistered slots")
    write_json(root / "takes.json", {"archive_sha256": args.archive_sha256, "label_index_sha256": args.labels_sha256,
                                      "source_window": "remaining_generic" if args.remaining_generic else "common_and_first_generic",
                                      "excluded_previous_actors": sorted(excluded_actors), "candidate_slots": len(index),
                                      "unresolved_slots": [list(key) for key, names in sorted(index.items()) if len(names) != 1],
                                      "missing_archive_members": sorted(chosen.keys() - found), "rows": takes})
    write_json(root / "ctc-input.json", {"review": ctc})
    write_json(root / "whisper-input.json", {"cases": whisper})


def match(args):
    root = args.input
    takes = read_pinned(root / "takes.json", args.takes_sha256)
    scripts = read_pinned(args.scripts, args.scripts_sha256)
    refs = {tuple(words(text)): text for text in scripts["sentences"]}
    if len(refs) != 13 or not all(refs):
        raise ValueError("Use the thirteen common and shared generic publisher passages")
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    whisper = read_pinned(args.whisper, args.whisper_sha256)
    if (ctc["input_sha256"] != digest(root / "ctc-input.json")
            or whisper["catalog_sha256"] != digest(root / "whisper-input.json")):
        raise ValueError("Both original recognizers must score the registered waveform catalogs")
    actual = {row["id"] for row in takes["rows"]}
    left = {row["parent"]: row for row in ctc["rows"]}
    right = {row["id"]: row for row in whisper["rows"]}
    if not (actual == left.keys() == right.keys()
            and len(actual) == len(takes["rows"]) == len(ctc["rows"]) == len(whisper["rows"])):
        raise ValueError("The two recognizers must account for every staged original recording")

    accepted, rejected = defaultdict(list), []
    for take in takes["rows"]:
        key = take["id"]
        if not take["sha256"] == left[key]["hash"] == right[key]["input_sha256"] == digest(root / take["file"]):
            raise ValueError(f"Both clock readings must come from the same original WAV: {key}")
        a = tuple(words(left[key]["decoded"]))
        b = tuple(words(right[key]["transcript"]))
        if a == b and a in refs:
            accepted[take["actor"], refs[a], take["style"], take["publisher_grade"]].append(take)
        else:
            rejected.append({"id": key, "ctc": left[key]["decoded"], "whisper": right[key]["transcript"]})

    groups, missing = [], []
    for actor, text, style in sorted({key[:3] for key in accepted if key[2] != "neutral"}):
        slots = {f"grade_{n}": accepted.get((actor, text, style, n), []) for n in (1, 2, 3)}
        slots["neutral"] = accepted.get((actor, text, "neutral", 1), [])
        base = {"actor": actor, "text": text, "text_sha256": transcript_digest(text), "affect": style}
        if all(len(takes_in_slot) == 1 for takes_in_slot in slots.values()):
            recordings = {label: slot[0] for label, slot in slots.items()}
            if len({row["sha256"] for row in recordings.values()}) != len(recordings):
                raise ValueError(f"Duplicated audio in publisher grades for {actor}/{style}")
            groups.append({**base, "recordings": recordings})
        else:
            missing.append({**base, "takes_per_slot": {label: len(slot) for label, slot in slots.items()}})
    write_json(args.out, {"scope": "Original recordings with publisher-acted levels and exact independent text agreement",
                          "recordings": len(actual), "matched_text": len(actual) - len(rejected),
                          "candidate_slots": takes["candidate_slots"], "complete_groups": len(groups),
                          "by_affect": Counter(group["affect"] for group in groups),
                          "groups": groups, "incomplete_groups": missing, "unmatched_text": rejected,
                          "input_sha256": args.takes_sha256, "scripts_sha256": args.scripts_sha256,
                          "ctc_sha256": args.ctc_sha256, "whisper_sha256": args.whisper_sha256})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(required=True)
    for name, handler, inputs, hashes in (
        ("stage", stage, ("archive", "labels", "exclude"), ("archive", "labels", "exclude")),
        ("match", match, ("input", "scripts", "ctc", "whisper"), ("takes", "scripts", "ctc", "whisper")),
    ):
        sub = modes.add_parser(name)
        sub.set_defaults(run=handler)
        sub.add_argument("--out", type=Path, required=True)
        for field in inputs:
            sub.add_argument(f"--{field}", type=Path, required=True)
        for field in hashes:
            sub.add_argument(f"--{field}-sha256", required=True)
        if name == "stage":
            sub.add_argument("--remaining-generic", action="store_true",
                             help="Stage generic filenames after the first three slots in each style")
    options = cli.parse_args()
    options.run(options)
