"""Register and stage human readings at neutral and three expressive grades."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile
from tempfile import TemporaryDirectory
import wave

from audit_opening_breath import digest, read_pinned, write_json
from prepare_expresso_read_pairs import to_model_wav
from training_suite.training.sophon_voice.data import SAMPLE_RATE, inspect_model_audio, transcript_digest
from training_suite.training.sophon_voice.graded_readings import PROTOCOL, SPLITS, STYLES, TAKES


PASSAGE_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
READER_CODE = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")
MAX_TAKE_BYTES = 24 * 96_000 * 2 + 65_536


def registered_cases(rows):
    cases, scripts = {}, set()
    for row in rows:
        name, split, style, text = (row[key] for key in ("id", "split", "style", "text"))
        if not isinstance(name, str) or not isinstance(text, str):
            raise ValueError("Graded reading prompts need a passage identifier and text")
        script = transcript_digest(text)
        if (not PASSAGE_ID.fullmatch(name) or name in cases or split not in SPLITS or style not in STYLES
                or not text.strip() or "<" in text or ">" in text or script in scripts):
            raise ValueError(f"Invalid or repeated graded reading prompt: {name}")
        cases[name] = {"id": name, "split": split, "style": style, "text": text, "script_sha256": script}
        scripts.add(script)
    if {(row["split"], row["style"]) for row in cases.values()} != {
        (split, style) for split in SPLITS for style in STYLES
    }:
        raise ValueError("Register all four affect directions in each reader group")
    return cases


def register(args):
    rows = read_pinned(args.prompts, args.prompts_sha256)
    cases = registered_cases(rows)
    write_json(args.out, {"protocol": PROTOCOL, "prompts_sha256": args.prompts_sha256,
                         "cases": list(cases.values())})


def archive_recordings(path, pin, registration_pin, *, protocol=PROTOCOL):
    if digest(Path(path)) != pin:
        raise ValueError(f"Returned archive digest changed: {path}")
    with tarfile.open(path, "r:") as archive:
        files = {}
        for member in archive:
            if not member.isfile() or member.name in files or member.size > MAX_TAKE_BYTES:
                raise ValueError(f"Unexpected archive member: {member.name}")
            files[member.name] = member
        if "capture.json" not in files:
            raise ValueError("The returned archive has no capture manifest")
        capture = json.load(archive.extractfile(files["capture.json"]))
        if capture.get("protocol") != protocol or capture["registration_sha256"] != registration_pin:
            raise ValueError("The returned recordings must bind their worksheet registration")
        recordings = capture["recordings"]
        expected = {f"audio/{row['case']}-{row['take']}.wav" for row in recordings}
        if len(expected) != len(recordings) or files.keys() != expected | {"capture.json"}:
            raise ValueError("The archive does not contain exactly its registered recordings")
        for row in recordings:
            name = f"audio/{row['case']}-{row['take']}.wav"
            if row["path"] != name:
                raise ValueError(f"Unexpected archive path for {row['case']}/{row['take']}")
            yield row, archive.extractfile(files[name]).read()


def capture_takes(cases, registration_pin, archives):
    groups = defaultdict(dict)
    reader_splits, used_sources = {}, set()
    for path, pin in archives:
        for row, raw in archive_recordings(path, pin, registration_pin):
            name, reader, take = (row[field] for field in ("case", "reader", "take"))
            if (name not in cases or not READER_CODE.fullmatch(reader) or take not in TAKES
                    or take in groups[name, reader]):
                raise ValueError(f"Unknown or duplicate graded take: {name}/{reader}/{take}")
            split = cases[name]["split"]
            if reader_splits.setdefault(reader, split) != split:
                raise ValueError("A graded recording reader cannot appear in both groups")
            source_pin = sha256(raw).hexdigest()
            if source_pin != row["sha256"] or source_pin in used_sources:
                raise ValueError(f"Changed or repeated original waveform: {name}/{reader}/{take}")
            used_sources.add(source_pin)
            try:
                with wave.open(BytesIO(raw), "rb") as original:
                    rate = original.getframerate()
                    frames = original.getnframes()
                    valid = (original.getnchannels() == 1 and original.getsampwidth() == 2
                             and original.getcomptype() == "NONE" and rate == row["sample_rate_hz"]
                             and 8_000 <= rate <= 96_000
                             and 3 * rate <= frames <= 24 * rate
                             and len(original.readframes(frames)) == frames * 2)
            except (EOFError, wave.Error):
                valid = False
            groups[name, reader][take] = (
                source_pin, raw, to_model_wav(raw, min_seconds=3, max_seconds=24) if valid else None,
            )
    return groups


def stage(args):
    plan = read_pinned(args.registration, args.registration_sha256)
    cases = registered_cases(plan["cases"])
    if plan.get("protocol") != PROTOCOL or list(cases.values()) != plan["cases"]:
        raise ValueError("Expected the pinned graded reading plan and transcript digests")
    captures = capture_takes(cases, args.registration_sha256, args.archive)
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(prefix=".graded-affect-", dir=args.out.parent) as workspace:
        output = Path(workspace) / "corpus"
        output.mkdir(mode=0o700)
        (output / "audio").mkdir(mode=0o700)
        (output / "original").mkdir(mode=0o700)
        observations, whisper, groups, omissions = [], [], [], []
        used_pcm = set()
        counts = Counter()
        for (name, reader), takes in sorted(captures.items()):
            missing = [take for take in TAKES if take not in takes or takes[take][2] is None]
            if missing:
                omissions.append({"case": name, "reader": reader, "missing_or_invalid_takes": missing})
                continue
            case = cases[name]
            identities = {}
            for take in TAKES:
                source_pin, raw, audio = takes[take]
                identity = sha256(f"{name}\0{reader}\0{take}".encode()).hexdigest()
                path = output / "audio" / f"{identity}.wav"
                original = output / "original" / path.name
                path.write_bytes(audio)
                original.write_bytes(raw)
                frames, pcm = inspect_model_audio(path)
                if pcm in used_pcm:
                    raise ValueError(f"Repeated model-rate waveform: {name}/{reader}/{take}")
                used_pcm.add(pcm)
                identities[take] = identity
                file, audio_pin = str(path.relative_to(output)), digest(path)
                observations.append({"parent": identity, "speaker": reader, "annotation": case["text"],
                                     "review_stratum": "default" if take == "neutral" else case["style"],
                                     "requested_grade": take, "seconds": frames / SAMPLE_RATE,
                                     "source_sha256": source_pin,
                                     "original_playback": {"file": str(original.relative_to(output)),
                                                           "sha256": source_pin},
                                     "playback": {"file": file, "sha256": audio_pin}})
                whisper.append({"id": identity, "text": case["text"], "file": file, "waveform_sha256": audio_pin,
                                "samples": frames, "language": "en", "max_arrival_gap_ms": None})
            groups.append({"case": name, "speaker": reader, "split": case["split"], "style": case["style"],
                           "script_sha256": case["script_sha256"], "takes": identities})
            counts[case["split"], case["style"]] += 1
        write_json(output / "manifest.json", {
            "protocol": PROTOCOL, "registration_sha256": args.registration_sha256,
            "archive_sha256": [pin for _, pin in args.archive], "review": observations, "groups": groups,
            "omissions": omissions,
            "complete_by_group_and_style": {f"{split}/{style}": counts[split, style]
                                            for split in SPLITS for style in STYLES},
            "scripts_without_complete_group": sorted(cases.keys() - {group["case"] for group in groups}),
        })
        write_json(output / "whisper-catalog.json", {"cases": whisper})
        output.rename(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    registrar = commands.add_parser("register")
    registrar.add_argument("--prompts", required=True, type=Path)
    registrar.add_argument("--prompts-sha256", required=True)
    registrar.add_argument("--out", required=True, type=Path)
    registrar.set_defaults(run=register)
    importer = commands.add_parser("stage")
    importer.add_argument("--registration", required=True, type=Path)
    importer.add_argument("--registration-sha256", required=True)
    importer.add_argument("--archive", nargs=2, required=True, action="append", metavar=("TAR", "SHA256"))
    importer.add_argument("--out", required=True, type=Path)
    importer.set_defaults(run=stage)
    options = parser.parse_args()
    options.run(options)
