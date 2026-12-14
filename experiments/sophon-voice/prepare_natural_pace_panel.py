"""Register transcript- and reader-disjoint natural-pacing recordings."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile

import soundfile

from audit_opening_breath import digest, read_pinned, write_json
from prepare_native_segment_pause import boundary_positions, stock_router
from training_suite.training.sophon_voice.data import transcript_digest


def prior_texts(paths):
    excluded = set()
    for path in paths:
        registered = read_pinned(Path(path), paths[path])
        excluded.update(transcript_digest(row["annotation"]) for row in registered.get("review", ()))
        excluded.update(row["script_sha256"] for row in registered.get("cases", ()))
    return excluded


def register(args):
    transcripts = read_pinned(args.transcripts, args.transcripts_sha256)
    split = stock_router(args.router)
    sources = {path: pin for path, pin in args.exclude}
    excluded = prior_texts(sources)
    candidates = []
    for name, text in sorted(transcripts.items()):
        if not re.fullmatch(r"sentences_\d{2}_regular", name):
            continue
        script = transcript_digest(text)
        boundaries = boundary_positions(split(text))
        if script not in excluded and len(boundaries) >= 2:
            candidates.append({"name": name, "text": text, "script_sha256": script, "boundaries": boundaries})
    candidates.sort(key=lambda row: sha256(f"natural-pacing-panel-v1:{row['script_sha256']}".encode()).digest())
    if len({row["script_sha256"] for row in candidates}) != len(candidates) or len(candidates) < 10:
        raise ValueError("The registry needs ten or more distinct new multi-sentence prompts")
    groups = {"fit": {"readers": args.fit, "scripts": candidates[4:]},
              "held": {"readers": args.held, "scripts": candidates[:4]}}
    readers = [*args.fit, *args.held]
    if any(not re.fullmatch(r"p\d{3}", reader) for reader in readers) or len(set(readers)) != len(readers):
        raise ValueError("Fitting and held readers must be distinct original speaker codes")
    write_json(args.out, {"scope": "Regular recorded English readings. Separate script and reader groups.",
                          "transcripts_sha256": args.transcripts_sha256, "prior_sources": sources, "groups": groups})


def stage(args):
    plan = read_pinned(args.registration, args.registration_sha256)
    archives = {reader: (Path(path), pin) for reader, path, pin in args.archive}
    group = plan["groups"][args.group]
    if archives.keys() != set(group["readers"]) or len(archives) != len(args.archive):
        raise ValueError("Use only the original speaker archives for the selected cohort")
    out = args.out
    audio = out / "audio"
    audio.mkdir(parents=True, mode=0o700)
    rows, archive_pins = [], {}
    for reader in group["readers"]:
        archive, expected = archives[reader]
        if digest(archive) != expected:
            raise ValueError(f"Original reader archive changed: {reader}")
        archive_pins[reader] = {"path": str(archive), "sha256": expected}
        with ZipFile(archive) as original:
            for case in group["scripts"]:
                source = f"{reader}/{case['name']}.wav"
                name = f"{reader}-{case['name']}"
                destination = audio / f"{name}.wav"
                raw = original.read(source)
                if len(raw) > 15_000_000:
                    raise ValueError("Registered long speech clip exceeds expected size")
                audio_info = soundfile.info(BytesIO(raw))
                if audio_info.format not in ("WAV", "WAVEX") or (audio_info.channels, audio_info.samplerate) != (1, 48000):
                    raise ValueError("Expected original mono 48 kHz reviewer audio")
                with destination.open("xb") as stream:
                    stream.write(raw)
                rows.append({"parent": name, "speaker": reader, "annotation": case["text"], "seconds": audio_info.duration,
                             "review_stratum": "ordinary", "script_sha256": case["script_sha256"],
                             "boundaries": case["boundaries"], "archive_member": source,
                             "playback": {"file": str(destination.relative_to(out)), "sha256": digest(destination)}})
    write_json(out / "manifest.json", {"audio_origin": "Original EARS regular speech",
                                      "registration_sha256": args.registration_sha256, "cohort": args.group,
                                      "archives": archive_pins, "review": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    registry = commands.add_parser("register")
    for name in ("transcripts", "router", "out"):
        registry.add_argument(f"--{name}", required=True, type=Path)
    registry.add_argument("--transcripts-sha256", required=True)
    registry.add_argument("--exclude", nargs=2, action="append", required=True)
    for name in ("fit", "held"):
        registry.add_argument(f"--{name}", nargs=2, required=True)
    registry.set_defaults(handler=register)
    acquire = commands.add_parser("stage")
    acquire.add_argument("--registration", type=Path, required=True)
    acquire.add_argument("--registration-sha256", required=True)
    acquire.add_argument("--group", choices=("fit", "held"), required=True)
    acquire.add_argument("--archive", nargs=3, action="append", required=True)
    acquire.add_argument("--out", type=Path, required=True)
    acquire.set_defaults(handler=stage)
    args = parser.parse_args()
    args.handler(args)
