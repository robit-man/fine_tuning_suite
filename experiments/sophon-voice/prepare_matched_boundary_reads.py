"""Register and stage matched human readings with multiple native sentence boundaries."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re

from audit_opening_breath import digest, read_pinned, write_json
from prepare_expresso_read_pairs import STYLES, to_model_wav
from prepare_native_segment_pause import boundary_positions, stock_router
from training_suite.sophon_speech import validate_speech_text
from training_suite.training.sophon_voice.data import SAMPLE_RATE, inspect_model_audio, transcript_digest


SPLITS = ("train", "dev")
TAKES = ("neutral", "directed")


def register(args):
    scripts = read_pinned(args.scripts, args.scripts_sha256)
    route = stock_router(args.server)
    previous = [read_pinned(Path(path), pin) for path, pin in args.exclude]
    used_scripts = {case["script_sha256"] for panel in previous for case in panel["pairs"]}
    prior_readers = {case["speaker"] for panel in previous for case in panel["pairs"]}
    names, cases = set(), []
    for row in scripts:
        name, split, style, text = (row[key] for key in ("id", "split", "style", "text"))
        if (not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) or name in names
                or split not in SPLITS or style not in STYLES or style == "default"):
            raise ValueError(f"Invalid or duplicate prompt registration: {name}")
        validate_speech_text(text)
        script = transcript_digest(text)
        boundaries = boundary_positions(route(text))
        if script in used_scripts or len(boundaries) < 2:
            raise ValueError(f"Expected a fresh script with multiple native boundaries: {name}")
        names.add(name)
        used_scripts.add(script)
        cases.append({"id": name, "split": split, "style": style, "text": text,
                      "script_sha256": script, "boundaries": boundaries})
    if {row["split"] for row in cases} != set(SPLITS):
        raise ValueError("Register independent training and development scripts")
    write_json(args.out, {
        "scope": "Matched human speech for multi-boundary pacing training and optimizer checks",
        "scripts_sha256": args.scripts_sha256, "server_sha256": digest(args.server),
        "excluded_manifest_sha256": [pin for _, pin in args.exclude], "prior_readers": sorted(prior_readers),
        "excluded_audio_sha256": sorted({row["playback"]["sha256"] for panel in previous for row in panel["review"]}),
        "cases": cases,
    })


def prepare(args):
    plan = read_pinned(args.registration, args.registration_sha256)
    capture = read_pinned(args.capture, args.capture_sha256)
    if capture["registration_sha256"] != args.registration_sha256:
        raise ValueError("Recordings must bind the original script registration")
    cases = {row["id"]: row for row in plan["cases"]}
    returned, speaker_split = defaultdict(dict), {}
    source_root = args.capture.parent.resolve()
    excluded_readers = set(plan["prior_readers"])
    excluded_audio = set(plan["excluded_audio_sha256"])
    for row in capture["recordings"]:
        name, reader, take = (row[field] for field in ("case", "reader", "take"))
        if (name not in cases or not reader or reader != reader.strip() or reader in excluded_readers
                or take not in TAKES or take in returned[name, reader]):
            raise ValueError(f"Invalid or duplicate recording identity: {name}/{reader}/{take}")
        split = cases[name]["split"]
        if speaker_split.setdefault(reader, split) != split:
            raise ValueError("A reader cannot span the training and optimizer groups")
        path = (source_root / row["path"]).resolve(strict=True)
        if not path.is_relative_to(source_root):
            raise ValueError("Recordings must reside alongside their capture manifest")
        source = path.read_bytes()
        if sha256(source).hexdigest() != row["sha256"]:
            raise ValueError(f"Original capture bytes changed: {path.name}")
        wav = to_model_wav(source, min_seconds=3., max_seconds=24.)
        if row["sha256"] in excluded_audio or (wav is not None and sha256(wav).hexdigest() in excluded_audio):
            raise ValueError(f"Recording reuses an archived evaluation waveform: {path.name}")
        returned[name, reader][take] = {"source_sha256": row["sha256"], "wav": wav}

    args.out.mkdir(mode=0o700)
    audio = args.out / "audio"
    audio.mkdir()
    reviewed, pairs, omissions = [], [], []
    used_pcm = set()
    counts = Counter()
    for (name, reader), takes in sorted(returned.items()):
        bad = [take for take in TAKES if take not in takes or takes[take]["wav"] is None]
        if bad:
            omissions.append({"case": name, "reader": reader, "missing_or_invalid_takes": bad})
            continue
        case = cases[name]
        recordings = {}
        pcm = set()
        for take in TAKES:
            identity = sha256(f"{name}\0{reader}\0{take}".encode()).hexdigest()
            path = audio / f"{identity}.wav"
            path.write_bytes(takes[take]["wav"])
            frames, waveform = inspect_model_audio(path)
            pcm.add(waveform)
            recordings[take] = {"parent": identity, "speaker": reader,
                                "review_stratum": "default" if take == "neutral" else case["style"],
                                "annotation": case["text"], "seconds": frames / SAMPLE_RATE,
                                "playback": {"file": str(path.relative_to(args.out)), "sha256": digest(path)},
                                "source_sha256": takes[take]["source_sha256"]}
        if len(pcm) != len(TAKES) or pcm & used_pcm:
            raise ValueError(f"Repeated waveform across registered human takes: {name}/{reader}")
        used_pcm.update(pcm)
        reviewed.extend(recordings.values())
        pairs.append({"case": name, "neutral": recordings["neutral"]["parent"],
                      "directed": recordings["directed"]["parent"], "split": case["split"],
                      "script_sha256": case["script_sha256"], "style": case["style"],
                      "speaker": reader, "boundaries": case["boundaries"]})
        counts[case["split"]] += len(case["boundaries"])
    write_json(args.out / "manifest.json", {
        "scope": plan["scope"], "registration_sha256": args.registration_sha256,
        "capture_sha256": args.capture_sha256, "server_sha256": plan["server_sha256"],
        "review": reviewed, "pairs": pairs, "candidate_boundaries_by_split": dict(counts),
        "omissions": omissions, "scripts_without_complete_pair": sorted(cases.keys() - {row["case"] for row in pairs}),
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    registrar = commands.add_parser("register")
    registrar.add_argument("--server", required=True, type=Path)
    registrar.add_argument("--exclude", nargs=2, action="append", required=True, metavar=("MANIFEST", "SHA256"))
    for command, paths, handler in ((registrar, ("scripts",), register),
                                    (commands.add_parser("prepare"), ("registration", "capture"), prepare)):
        for name in paths:
            command.add_argument(f"--{name}", required=True, type=Path)
            command.add_argument(f"--{name}-sha256", required=True)
        command.add_argument("--out", required=True, type=Path)
        command.set_defaults(run=handler)
    options = cli.parse_args()
    options.run(options)
