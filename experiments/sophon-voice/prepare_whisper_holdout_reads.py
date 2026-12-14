"""Register fresh held scripts and stage matched human neutral and whispered recordings."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from audit_opening_breath import digest, read_pinned, write_json
from prepare_expresso_read_pairs import to_model_wav
from prepare_graded_affect_reads import archive_recordings
from score_native_whisper_transfer import word_scores
from training_suite.sophon_speech import validate_speech_text
from training_suite.training.sophon_voice.data import SAMPLE_RATE, inspect_model_audio, transcript_digest
from training_suite.training.sophon_voice.whisper_readings import PROTOCOL


TAKES = ("neutral", "directed")


def register(args):
    excluded = set()
    for path, pin in args.exclude:
        rows = read_pinned(Path(path), pin)
        excluded.update(transcript_digest(text) for _, _, text in rows)
    cases = []
    for index, text in enumerate(read_pinned(args.scripts, args.scripts_sha256), 1):
        validate_speech_text(text)
        script = transcript_digest(text)
        if script in excluded:
            raise ValueError(f"Repeated or previously opened text at passage {index}")
        excluded.add(script)
        cases.append({"id": f"whisper-held-{index:03d}", "split": "holdout", "style": "whisper", "text": text,
                      "script_sha256": script})
    if not cases:
        raise ValueError("The held recording packet needs original scripts")
    write_json(args.out, {"protocol": PROTOCOL, "scope": "Independent human Whisper transfer evaluation",
                         "scripts_sha256": args.scripts_sha256, "excluded_panel_sha256": [pin for _, pin in args.exclude],
                         "cases": cases})


def stage(args):
    plan = read_pinned(args.registration, args.registration_sha256)
    cases = {case["id"]: case for case in plan["cases"]}
    if (plan.get("protocol") != PROTOCOL or len(cases) != len(plan["cases"])
            or any(case["split"] != "holdout" or case["style"] != "whisper" for case in cases.values())):
        raise ValueError("Use the original held Whisper registration")
    claims, originals = defaultdict(dict), set()
    for path, pin in args.archive:
        for row, source in archive_recordings(path, pin, args.registration_sha256, protocol=PROTOCOL):
            case, reader, take = (row[key] for key in ("case", "reader", "take"))
            original = sha256(source).hexdigest()
            if (case not in cases or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", reader) or take not in TAKES
                    or take in claims[case, reader] or original != row["sha256"] or original in originals):
                raise ValueError(f"Invalid or duplicated original reading for {case}/{reader}/{take}")
            originals.add(original)
            claims[case, reader][take] = (original, source, to_model_wav(source, min_seconds=3., max_seconds=24.))

    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(prefix=".held-whisper-", dir=args.out.parent) as temporary:
        output = Path(temporary) / "corpus"
        (output / "audio").mkdir(parents=True, mode=0o700)
        (output / "original").mkdir(mode=0o700)
        review, clock_rows, pairs, omissions = [], [], [], []
        used_pcm = set()
        for (case, reader), takes in sorted(claims.items()):
            if set(takes) != set(TAKES) or any(row[2] is None for row in takes.values()):
                omissions.append({"case": case, "reader": reader, "reason": "Incomplete or invalid pair"})
                continue
            identifiers = {}
            for take in TAKES:
                source_pin, source, wav = takes[take]
                identity = sha256(f"{case}\0{reader}\0{take}".encode()).hexdigest()
                original = output / "original" / f"{identity}.wav"
                original.write_bytes(source)
                path = output / "audio" / original.name
                path.write_bytes(wav)
                frames, pcm = inspect_model_audio(path)
                if pcm in used_pcm:
                    raise ValueError(f"Repeated native waveform for {case}/{reader}/{take}")
                used_pcm.add(pcm)
                relative = str(path.relative_to(output))
                audio_sha = digest(path)
                text = cases[case]["text"]
                review.append({"parent": identity, "speaker": reader, "annotation": text,
                               "review_stratum": "default" if take == "neutral" else "whisper",
                               "seconds": frames / SAMPLE_RATE, "playback": {"file": relative, "sha256": audio_sha},
                               "original_playback": {"file": str(original.relative_to(output)), "sha256": source_pin}})
                clock_rows.append({"id": identity, "text": text, "file": relative, "waveform_sha256": audio_sha,
                                   "samples": frames, "language": "en", "max_arrival_gap_ms": None})
                identifiers[take] = identity
            pairs.append({"case": case, "script_sha256": cases[case]["script_sha256"], "speaker": reader,
                          "split": "holdout", "style": "whisper", **identifiers})
        write_json(output / "manifest.json", {"protocol": PROTOCOL, "scope": plan["scope"], "review": review, "pairs": pairs,
                                             "registration_sha256": args.registration_sha256,
                                             "archives_sha256": [pin for _, pin in args.archive], "omissions": omissions,
                                             "unrecorded_cases": sorted(set(cases) - {pair["case"] for pair in pairs})})
        write_json(output / "whisper-catalog.json", {"cases": clock_rows})
        output.rename(args.out)


def admit(args):
    manifest = read_pinned(args.manifest, args.manifest_sha256)
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError("Use a staged independent Whisper recording manifest")
    catalog = args.manifest.with_name("whisper-catalog.json")
    ctc, whisper = (Path(path) for path, _ in (args.ctc, args.whisper))
    ctc_pin, whisper_pin = args.ctc[1], args.whisper[1]
    read_pinned(ctc, ctc_pin)
    read_pinned(whisper, whisper_pin)
    scores = word_scores(args.manifest, ctc, catalog, whisper)
    retained, omitted = [], []
    for pair in manifest["pairs"]:
        edits = {take: {key: scores[pair[take]][key] for key in ("ctc_edits", "whisper_edits")} for take in TAKES}
        record = {**pair, "word_edits": edits}
        target = omitted if any(value for take in edits.values() for value in take.values()) else retained
        target.append(record)
    write_json(args.out, {"protocol": PROTOCOL, "scope": "Independent evaluation only. Automatic paired word check.",
                         "manifest_sha256": args.manifest_sha256, "word_clock_sha256": {"ctc": ctc_pin, "whisper": whisper_pin},
                         "complete_pairs": len(manifest["pairs"]), "retained": retained, "word_misses": omitted,
                         "capture_omissions": manifest["omissions"], "unrecorded_cases": manifest["unrecorded_cases"]})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    register_cli = commands.add_parser("register")
    register_cli.add_argument("--exclude", nargs=2, action="append", required=True, metavar=("PANEL", "SHA256"))
    stage_cli = commands.add_parser("stage")
    stage_cli.add_argument("--archive", nargs=2, action="append", required=True, metavar=("TAR", "SHA256"))
    admit_cli = commands.add_parser("admit")
    for clock in ("ctc", "whisper"):
        admit_cli.add_argument(f"--{clock}", nargs=2, required=True, metavar=("RECEIPT", "SHA256"))
    for command, source, handler in ((register_cli, "scripts", register), (stage_cli, "registration", stage),
                                     (admit_cli, "manifest", admit)):
        command.add_argument(f"--{source}", type=Path, required=True)
        command.add_argument(f"--{source}-sha256", required=True)
        command.add_argument("--out", type=Path, required=True)
        command.set_defaults(run=handler)
    args = cli.parse_args()
    args.run(args)
