"""Verify same-speaker neutral and strong speech pairs in the MEAD EAT archive."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
import re
import wave
from zipfile import ZipFile

from audit_opening_breath import digest, read_pinned, words, write_json
from training_suite.training.sophon_voice.data import transcript_digest


STYLES = {"neu": "neutral", "ang": "anger", "hap": "happiness", "sad": "sadness", "sur": "surprise"}
TAKE = re.compile(r"wav_16000/([MW]\d{3})_([a-z]{3})_([123])_(\d{3})\.wav")


def stage(args):
    if digest(args.archive) != args.archive_sha256:
        raise ValueError("MEAD archive differs from the registered source")
    args.out.mkdir(mode=0o700)
    (args.out / "original").mkdir(mode=0o700)
    inputs, ctc, whisper = [], [], []
    with ZipFile(args.archive) as archive:
        for member in archive.infolist():
            match = TAKE.fullmatch(member.filename)
            if not match or match[2] not in STYLES:
                continue
            actor, emotion, grade, index = match.groups()
            neutral = emotion == "neu"
            generic_start = 31 if neutral else 21
            number = int(index)
            if (grade != ("1" if neutral else "3")
                    or not (1 <= number <= 3 or generic_start <= number < generic_start + 10)):
                continue
            identity = Path(member.filename).stem
            path = args.out / "original" / f"{identity}.wav"
            raw = archive.read(member)
            with wave.open(BytesIO(raw)) as audio:
                frames = audio.getnframes()
                if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16_000):
                    raise ValueError(f"Unexpected original audio format for {identity}")
            with path.open("xb") as output:
                output.write(raw)
            file, pin = str(path.relative_to(args.out)), digest(path)
            inputs.append({"id": identity, "actor": actor, "style": STYLES[emotion], "grade": int(grade),
                           "archive_member": member.filename, "file": file, "sha256": pin})
            ctc.append({"parent": identity, "speaker": actor, "annotation": "", "review_stratum": STYLES[emotion],
                        "playback": {"file": file, "sha256": pin}})
            whisper.append({"id": identity, "text": "", "language": "en", "file": file,
                            "waveform_sha256": pin, "samples": frames, "sample_rate_hz": 16_000,
                            "max_arrival_gap_ms": None})
    if not inputs:
        raise ValueError("The archive contains no common and generic speech candidates")
    write_json(args.out / "takes.json", {"archive_sha256": args.archive_sha256, "rows": inputs})
    write_json(args.out / "ctc.json", {"review": ctc})
    write_json(args.out / "whisper.json", {"cases": whisper})


def score(args):
    takes = read_pinned(args.input / "takes.json", args.takes_sha256)
    scripts = read_pinned(args.scripts, args.scripts_sha256)
    refs = {tuple(words(text)): text for text in scripts["sentences"]}
    if len(refs) != 13 or any(not reference for reference in refs):
        raise ValueError("Use the 13 unique shared passages from the MEAD supplement")
    ctc, whisper = (read_pinned(path, pin) for path, pin in
                    ((args.ctc, args.ctc_sha256), (args.whisper, args.whisper_sha256)))
    if (ctc["input_sha256"] != digest(args.input / "ctc.json")
            or whisper["catalog_sha256"] != digest(args.input / "whisper.json")):
        raise ValueError("Both recognizers must score the staged original WAVs")
    left = {row["parent"]: row for row in ctc["rows"]}
    right = {row["id"]: row for row in whisper["rows"]}
    expected = {row["id"] for row in takes["rows"]}
    if (left.keys() != expected or right.keys() != expected
            or not len(expected) == len(takes["rows"]) == len(ctc["rows"]) == len(whisper["rows"])):
        raise ValueError("Both recognizers must cover every original WAV exactly once")
    groups, rejected = defaultdict(list), []
    for take in takes["rows"]:
        key = take["id"]
        if not take["sha256"] == left[key]["hash"] == right[key]["input_sha256"] == digest(args.input / take["file"]):
            raise ValueError(f"Source audio digest changed for {key}")
        a, b = tuple(words(left[key]["decoded"])), tuple(words(right[key]["transcript"]))
        if a != b or a not in refs:
            rejected.append({"id": key, "ctc": left[key]["decoded"], "whisper": right[key]["transcript"]})
            continue
        groups[take["actor"], refs[a], take["style"]].append(take)
    pairs = []
    for (actor, text, style), directed in sorted(groups.items()):
        if style == "neutral":
            continue
        neutral = groups.get((actor, text, "neutral"), [])
        if len(neutral) == len(directed) == 1 and neutral[0]["sha256"] != directed[0]["sha256"]:
            pairs.append({"actor": actor, "text": text, "text_sha256": transcript_digest(text), "style": style,
                          "neutral": neutral[0], "directed": directed[0]})
    write_json(args.out, {
        "scope": "Real neutral and level-3 MEAD readings. Publisher intensity directions with exact independent transcript agreement.",
        "takes_sha256": args.takes_sha256, "scripts_sha256": args.scripts_sha256,
        "ctc_sha256": args.ctc_sha256, "whisper_sha256": args.whisper_sha256,
        "original_takes": len(expected), "matched_text_takes": len(expected) - len(rejected),
        "pairs_by_style": Counter(row["style"] for row in pairs),
        "pairs": pairs, "unmatched_text": rejected,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(required=True)
    staging = modes.add_parser("stage")
    staging.add_argument("--archive", type=Path, required=True)
    staging.add_argument("--archive-sha256", required=True)
    staging.add_argument("--out", type=Path, required=True)
    staging.set_defaults(run=stage)
    scoring = modes.add_parser("score")
    for name in ("input", "scripts", "ctc", "whisper", "out"):
        scoring.add_argument(f"--{name}", type=Path, required=True)
    for name in ("takes", "scripts", "ctc", "whisper"):
        scoring.add_argument(f"--{name}-sha256", required=True)
    scoring.set_defaults(run=score)
    options = cli.parse_args()
    options.run(options)
