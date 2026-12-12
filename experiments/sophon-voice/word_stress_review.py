"""Prepare a blinded word stress worksheet and score returned ratings."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from html import escape
import json
import os
from pathlib import Path
from random import Random
from secrets import token_hex
from shutil import copyfile
from tempfile import TemporaryDirectory
import wave

from audit_opening_breath import digest, read_pinned, write_json
from voice_parity_review import write_review_page


CHOICES = (("", "Unrated"), ("FIRST", "First syllable"), ("SECOND", "Second syllable"),
           ("EVEN", "Both sound equally strong"), ("UNCLEAR", "Cannot distinguish the syllables"))
COLUMNS = ("case", "stress", "notes", "review_id")


def article(case, row, file):
    choices = "".join(
        f'<label><input type="radio" name="{case}-stress" value="{value}"'
        f'{" checked" if not value else ""}> {label}</label>' for value, label in CHOICES
    )
    return (f'<article class="card review-pair" data-case="{case}" tabindex="-1">'
            f'<h2>Target word <strong>{escape(row["word"])}</strong></h2>'
            f'<p class="utterance">{escape(row["text"])}</p>'
            f'<audio controls preload="none" src="{file}" aria-label="Play recording"></audio>'
            f'<fieldset class="review-ratings"><fieldset data-criterion="stress">'
            f'<legend>Which syllable sounds stronger?</legend><div class="review-choices">{choices}</div>'
            f'</fieldset></fieldset><label class="review-note">Notes (optional)'
            f'<textarea name="notes" rows="2"></textarea></label></article>')


def prepare(manifest, manifest_sha256, out, key_path):
    registered = read_pinned(manifest, manifest_sha256)["cases"]
    if not registered or len({row["id"] for row in registered}) != len(registered):
        raise ValueError("Provide distinct registered examples")
    if key_path.resolve().is_relative_to(out.resolve()):
        raise ValueError("Keep the organizer key outside the reviewer directory")
    if out.exists() or key_path.exists():
        raise FileExistsError("Choose unused reviewer and key paths")
    review_id = token_hex(16)
    randomized = registered[:]
    Random(int(review_id, 16)).shuffle(randomized)
    organizer = {}
    markup = []
    with TemporaryDirectory(prefix=".stress-review-", dir=out.parent) as temp:
        staging = Path(temp) / "review"
        staging.mkdir()
        (staging / "audio").mkdir()
        for index, row in enumerate(randomized, 1):
            case = f"take-{index:03d}"
            source = manifest.parent / row["file"]
            file = f"audio/{case}.wav"
            if row["expected"] not in {"FIRST", "SECOND"} or not row["group"]:
                raise ValueError(f"Missing registered stress or group for {row['id']}")
            copyfile(source, staging / file)
            if digest(staging / file) != row["sha256"]:
                raise ValueError(f"Waveform identity differs for {row['id']}")
            with wave.open(str(staging / file), "rb") as audio:
                if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 24000):
                    raise ValueError(f"Expected original 24 kHz mono PCM for {row['id']}")
                if audio.getnframes() <= 0:
                    raise ValueError(f"Missing audio frames for {row['id']}")
            organizer[case] = {**row, "review_file": file}
            markup.append(article(case, row, file))
        with (staging / "ratings.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(COLUMNS)
            writer.writerows((case, "", "", review_id) for case in organizer)
        write_review_page(staging, review_id, markup, title="Word stress listening review", criteria=("stress",),
                          item="recording", instructions="Play each recording at the same volume. Focus on the "
                          "highlighted word and choose the syllable that sounds stronger. Use the even or unclear "
                          "option when appropriate. Download the ratings CSV when you finish.")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        with os.fdopen(os.open(key_path, flags, 0o600), "w", encoding="utf-8") as handle:
            json.dump({"review_id": review_id, "manifest_sha256": manifest_sha256, "cases": organizer},
                      handle, indent=2)
            handle.write("\n")
        staging.rename(out)


def score(key_path, key_sha256, ratings_paths):
    key = read_pinned(key_path, key_sha256)
    registered = key["cases"]
    reviewers = []
    seen_files = set()
    valid = {value for value, _ in CHOICES}
    for path in ratings_paths:
        checksum = digest(path)
        if checksum in seen_files:
            raise ValueError("Submit each ratings file once")
        seen_files.add(checksum)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != COLUMNS:
                raise ValueError("Use the worksheet's original column names")
            votes = {}
            for row in reader:
                case = row["case"]
                if (row["review_id"] != key["review_id"] or case not in registered or case in votes
                        or row["stress"] not in valid):
                    raise ValueError("Ratings contain an invalid choice, example or packet ID")
                votes[case] = row["stress"]
        groups = defaultdict(Counter)
        for case, registered_case in registered.items():
            vote = votes.get(case, "")
            group = groups[registered_case["group"]]
            group["registered"] += 1
            if vote in {"FIRST", "SECOND"}:
                group["matches_expected" if vote == registered_case["expected"] else "opposite"] += 1
            else:
                group[vote.lower() or "unrated"] += 1
        reviewers.append({"ratings_sha256": checksum, "groups": groups, "votes": votes})
    return {"review_id": key["review_id"], "registered": len(registered), "reviewers": reviewers}


def main():
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("--manifest", type=Path, required=True)
    build.add_argument("--manifest-sha256", required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--key", type=Path, required=True)
    rate = commands.add_parser("score")
    rate.add_argument("--key", type=Path, required=True)
    rate.add_argument("--key-sha256", required=True)
    rate.add_argument("--ratings", type=Path, nargs="+", required=True)
    rate.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "prepare":
        prepare(args.manifest, args.manifest_sha256, args.out, args.key)
    else:
        write_json(args.out, score(args.key, args.key_sha256, args.ratings))


if __name__ == "__main__":
    main()
