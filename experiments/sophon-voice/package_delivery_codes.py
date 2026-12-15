"""Include full training speech codes in the original-level reviewed speech archive."""

import json
from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, words
from label_delivery_codes import weighted_openings
from package_synthetic_speech import verified_archive


def check_index(rows, original):
    inventory = {item["sha256"]: item for item in original}
    if len(inventory) != len(original) or not original:
        raise ValueError("Need one annotated row per distinct provider waveform")
    for row in rows:
        key = row["sha256"]
        source = inventory.pop(key, None)
        if (
            source is None
            or source["split"] != "train"
            or row["split"] != "train"
            or row["text"] != words(source["text"])
            or not row["codes"]
            or any(type(c) is not int or not 0 <= c < 6561 for c in row["codes"])
            or any(row[k] != source[k] for k in ("id", "family", "speaker"))
        ):
            raise ValueError("Invalid or duplicated training label")
        first = row["first_word"]
        expected = []
        if not source["lexical_exact_both"]:
            expected.append("transcript")
        if not first or first["start_s"] < 0.04:
            expected.append("early_or_missing_word")
        if row["peak_bin_dbfs"] > -50:
            expected.append("active_start")
        if row["excluded"] != expected or row["eligible"] is not (not expected):
            raise ValueError("Changed speech-code eligibility")
    if inventory:
        raise ValueError("Incomplete training label coverage")


def package(root, codes, pin, out):
    labels = read_pinned(codes, pin)
    manifest = root / "CONTENTS.sha256"
    if digest(manifest) != labels["manifest_sha256"]:
        raise ValueError("Changed input corpus")
    audio, metadata = {}, {}
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        source = root / name
        if (
            name in audio
            or name in metadata
            or name.startswith("codec/")
            or not source.resolve(strict=True).is_relative_to(root.resolve())
            or digest(source) != expected
        ):
            raise ValueError("Duplicate or changed archive input")
        if name.endswith(".wav"):
            audio[name] = expected
        else:
            metadata[name] = source.read_bytes()
    original = [json.loads(line) for line in metadata["delivery.jsonl"].splitlines()]
    check_index(labels["rows"], original)
    if any(audio.get(take["file"]) != take["sha256"] for take in original):
        raise ValueError("Missing original provider waveform")
    if labels["distribution"] != weighted_openings(labels["rows"]):
        raise ValueError("Changed quiet target distribution")
    metadata["codec/codes.json"] = codes.read_bytes()
    metadata["codec/input-manifest.sha256"] = manifest.read_bytes()
    metadata["codec/input-readme.md"] = metadata["README.md"]
    metadata["README.md"] += b"""
## Speech-code labels

Join codec/codes.json rows to delivery.jsonl by sha256. Each codes array is an ordered sequence of speech-token IDs from the pinned CPU tokenizer at 25 Hz. All provider recordings are training-only, including excluded ones. Each recording has its own clock.

The eligible field applies ONLY to the quiet first-code distribution. It requires both transcripts to match, a supported first word starting at or after 40 ms and all eight initial 5 ms bins at or below -50 dBFS. Inspect excluded for reasons. Use the existing lexical_weight and onset_weight for pronunciation and word attacks. A quiet code by itself cannot guarantee quiet generated speech.

To reconstruct the input archive in a fresh directory, omit codec/, use codec/input-readme.md as README.md and codec/input-manifest.sha256 as CONTENTS.sha256. Verify all checksums before re-extracting codes.
"""
    verified_archive(root, out, audio, metadata)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("corpus", "codes", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--codes-sha256", required=True)
    args = cli.parse_args()
    package(args.corpus, args.codes, args.codes_sha256, args.out)
