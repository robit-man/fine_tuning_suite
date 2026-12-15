"""Attach a separate model listening pass to a verified paired speech archive."""

import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from audit_opening_breath import digest, read_pinned
from package_synthetic_speech import verified_archive

FEATURES = {
    "breath": "a distinct intake or exhale",
    "breathy": "audible airflow during speech",
    "change": "an audible change in delivery within the line",
    "clipped": "short, separated attacks",
    "emphasis": "prominent stress",
    "fall": "falling pitch",
    "filled_pause": "voiced hesitation",
    "laugh": "audible laughter or chuckle",
    "lift": "pitch lift",
    "modal": "ordinary voiced speech",
    "pause": "audible break between phrases",
    "pressed": "tight or compressed sounding delivery",
    "raised": "projected delivery",
    "unsteady": "perceptible catch or wavering",
    "whisper": "whisper-like delivery",
}


def join(rows, notes, audio):
    """One observation per unique provider waveform, regardless of native repetitions."""
    recordings = {}
    for row in rows:
        take = row["provider"]
        key = take["sha256"]
        if (
            row["split"] != "train"
            or take["split"] != "train"
            or take["synthetic"] is not True
            or row["family"] != take["script_family"]
            or row["text"] != take["text"]
            or audio.get(take["file"]) != key
            or not take["file"].startswith("provider/")
            or recordings.setdefault(key, take) != take
        ):
            raise ValueError("Expected consistent synthetic training recordings")
    expected = {v for k, v in audio.items() if k.startswith("provider/")}
    if not recordings or set(recordings) != expected:
        raise ValueError("Incomplete provider inventory")
    labels = []
    for note in notes:
        key = note["sha256"]
        take = recordings.pop(key, None)
        tags = note["features"]
        if (
            not take
            or not isinstance(tags, list)
            or not tags
            or len(set(tags)) != len(tags)
            or set(tags) - FEATURES.keys()
            or not note["observation"].strip()
        ):
            raise ValueError("Unknown or repeated waveform or invalid delivery observation")
        labels.append(
            {
                "id": take["id"],
                "file": take["file"],
                "sha256": key,
                "speaker": take["speaker"],
                "family": take["script_family"],
                "split": take["split"],
                "text": take["text"],
                "lexical_exact_both": take["lexical_exact_both"],
                "requested_style": take["requested_style"],
                "requested_strength": take["requested_strength"],
                "model_observed_features": tags,
                "model_listening_note": note["observation"],
                "human_review": None,
            }
        )
    if recordings:
        raise ValueError("Missing delivery observations")
    return labels


def package(root, review, pin, out):
    data = read_pinned(review, pin)
    manifest = root / "CONTENTS.sha256"
    if data["schema"] != 1 or digest(manifest) != data["source_manifest_sha256"]:
        raise ValueError("Review requires its original training archive")
    audio, metadata = {}, {}
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = root / name
        if (
            name in audio
            or name in metadata
            or not path.resolve(strict=True).is_relative_to(root.resolve())
            or digest(path) != expected
        ):
            raise ValueError("Changed or repeated source file")
        if name.endswith(".wav"):
            audio[name] = expected
        else:
            metadata[name] = path.read_bytes()
    rows = [json.loads(line) for line in metadata["paired.jsonl"].splitlines()]
    labels = join(rows, data["recordings"], audio)
    summary = {k: data[k] for k in ("schema", "reviewer", "method", "date", "source_manifest_sha256")}
    summary.update(
        review_sha256=pin,
        recordings=len(labels),
        definitions=FEATURES,
        counts=dict(Counter(t for row in labels for t in row["model_observed_features"])),
    )
    metadata["delivery.jsonl"] = "".join(json.dumps(row) + "\n" for row in labels).encode()
    metadata["delivery-review.json"] = (json.dumps(summary, indent=2) + "\n").encode()
    metadata["README.md"] += b"""
## Model listening notes

Join delivery.jsonl to provider.sha256 in paired.jsonl. Each unique ElevenLabs take has one set of observations. See delivery-review.json for the method and tag definitions. Tags describe a model's listening impressions. A missing tag means unmarked, and several may apply to one take. Keep these weak labels separate from requested styles, measured acoustics and human ratings. Do not change lexical or onset eligibility from these notes. Human review remains open.
"""
    verified_archive(root, out, audio, metadata)
    return summary


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for field in ("root", "review", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--review-sha256", required=True)
    args = cli.parse_args()
    print(json.dumps(package(args.root, args.review, args.review_sha256, args.out), indent=2))
