"""Prepare blinded listening clips from verified, matched expression renders."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from prism_expression_fit_data import _audio, load_examples


def prepare(renders, screen, out, split, styles, seed):
    eligible = load_examples(renders, screen)[split]
    manifest = json.loads(renders.read_text())
    assets = {group["id"]: group["variants"] for group in manifest["groups"]}
    groups = defaultdict(list)
    clips = {}
    for sample in eligible:
        if styles and sample.style not in styles:
            continue
        asset = assets[sample.name][str(sample.level)]
        digest = asset["waveform_sha256"]
        metadata = {"level": sample.level, "intended_style": sample.style, "sha256": digest}
        groups[sample.name].append(metadata)
        clips.setdefault(digest, asset["file"])
    if not clips:
        raise ValueError("no matched, lexically screened groups satisfy the selection")
    ordered = sorted(clips)
    Random(seed).shuffle(ordered)
    ids = {digest: f"clip-{i:03}" for i, digest in enumerate(ordered, 1)}
    out.mkdir(mode=0o700)
    listening = out / "listening"
    listening.mkdir()
    for digest in ordered:
        (listening / f"{ids[digest]}.wav").write_bytes(_audio(renders.parent, clips[digest], digest))
    with (listening / "ratings.csv").open("w", newline="") as file:
        rows = csv.writer(file)
        rows.writerow(["clip", "intensity_0_to_4", "fear_0_to_4", "anger_0_to_4", "naturalness_0_to_4",
                       "heard_cue", "word_error", "notes"])
        rows.writerows([ids[digest]] for digest in ordered)
    (listening / "instructions.txt").write_text(
        "Listen in clip order at a consistent volume. Rate intensity from 0 (flat) to 4 (very strong).\n"
        "Rate fear and anger separately from 0 (absent) to 4 (strong).\n"
        "Rate naturalness from 0 (very unnatural) to 4 (natural).\n"
        "Mark any audible gasp, breath, sigh, cry, laugh, or emphasis. Flag possible word errors.\n"
    )
    key = {
        "scope": "blinded listening panel with authored labels withheld until ratings are complete",
        "split": split,
        "seed": seed,
        "render_sha256": sha256(renders.read_bytes()).hexdigest(),
        "screen_sha256": sha256(screen.read_bytes()).hexdigest(),
        "distinct_clips": len(clips),
        "groups": {
            name: [{**entry, "clip": ids[entry["sha256"]]} for entry in entries]
            for name, entries in groups.items()
        },
    }
    (out / "key.json").write_text(json.dumps(key, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renders", required=True, type=Path, help="Render summary JSON")
    parser.add_argument("--screen", required=True, type=Path, help="Lexical screen JSON")
    parser.add_argument("--split", choices=("train", "validation", "holdout"), required=True)
    parser.add_argument("--style", choices=("fear", "anger", "neutral", "sadness", "joy"), action="append")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.renders, args.screen, args.out, args.split, args.style, args.seed)


if __name__ == "__main__":
    main()
