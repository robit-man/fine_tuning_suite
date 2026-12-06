"""Prepare and score blinded adjacent comparisons of fixed-word renders."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from secrets import randbits
from shutil import copyfile

from render_expression_controls import INTENSITY_LEVELS, load_intensity_panel


def prepare(panel, renders, output, seed):
    groups, panel_digest = load_intensity_panel(panel)
    report_bytes = renders.read_bytes()
    report = json.loads(report_bytes)
    if report["manifest_sha256"] != panel_digest:
        raise ValueError("render summary and frozen panel differ")
    rows = report["cases"]
    by_id = {row["id"]: row for row in rows}
    expected = {
        f"{group['id']}-{level}": (group["line"], text)
        for group in groups
        for level, text in zip(INTENSITY_LEVELS[len(group["variants"])], group["variants"], strict=True)
    }
    if len(by_id) != len(rows) or set(by_id) != set(expected):
        raise ValueError("render summary must include every attempt, including failures")
    random = Random(seed)
    order = sorted(by_id)
    random.shuffle(order)
    output.mkdir(mode=0o700)
    listening = output / "listening"
    audio = listening / "audio"
    audio.mkdir(mode=0o700, parents=True)
    clips = {}
    for index, identifier in enumerate(order, 1):
        row = by_id[identifier]
        if (row["line"], row["text"]) != expected[identifier]:
            raise ValueError(f"render instructions differ for {identifier}")
        if "error" in row:
            continue
        source = renders.parent / f"{identifier}.wav"
        if source.name != row["file"] or sha256(source.read_bytes()).hexdigest() != row["waveform_sha256"]:
            raise ValueError(f"unexpected render path or digest: {identifier}")
        clip = f"clip-{index:03}.wav"
        copyfile(source, audio / clip)
        clips[identifier] = clip

    pairs = []
    for group in groups:
        name = group["id"]
        levels = INTENSITY_LEVELS[len(group["variants"])]
        for low, high in zip(levels, levels[1:]):
            comparison = [f"{name}-{low}", f"{name}-{high}"]
            if random.getrandbits(1):
                comparison.reverse()
            pairs.append({
                "group": name, "levels": [low, high],
                "left": clips.get(comparison[0]), "right": clips.get(comparison[1]),
                "stronger": "left" if comparison[0] == f"{name}-{high}" else "right",
            })
    random.shuffle(pairs)
    rows = []
    for index, pair in enumerate(pairs, 1):
        pair["pair"] = f"pair-{index:03}"
        rows.append([pair["pair"], pair["left"], pair["right"], "", "", ""])
    with (listening / "ratings.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["pair", "left_clip", "right_clip", "stronger", "word_or_voice_difference", "notes"])
        writer.writerows(rows)
    (listening / "instructions.txt").write_text(
        "Use the same player volume for both clips. Listen to both clips in the audio folder for each row.\n"
        "In stronger, enter left or right for the clip with more intense delivery. Enter tie if the delivery "
        "is equally intense. Leave the rating blank if either clip is missing or unplayable.\n"
        "Use word_or_voice_difference to flag different words, extraneous speech, or a change in the voice. "
        "Use notes for what you heard.\n"
        "Save your completed ratings as a separate CSV file.\n"
    )
    key = {
        "scope": "fixed-word renderer development, private key for blinded adjacent intensity",
        "seed": seed, "panel_sha256": panel_digest, "render_sha256": sha256(report_bytes).hexdigest(),
        "voice_sha256": report["voice_sha256"],
        "items": len(groups), "attempted_renders": len(expected), "available_clips": len(clips),
        "pairs": pairs,
    }
    (output / "private-key.json").write_text(json.dumps(key, indent=2) + "\n")


def score(key_path, sheets):
    key = json.loads(key_path.read_text())
    pairs = {pair["pair"]: pair for pair in key["pairs"]}
    groups = defaultdict(lambda: [0, 0])
    counts = dict(correct=0, tie=0, wrong=0, missing_rating=0, missing_audio=0)
    seen_sheets = set()
    for sheet in sheets:
        identity = sheet.resolve()
        if identity in seen_sheets:
            raise ValueError("a ratings sheet was supplied twice")
        seen_sheets.add(identity)
        with sheet.open(newline="") as file:
            rows = list(csv.DictReader(file))
        votes = {}
        for row in rows:
            pair_id = row["pair"]
            value = row["stronger"].strip().lower()
            if pair_id in votes or pair_id not in pairs or value not in {"", "left", "right", "tie"}:
                raise ValueError(f"invalid or repeated vote for {pair_id}")
            pair = pairs[pair_id]
            if (row["left_clip"] or None, row["right_clip"] or None) != (pair["left"], pair["right"]):
                raise ValueError(f"clip identity differs for {pair_id}")
            votes[pair_id] = value
        for pair_id, pair in pairs.items():
            vote = votes.get(pair_id, "")
            if not pair["left"] or not pair["right"]:
                result = "missing_audio"
            elif not vote:
                result = "missing_rating"
            elif vote == "tie":
                result = "tie"
            else:
                result = "correct" if vote == pair["stronger"] else "wrong"
            counts[result] += 1
            item = groups[pair["group"]]
            item[0] += result == "correct"
            item[1] += 1
    total = sum(counts.values())
    random = Random(4907)
    item_scores = list(groups.values())
    draws = []
    for _ in range(10_000):
        sample = random.choices(item_scores, k=len(item_scores))
        draws.append(sum(item[0] for item in sample) / sum(item[1] for item in sample))
    draws.sort()
    return {
        "scope": key["scope"], "submitted_sheets": len(sheets), "items": len(item_scores),
        "counts": counts, "assigned_comparisons": total, "accuracy": counts["correct"] / total,
        "item_cluster_bootstrap_95_percent": [draws[250], draws[9749]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("prepare")
    for name in ("panel", "renders", "out"):
        create.add_argument(f"--{name}", type=Path, required=True)
    create.add_argument("--seed", type=int)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("--key", type=Path, required=True)
    evaluate.add_argument("--ratings", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        seed = args.seed if args.seed is not None else randbits(64)
        prepare(args.panel, args.renders, args.out, seed)
    else:
        print(json.dumps(score(args.key, args.ratings), indent=2))


if __name__ == "__main__":
    main()
