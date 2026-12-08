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


REVIEW_FIELDS = ("pair", "left_clip", "right_clip", "stronger", "word_or_voice_difference", "notes")


def read_renders(panel, renders):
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
    for identifier, row in by_id.items():
        if (row["line"], row["text"]) != expected[identifier]:
            raise ValueError(f"render instructions differ for {identifier}")
        if "error" not in row and row["file"] != f"{identifier}.wav":
            raise ValueError(f"unexpected render path: {identifier}")
    return groups, by_id, {"panel_sha256": panel_digest, "render_sha256": sha256(report_bytes).hexdigest(),
                           "voice_sha256": report["voice_sha256"]}


def listening_layout(groups, by_id, seed):
    random = Random(seed)
    order = sorted(by_id)
    random.shuffle(order)
    clips = {identifier: f"clip-{index:03}.wav" for index, identifier in enumerate(order, 1)
             if "error" not in by_id[identifier]}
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
    for index, pair in enumerate(pairs, 1):
        pair["pair"] = f"pair-{index:03}"
    return clips, pairs


def prepare(panel, renders, output, seed):
    groups, by_id, bindings = read_renders(panel, renders)
    clips, pairs = listening_layout(groups, by_id, seed)
    output.mkdir(mode=0o700)
    listening = output / "listening"
    audio = listening / "audio"
    audio.mkdir(mode=0o700, parents=True)
    for identifier, clip in clips.items():
        row = by_id[identifier]
        source = renders.parent / row["file"]
        if sha256(source.read_bytes()).hexdigest() != row["waveform_sha256"]:
            raise ValueError(f"unexpected render digest: {identifier}")
        copyfile(source, audio / clip)
    with (listening / "ratings.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(REVIEW_FIELDS)
        writer.writerows([pair["pair"], pair["left"], pair["right"], "", "", ""] for pair in pairs)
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
        "seed": seed, **bindings,
        "items": len(groups), "attempted_renders": len(by_id), "available_clips": len(clips),
        "pairs": pairs,
    }
    (output / "private-key.json").write_text(json.dumps(key, indent=2) + "\n")


def verify_qualification(key_path, key, panel, renders, gates):
    groups, by_id, bindings = read_renders(panel, renders)
    gate = json.loads(gates.read_text())["gates"]["expressiveness"]
    levels = gate["intensity_levels"]
    minimum_items = gate["matched_intensity_items_min"]
    if len(groups) < minimum_items or any(len(group["variants"]) != levels for group in groups):
        raise ValueError("intensity panel lacks the registered items or levels")
    clips, pairs = listening_layout(groups, by_id, key["seed"])
    if (any(key[name] != value for name, value in bindings.items()) or key["pairs"] != pairs
            or key["items"] != len(groups) or key["attempted_renders"] != len(by_id)
            or key["available_clips"] != len(clips)):
        raise ValueError("private key differs from the registered blind packet")
    audio = key_path.parent / "listening" / "audio"
    hashes = {}
    for identifier, clip in clips.items():
        digest = sha256((audio / clip).read_bytes()).hexdigest()
        if digest != by_id[identifier]["waveform_sha256"]:
            raise ValueError(f"review audio differs from the sealed render: {clip}")
        hashes[clip] = digest
    identical = {pair["pair"] for pair in pairs
                 if pair["left"] in hashes and pair["right"] in hashes
                 and hashes[pair["left"]] == hashes[pair["right"]]}
    return gate["blind_adjacent_ordering_accuracy_min"], identical


def score(key_path, sheets, *, panel=None, renders=None, gates=None):
    key = json.loads(key_path.read_text())
    if any((panel, renders, gates)) and not all((panel, renders, gates)):
        raise ValueError("qualification requires the panel, render summary and registered gates")
    threshold, identical = verify_qualification(key_path, key, panel, renders, gates) if gates else (None, set())
    if not sheets and threshold is None:
        raise ValueError("supply at least one ratings sheet for development scoring")
    pairs = {pair["pair"]: pair for pair in key["pairs"]}
    groups = defaultdict(lambda: [0, 0])
    counts = dict(correct=0, tie=0, wrong=0, missing_rating=0, missing_audio=0)
    seen_sheets = set()
    ratings_received = 0
    for sheet in sheets or [None]:
        rows = []
        if sheet is not None:
            identity = sheet.resolve()
            if identity in seen_sheets:
                raise ValueError("a ratings sheet was supplied twice")
            seen_sheets.add(identity)
            with sheet.open(newline="") as file:
                reader = csv.DictReader(file)
                if threshold is not None and tuple(reader.fieldnames or ()) != REVIEW_FIELDS:
                    raise ValueError("use the registered intensity listening worksheet columns")
                rows = list(reader)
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
        ratings_received += sum(bool(value) for value in votes.values())
        for pair_id, pair in pairs.items():
            vote = votes.get(pair_id, "")
            if not pair["left"] or not pair["right"]:
                result = "missing_audio"
            elif pair_id in identical:
                result = "tie"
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
    report = {
        "scope": key["scope"], "submitted_sheets": len(sheets), "items": len(item_scores),
        "counts": counts, "assigned_comparisons": total, "accuracy": counts["correct"] / total,
        "item_cluster_bootstrap_95_percent": [draws[250], draws[9749]],
    }
    if threshold is not None:
        lower = counts["correct"] / total
        upper = (counts["correct"] + counts["missing_rating"]) / total
        report["qualification"] = {
            "registered_adjacent_comparisons": len(pairs), "identical_waveform_adjacent_pairs": len(identical),
            "ratings_received": ratings_received,
            "possible_final_accuracy": [lower, upper], "threshold": threshold,
            "result": "failed" if upper < threshold else "passed" if lower >= threshold else "pending",
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("prepare")
    for name in ("panel", "renders", "out"):
        create.add_argument(f"--{name}", type=Path, required=True)
    create.add_argument("--seed", type=int)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("--key", type=Path, required=True)
    evaluate.add_argument("--ratings", type=Path, nargs="+", default=[])
    for name in ("panel", "renders", "gates"):
        evaluate.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        seed = args.seed if args.seed is not None else randbits(64)
        prepare(args.panel, args.renders, args.out, seed)
    else:
        print(json.dumps(score(args.key, args.ratings, panel=args.panel, renders=args.renders, gates=args.gates), indent=2))


if __name__ == "__main__":
    main()
