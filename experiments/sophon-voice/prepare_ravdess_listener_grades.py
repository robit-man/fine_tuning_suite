"""Screen original same-actor speech for listener-supported intensity triplets."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations
from math import comb
from pathlib import Path
import re
from statistics import mean
from xml.etree import ElementTree
from zipfile import ZipFile

from audit_opening_breath import digest, write_json


STYLES = {3: "happiness", 4: "sadness", 5: "anger", 7: "surprise"}
CLIP = re.compile(r"03-01-0([1-8])-0([12])-0([12])-0([12])-([0-9]{2})\.wav")
MIN_CORRECT = 6
MIN_STEP = 0.5
FAMILY_ALPHA = 0.05
COLUMNS = tuple("PQRSTUVWXY")


def sheet_rows(workbook, path, strings):
    with workbook.open(path) as stream:
        for _, row in ElementTree.iterparse(stream, events=("end",)):
            if not row.tag.endswith("}row"):
                continue
            values = {}
            for cell in row.findall("{*}c"):
                value = cell.findtext("{*}v")
                if value is not None:
                    column = cell.attrib["r"].rstrip("0123456789")
                    values[column] = strings[int(value)] if cell.get("t") == "s" else value
            if row.get("r") == "3" and tuple(values.get(column) for column in COLUMNS) != tuple(f"R{i}" for i in range(1, 11)):
                raise ValueError(f"The workbook changed its ten response columns in {path}")
            name = values.get("A", "")
            if CLIP.fullmatch(name):
                yield name, tuple(int(values[column]) for column in COLUMNS)
            row.clear()


def validity(path):
    with ZipFile(path) as book:
        workbook = ElementTree.fromstring(book.read("xl/workbook.xml"))
        relationships = ElementTree.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        paths = {row.get("Id"): row.get("Target") for row in relationships}
        names = {sheet.get("name"): "xl/" + paths[next(value for key, value in sheet.attrib.items()
                                                          if key.endswith("}id"))]
                 for sheet in workbook.findall(".//{*}sheet")}
        strings = ["".join(node.text or "" for node in row.findall(".//{*}t"))
                   for row in ElementTree.fromstring(book.read("xl/sharedStrings.xml"))]
        results = {}
        for label in ("RawAccuracy", "EmoCategory", "Intensity", "Genuineness"):
            rows = list(sheet_rows(book, names[f"Speech_{label}"], strings))
            results[label] = dict(rows)
            if len(rows) != 1440 or len(results[label]) != 1440:
                raise ValueError(f"Expected every unique audio-only speech trial in {label}")
        if any(values.keys() != results["RawAccuracy"].keys() for values in results.values()):
            raise ValueError("Workbook response tables have different audio inventories")
        return results


def permutation_p(left, right):
    size = len(left)
    all_scores = (*left, *right)
    total = sum(all_scores)
    observed = abs(sum(left) * len(all_scores) - total * size)
    # Count labeled assignments by chosen sample size and sum. Rating ties remain in the distribution.
    sums = [Counter({0: 1}), *(Counter() for _ in left)]
    for value in all_scores:
        for count in range(size, 0, -1):
            for subtotal, ways in sums[count - 1].items():
                sums[count][subtotal + value] += ways
    tail = sum(ways for subtotal, ways in sums[size].items()
               if abs(subtotal * len(all_scores) - total * size) >= observed)
    return tail / comb(len(all_scores), size)


def rank_group(rows):
    admitted = [row for row in rows if len(row["matched_intensity"]) >= MIN_CORRECT]
    admitted.sort(key=lambda row: (mean(row["matched_intensity"]), row["file"]))
    pairs = {}
    for left, right in combinations(admitted, 2):
        a, b = left["matched_intensity"], right["matched_intensity"]
        gap = (sum(b) * len(a) - sum(a) * len(b)) / (len(a) * len(b))
        pairs[left["file"], right["file"]] = {"gap": gap, "p": permutation_p(a, b)}
    adjusted = 0.
    for order, pair in enumerate(sorted(pairs.values(), key=lambda row: row["p"])):
        adjusted = max(adjusted, min(1., pair["p"] * (len(pairs) - order)))
        pair["holm_p"] = adjusted
    candidates = []
    for triplet in combinations(admitted, 3):
        names = tuple(row["file"] for row in triplet)
        steps = [pairs[left, right] for left, right in zip(names, names[1:])]
        if all(step["gap"] >= MIN_STEP and step["holm_p"] <= FAMILY_ALPHA for step in steps):
            candidates.append((names, steps))
    chosen = min(candidates, key=lambda item: (-min(step["gap"] for step in item[1]), item[0]), default=None)
    return chosen, [{"left": left, "right": right, **row} for (left, right), row in pairs.items()]


def prepare(args):
    if digest(args.workbook) != args.workbook_sha256 or digest(args.audio) != args.audio_sha256:
        raise ValueError("The workbook and original archive must match their registered digests")
    data = validity(args.workbook)
    groups, neutral, rows = defaultdict(list), defaultdict(list), {}
    for name, labels in data["EmoCategory"].items():
        emotion, grade, statement, repetition, actor = map(int, CLIP.fullmatch(name).groups())
        baseline_labels = (1, 2) if emotion in (1, 2) else (emotion,)
        accurate = tuple(int(label in baseline_labels) for label in labels)
        if accurate != data["RawAccuracy"][name]:
            raise ValueError(f"The category and correctness columns disagree for {name}")
        intensity, genuine = data["Intensity"][name], data["Genuineness"][name]
        if any(value not in range(1, 6) for value in (*intensity, *genuine)):
            raise ValueError(f"Invalid rating scale for {name}")
        row = {"file": name, "actor": actor, "statement": statement, "nominal_grade": grade,
               "repetition": repetition, "emotion_id": emotion, "correct": sum(accurate),
               "matched_intensity": [value for value, match in zip(intensity, accurate, strict=True) if match],
               "matched_genuineness": [value for value, match in zip(genuine, accurate, strict=True) if match]}
        rows[name] = row
        if emotion == 1 and row["correct"] >= MIN_CORRECT:
            neutral[actor, statement].append(row)
        elif emotion in STYLES:
            groups[actor, statement, emotion].append(row)
    if len(groups) != 192 or any(len(takes) != 4 for takes in groups.values()):
        raise ValueError("Expected four directed repetitions for each actor, statement and affect")
    selected, assessment = [], []
    for (actor, statement, emotion), takes in sorted(groups.items()):
        choice, pairs = rank_group(takes)
        base = min(neutral[actor, statement], key=lambda row: (-row["correct"], row["file"]), default=None)
        group = {"actor": actor, "statement": statement, "style": STYLES[emotion]}
        assessment.append({**group, "takes": [row["file"] for row in takes], "contrasts": pairs,
                           "has_supported_triplet": choice is not None, "has_neutral_anchor": base is not None})
        if choice is not None and base is not None:
            names, steps = choice
            selected.append({**group, "neutral": base["file"], "grades": names, "ordered_steps": steps})
    args.out.mkdir(mode=0o700)
    (args.out / "original").mkdir(mode=0o700)
    assets = {}
    with ZipFile(args.audio) as audio:
        paths = {Path(name).name: name for name in audio.namelist() if CLIP.fullmatch(Path(name).name)}
        if paths.keys() != rows.keys():
            raise ValueError("Original audio archive and response workbook have different inventories")
        filenames = {name for item in selected for name in (item["neutral"], *item["grades"])}
        for name in sorted(filenames):
            path = args.out / "original" / name
            path.write_bytes(audio.read(paths[name]))
            assets[name] = {"source_member": paths[name], "file": str(path.relative_to(args.out)), "sha256": digest(path)}
    write_json(args.out / "grades.json", {
        "scope": "Audio-only listener evidence on same-actor RAVDESS excerpts. Nominal directions and perceived order are distinct.",
        "method": "Unpaired exact two-sided permutation of intensity ratings conditional on correct emotion; Holm within each group.",
        "baseline_category_rule": "The publisher accepts neutral or calm for both baseline labels. Only intended neutral supplies anchors.",
        "minimum_correct": MIN_CORRECT, "minimum_rating_gap": MIN_STEP, "family_alpha": FAMILY_ALPHA,
        "workbook_sha256": args.workbook_sha256, "audio_sha256": args.audio_sha256,
        "total_groups": len(groups), "ordered_by_style": Counter(row["style"] for row in selected),
        "selected": selected, "assessment": assessment, "ratings": rows, "assets": assets,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("workbook", "audio", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("workbook", "audio"):
        cli.add_argument(f"--{name}-sha256", required=True)
    prepare(cli.parse_args())
