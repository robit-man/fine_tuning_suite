"""Screen pinned training transcripts for contextual stress across independent readers."""

import json
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from audit_opening_breath import digest, read_pinned, words, write_json
from nltk.tag.perceptron import PerceptronTagger
from nltk.tokenize import TreebankWordTokenizer
from score_contextual_shared_eval import pinned

from training_suite.training.sophon_voice.data import transcript_digest

ROLES = {"VB": "verb", "VBP": "verb", "NN": "noun", "NNS": "noun"}


def read_tagger(path):
    expected = path.with_suffix(".sha256").read_text().split()[0]
    if digest(path) != expected:
        raise ValueError("The part-of-speech tagger differs from its pinned artifact")
    tagger = PerceptronTagger(load=False)
    with ZipFile(path) as archive:
        tagger.decode_json_params(json.loads(archive.read(f"averaged_perceptron_tagger_eng/{name}"))
                                  for name in tagger.param_files("eng"))
    return tagger, expected


def excluded_recordings(registrations):
    excluded = {"readers": set(), "texts": set(), "ids": set()}
    for path, pin in registrations:
        rows = read_pinned(Path(path), pin)["cases"]
        for row in rows:
            text = row.get("text_normalized", row.get("text"))
            reader = row.get("speaker_id", row.get("reader", row.get("speaker")))
            if text is None or reader is None:
                raise ValueError("Protected speech registration omitted the reader or transcript")
            excluded["readers"].add(str(reader).split(":")[-1])
            excluded["texts"].add(transcript_digest(text))
            excluded["ids"].add(str(row.get("id", row.get("case"))).replace("-", "_"))
    return excluded


def candidates(directory, excluded, families, tagger, all_occurrences=False):
    manifest = directory / "outputs.sha256"
    review_file = "all-occurrences.json" if all_occurrences else "review.json"
    review = pinned(directory / review_file, manifest)
    source = pinned(directory / "source.json", manifest)
    if review["source_sha256"] != digest(directory / "source.json") or not source["split"].startswith("data/train."):
        raise ValueError("Scanner review must refer to the pinned publisher training metadata")
    tokenizer = TreebankWordTokenizer()
    rows = []
    for cell in review["cells"]:
        focus, reader = cell["focus"], str(cell["reader"])
        if focus in families or reader in excluded["readers"] or reader in source["protected_reader_ids"]:
            continue
        for category in ("noun", "verb", "unclassified"):
            for row in cell.get(category, ()):
                text = row["text_normalized"]
                pin = transcript_digest(text)
                if (row["id"].replace("-", "_") in excluded["ids"] or pin in excluded["texts"]
                        or families.intersection(words(text)) or not 8 <= len(words(text)) <= 36):
                    continue
                tokens = tokenizer.tokenize(text.replace("’", "'"))
                targets = [index for index, token in enumerate(tokens) if token.casefold() == focus]
                if len(targets) != 1:
                    continue
                _, tag, confidence = tagger.tag(tokens, return_conf=True, use_tagdict=False)[targets[0]]
                role = ROLES.get(tag)
                if role is None or category not in ("unclassified", role):
                    continue
                rows.append({**row, "candidate_role": role, "confidence": float(confidence),
                             "transcript_sha256": pin, "source_inventory": str(directory / "source.json"),
                             "dictionary_candidates_by_primary_position": cell["dictionary_candidates_by_primary_position"]})
    return rows


def rank(row):
    return (row["context_role"] != row["candidate_role"], -row["confidence"], len(row["text_normalized"]), row["id"])


def run(args):
    tagger, tagger_pin = read_tagger(args.tagger)
    excluded = excluded_recordings(args.exclude_recordings)
    families = set(args.exclude_family)
    groups = defaultdict(lambda: defaultdict(list))
    for directory in args.inventory:
        for row in candidates(directory.resolve(), excluded, families, tagger, args.all_occurrences):
            groups[row["focus"]][row["candidate_role"]].append(row)
    retained = []
    for focus, group in sorted(groups.items()):
        if group.keys() != {"noun", "verb"}:
            continue
        if not any(noun["speaker_id"] != verb["speaker_id"] and noun["transcript_sha256"] != verb["transcript_sha256"]
                   for noun in group["noun"] for verb in group["verb"]):
            continue
        retained.append({"focus": focus, **{role: sorted(rows, key=rank) for role, rows in group.items()}})
    write_json(args.out, {"scope": "Training-only reader-disjoint transcript candidates pending acoustic verification",
                          "families": retained, "tagger_sha256": tagger_pin, "protected_families": sorted(families),
                          "excluded_counts": {key: len(values) for key, values in excluded.items()},
                          "inventories": {str(path.resolve()): digest(path / "outputs.sha256") for path in args.inventory}})
    print(f"{len(retained)} families with both proposed roles from independent readers", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, action="append", required=True)
    parser.add_argument("--tagger", type=Path, required=True)
    parser.add_argument("--exclude-recordings", nargs=2, action="append", required=True, metavar=("REGISTRATION", "SHA256"))
    parser.add_argument("--exclude-family", action="append", required=True)
    parser.add_argument("--all-occurrences", action="store_true", help="include single-reader singleton occurrences")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
