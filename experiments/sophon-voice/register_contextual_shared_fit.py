"""Register contextual pronunciation splits alongside the verified broad Talker corpus."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_shared_talker import read_rehearsal, split_rows
from training_suite.sophon_speech import MARKUP
from training_suite.training.sophon_voice.data import transcript_digest


def register(args):
    contextual = read_pinned(args.contextual, args.contextual_sha256)
    audit = read_pinned(args.audit, args.audit_sha256)
    base = args.base.resolve()
    base_pins = {name: checksum for checksum, name in
                 (line.split(maxsplit=1) for line in (base / "fit-inputs.sha256").read_text().splitlines())}

    def base_receipt(relative):
        path = base / relative
        checksum = base_pins[str(path)]
        return read_pinned(path, checksum), {"path": str(path), "sha256": checksum}

    base_targets, target_pin = base_receipt("targets/summary.json")
    base_split, split_pin = base_receipt("split.json")
    rehearsal_path = base / "rehearsal.json"
    rehearsal_pin = base_pins[str(rehearsal_path)]
    captures = read_rehearsal(rehearsal_path, rehearsal_pin, audit, base_split)
    legacy = split_rows(base_targets, base_split)
    if base_targets["audit_sha256"] != args.audit_sha256:
        raise ValueError("The broad corpus belongs to a different Talker audit")
    capture_dir = args.contextual.parent / "latent"
    stock = read_pinned(capture_dir / "summary.json", contextual["native_summary_sha256"])
    by_id = {row["id"]: row for row in stock["rows"]}
    cases = contextual["cases"]
    if not stock["planned"] == stock["completed"] == stock["replay_exact"] == len(cases) == len(by_id):
        raise ValueError("The contextual corpus must have a complete exact native replay")

    historical_readers = {row["pair"]["speaker"].split(":")[-1] for rows in legacy.values() for row in rows}
    historical_ids = {row["pair"]["id"] for rows in legacy.values() for row in rows}
    historical_texts = set()
    rehearsal_words = Counter()
    for pool in captures.values():
        for rows in pool["groups"].values():
            historical_ids.update(row["id"] for row in rows)
            for row in rows:
                text = MARKUP.sub("", row["tagged_text"])
                historical_texts.add(transcript_digest(text))
                rehearsal_words.update(words(text))
    neutral_ids = {row["id"] for pool in captures.values() if pool["neutral"]
                   for rows in pool["groups"].values() for row in rows}
    broad_ids = {row["pair"]["id"] for rows in legacy.values() for row in rows}
    if not broad_ids <= neutral_ids:
        raise ValueError("The neutral replay must cover every broad transcript for the held-word check")

    groups = defaultdict(list)
    transcript_by_id = {}
    for case in cases:
        key = case["id"]
        native = by_id[key]
        text = MARKUP.sub("", native["tagged_text"])
        text_sha256 = transcript_digest(text)
        if (case["reader"] in historical_readers or key in historical_ids or text_sha256 in historical_texts
                or text_sha256 != case["transcript_sha256"] or words(text).count(case["focus"]) != 1
                or not native["native_replay_exact"]):
            raise ValueError(f"Contextual recording has changed or overlaps earlier corpus material: {key}")
        transcript_by_id[key] = text
        groups[case["reader"], case["focus"]].append(case)
    readers = {reader for reader, _ in groups}
    if len(readers) != len(groups) or any(len(rows) != 2 or sum(row["role"] == "verb" for row in rows) != 1
                                         for rows in groups.values()):
        raise ValueError("Each contextual reader must supply exactly one paired pronunciation contrast")

    held = set(args.held_word)
    by_word = defaultdict(list)
    for (reader, word), rows in groups.items():
        by_word[word].append((reader, rows))
    if not held < by_word.keys() or any(rehearsal_words[word] for word in held):
        raise ValueError("Held words must be present in the contextual corpus and absent from both rehearsal splits")
    partitions = {"train": [], "validation": [], "held-words": []}
    for word, readers_for_word in sorted(by_word.items()):
        order = sorted(readers_for_word, key=lambda item: sha256(f"contextual-speaker-split-v1/{word}/{item[0]}".encode()).hexdigest())
        if word in held:
            partitions["held-words"].extend(row["id"] for _, pair in order for row in pair)
            continue
        if len(order) < 2:
            raise ValueError(f"Need multiple speakers to estimate development transfer for {word}")
        reserve = max(1, len(order) // 5)
        for part, chunk in (("validation", order[:reserve]), ("train", order[reserve:])):
            partitions[part].extend(row["id"] for _, pair in chunk for row in pair)
    if any(held & set(words(transcript_by_id[key])) for key in partitions["train"] + partitions["validation"]):
        raise ValueError("A held target word occurs in another shared training or validation transcript")
    transcript_groups = {name: {transcript_digest(transcript_by_id[key]) for key in keys}
                         for name, keys in partitions.items()}
    if any(transcripts & other for index, transcripts in enumerate(transcript_groups.values())
           for other in list(transcript_groups.values())[index + 1:]):
        raise ValueError("Contextual split must preserve disjoint transcripts")
    write_json(args.out, {
        "scope": "Shared Talker training with speaker-disjoint calibration and word-disjoint targeted evaluation",
        "inputs": {"contextual": {"path": str(args.contextual.resolve()), "sha256": args.contextual_sha256},
                   "broad_targets": target_pin, "broad_split": split_pin,
                   "rehearsal": {"path": str(rehearsal_path), "sha256": rehearsal_pin},
                   "audit": {"path": str(args.audit.resolve()), "sha256": args.audit_sha256},
                   "script_sha256": digest(Path(__file__))},
        "partitions": partitions, "held_words": sorted(held),
        "held_word_policy": "Reserve both readings, readers and transcripts. Use only training recordings for "
                            "inverse-fit arm selection and use only validation recordings for shared checkpoint selection.",
        "counts": {name: len(keys) for name, keys in partitions.items()},
        "broad_counts": {name: len(rows) for name, rows in legacy.items()},
        "rehearsal_counts": {name: {part: len(rows) for part, rows in pool["groups"].items()}
                             for name, pool in captures.items()},
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("contextual", "base", "audit", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("contextual-sha256", "audit-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--held-word", action="append", required=True)
    register(parser.parse_args())
