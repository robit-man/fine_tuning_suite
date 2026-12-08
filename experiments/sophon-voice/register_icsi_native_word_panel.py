"""Freeze a split-isolated ICSI panel for original Talker frame supervision."""

import argparse
from collections import defaultdict
from pathlib import Path
from random import Random

import numpy as np
from safetensors import safe_open

from audit_opening_breath import digest, read_pinned, write_json
from training_suite.sophon_speech import validate_speech_text


def choose_units(units, count, seed):
    rng = Random(seed)
    by_speaker = defaultdict(list)
    for pair in units:
        if len({row["speaker"] for row in pair}) != 1:
            raise ValueError("a contrast must use one original speaker")
        by_speaker[pair[0]["speaker"]].append(pair)
    speakers = sorted(by_speaker)
    rng.shuffle(speakers)
    for choices in by_speaker.values():
        rng.shuffle(choices)
    selected = []
    while speakers and len(selected) < count:
        available = []
        for speaker in speakers:
            choices = by_speaker[speaker]
            selected.append(choices.pop())
            if len(selected) == count:
                return selected
            if choices:
                available.append(speaker)
        speakers = available
    raise ValueError("the requested split exceeds the admitted complete pairs")


def run(args):
    targets = read_pinned(args.source / "targets" / "targets.json", args.targets_sha256)
    corpus = read_pinned(args.source / "corpus" / "manifest.json", targets["corpus_sha256"])
    sample = {row["id"]: row for row in corpus["samples"]}
    masks_path = args.source / "targets" / "timing-targets.safetensors"
    if digest(masks_path) != targets["timing_targets_sha256"]:
        raise ValueError("the protected first-word code targets changed")
    pairs = defaultdict(list)
    with safe_open(masks_path, framework="np") as masks:
        for row in targets["rows"]:
            key = row["id"]
            original = sample[key]
            if row["split"] != original["split"] or row["role"] != original["style"]:
                raise ValueError(f"corpus and word targets disagree for {key}")
            lexical = np.flatnonzero(masks.get_tensor(f"{key}/first-word"))
            if len(lexical) == 0:
                continue
            text = original["text_verbatim"]
            native_text = ("[breath] " if row["role"] == "marked-inhale" else "") + text
            validate_speech_text(native_text)
            pairs[(row["split"], row["pair_id"])].append({
                **row, "id": key.lower(), "source_id": key,
                "speaker": original["speaker_id"], "meeting": original["session_id"],
                "native_text": native_text, "reference": text,
                "human_wav": original["audio"], "first_word_code_indices": lexical.tolist(),
            })
    cases = []
    for split, limit in (("train", args.train_pairs), ("dev", args.dev_pairs), ("test", args.test_pairs)):
        available = [pair for (tag, _), pair in pairs.items()
                     if tag == split and sorted(row["role"] for row in pair) == ["marked-inhale", "unmarked-gap"]]
        cases.extend(row for pair in choose_units(available, limit, args.seed) for row in pair)
    if len({row["id"] for row in cases}) != len(cases):
        raise ValueError("native case identifiers collide after normalizing the source channels")
    args.out.mkdir(mode=0o700)
    panel = args.out / "panel.json"
    write_json(panel, [[row["id"], "en", row["native_text"]] for row in cases])
    write_json(args.out / "selection.json", {
        "scope": "ICSI research-only native E2 target comparison with a matched marked and unmarked clip per pair.",
        "targets_sha256": args.targets_sha256, "panel_sha256": digest(panel), "seed": args.seed,
        "cases": cases,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--targets-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--train-pairs", type=int, default=8)
    parser.add_argument("--dev-pairs", type=int, default=4)
    parser.add_argument("--test-pairs", type=int, default=4)
    inputs = parser.parse_args()
    if min(inputs.train_pairs, inputs.dev_pairs, inputs.test_pairs) < 1:
        parser.error("each split needs at least one complete pair")
    run(inputs)
