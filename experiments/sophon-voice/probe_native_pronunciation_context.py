"""Measure held-family pronunciation roles in the original Talker text representation."""

import importlib.util
import re
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from register_native_word_control import JUNK
from safetensors.torch import load_file
from score_contextual_shared_eval import pinned
from tokenizers import Tokenizer

from training_suite.training.sophon_voice.data import transcript_digest

CONTEXT_TOKENS = 4
RIDGE = .25
VIEWS = ("word", "neighbors", "word_and_neighbors")


def stock_inputs(directory, source, summary):
    if (not source.get("text_memory") or not source.get("cursors") or
            len(summary["rows"]) != summary["completed"] or summary["completed"] != summary["replay_exact"]):
        raise ValueError(f"The frozen text memory requires complete exact native captures at {directory}")
    rows = {row["id"]: row for row in summary["rows"]}
    if len(rows) != len(summary["rows"]):
        raise ValueError(f"Duplicate native text memory receipt at {directory}")
    return rows, source


def contextual_examples(args, registration):
    old = registration["inputs"]["contextual"]
    originals = read_pinned(Path(old["path"]), old["sha256"])
    root = Path(old["path"]).parent / "latent"
    old_rows, old_source = stock_inputs(root, read_pinned(root / "source.json", args.original_source_sha256),
                                      read_pinned(root / "summary.json", originals["native_summary_sha256"]))
    extra = args.new.resolve()
    admitted = pinned(extra / "admitted-phone-targets.json", extra / "admitted-phone-targets.sha256")
    new_root = extra / "native"
    new_rows, new_source = stock_inputs(new_root, pinned(new_root / "source.json", extra / "native-capture.sha256"),
                                      pinned(new_root / "summary.json", extra / "native-capture.sha256"))
    compared = ("audit_sha256", "model", "voice_sha256", "upstream_commit", "dtype")
    if any(old_source[k] != new_source[k] for k in compared):
        raise ValueError("Pronunciation role probes require the same original native text compiler and clone")
    if old_source["audit_sha256"] != registration["inputs"]["audit"]["sha256"]:
        raise ValueError("Native text memories differ from the registered speech audit")

    partition = {key: part for part in ("train", "validation") for key in registration["partitions"][part]}
    reserved = set(registration["held_words"])
    rows = [(root, old_rows[row["id"]], row, partition[row["id"]]) for row in originals["cases"]
            if row["id"] in partition]
    if {native["id"] for _, native, _, _ in rows} != set(partition):
        raise ValueError("The probe omitted a registered training or calibration recording")
    for pair in admitted["pairs"]:
        for item in pair["targets"]:
            key = item["case"].replace("_", "-")
            rows.append((new_root, new_rows[key], {**item, "reader": pair["reader"],
                                                    "focus": pair["focus"]}, "train"))
    if any(row["focus"] in reserved for _, _, row, _ in rows):
        raise ValueError("An opened pronunciation holdout entered the probe")
    return rows


def token_features(tokenizer, tags, path, native, focus):
    text = native["tagged_text"]
    characters, lead = tags.walk(text)
    if lead or any(char["a"] or any(char["sp"]) for char in characters):
        raise ValueError(f"The role probe requires plain native text for {native['id']}")
    cleaned = "".join(char["c"] for char in characters if not JUNK.fullmatch(char["c"])).strip()
    encoded = tokenizer.encode(cleaned, add_special_tokens=False)
    clock = native["text_alignment"]
    if [*encoded.ids, tokenizer.token_to_id("<|im_end|>")] != clock["token_ids"]:
        raise ValueError(f"Text tokens do not reproduce the original native compiler for {native['id']}")
    span = list(re.finditer(r"(?<![\w'])" + re.escape(focus) + r"(?![\w'])", cleaned, flags=re.IGNORECASE))
    if len(span) != 1:
        raise ValueError(f"The focus word occurs ambiguously in {native['id']}")
    begin, end = span[0].span()
    tokens = [index for index, (left, right) in enumerate(encoded.offsets) if left < end and right > begin]
    if not tokens or tokens != list(range(tokens[0], tokens[-1] + 1)):
        raise ValueError(f"The focus word does not have a contiguous native token span for {native['id']}")
    if digest(path) != native["latent_sha256"]:
        raise ValueError(f"Native text memory changed for {native['id']}")
    memory = load_file(path)["text_memory"].float().numpy()
    offset = clock["text_context_length"]
    if memory.ndim != 2 or len(memory) != offset + len(clock["token_ids"]) or not np.isfinite(memory).all():
        raise ValueError(f"Unexpected native text memory layout for {native['id']}")
    memory = memory[offset:offset + len(encoded.ids)]
    left, right = tokens[0], tokens[-1] + 1

    def mean_unit(first, last):
        if first == last:
            return np.zeros_like(memory[0], dtype=np.float64)
        avg = memory[first:last].mean(axis=0, dtype=np.float64)
        return avg / max(np.linalg.norm(avg), 1e-12)

    word = mean_unit(left, right)
    neighbors = np.concatenate((mean_unit(max(0, left - CONTEXT_TOKENS), left),
                                mean_unit(right, min(len(memory), right + CONTEXT_TOKENS)))) / np.sqrt(2)
    return {"word": word, "neighbors": neighbors, "word_and_neighbors": np.concatenate((word, neighbors)) / np.sqrt(2)}, tokens


def metrics(pairs, fitted, view):
    families = Counter(pair["focus"] for pair in fitted)
    differences = np.stack([pair["verb"][view] - pair["nominal"][view] for pair in fitted])
    midpoints = np.stack([(pair["verb"][view] + pair["nominal"][view]) / 2 for pair in fitted])
    weights = np.array([1 / families[pair["focus"]] for pair in fitted])
    design = differences * np.sqrt(weights[:, None])
    direction = design.T @ np.linalg.solve(design @ design.T + RIDGE * np.eye(len(design)), np.sqrt(weights))
    threshold = float(np.average(midpoints @ direction, weights=weights))
    scores = []
    for pair in pairs:
        verb, nominal = (float(pair[field][view] @ direction - threshold) for field in ("verb", "nominal"))
        scores.append({"reader": pair["reader"], "focus": pair["focus"], "verb": verb, "nominal": nominal,
                       "ordered": verb > nominal, "both_roles": nominal < 0 < verb})
    return {"fitted_pairs": len(fitted), "fitted_families": sorted(families), "scored_pairs": len(scores),
            "ordered_pairs": sum(row["ordered"] for row in scores), "both_roles": sum(row["both_roles"] for row in scores),
            "scores": scores}


def run(args):
    registration = read_pinned(args.registration, args.registration_sha256)
    ref = registration["inputs"]["audit"]
    audit = read_pinned(Path(ref["path"]), ref["sha256"])
    path = args.model / "talker220/tokenizer.json"
    tag_path = args.upstream / "sophon_expressive/ev_tags.py"
    if (digest(path) != audit["assets"]["talker220/tokenizer.json"]["sha256"]
            or digest(tag_path) != audit["upstream_sources"]["ev_tags.py"]):
        raise ValueError("Pronunciation role probe requires the verified native tokenizer and tag parser")
    tokenizer = Tokenizer.from_file(str(path))
    module = importlib.util.spec_from_file_location("pronunciation_probe_tags", tag_path)
    tags = importlib.util.module_from_spec(module)
    module.loader.exec_module(tags)
    examples = contextual_examples(args, registration)
    groups = defaultdict(dict)
    for index, (root, native, record, partition) in enumerate(examples, 1):
        if transcript_digest(native["tagged_text"]) != record["transcript_sha256"]:
            raise ValueError(f"Training script does not match the pinned native recording for {native['id']}")
        representation, tokens = token_features(tokenizer, tags, root / f'{native["id"]}.safetensors', native, record["focus"])
        identity = (partition, record["reader"], record["focus"])
        role = "verb" if record["role"] == "verb" else "nominal"
        if record["role"] not in ("verb", "noun", "adjective") or role in groups[identity]:
            raise ValueError(f"Expected two distinct verified pronunciation roles for {identity}")
        groups[identity][role] = {**representation, "case": native["id"], "word_tokens": tokens}
        print(f"{index}/{len(examples)} {native['id']} text memory verified", flush=True)
    if any(rows.keys() != {"verb", "nominal"} for rows in groups.values()):
        raise ValueError("Incomplete same-reader pronunciation pair in the native text probe")
    parts = defaultdict(list)
    for (part, reader, focus), pair in groups.items():
        parts[part].append({"reader": reader, "focus": focus, **pair})
    train, calibration = parts["train"], parts["validation"]
    families = sorted({pair["focus"] for pair in train})
    if len(families) < 2:
        raise ValueError("The role probe needs multiple word families for disjoint folds")
    results = {}
    for view in VIEWS:
        folds = {word: metrics([pair for pair in train if pair["focus"] == word],
                              [pair for pair in train if pair["focus"] != word], view) for word in families}
        results[view] = {"family_folds": folds, "ordered_pairs": sum(row["ordered_pairs"] for row in folds.values()),
                         "both_roles": sum(row["both_roles"] for row in folds.values()),
                         "calibration_readers": metrics(calibration, train, view)}
    write_json(args.out, {"scope": "Fixed-text training-only role probe. Pronunciation and streaming require separate tests.",
                          "registration_sha256": args.registration_sha256,
                          "new_targets_sha256": digest(args.new / "admitted-phone-targets.json"),
                          "ridge": RIDGE, "context_tokens": CONTEXT_TOKENS, "training_pairs": len(train),
                          "training_families": families, "calibration_pairs": len(calibration),
                          "roles": {part: [{"reader": pair["reader"], "focus": pair["focus"],
                                            **{key: {name: pair[key][name] for name in ("case", "word_tokens")}
                                               for key in ("nominal", "verb")}} for pair in pairs]
                                    for part, pairs in parts.items()},
                          "views": results})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("registration", "new", "model", "upstream", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration-sha256", "original-source-sha256"):
        cli.add_argument(f"--{name}", required=True)
    run(cli.parse_args())
