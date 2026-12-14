"""Compare character evidence on the same native frames with matched source timestamps."""

import argparse
from pathlib import Path
import os

import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_paired_whisper_mel import HOP_SECONDS
from fit_whisper_phone_aligned_mels import MIN_CHARACTER_PEAK, read_manifest
from fit_whisper_same_take import input_rows
from fit_whisper_waveform_words import anchors
from prepare_talker_word_alignment import anchors_on_reference
from probe_whisper_lexical_readout import ALPHABET, REPRESENTATIONS, source_texts


LAGS = (0, 2, 5, 10)
REGULARIZATION = .15


def original_clocks(args):
    docs = [read_manifest(directory / "characters/summary.json", directory / "character-evidence.sha256")
            for directory in (args.short_clock, args.long_clock)]
    for key in ("aligner_sha256", "device", "compute_dtype", "guard_s"):
        if docs[0][key] != docs[1][key]:
            raise ValueError(f"Character captures disagree on {key}")
    assert docs[0]["device"] == "cpu"
    rows = {row["parent"]: row for doc in docs for row in doc["rows"]}
    if len(rows) != sum(len(doc["rows"]) for doc in docs):
        raise ValueError("Duplicate original character timing rows")
    return rows


def source_labels(take, text, observed, support):
    reference = words(text)
    word_clock = anchors_on_reference(reference, observed)
    frames = (torch.arange(take.stock.shape[-1]) + .5) * HOP_SECONDS
    labels = torch.zeros(len(frames), dtype=torch.long)
    for mark in support:
        index = mark["word_index"]
        if index not in word_clock:
            continue
        bounds = word_clock[index]
        glyphs = [part for part in observed["character_spans"]
                  if bounds["start_s"] <= part["start_s"] < part["end_s"] <= bounds["end_s"]]
        if "".join(part["character"].lower() for part in glyphs) != mark["word"]:
            continue
        span = mark["directed"]
        for part in glyphs:
            char = part["character"].lower()
            if char not in ALPHABET or part["posterior_peak"] < MIN_CHARACTER_PEAK:
                continue
            start, stop = max(span["start_s"], part["start_s"]), min(span["end_s"], part["end_s"])
            active = (frames >= start) & (frames < stop)
            if (labels[active] != 0).any():
                raise ValueError(f"Conflicting confirmed source characters for {take.key}")
            labels[active] = ALPHABET.index(char)
    return labels


def features(signal, positions):
    return torch.cat([signal[:, (positions - offset).clamp_min(0)].T for offset in LAGS], dim=1)


def fit_ridge(x, y):
    center, scale = x.mean(dim=0), x.std(dim=0).clamp_min(.05)
    x = (x - center) / scale
    counts = torch.bincount(y, minlength=len(ALPHABET))
    inv = counts[y].float().reciprocal().sqrt()
    x = torch.cat((x, x.new_ones((len(x), 1))), dim=1) * inv[:, None]
    classes = F.one_hot(y, num_classes=len(ALPHABET)).float() * inv[:, None]
    penalty = torch.eye(x.shape[1], dtype=x.dtype) * REGULARIZATION
    weights = torch.linalg.solve(x.T @ x + penalty, x.T @ classes)
    return center, scale, weights, counts > 0


def ridge_logits(evaluate, readout):
    center, scale, weights, known = readout
    evaluate = (evaluate - center) / scale
    evaluate = torch.cat((evaluate, evaluate.new_ones((len(evaluate), 1))), dim=1)
    return (evaluate @ weights).masked_fill(~known, float("-inf"))


def character_labels(args, takes):
    scripts = source_texts(args)
    marks = anchors(args.root, args.extended, args.ears)
    clock = original_clocks(args)
    source = read_manifest(args.source / "sources.json", args.source / "capture-evidence.sha256")
    hashes = {row["id"]: row["sha256"] for row in source}
    if set(hashes) != {row.key for row in takes} or any(hashes[key] != clock[key]["hash"] for key in hashes):
        raise ValueError("Character clocks must use all original directed source recordings")
    return {take.key: source_labels(take, scripts[take.key], clock[take.key], marks[take.key]) for take in takes}


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Character readouts are scoped to CPU")
    torch.set_num_threads(3)
    _, sources = input_rows(args.root, args.extended, args.ears)
    takes = [row for row in sources if row.role == "whisper"]
    labels = character_labels(args, takes)
    prior = read_manifest(args.prior / "fit/fit.json", args.prior / "fit-evidence.sha256")
    folds, totals = {}, {}
    for actor, freeze in sorted(prior["folds"].items()):
        held = [row for row in takes if row.actor == actor]
        scripts_on_hold = {row.script for row in held}
        fitting = [row for row in takes if row.actor != actor and row.script not in scripts_on_hold]
        if ({row.key for row in fitting} != set(freeze["training"])
                or {row.key for row in held} != {row["id"] for row in freeze["held"]}):
            raise ValueError(f"Character readout split changed for {actor}")
        outcome = {}
        train_y = torch.cat([labels[row.key][labels[row.key] > 0] for row in fitting])
        seen_y = torch.cat([labels[row.key][labels[row.key] > 0] for row in held])
        available = torch.bincount(seen_y, minlength=len(ALPHABET))
        for name, field in REPRESENTATIONS.items():
            matrices = [torch.cat([features(getattr(row, field), labels[row.key].nonzero().flatten())
                                   for row in group]) for group in (fitting, held)]
            readout = fit_ridge(matrices[0], train_y)
            correct = ridge_logits(matrices[1], readout).argmax(dim=1) == seen_y
            accepted = torch.bincount(seen_y[correct], minlength=len(ALPHABET))
            outcome[name] = {"correct": int(correct.sum()), "frames": len(correct),
                             "correct_by_character": accepted.tolist(), "frames_by_character": available.tolist()}
            if name not in totals:
                totals[name] = torch.zeros(len(ALPHABET), dtype=torch.long), torch.zeros_like(available)
            totals[name][0].add_(accepted)
            totals[name][1].add_(available)
        folds[actor] = {"held_takes": len(held), "timed_frames": len(seen_y), "arms": outcome}
        print(f"Character probe folds {len(folds)}/6", flush=True)
    summary = {name: {"correct": int(right.sum()), "frames": int(count.sum()),
                      "balanced_accuracy": float((right[count > 0] / count[count > 0]).mean())}
               for name, (right, count) in totals.items()}
    write_json(args.out, {"scope": "Speaker- and script-disjoint readouts on confirmed original character frames",
                          "alphabet": ALPHABET, "lags_in_frames": list(LAGS), "ridge": REGULARIZATION,
                          "full_frames": sum(len(item) for item in labels.values()), "takes": len(takes),
                          "summary": summary, "folds": folds, "prior_sha256": digest(args.prior / "fit/fit.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "extended", "prior", "short-clock", "long-clock", "source", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ears", nargs=2, type=Path, required=True)
    run(parser.parse_args())
