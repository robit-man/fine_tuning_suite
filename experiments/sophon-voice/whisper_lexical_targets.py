"""Transcript phone targets on independently measured native training word spans."""

from collections import Counter
from pathlib import Path

import numpy as np

from admit_whisper_word_pairs import supported_words
from align_native_pause_phones import ALIASES, pronunciation_dictionary
from audit_opening_breath import digest, read_pinned, words
from audit_pronunciation_phones import phone_log_marginal
from capture_native_pause_phones import convolution_clock
from fit_native_whisper_spectrum import input_file


OPENING_WORDS = 3


def lexical_score(windows, blank, frame_count, *, opening_indices=None):
    """Score each known word while allowing the CTC phone timing to move within its span."""
    def loss(posterior):
        if len(posterior) != frame_count:
            raise ValueError("The original phonetic stride differs from the registered training word clock")
        scores = []
        for left, right, phones, phone_ids in windows:
            frames = posterior[left:right]
            signals = np.column_stack([frames[:, indices].sum(axis=1) for indices in phone_ids])
            scores.append(-phone_log_marginal(frames[:, blank], signals, phones) / len(phones))
        mean = float(np.mean(scores))
        if opening_indices is None:
            return mean
        opening = float(np.mean([scores[index] for index in opening_indices]))
        return mean, opening
    return loss


def register_lexical_targets(spec, plan, training_sha256, *, opening_objective=False):
    alignment = input_file(spec["alignment"])
    sources = alignment["sources"]
    if sources["mels"]["sha256"] != plan["mels"]["sha256"] or sources["capture_plan"]["sha256"] != training_sha256:
        raise ValueError("The lexical scorer must use the existing training scripts and exact native mel capture")
    training, ctc, whisper = (input_file(sources[key]) for key in ("capture_plan", "ctc", "whisper"))
    if (ctc["input_sha256"] != sources["ctc_catalog"]["sha256"]
            or whisper["catalog_sha256"] != sources["whisper_catalog"]["sha256"]):
        raise ValueError("The two training clocks do not match their frozen catalogs")
    dictionary_spec = input_file(spec["dictionary_manifest"])
    dictionary_path = Path(spec["dictionary"]["path"])
    if dictionary_spec["sha256"] != spec["dictionary"]["sha256"]:
        raise ValueError("The pronunciation dictionary manifest and requested digest differ")
    if digest(dictionary_path) != dictionary_spec["sha256"]:
        raise ValueError("The original pronunciation dictionary changed")
    dictionary = pronunciation_dictionary(dictionary_path)
    teacher = input_file(plan["teacher"])
    directory = Path(plan["teacher"]["path"]).parent / "phone-model"
    hashes = {record["name"]: record["sha256"] for record in teacher["files"]}
    vocabulary = read_pinned(directory / "vocab.json", hashes["vocab.json"])
    config = read_pinned(directory / "config.json", hashes["config.json"])
    stride, field = convolution_clock(config["conv_kernel"], config["conv_stride"])
    blank = config["pad_token_id"]
    if vocabulary.get("<pad>") != blank:
        raise ValueError("The pinned phone model has a different CTC blank")
    phone_map = {key: tuple(sorted({vocabulary[phone] for phone in realizations.split() if phone in vocabulary}))
                 for key, realizations in ALIASES.items()}

    mels = {row["id"]: row for row in input_file(plan["mels"])["rows"]}
    ctc_rows = {row["parent"]: row for row in ctc["rows"]}
    whisper_rows = {row["id"]: row for row in whisper["rows"]}
    pairs = {row["id"]: row for row in training["pairs"]}
    if not mels.keys() == ctc_rows.keys() == whisper_rows.keys() == pairs.keys():
        raise ValueError("The training clocks must cover the original registered native captures")
    scorers, coverage = {}, []
    for row in input_file(plan["admission"])["rows"]:
        if not row["admitted"]:
            continue
        key = row["id"]
        mel = mels[key]
        if not mel["waveform_sha256"] == ctc_rows[key]["hash"] == whisper_rows[key]["input_sha256"]:
            raise ValueError(f"The native clocks do not measure the registered training waveform: {key}")
        tokens = words(pairs[key]["text"])
        anchors = list(supported_words(pairs[key]["text"], ctc_rows[key], whisper_rows[key]).items())
        count = ((mel["pcm_samples"] * 16000 + 23999) // 24000 - field) // stride + 1
        times = (np.arange(count) * stride + (field - 1) / 2) / 16000
        windows, opening, misses = [], [], Counter()
        for pos, (index, span) in enumerate(anchors):
            word = tokens[index]
            phones = dictionary.get(word)
            if not phones:
                misses["dictionary"] += 1
                continue
            phone_ids = tuple(phone_map.get(phone, ()) for phone in phones)
            if not all(phone_ids):
                misses["phone_inventory"] += 1
                continue
            # Allow one phone frame at the edges without overlapping another measured word.
            pad = stride / 16000
            left, right = span["start_s"] - pad, span["end_s"] + pad
            if pos:
                left = max(left, (span["start_s"] + anchors[pos - 1][1]["end_s"]) / 2)
            if pos + 1 < len(anchors):
                right = min(right, (span["end_s"] + anchors[pos + 1][1]["start_s"]) / 2)
            begin, end = np.searchsorted(times, [left, right])
            minimum = len(phones) + sum(a == b for a, b in zip(phones[:-1], phones[1:], strict=True))
            if end - begin < minimum:
                misses["short_span"] += 1
                continue
            if index < OPENING_WORDS:
                opening.append(len(windows))
            windows.append((begin, end, phones, phone_ids))
        if not windows:
            raise ValueError(f"No pronunciation targets remain for admitted training script {key}")
        if opening_objective and not opening:
            raise ValueError(f"No opening pronunciation targets remain for admitted training script {key}")
        scorers[key] = lexical_score(windows, blank, count, opening_indices=opening if opening_objective else None)
        coverage.append({"id": key, "reference_words": len(tokens), "clock_supported_words": len(anchors),
                         "lexical_words": len(windows), "opening_lexical_words": len(opening),
                         "excluded_words": dict(misses)})
    return scorers, coverage
