"""Fit matched human and native input models on identical paired whisper targets."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from admit_whisper_word_pairs import MIN_COVERAGE, MIN_WORDS, supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from fit_native_whisper_spectrum import (
    fit_residual,
    frame_context,
    input_file,
    source_mel,
)


def sample_at(values, times, position):
    return np.column_stack([np.interp(position, times, column) for column in values.T])


def word_examples(native, neutral, directed, anchors, native_words):
    native_context, human_context = frame_context(native), frame_context(neutral)
    native_times, human_times, directed_times = (
        (np.arange(len(mel)) + 0.5) * 0.02 for mel in (native, neutral, directed)
    )
    examples_human, examples_native = [], []
    for anchor in anchors:
        native_word = native_words.get(anchor["word_index"])
        if native_word is None:
            continue
        start, end = native_word["start_s"], native_word["end_s"]
        offsets = np.flatnonzero((native_times >= start) & (native_times < end))
        if len(offsets) < 2:
            continue
        progress = (native_times[offsets] - start) / (end - start)
        anchor_neutral, anchor_directed = (
            anchor[role] for role in ("neutral", "directed")
        )
        neutral_position = anchor_neutral["start_s"] + progress * (
            anchor_neutral["end_s"] - anchor_neutral["start_s"]
        )
        directed_position = anchor_directed["start_s"] + progress * (
            anchor_directed["end_s"] - anchor_directed["start_s"]
        )
        if (
            neutral_position[0] < human_times[0]
            or neutral_position[-1] > human_times[-1]
            or directed_position[0] < directed_times[0]
            or directed_position[-1] > directed_times[-1]
        ):
            continue
        residual = sample_at(directed, directed_times, directed_position) - sample_at(
            neutral, human_times, neutral_position
        )
        residual -= residual.mean(axis=1, keepdims=True)
        examples_human.append(
            (sample_at(human_context, human_times, neutral_position), residual)
        )
        examples_native.append((native_context[offsets], residual))
    return examples_human, examples_native


def index(rows, key):
    mapped = {row[key]: row for row in rows}
    if len(mapped) != len(rows):
        raise ValueError(f"Duplicate registered case {key}")
    return mapped


def training_examples(plan):
    references = plan["sources"]
    capture_plan, captured, ctc, whisper, spectral = (
        input_file(references[key])
        for key in ("capture_plan", "mels", "ctc", "whisper", "spectral")
    )
    if (
        captured["registration_sha256"] != references["capture_plan"]["sha256"]
        or captured["mel_hop_samples"] != 480
        or captured["sample_rate_hz"] != 24_000
        or ctc["input_sha256"] != references["ctc_catalog"]["sha256"]
        or whisper["catalog_sha256"] != references["whisper_catalog"]["sha256"]
    ):
        raise ValueError(
            "The original mel capture and both word clocks must match their registered paths"
        )
    train = input_file(capture_plan["train"])
    excluded = input_file(capture_plan["excluded_transfer"])
    normalized = lambda row: tuple(words(row["text"]))
    if (
        train["split"] != "train"
        or {normalized(row) for row in train["rows"]}
        & {normalized(row) for row in excluded["rows"]}
        or {row["actor"] for row in train["rows"]}
        & {row["actor"] for row in excluded["rows"]}
    ):
        raise ValueError(
            "Previously reserved actors and scripts must remain outside this fit"
        )
    humans = index(train["rows"], "id")
    mels, a, b = (
        index(captured["rows"], "id"),
        index(ctc["rows"], "parent"),
        index(whisper["rows"], "id"),
    )
    pairs = index(capture_plan["pairs"], "id")
    if (
        not mels.keys() == a.keys() == b.keys() == pairs.keys()
        or {row["human_case"] for row in pairs.values()} != humans.keys()
    ):
        raise ValueError(
            "Both native word clocks must cover the complete registered training split"
        )

    torch.set_num_threads(2)
    examples = {"human-input": [], "native-input": []}
    admission = []
    mel_directory = Path(references["mels"]["path"]).parent
    for key, pair in pairs.items():
        row, mel = humans[pair["human_case"]], mels[key]
        path = mel_directory / mel["file"]
        if (
            digest(path) != mel["sha256"]
            or not mel["waveform_sha256"] == a[key]["hash"] == b[key]["input_sha256"]
            or any(
                pair[field] != row[field] for field in ("text", "actor", "text_sha256")
            )
        ):
            raise ValueError(
                f"The registered native mel, text or clocks changed for {key}"
            )
        native = np.load(path, allow_pickle=False).T
        if native.shape != (mel["mel_frames"], 80) or not np.isfinite(native).all():
            raise ValueError(f"Malformed original mel frames for {key}")
        timings = supported_words(row["text"], a[key], b[key])
        neutral, directed = (
            source_mel(row[role]["file"], row[role]["sha256"])
            for role in ("neutral", "directed")
        )
        selected_human, selected_native = word_examples(
            native, neutral, directed, row["word_anchors"], timings
        )
        matched = len(selected_native)
        admitted = (
            matched >= MIN_WORDS and matched / row["reference_words"] >= MIN_COVERAGE
        )
        admission.append(
            {
                "id": key,
                "actor": row["actor"],
                "admitted": admitted,
                "native_words": len(timings),
                "joint_words": matched,
                "reference_words": row["reference_words"],
            }
        )
        if admitted:
            examples["human-input"].append((key, row["actor"], selected_human))
            examples["native-input"].append((key, row["actor"], selected_native))

    return examples, admission, spectral, {key: row["text_sha256"] for key, row in pairs.items()}


def require_actor_coverage(admission):
    if {row["actor"] for row in admission if row["admitted"]} != {row["actor"] for row in admission}:
        raise ValueError(
            "Both original training actors must contribute supported native anchors"
        )


def fit(args):
    plan = read_pinned(args.registration, args.registration_sha256)
    examples, admission, spectral, _ = training_examples(plan)
    args.out.mkdir(mode=0o700)
    write_json(
        args.out / "admission.json",
        {
            "registered": len(admission),
            "admitted": sum(row["admitted"] for row in admission),
            "rows": admission,
            "registration_sha256": args.registration_sha256,
        },
    )
    require_actor_coverage(admission)
    for label, data in examples.items():
        directory = args.out / label
        directory.mkdir()
        weights, training = fit_residual(data, spectral["alpha"], balance_actors=True)
        checkpoint = directory / "spectral-residual.npz"
        np.savez(checkpoint, **weights)
        write_json(
            directory / "fit.json",
            {
                "scope": "Paired human spectral change supervised on a shared native word clock",
                "inputs": label,
                "plan_sha256": plan["sources"]["spectral"]["sha256"],
                "registration_sha256": args.registration_sha256,
                "weights_sha256": digest(checkpoint),
                "admission_sha256": digest(args.out / "admission.json"),
                "training": training,
            },
        )
        print(f"{label}: fitted {len(data)} admitted training scripts", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    fit(parser.parse_args())
