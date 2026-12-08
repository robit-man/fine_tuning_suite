"""Join source word spans and uncertain inhale brackets to native codec targets."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from audit_opening_breath import digest, read_pinned, write_json
from prepare_talker_codec_alignment import read_feature_index


def full_frames(span, clip_start, count, seconds):
    start, end = (boundary - clip_start for boundary in span)
    interval_starts = np.arange(count) * seconds
    return (interval_starts >= start - 1e-8) & (interval_starts + seconds <= end + 1e-8)


def timing_targets(row, count, source_rate, seconds):
    clip_start = row["source_samples"][0] / source_rate
    lexical = np.full(count, -1, dtype=np.int16)
    for index, word in enumerate(row["words"]):
        active = full_frames(word["clock"], clip_start, count, seconds)
        if np.any(lexical[active] >= 0):
            raise ValueError(f"overlapping annotated words for {row['id']}")
        lexical[active] = index
    bracket = row["adjacent_word_bracket_s"]
    allowed = full_frames(bracket, clip_start, count, seconds)
    event = np.full(count, -1, dtype=np.int8)
    if row["event_clock_s"] is not None:
        first, last = row["event_clock_s"]
        if bracket[0] <= first < last <= bracket[1]:
            event[full_frames((first, last), clip_start, count, seconds)] = 1
    event[lexical >= 0] = 0
    return {
        "lexical-word-index": lexical, "first-word": lexical == 0,
        "adjacent-word-gap": allowed, "possible-inhale": allowed & (row["role"] == "marked-inhale"),
        "timed-inhale-or-word": event,
    }


def run(args):
    timing = read_pinned(args.corpus / "timing.json", args.timing_sha256)
    corpus = read_pinned(args.corpus / "manifest.json", timing["manifest_sha256"])
    summary = read_pinned(args.codec / "summary.json", args.codec_summary_sha256)
    contract = read_pinned(args.codec / "contract.json", summary["contract_sha256"])
    if contract["admission"]["manifest_sha256"] != timing["manifest_sha256"]:
        raise ValueError("the pinned frontend belongs to a different training corpus")
    seconds = contract["seconds_per_code"]
    if seconds != .04:
        raise ValueError("use the pinned native 25 Hz codec")
    samples = {row["id"]: row for row in corpus["samples"]}
    features = {key: row for split in ("train", "dev", "test")
                for key, row in read_feature_index(args.codec, split).items()}
    if set(samples) != set(features) or set(samples) != {row["id"] for row in timing["rows"]}:
        raise ValueError("corpus, timing and codec cover different sample IDs")

    # Drop both members when one pair cannot meet the same frontend contract.
    failed_pairs = {row["pair_id"] for row in timing["rows"] if "rejected" in features[row["id"]]}
    args.out.mkdir(mode=0o700)
    targets = {}
    receipts = []
    counts = {split: Counter() for split in ("train", "dev", "test")}
    for row in timing["rows"]:
        key = row["id"]
        if row["pair_id"] in failed_pairs:
            continue
        sample, feature = samples[key], features[key]
        if (row["split"] != sample["split"] or sample["split"] != feature["split"]
                or sample["audio"]["sha256"] != feature["wav_sha256"] or row["speaker"] != feature["speaker_id"]
                or sample["text_verbatim"] != row["text_verbatim"]):
            raise ValueError(f"feature omits or changes its annotation source for {key}")
        path = args.codec / feature["feature_file"]
        if digest(path) != feature["feature_sha256"]:
            raise ValueError(f"native feature digest changed for {key}")
        with safe_open(path, framework="np") as tensors:
            codes = tensors.get_tensor("speech_token")[0]
            mels = tensors.get_tensor("speech_feat")[0]
        if codes.shape != (feature["codes"],) or mels.shape != (2 * feature["codes"], 80):
            raise ValueError(f"unexpected frontend clock for {key}")
        masks = timing_targets(row, len(codes), timing["source_rate_hz"], seconds)
        targets.update({f"{key}/{name}": value for name, value in masks.items()})
        part = counts[row["split"]]
        part["clips"] += 1
        part[row["role"]] += 1
        part["codec_frames"] += len(codes)
        part["first_word_frames"] += int(masks["first-word"].sum())
        part["first_word_covered"] += int(masks["first-word"].any())
        part["lexical_frames"] += int((masks["lexical-word-index"] >= 0).sum())
        part["possible_inhale_frames"] += int(masks["possible-inhale"].sum())
        part["confirmed_timed_inhale_frames"] += int((masks["timed-inhale-or-word"] == 1).sum())
        receipts.append({
            "id": key, "pair_id": row["pair_id"], "split": row["split"], "word_spans": row["words"],
            "first_word_onset_sample_24k": row["first_word_onset_sample_24k"], "role": row["role"],
            "source_samples": row["source_samples"], "original_gap_s": row["adjacent_word_bracket_s"],
            "codec_file": feature["feature_file"], "codec_file_sha256": feature["feature_sha256"],
        })
    if any(part["clips"] == 0 for part in counts.values()):
        raise ValueError("pair exclusions removed a required split")
    arrays = args.out / "timing-targets.safetensors"
    save_file(targets, arrays)
    write_json(args.out / "targets.json", {
        "scope": "Human word intervals joined to 25 Hz native codes. Brackets permit an inhale without assigning an event boundary.",
        "corpus_sha256": timing["manifest_sha256"], "timing_sha256": args.timing_sha256,
        "codec_summary_sha256": args.codec_summary_sha256, "codec_seconds_per_frame": seconds,
        "timing_targets_sha256": digest(arrays), "counts": counts, "rejected_pairs": sorted(failed_pairs), "rows": receipts,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "codec", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("timing-sha256", "codec-summary-sha256"):
        parser.add_argument(f"--{name}", required=True)
    run(parser.parse_args())
