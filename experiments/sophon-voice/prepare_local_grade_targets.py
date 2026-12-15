"""Recover independently supported local acoustic targets from rejected training takes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from math import log2
from pathlib import Path
from tarfile import open as open_tar

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_expression_trajectory_triplets import duration_changes, read_archive


LOCAL_REASONS = {"transcript_disagreement", "no_word_supported_at_both_strengths"}


def occurs_once(tokens, neighborhood):
    size = len(neighborhood)
    return sum(tokens[i:i + size] == neighborhood for i in range(len(tokens) - size + 1)) == 1


def supported_neighborhood(tokens, index, take, marks):
    neighborhood = tokens[index - 1:index + 2]
    nearby = [marks.get(i) for i in range(index - 1, index + 2)]
    if not all(row and row["alignment"] and row["word"] == word
               for row, word in zip(nearby, neighborhood, strict=True)):
        return False
    if not nearby[1]["voice"]:
        return False
    spans = [item["alignment"] for item in nearby]
    if not all(a["end_s"] <= b["start_s"] for a, b in zip(spans, spans[1:])):
        return False
    transcripts = take["word_clock_transcripts"]
    return set(transcripts) == {"ctc", "whisper"} and all(
        occurs_once(words(transcript), neighborhood) for transcript in transcripts.values()
    )


def recover(args):
    graded = read_pinned(args.triplets, args.triplets_sha256)
    registration = read_pinned(args.registration, args.registration_sha256)
    if registration["triplets_sha256"] != args.triplets_sha256:
        raise ValueError("The held script registration uses a different triplet archive")
    protected = {case["text_sha256"] for case in registration["rows"] if case["split"] == "dev"}
    rejects = [row for row in graded["rows"] if row["excluded_reason"] in LOCAL_REASONS]
    candidates = [row for row in rejects if row["text_sha256"] not in protected]
    archives = {(Path(take["archive"]), take["archive_sha256"]) for row in graded["rows"] for take in row["takes"]}
    recorded, labels = {}, defaultdict(dict)
    for path, checksum in sorted(archives):
        takes, _ = read_archive(path, checksum)
        for take in takes:
            if take["id"] in recorded:
                raise ValueError("Overlapping archived original recording")
            recorded[take["id"]] = take
        with open_tar(path, "r:*") as archive:
            for line in archive.extractfile("words.jsonl"):
                item = json.loads(line)
                marks = labels[item["id"]]
                if item["id"] not in recorded or item["index"] in marks:
                    raise ValueError("Duplicate or foreign source word")
                marks[item["index"]] = item
        if digest(path) != checksum:
            raise ValueError("The local labels archive changed while reading it")
    recovered = []
    for row in candidates:
        original = [recorded[take["id"]] for take in row["takes"]]
        expected = [take["sha256"] for take in row["takes"]]
        if ([take["sha256"] for take in original] != expected
                or [take["requested_strength"] for take in original] != [0., .5, 1.]
                or any(take["text"] != row["text"] or take["speaker"] != row["speaker"] for take in original)):
            raise ValueError("Changed sources, script or grades in rejected triplet")
        tokens = words(row["text"])
        targets = []
        for index in range(1, len(tokens) - 1):
            neighborhood = tokens[index - 1:index + 2]
            if not occurs_once(tokens, neighborhood) or not all(
                supported_neighborhood(tokens, index, take, labels[take["id"]]) for take in original
            ):
                continue
            neutral, light, strong = (labels[take["id"]][index]["voice"] for take in original)
            targets.append({
                "index": index, "word": tokens[index], "verified_neighborhood": neighborhood,
                "pitch_change_st": [0., *(12 * log2(item["median_f0_hz"] / neutral["median_f0_hz"])
                                         for item in (light, strong))],
                "periodicity_change_db": [0., *(item["hnr_median_db"] - neutral["hnr_median_db"]
                                               for item in (light, strong))],
                "duration_change_ms": {clock: duration_changes(*original, index, clock) for clock in ("ctc", "whisper")},
            })
        recovered.append({
            "family": row["family"], "style": row["style"], "speaker": row["speaker"], "text": row["text"],
            "text_sha256": row["text_sha256"], "split": "train", "original_exclusion": row["excluded_reason"],
            "takes": row["takes"], "whole_script_word_edits": [take["word_edits"] for take in original],
            "word_targets": targets,
        })
    counts = Counter(row["style"] for row in recovered if row["word_targets"])
    target_counts = Counter()
    for row in recovered:
        target_counts[row["style"]] += len(row["word_targets"])
    write_json(args.out, {
        "scope": "Local acoustic training targets only. Each original whole-script admission decision stays in force.",
        "triplets_sha256": args.triplets_sha256, "held_registration_sha256": args.registration_sha256,
        "eligible_script_groups": sum(counts.values()),
        "candidate_script_groups": len(candidates), "protected_groups": len(rejects) - len(candidates),
        "local_targets": sum(len(row["word_targets"]) for row in recovered),
        "targets_by_direction": {style: target_counts[style] for style in counts},
        "groups_by_direction": dict(counts), "rows": recovered,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("triplets", "registration", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("triplets-sha256", "registration-sha256"):
        parser.add_argument(f"--{name}", required=True)
    recover(parser.parse_args())
