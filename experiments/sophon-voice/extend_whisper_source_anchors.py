"""Add same-source timing supervision where a third recognizer corroborates an original clock."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from admit_whisper_word_pairs import MIN_CTC_POSTERIOR, MIN_SUPPORT_S
from audit_opening_breath import digest, read_pinned, words, write_json
from fit_whisper_native_word_clock import matched_words
from fit_whisper_phone_aligned_mels import read_manifest
from fit_whisper_waveform_words import anchors
from prepare_talker_word_alignment import anchors_on_reference


CLOCK_NAMES = ("ctc", "whisper")


def source_scores(root, longer, ears):
    raw = read_manifest(root / "rendered.json", root / "render-evidence.sha256")
    registration = read_pinned(root / "registration.json", raw["registration_sha256"])
    scores = {clock: {} for clock in CLOCK_NAMES}
    pins = read_pinned(longer / "inputs.json", digest(longer / "inputs.json"))
    for source in registration["sources"]:
        for clock, key in (("ctc", "hash"), ("whisper", "input_sha256")):
            ref = source[clock]
            document = read_pinned(Path(ref["path"]), ref["sha256"])
            scores[clock].update({row[key]: row for row in document["rows"]})
    for admission in ears:
        bank = read_pinned(admission, pins[str(admission)])
        if bank["split"] != "train":
            raise ValueError("Source expansion is restricted to the sealed fitting roster")
        for clock, key, rel in (("ctc", "hash", "ctc/summary.json"),
                                ("whisper", "input_sha256", "whisper.json")):
            document = read_pinned(admission.parent / rel, bank[f"{clock}_sha256"])
            scores[clock].update({row[key]: row for row in document["rows"]})
    return scores


def overlap(left, right):
    lo, hi = max(left[0], right[0]), min(left[1], right[1])
    common = hi - lo
    required = max(MIN_SUPPORT_S, .4 * min(left[1] - left[0], right[1] - right[0]))
    if common >= required:
        return lo, hi
    return None


def verified_spans(source, ctc, whisper, transducer):
    text = source["text"]
    reference = words(text)
    ctc_words = {
        idx: (part["start_s"], part["end_s"])
        for idx, part in anchors_on_reference(reference, ctc).items()
        if part["posterior_mean"] >= MIN_CTC_POSTERIOR
    }
    span_source = {"words": transducer["word_spans"], "audio_seconds": ctc["seconds"]}
    _, incoming = matched_words(text, span_source)
    _, whisper_words = matched_words(text, {**whisper, "audio_seconds": whisper["duration_s"]})
    return reference, incoming, {"ctc": ctc_words, "whisper": whisper_words}


def expand(source, previous, transducer, ctc, whisper):
    if not source["sha256"] == transducer["source_sha256"] == ctc["hash"] == whisper["input_sha256"]:
        raise ValueError(f"Waveform identity mismatch for {source['id']}")
    reference, incoming, existing = verified_spans(source, ctc, whisper, transducer)
    old = {mark["word_index"]: mark for mark in previous}
    if any(reference[index] != mark["word"] for index, mark in old.items()):
        raise ValueError(f"Prior source word positions changed for {source['id']}")
    candidates = {}
    old_center_deltas = []
    methods = Counter()
    for index, new_span in sorted(incoming.items()):
        matches = {name: common for name, spans in existing.items()
                   if index in spans and (common := overlap(spans[index], new_span))}
        if not matches:
            continue
        if index in old:
            part = old[index]["directed"]
            if overlap((part["start_s"], part["end_s"]), new_span):
                old_center_deltas.append(abs((part["start_s"] + part["end_s"] - sum(new_span)) / 2))
            continue
        # A continuous source interval must support the word when both original clocks corroborate it.
        if len(matches) == 2:
            span = overlap(matches["ctc"], matches["whisper"])
            if span is None:
                continue
        else:
            span = next(iter(matches.values()))
        candidates[index] = {"word_index": index, "word": reference[index],
                             "directed": {"start_s": span[0], "end_s": span[1]},
                             "timing_clocks": ["parakeet", *matches]}
    combined = {**old, **candidates}
    positions = sorted(combined)
    added = []
    for position, index in enumerate(positions):
        if index not in candidates:
            continue
        part = candidates[index]["directed"]
        before = combined[positions[position - 1]]["directed"] if position else {"end_s": 0.}
        after = (combined[positions[position + 1]]["directed"]
                 if position + 1 < len(positions) else {"start_s": ctc["seconds"]})
        if before["end_s"] <= part["start_s"] < part["end_s"] <= after["start_s"]:
            added.append(candidates[index])
            methods["+".join(candidates[index]["timing_clocks"])] += 1
    return {"id": source["id"], "actor": source["actor"], "source_sha256": source["sha256"],
            "reference_words": len(reference), "original_anchors": len(old), "added_anchors": added,
            "anchor_methods": methods, "old_agreeing_center_distances_s": old_center_deltas}


def run(args):
    transducer = read_manifest(args.capture / "parakeet.json", args.capture / "capture-evidence.sha256")
    source_path = args.capture / "sources.json"
    inventory = read_pinned(source_path, transducer["inventory_sha256"])
    originals = anchors(args.root, args.extended, args.ears)
    third = {row["id"]: row for row in transducer["rows"]}
    if len(inventory) != 158 or {row["id"] for row in inventory} != set(originals) or set(originals) != set(third):
        raise ValueError("Source clock inventories differ from the frozen 158 fitting takes")
    data = source_scores(args.root, args.extended, args.ears)
    rows = [
        expand(source, originals[source["id"]], third[source["id"]],
               data["ctc"][source["sha256"]], data["whisper"][source["sha256"]])
        for source in inventory
    ]
    distances = [value for row in rows for value in row["old_agreeing_center_distances_s"]]
    summary = dict(
        takes=len(rows), reference_words=sum(row["reference_words"] for row in rows),
        original_anchors=sum(row["original_anchors"] for row in rows),
        additional_anchors=sum(len(row["added_anchors"]) for row in rows),
        source_takes_with_new_support=sum(bool(row["added_anchors"]) for row in rows),
        old_agreeing_anchors=len(distances),
        old_agreeing_median_center_shift_s=median(distances) if distances else None,
    )
    write_json(args.out, {"scope": "Original directed fitting takes, append-only source timing supervision",
                          "transducer_sha256": digest(args.capture / "parakeet.json"),
                          "inventory_sha256": digest(source_path), "summary": summary, "rows": rows})
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "extended", "capture", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ears", nargs=2, required=True, type=Path)
    run(parser.parse_args())
