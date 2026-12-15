"""Fit native speech protection from agreement between two neutral-audio clocks."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from fit_native_cadence_mask import HOP_S, classify, features, labels, score, train
from score_native_cadence_mask import key


def consensus_labels(reference, ctc, whisper, count):
    intervals = supported_words(reference, ctc, whisper)
    times = (np.arange(count) + .5) * HOP_S
    result = np.full(count, -1, dtype=np.int8)

    def protect(lo, hi):
        result[(times >= lo + HOP_S) & (times < hi - HOP_S)] = 0

    if 0 in intervals:
        before = intervals[0]
        protect(0., min(before["ctc"]["start_s"], before["whisper"][0]))
    if (end_index := len(words(reference)) - 1) in intervals:
        end = intervals[end_index]
        protect(max(end["ctc"]["end_s"], end["whisper"][1]), count * HOP_S)
    for index, here in intervals.items():
        if (following := intervals.get(index + 1)) is not None:
            protect(max(here["ctc"]["end_s"], here["whisper"][1]),
                    min(following["ctc"]["start_s"], following["whisper"][0]))
    for span in intervals.values():
        result[(times >= span["start_s"] + HOP_S) & (times < span["end_s"] - HOP_S)] = 1
    return result, len(intervals)


def measured_audio(root, path, pin, catalog_name, recognizer, replay_pin, model_pin):
    data = read_pinned(path, pin)
    hash_field, asset_field, name_field = (("input_sha256", "aligner_sha256", "parent") if recognizer == "ctc"
                                          else ("catalog_sha256", "asr_model_sha256", "id"))
    if (data[asset_field] != model_pin or data["device"] != "cpu" or data.get("temperature_fallback", False)
            or read_pinned(root / catalog_name, data[hash_field])["replay_sha256"] != replay_pin):
        raise ValueError("Consensus protection requires the same pinned independent word clocks on original audio")
    by_name = {row[name_field]: row for row in data["rows"]}
    if len(by_name) != len(data["rows"]):
        raise ValueError("A registered neutral waveform appears twice in the word clock")
    return by_name


def candidate_profiles(rows, variant, require_agreement):
    legacy_rows = [{**row, "labels": row["legacy_labels"]} for row in rows]
    legacy = train(legacy_rows, variant, calibration_by_reader=True)
    consensus = train(rows, variant, calibration_by_reader=True)
    candidate = {"agreement": [legacy, consensus]} if require_agreement else consensus
    return legacy, candidate


def fit(args):
    replay = read_pinned(args.root / "render/summary.json", args.render_sha256)
    original = read_pinned(args.mask, replay["mask_fit_sha256"])
    captures = read_pinned(args.anchors / "mels/summary.json", original["mel_sha256"])
    ctc = measured_audio(args.root, args.ctc, args.ctc_sha256, "ctc-input.json", "ctc", args.render_sha256, args.aligner_sha256)
    whisper = measured_audio(args.root, args.whisper, args.whisper_sha256, "whisper-catalog.json", "whisper",
                             args.render_sha256, args.asr_sha256)
    frame_map = {row["id"]: row for row in captures["rows"]}
    registration = {row["id"]: row for row in original["cases"]}
    if {row["id"] for row in replay["rows"]} != registration.keys() or not original["passed"]:
        raise ValueError("Use all fitting scripts from the qualified source mask")
    population, coverage = [], []
    for row in replay["rows"]:
        native_id = key(row, "stock")
        case = registration[row["id"]]
        frame = frame_map[row["anchor"]]
        exact = row["arms"]["stock"]["sha256"]
        path = args.anchors / "mels" / frame["mel"]
        if (exact != frame["waveform_sha256"] or exact != ctc[native_id]["hash"] or exact != whisper[native_id]["input_sha256"]
                or row["actor"] != case["actor"] or row["script_sha256"] != case["script_sha256"]
                or digest(path) != frame["mel_sha256"]):
            raise ValueError("Consensus timing requires the original neutral waveform and matching fitting metadata")
        mel = np.load(path, allow_pickle=False).astype(np.float64)
        truth, matched = consensus_labels(row["text"], ctc[native_id], whisper[native_id], mel.shape[-1])
        legacy_truth = labels(words(row["text"]), ctc[native_id], mel.shape[-1])
        population.append({**case, "mel": mel, "data": features(mel, original["variant"]), "labels": truth,
                           "legacy_labels": legacy_truth})
        coverage.append({"id": row["id"], "actor": row["actor"], "recognized": matched,
                         "expected": len(words(row["text"])), "speech_frames": int(np.count_nonzero(truth == 1)),
                         "protected_frames": int(np.count_nonzero(truth == 0))})
    trials = {}
    for actor in sorted({row["actor"] for row in population}):
        held = [row for row in population if row["actor"] == actor]
        excluded = {row["script_sha256"] for row in held}
        fitting = [row for row in population if row["actor"] != actor and row["script_sha256"] not in excluded]
        legacy, candidate = candidate_profiles(fitting, original["variant"], args.require_agreement)
        trials[actor] = {"fitting_anchors": len(fitting), "held_anchors": len(held),
                         "original_labels": score(held, legacy), "consensus_labels": score(held, candidate)}
    old_worst = max(row["original_labels"]["protected_false_action_rate"] for row in trials.values())
    new_worst = max(row["consensus_labels"]["protected_false_action_rate"] for row in trials.values())
    passed = all(row["consensus_labels"]["passed"] for row in trials.values()) and new_worst < old_worst
    profile = candidate_profiles(population, original["variant"], args.require_agreement)[1] if passed else None
    calibration = {"legacy_worst_false_rate": old_worst, "consensus_worst_false_rate": new_worst,
                   "require_agreement": args.require_agreement}
    if profile is not None:
        calibration["mean_weight_difference"] = float(np.mean([np.mean(classify(row["mel"], profile) -
                                                                       classify(row["mel"], original["profile"])) for row in population]))
    write_json(args.out, {**original, "folds": {actor: row["consensus_labels"] for actor, row in trials.items()},
                          "training_anchors": len(population), "consensus_retention": trials, "consensus_calibration": calibration,
                          "parent_render_sha256": args.render_sha256, "recognizer_ctc_sha256": args.ctc_sha256,
                          "recognizer_whisper_sha256": args.whisper_sha256, "coverage": coverage, "passed": passed, "profile": profile})


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "mask", "anchors", "ctc", "whisper", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("render", "ctc", "whisper", "aligner", "asr"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--require-agreement", action="store_true",
                        help="Gate stretching on both independently trained reference masks")
    fit(parser.parse_args())


if __name__ == "__main__":
    main()
