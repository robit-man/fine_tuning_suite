"""Compare duration resizing with recognizer-anchored native Talker frame targets."""

import argparse
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_talker_codec_alignment import emitted_codes, read_feature_index


MIN_ANCHORS = 5
MIN_COVERAGE = .6
MIN_POSTERIOR = .6
SECONDS_PER_CODE = .04


def stage(args):
    pairs = read_pinned(args.pairs, args.pairs_sha256)
    capture = read_pinned(args.capture, args.capture_sha256)
    frontend = read_pinned(args.frontend / "contract.json", args.frontend_sha256)
    corpus_path = Path(frontend["source"])
    corpus_sha256 = frontend["admission"]["manifest_sha256"]
    corpus = read_pinned(corpus_path, corpus_sha256)
    if corpus["lane"] != "deployable" or frontend["seconds_per_code"] != SECONDS_PER_CODE:
        raise ValueError("the comparison needs the released human-code timing and original admitted audio")
    training = read_feature_index(args.frontend, "train")
    validation = read_feature_index(args.frontend, "dev")
    held_speakers = {row["speaker_id"] for row in validation.values()}
    source = {row["id"]: row for row in corpus["samples"]}
    stock = {row["id"]: row for row in capture["rows"]}
    if len(pairs) != capture["completed"] or capture["completed"] != capture["replay_exact"]:
        raise ValueError("paired timing requires a complete exact native replay")
    args.out.mkdir(mode=0o700)
    (args.out / "audio").mkdir()
    rows = []
    for pair in pairs:
        case_id, speaker = (pair[key] for key in ("id", "speaker"))
        human_id = pair["human_recording"]
        human, feature, native = source[human_id], training[human_id], stock[case_id]
        if (not case_id.replace("-", "").isalnum() or speaker in held_speakers or human["split"] != "train"
                or speaker != human["speaker_id"] or speaker != feature["speaker_id"]
                or feature["wav_sha256"] != human["audio"]["sha256"]
                or pair["human_features_sha256"] != feature["feature_sha256"]
                or pair["native_latent_sha256"] != native["latent_sha256"]
                or words(human["text_verbatim"]) != words(native["tagged_text"])):
            raise ValueError(f"identity, held-out status, or paired words changed for {case_id}")
        human_audio = (corpus_path.parent / human["audio"]["path"]).resolve(strict=True)
        if not human_audio.is_relative_to(corpus_path.parent.resolve()):
            raise ValueError("human recording is outside its admitted corpus")
        sides = {"human": (human_audio, human["audio"]["sha256"]),
                 "native": (args.capture.parent / f"{case_id}.wav", native["waveform_sha256"])}
        for label, (path, expected) in sides.items():
            if digest(path) != expected:
                raise ValueError(f"changed audio in {label} {case_id}")
            relative = f"audio/{case_id}-{label}.wav"
            (args.out / relative).symlink_to(path.resolve(strict=True))
            rows.append({"parent": case_id, "speaker": speaker, "review_stratum": label,
                         "annotation": human["text_verbatim"], "playback": {"file": relative, "sha256": expected}})
    if len({(row["parent"], row["review_stratum"]) for row in rows}) != len(rows):
        raise ValueError("duplicate recording in the timing panel")
    write_json(args.out / "manifest.json", {
        "scope": "Training-only native and licensed human readings of the same texts",
        "pairs_sha256": args.pairs_sha256, "capture_sha256": args.capture_sha256,
        "corpus_sha256": corpus_sha256, "review": rows,
    })


def anchors_on_reference(reference, observation):
    spans = observation["word_spans"]
    decoded = [span["word"] for span in spans]
    matcher = SequenceMatcher(None, reference, decoded, autojunk=False)
    return {a + delta: spans[b + delta] for a, b, size in matcher.get_matching_blocks() for delta in range(size)
            if spans[b + delta]["posterior_mean"] >= MIN_POSTERIOR}


def compare_clock(reference, human, native, pair):
    human_words = anchors_on_reference(reference, human)
    native_words = anchors_on_reference(reference, native)
    human_end = min(human["seconds"], pair["target_codes"] * SECONDS_PER_CODE)
    native_end = native["seconds"]
    anchors = [(human_words[index]["start_s"], native_words[index]["start_s"], index)
               for index in sorted(human_words.keys() & native_words.keys())
               if 0 < human_words[index]["start_s"] < human_end and 0 < native_words[index]["start_s"] < native_end]
    if len(anchors) < MIN_ANCHORS or len(anchors) / len(reference) < MIN_COVERAGE:
        return {"status": "insufficient_matched_words", "reliable_words": len(anchors), "reference_words": len(reference)}
    human_clock, native_clock, _ = np.asarray(anchors).T
    x = np.r_[0., human_clock, human_end]
    y = np.r_[0., native_clock, native_end]
    if np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
        return {"status": "non_monotone_clock", "reliable_words": len(anchors), "reference_words": len(reference)}
    # Measure unseen clock points before building the final schedule from all anchors.
    control_errors = []
    acoustic_errors = []
    for parity in (0, 1):
        kept = np.arange(len(anchors)) % 2 == parity
        measured, expected = human_clock[~kept], native_clock[~kept]
        fit_x = np.r_[0., human_clock[kept], human_end]
        fit_y = np.r_[0., native_clock[kept], native_end]
        control_errors.extend(abs(measured / human_end * native_end - expected).tolist())
        acoustic_errors.extend(abs(np.interp(measured, fit_x, fit_y) - expected).tolist())
    native_grid = np.array([emitted_codes(index) * SECONDS_PER_CODE for index in range(pair["native_frames"])])
    target_clock = [emitted_codes(index) * SECONDS_PER_CODE for index in range(pair["target_frames"])]
    native_frame_map = np.interp(np.interp(target_clock, x, y), native_grid, np.arange(len(native_grid)))
    indices = np.floor(native_frame_map + .5).astype(int)
    cursors = [pair["text_alignment"]["pre_step_cursors"][index] for index in indices]
    return {"status": "screened", "reliable_words": len(anchors), "reference_words": len(reference),
            "anchors": anchors, "duration_linear_errors_s": control_errors, "word_anchored_errors_s": acoustic_errors,
            "native_frame_map": native_frame_map.tolist(), "word_aligned_cursors": cursors,
            "changed_cursor_count": sum(a != b for a, b in zip(cursors, pair["text_alignment"]["duration_aligned_cursors"],
                                                             strict=True))}


def compare(args):
    pairs = read_pinned(args.pairs, args.pairs_sha256)
    manifest = read_pinned(args.manifest, args.manifest_sha256)
    evidence = read_pinned(args.timing, args.timing_sha256)
    if evidence["input_sha256"] != args.manifest_sha256 or manifest["pairs_sha256"] != args.pairs_sha256:
        raise ValueError("acoustic timing or paired target provenance changed")
    rows = {(row["parent"], row["label"]): row for row in evidence["rows"]}
    corpus = {(row["parent"], row["review_stratum"]): row for row in manifest["review"]}
    if set(rows) != set(corpus) or len(rows) != len(evidence["rows"]) or len(corpus) != 2 * len(pairs):
        raise ValueError("timing must cover the entire frozen panel")
    result = []
    for pair in pairs:
        key_h, key_n = ((pair["id"], side) for side in ("human", "native"))
        human, native = rows[key_h], rows[key_n]
        if any(rows[key]["hash"] != corpus[key]["playback"]["sha256"] for key in (key_h, key_n)):
            raise ValueError("timing audio hash differs from the registered pair")
        comparison = compare_clock(words(corpus[key_h]["annotation"]), human, native, pair)
        result.append({"id": pair["id"], "speaker": pair["speaker"], **comparison})
    admitted = [row for row in result if row["status"] == "screened"]
    errors = {name: [entry for row in admitted for entry in row[name]]
              for name in ("duration_linear_errors_s", "word_anchored_errors_s")}
    write_json(args.out, {"scope": "Held-out alternating word emissions within paired read-speech training utterances",
                          "pairs_sha256": args.pairs_sha256, "timing_sha256": args.timing_sha256,
                          "manifest_sha256": args.manifest_sha256, "screened": len(admitted), "total": len(result),
                          "median_error_ms": {name: float(np.median(errors[name]) * 1000) if errors[name] else None
                                              for name in errors}, "rows": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, handler, sources in (("stage", stage, ("capture", "frontend")),
                                   ("compare", compare, ("manifest", "timing"))):
        command = commands.add_parser(name)
        for source in ("pairs", *sources):
            command.add_argument(f"--{source}", type=Path, required=True)
            command.add_argument(f"--{source}-sha256", required=True)
        command.add_argument("--out", required=True, type=Path)
        command.set_defaults(run=handler)
    args = parser.parse_args()
    args.run(args)
