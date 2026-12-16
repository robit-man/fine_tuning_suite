"""Register and measure original same-reader faster and slower speech."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from math import log
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import soundfile

from admit_whisper_word_pairs import MIN_COVERAGE, MIN_WORDS
from audit_opening_breath import digest, read_pinned, words, write_json
from compare_native_expression import verified_word_clocks, word_catalog
from training_suite.training.sophon_voice.data import transcript_digest


PACE = ("regular", "slow", "fast")


def select_scripts(transcripts, excluded):
    by_family = defaultdict(list)
    seen = set()
    for name, text in sorted(transcripts.items()):
        if not name.endswith("_regular") or not name.startswith(("rainbow_", "sentences_")):
            continue
        key = name.removesuffix("_regular")
        variants = {pace: f"{key}_{pace}" for pace in PACE}
        if any(variant not in transcripts for variant in variants.values()):
            continue
        if any(transcript_digest(transcripts[variant]) != transcript_digest(text) for variant in variants.values()):
            raise ValueError(f"Published pace takes disagree on the text for {key}")
        fingerprint = transcript_digest(text)
        if fingerprint in excluded or fingerprint in seen:
            continue
        seen.add(fingerprint)
        family = key.split("_", 1)[0]
        by_family[family].append({"script": key, "text": text, "text_sha256": fingerprint, "takes": variants})
    if set(by_family) != {"rainbow", "sentences"} or any(len(group) < 2 for group in by_family.values()):
        raise ValueError("Need disjoint fitting and reserved scripts from each original text family")
    splits = {"fit": [], "held": []}
    for group in by_family.values():
        order = sorted(group, key=lambda item: sha256(f"ears-signed-pace-v1:{item['text_sha256']}".encode()).digest())
        held_count = max(1, len(order) // 4)
        splits["held"].extend(order[:held_count])
        splits["fit"].extend(order[held_count:])
    return splits


def stage_split(root, cases, readers, archives):
    (root / "audio").mkdir(parents=True, mode=0o700)
    groups, ctc, whisper = [], [], []
    for reader in readers:
        archive, pin = archives[reader]
        if digest(archive) != pin:
            raise ValueError(f"Original speaker archive changed for {reader}")
        with ZipFile(archive) as original:
            for case in cases:
                group = {"reader": reader, **case, "takes": {}}
                for pace, name in case["takes"].items():
                    member = f"{reader}/{name}.wav"
                    identifier = f"{reader}-{name}"
                    relative = f"audio/{identifier}.wav"
                    raw = original.read(member)
                    info = soundfile.info(BytesIO(raw))
                    if (info.format not in {"WAV", "WAVEX"} or info.channels != 1 or info.samplerate != 48000
                            or not 0 < info.duration < 60):
                        raise ValueError(f"Unexpected original WAV format for {member}")
                    with (root / relative).open("xb") as stream:
                        stream.write(raw)
                    fingerprint = sha256(raw).hexdigest()
                    group["takes"][pace] = {"id": identifier, "sha256": fingerprint, "source_member": member}
                    ctc.append({"parent": identifier, "speaker": reader, "annotation": case["text"],
                                "review_stratum": pace, "playback": {"file": relative, "sha256": fingerprint}})
                    whisper.append({"id": identifier, "text": case["text"], "file": relative, "samples": info.frames,
                                    "waveform_sha256": fingerprint, "sample_rate_hz": info.samplerate,
                                    "language": "en", "max_arrival_gap_ms": None})
                groups.append(group)
    write_json(root / "ctc-input.json", {"review": ctc})
    write_json(root / "whisper-input.json", {"cases": whisper})
    return {"groups": groups, "ctc_input_sha256": digest(root / "ctc-input.json"),
            "whisper_input_sha256": digest(root / "whisper-input.json")}


def stage(args):
    transcripts = read_pinned(args.transcripts, args.transcripts_sha256)
    parent = read_pinned(args.previous_pace, args.previous_pace_sha256)
    native = read_pinned(args.native, args.native_sha256)
    provider = read_pinned(args.provider, native["held_provider_panel_sha256"])
    reader_splits = {split: parent["groups"][split]["readers"] for split in ("fit", "held")}
    readers = reader_splits["fit"] + reader_splits["held"]
    archives = {reader: (Path(path), pin) for reader, path, pin in args.archive}
    if len(set(readers)) != len(readers) or set(archives) != set(readers) or len(args.archive) != len(readers):
        raise ValueError("Use exactly the previously reserved disjoint speaker cohorts")
    excluded = {row["text_sha256"] for row in native["rows"]}
    excluded.update(transcript_digest(row["text"]) for row in provider["cases"].values())
    excluded.update(row["script_sha256"] for row in parent["groups"]["held"]["scripts"])
    splits = select_scripts(transcripts, excluded)
    result = {split: stage_split(args.out / split, scripts, reader_splits[split], archives)
              for split, scripts in splits.items()}
    write_json(args.out / "registration.json", {
        "scope": "Original EARS English recordings with two signed directions relative to regular speech.",
        "transcripts_sha256": args.transcripts_sha256,
        "archives": {reader: {"path": str(path), "sha256": pin} for reader, (path, pin) in archives.items()},
        "protected": {"native_sha256": args.native_sha256, "prior_pace_sha256": args.previous_pace_sha256,
                      "provider_sha256": native["held_provider_panel_sha256"]},
        "splits": result,
    })


def log_duration_change(neutral, directed):
    result = {}
    for key in ("ctc", "whisper"):
        bounds = [span[key] for span in (neutral, directed)]
        if key == "ctc":
            bounds = [(span["start_s"], span["end_s"]) for span in bounds]
        before, after = (stop - start for start, stop in bounds)
        result[key] = log(after / before)
    return result


def paired_word_targets(observations, reference, pace):
    regular, directed = (observations[key] for key in ("regular", pace))
    if any(regular[0]) or any(directed[0]):
        common = regular[2] & directed[2]
    else:
        common = regular[1].keys() & directed[1].keys()
    targets = [{"index": index, "word": reference[index],
                "regular_window_s": [regular[1][index][bound] for bound in ("start_s", "end_s")],
                "log_duration_change": log_duration_change(regular[1][index], directed[1][index])}
               for index in sorted(common)]
    return {"word_targets": targets, "eligible_for_word_fit": len(targets) >= MIN_WORDS,
            "coverage": len(targets) / len(reference)}


def measure(args):
    plan = read_pinned(args.root / "registration.json", args.registration_sha256)["splits"][args.split]
    root = args.root / args.split
    for key in ("ctc", "whisper"):
        if digest(root / f"{key}-input.json") != plan[f"{key}_input_sha256"]:
            raise ValueError("The word clocks must use the unchanged original input catalogs")
    audio = word_catalog(root)
    if set(audio) != {take["id"] for group in plan["groups"] for take in group["takes"].values()}:
        raise ValueError("The word clocks must account for all original recordings")
    verified = verified_word_clocks(root, audio)
    results = []
    for group in plan["groups"]:
        text = group["text"]
        reference = words(text)
        observations = {}
        for pace, take in group["takes"].items():
            if audio[take["id"]]["waveform_sha256"] != take["sha256"] or audio[take["id"]]["text"] != text:
                raise ValueError("The signed pace comparison changed an original or its text")
            observations[pace] = verified[take["id"]]
        if any(any(edit) for edit, _, _ in observations.values()):
            common = set.intersection(*(nearby for _, _, nearby in observations.values()))
        else:
            common = set.intersection(*(set(spans) for _, spans, _ in observations.values()))
        targets = [{"index": index, "word": reference[index],
                    "regular_window_s": [observations["regular"][1][index][bound] for bound in ("start_s", "end_s")],
                    **{pace: log_duration_change(observations["regular"][1][index], observations[pace][1][index])
                       for pace in ("slow", "fast")}} for index in sorted(common)]
        coverage = len(targets) / len(reference)
        medians = {pace: {key: median(row[pace][key] for row in targets) for key in ("ctc", "whisper")}
                   for pace in ("slow", "fast")} if targets else {}
        if coverage < MIN_COVERAGE:
            decision = "insufficient_twin_clock_coverage"
        elif any(value <= 0 for value in medians["slow"].values()) or any(value >= 0 for value in medians["fast"].values()):
            decision = "directions_not_supported_by_both_clocks"
        else:
            decision = "measured_both_directions"
        results.append({**group, "reference_words": len(reference), "coverage": coverage,
                        "utterance_word_edits": {pace: val[0] for pace, val in observations.items()},
                        "median_log_duration_change": medians, "decision": decision, "targets": targets})
        if args.paired_directions:
            results[-1]["paired_directions"] = {pace: paired_word_targets(observations, reference, pace)
                                                for pace in ("slow", "fast")}
    write_json(args.out, {"scope": "Signed word duration changes measured in original human speech.", "split": args.split,
                          "registration_sha256": args.registration_sha256,
                          "word_clock_sha256": digest(root / "clock-evidence.sha256"),
                          "counts": Counter(row["decision"] for row in results), "rows": results})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    intake = commands.add_parser("stage")
    for name in ("transcripts", "previous-pace", "native", "provider", "out"):
        intake.add_argument(f"--{name}", required=True, type=Path)
    for name in ("transcripts", "previous-pace", "native"):
        intake.add_argument(f"--{name}-sha256", required=True)
    intake.add_argument("--archive", nargs=3, action="append", required=True, metavar=("READER", "PATH", "SHA256"))
    intake.set_defaults(handler=stage)
    score = commands.add_parser("measure")
    score.add_argument("--root", required=True, type=Path)
    score.add_argument("--registration-sha256", required=True)
    score.add_argument("--split", choices=("fit", "held"), required=True)
    score.add_argument("--out", required=True, type=Path)
    score.add_argument("--paired-directions", action="store_true")
    score.set_defaults(handler=measure)
    options = parser.parse_args()
    options.handler(options)
