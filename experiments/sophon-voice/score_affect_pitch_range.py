"""Qualify the isolated pitch-range control on exact native fitting waveforms."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median

import numpy as np

from admit_whisper_word_pairs import supported_words
from audit_native_cadence_pitch import PITCH_HOP, RATE, measure
from audit_opening_breath import digest, read_pinned, write_json
from confirm_four_affect_strength import clock_transcripts
from score_native_cadence_mask import MIN_CLONE_DELTA, MIN_ORDERED, MIN_TIMING_COVERAGE
from search_native_effort import BASELINE
from training_suite.evals.transcription import word_error_counts


CANDIDATE = "fixed-frame"


def read_panel(root, search_pin, render_pin):
    plan = read_pinned(root / "search.json", search_pin)
    render = read_pinned(root / "render/summary.json", render_pin)
    by_id = {row["id"]: row for row in render["rows"]}
    if (not plan["pitch_targets"] or plan["optimizer_validation_audio_opened"] is not False
            or by_id.keys() != plan["trials"].keys() or len(by_id) != len(render["rows"])
            or len(by_id) != render["planned"] or len(by_id) != render["replay_exact"]):
        raise ValueError("Use the complete repeated pitch-range fitting waveform inventory")
    return plan, by_id


def catalog(args):
    plan, captures = read_panel(args.root, args.search_sha256, args.render_sha256)
    arms = {}
    for row in plan["cases"]:
        neutral, zero = (captures[row[name]] for name in ("stock", "zero"))
        if neutral["waveform_sha256"] != zero["waveform_sha256"]:
            raise ValueError("The pitch range replay changed zero-strength audio")
        arms[row["stock"]] = "stock"
        for arm in (BASELINE, CANDIDATE):
            for key in row["arms"][arm].values():
                if arms.setdefault(key, arm) != arm:
                    raise ValueError("One audio identity appears in conflicting pitch-range arms")
                if captures[key]["replay_samples"] != neutral["replay_samples"] and arm == CANDIDATE:
                    raise ValueError("Pitch range changed the native Talker sample clock")
    clips = []
    for key, arm in sorted(arms.items()):
        take = captures[key]
        relative = f"render/{key}.wav"
        if digest(args.root / relative) != take["waveform_sha256"] or not take["native_replay_exact"]:
            raise ValueError("The original fitting waveform changed after repeat replay")
        clips.append({"id": key, "arm": arm, "file": relative, "text": take["tagged_text"], "language": take["language"],
                      "waveform_sha256": take["waveform_sha256"], "samples": take["replay_samples"], "max_arrival_gap_ms": None})
    inputs = {"search_sha256": args.search_sha256, "render_sha256": args.render_sha256}
    for name in ("whisper-catalog.json", "speaker-catalog.json"):
        write_json(args.root / name, {**inputs, "cases": clips})
    write_json(args.root / "ctc-input.json", {**inputs, "review": [
        {"parent": row["id"], "annotation": row["text"], "speaker": "phosphor-default", "review_stratum": row["arm"],
         "playback": {"file": row["file"], "sha256": row["waveform_sha256"]}} for row in clips]})


def track(task):
    root, clip = task
    pitch, voiced = measure(root / clip["file"], {**clip, "sha256": clip["waveform_sha256"]})
    return clip["id"], 12. * np.log2(pitch), voiced


def word_range(trace, intervals):
    pitch, voiced = trace
    times = np.arange(len(pitch)) * PITCH_HOP / RATE
    selected = np.logical_or.reduce([(times >= span["start_s"]) & (times < span["end_s"]) for span in intervals])
    values = pitch[selected & voiced]
    if len(values) < 6:
        return None
    lower, upper = np.quantile(values, (.10, .90))
    return float(upper - lower) if upper - lower >= .5 else None


def score(args):
    plan, _ = read_panel(args.root, args.search_sha256, args.render_sha256)
    paths = {name: args.root / file for name, file in (("ctc", "ctc-input.json"), ("whisper", "whisper-catalog.json"),
                                                      ("speaker", "speaker-catalog.json"))}
    catalog_pins = {name: digest(path) for name, path in paths.items()}
    catalogs = {name: read_pinned(path, catalog_pins[name]) for name, path in paths.items()}
    if any(item["render_sha256"] != args.render_sha256 or item["search_sha256"] != args.search_sha256 for item in catalogs.values()):
        raise ValueError("The independent score catalogs differ from the original pitch replay")
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    whisper = read_pinned(args.whisper, args.whisper_sha256)
    speaker = read_pinned(args.speaker, args.speaker_sha256)
    if (ctc["input_sha256"] != catalog_pins["ctc"] or ctc["aligner_sha256"] != args.aligner_sha256 or ctc["device"] != "cpu"
            or whisper["catalog_sha256"] != catalog_pins["whisper"] or whisper["asr_model_sha256"] != args.asr_sha256
            or whisper["device"] != "cpu" or whisper["temperature_fallback"] or speaker["catalog_sha256"] != catalog_pins["speaker"]
            or speaker["speaker_model_sha256"] != args.speaker_model_sha256 or speaker["voice_sha256"] != plan["voice_sha256"]):
        raise ValueError("Use the original pinned speaker model and both frozen word clocks")
    clips = {row["id"]: row for row in catalogs["whisper"]["cases"]}
    texts = {name: clock_transcripts(clock, clips, name) for name, clock in (("ctc", ctc), ("whisper", whisper))}
    recognized = {name: {ident: word_error_counts(clips[ident]["text"], text) for ident, text in items.items()}
                  for name, items in texts.items()}
    anchors = {row["parent"]: row for row in ctc["rows"]}
    observations = {row["id"]: row for row in whisper["rows"]}
    voices = {row["id"]: row for row in speaker["rows"]}
    if (voices.keys() != clips.keys() or len(voices) != len(speaker["rows"])
            or any(row["waveform_sha256"] != clips[key]["waveform_sha256"] for key, row in voices.items())):
        raise ValueError("The identity scorer must cover the same original PCM once per track")

    required = {row["stock"] for row in plan["cases"]}
    required.update(key for row in plan["cases"] for key in row["arms"][CANDIDATE].values())
    tracks = {}
    tasks = ((args.root, clips[key]) for key in sorted(required))
    with ProcessPoolExecutor(max_workers=3) as workers:
        for completed, (key, pitch, voiced) in enumerate(workers.map(track, tasks), 1):
            tracks[key] = pitch, voiced
            print(f"Affect pitch replay tracks {completed}/{len(required)} {key}", flush=True)
    all_spans = {key: supported_words(clips[key]["text"], anchors[key], observations[key]) for key in required}
    strengths = [str(grade) for grade in plan["strengths"]]
    by_style = {}
    for style in plan["styles"]:
        pairs = [row for row in plan["cases"] if row["style"] == style]
        target = plan["pitch_targets"][style]
        shifts, lexical, identity = [], {}, {}
        for grade in strengths:
            changed = [row["arms"][CANDIDATE][grade] for row in pairs]
            grouped = {"stock": [row["stock"] for row in pairs], BASELINE: [row["arms"][BASELINE][grade] for row in pairs],
                       CANDIDATE: changed}
            lexical[grade] = {clock: {arm: {"edits": sum(items[key][0] for key in keys),
                                          "words": sum(items[key][1] for key in keys)} for arm, keys in grouped.items()}
                              for clock, items in recognized.items()}
            identity[grade] = median(voices[candidate]["enrollment_cosine"] - voices[stock]["enrollment_cosine"]
                                     for candidate, stock in zip(changed, grouped["stock"], strict=True))
        for row in pairs:
            ids = [row["stock"], *(row["arms"][CANDIDATE][grade] for grade in strengths)]
            common = sorted(set.intersection(*(set(all_spans[key]) for key in ids)))
            if len(common) < 2:
                continue
            spans = [word_range(tracks[key], [all_spans[key][index] for index in common]) for key in ids]
            if None not in spans:
                shifts.append([float(np.log(value / spans[0])) for value in spans])
        steps = sum((after - before) * target > 0 for shifts_row in shifts for before, after in zip(shifts_row, shifts_row[1:]))
        unit_error = mean(abs(row[strengths.index("100") + 1] - target) for row in shifts) if shifts else None
        word_pass = all(len({row["words"] for row in items.values()}) == 1
                        and items[CANDIDATE]["edits"] <= min(items[BASELINE]["edits"], items["stock"]["edits"])
                        for grade in lexical.values() for items in grade.values())
        gates = {"pitch_coverage": len(shifts) >= len(pairs) * MIN_TIMING_COVERAGE,
                 "pitch_order": steps >= len(pairs) * len(strengths) * MIN_ORDERED,
                 "unit_pitch_error": unit_error is not None and unit_error < abs(target),
                 "word_retention": word_pass, "clone": min(identity.values()) >= MIN_CLONE_DELTA}
        by_style[style] = {"cases": len(pairs), "pitch_cases": len(shifts), "ordered_steps": steps,
                           "planned_steps": len(pairs) * len(strengths), "unit_pitch_log_range_mae": unit_error,
                           "target_log_range": target, "median_clone_delta": identity, "word_clocks": lexical,
                           "gates": gates, "passed": all(gates.values())}
    write_json(args.root / "pitch-range-decision.json", {"scope": "Isolated pitch-range fitting, original Talker waveform",
               "search_sha256": args.search_sha256, "render_sha256": args.render_sha256,
               "passed": all(style["passed"] for style in by_style.values()), "by_style": by_style})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    listing = commands.add_parser("catalog")
    scoring = commands.add_parser("score")
    listing.set_defaults(run=catalog)
    scoring.set_defaults(run=score)
    for command in (listing, scoring):
        command.add_argument("--root", type=Path, required=True)
        for name in ("search", "render"):
            command.add_argument(f"--{name}-sha256", required=True)
    for name in ("ctc", "whisper", "speaker"):
        scoring.add_argument(f"--{name}", type=Path, required=True)
    for name in ("ctc", "whisper", "speaker", "aligner", "asr", "speaker-model"):
        scoring.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    args.run(args)
