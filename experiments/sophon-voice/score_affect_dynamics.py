"""Measure emitted affect dynamics, word retention and clone identity."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, median

import numpy as np

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, write_json
from confirm_four_affect_strength import clock_transcripts
from fit_affect_dynamics_context import predict
from fit_human_affect_dynamics import level_track, word_levels
from replay_affect_dynamics import AXIS, CANDIDATE, read_pcm
from score_native_cadence_mask import MIN_CLONE_DELTA, MIN_ORDERED, MIN_TIMING_COVERAGE
from search_native_effort import BASELINE
from training_suite.evals.transcription import word_error_counts


def panel(args):
    plan = read_pinned(args.root / "search.json", args.search_sha256)
    render = read_pinned(args.root / "render/summary.json", args.render_sha256)
    rows = {row["id"]: row for row in render["rows"]}
    if (not plan["dynamics_profiles"] or plan["optimizer_validation_audio_opened"] is not False
            or rows.keys() != plan["trials"].keys() or len(rows) != len(render["rows"])
            or len(rows) != render["planned"] or len(rows) != render["replay_exact"]):
        raise ValueError("The fitted dynamics comparison must account for the complete native waveform panel")
    return plan, rows


def catalog(args):
    plan, takes = panel(args)
    identities = {}
    for case in plan["cases"]:
        stock, zero = (takes[case[name]] for name in ("stock", "zero"))
        if stock["waveform_sha256"] != zero["waveform_sha256"]:
            raise ValueError("Zero dynamics changed original PCM")
        identities[case["stock"]] = "stock"
        for arm in (BASELINE, CANDIDATE):
            for key in case["arms"][arm].values():
                if identities.setdefault(key, arm) != arm:
                    raise ValueError("An archived waveform identity cannot belong to two dynamics arms")
                if arm == CANDIDATE and takes[key]["replay_samples"] != stock["replay_samples"]:
                    raise ValueError("Dynamics changed the native duration")
    clips = []
    for ident in sorted(identities):
        waveform = takes[ident]
        relative = f"render/{ident}.wav"
        if digest(args.root / relative) != waveform["waveform_sha256"] or not waveform["native_replay_exact"]:
            raise ValueError("A fitting waveform differs from the exact replay receipt")
        clips.append({"id": ident, "file": relative, "text": waveform["tagged_text"], "language": waveform["language"],
                      "waveform_sha256": waveform["waveform_sha256"], "samples": waveform["replay_samples"],
                      "sample_rate_hz": 24000, "max_arrival_gap_ms": None})
    scope = {"search_sha256": args.search_sha256, "render_sha256": args.render_sha256}
    write_json(args.root / "ctc-input.json", {**scope, "review": [
        {"parent": row["id"], "annotation": row["text"], "speaker": "phosphor-default", "review_stratum": "fitting-only",
         "playback": {"file": row["file"], "sha256": row["waveform_sha256"]}} for row in clips]})
    write_json(args.root / "whisper-catalog.json", {**scope, "cases": clips})
    write_json(args.root / "speaker-catalog.json", {**scope, "cases": [
        {**row, "arm": identities[row["id"]]} for row in clips]})


def score(args):
    plan, takes = panel(args)
    files = {name: args.root / file for name, file in (("ctc", "ctc-input.json"), ("whisper", "whisper-catalog.json"),
                                                       ("speaker", "speaker-catalog.json"))}
    pins = {name: digest(path) for name, path in files.items()}
    catalogs = {name: read_pinned(path, pins[name]) for name, path in files.items()}
    if any(item["render_sha256"] != args.render_sha256 or item["search_sha256"] != args.search_sha256 for item in catalogs.values()):
        raise ValueError("The scoring catalogs refer to another dynamics comparison")
    ctc, whisper, speaker = (read_pinned(getattr(args, name), getattr(args, name + "_sha256")) for name in files)
    if (ctc["input_sha256"] != pins["ctc"] or ctc["aligner_sha256"] != args.aligner_sha256 or ctc["device"] != "cpu"
            or whisper["catalog_sha256"] != pins["whisper"] or whisper["asr_model_sha256"] != args.asr_sha256
            or whisper["temperature_fallback"] or whisper["device"] != "cpu" or speaker["catalog_sha256"] != pins["speaker"]
            or speaker["speaker_model_sha256"] != args.speaker_model_sha256 or speaker["voice_sha256"] != plan["voice_sha256"]):
        raise ValueError("Use the original pinned speaker model and both frozen word clocks")
    clips = {row["id"]: row for row in catalogs["whisper"]["cases"]}
    clocks = {name: {key: word_error_counts(clips[key]["text"], value) for key, value in clock_transcripts(data, clips, name).items()}
              for name, data in (("ctc", ctc), ("whisper", whisper))}
    by_ctc = {row["parent"]: row for row in ctc["rows"]}
    by_whisper = {row["id"]: row for row in whisper["rows"]}
    voices = {row["id"]: row for row in speaker["rows"]}
    if (voices.keys() != clips.keys() or len(voices) != len(speaker["rows"])
            or any(row["waveform_sha256"] != clips[ident]["waveform_sha256"] for ident, row in voices.items())):
        raise ValueError("The identity receipt needs the same complete verified PCM inventory")
    measures = {}
    strengths = [str(grade) for grade in plan["strengths"]]
    by_style = {}
    for style in plan["styles"]:
        comparisons = [row for row in plan["cases"] if row["style"] == style]
        measured_dynamics = []
        for case in comparisons:
            ids = [case["stock"], *(case["arms"][CANDIDATE][grade] for grade in strengths)]
            for ident in ids:
                if ident not in measures:
                    clip = clips[ident]
                    path = args.root / clip["file"]
                    if digest(path) != clip["waveform_sha256"]:
                        raise ValueError("The Level and ASR waveforms must have the same digest")
                    intervals = supported_words(clip["text"], by_ctc[ident], by_whisper[ident])
                    measures[ident] = word_levels(*level_track(read_pcm(path).astype(np.float64) / 32768.), intervals)
            common = sorted(set.intersection(*(set(measures[key]) for key in ids)))
            ranges = [median(measures[key][index][1] for index in common) for key in ids] if common else []
            if len(common) >= 2 and min(ranges) >= .5:
                target = float(predict([{"neutral_level_ranges_db": {AXIS: ranges[0]}}], AXIS, plan["dynamics_profiles"][style])[0])
                changes = np.log(np.asarray(ranges) / ranges[0]).tolist()
                ordered = sum((right - left) * target > 0. for left, right in zip(changes, changes[1:]))
                measured_dynamics.append({"id": case["id"], "common_words": len(common), "changes": changes,
                                          "target": target, "ordered": ordered})
        lexical, identity = {}, {}
        for grade in strengths:
            grouped = {"stock": [row["stock"] for row in comparisons], **{
                arm: [row["arms"][arm][grade] for row in comparisons] for arm in (BASELINE, CANDIDATE)}}
            lexical[grade] = {clock: {arm: {"edits": sum(scores[key][0] for key in ids), "words": sum(scores[key][1] for key in ids)}
                                      for arm, ids in grouped.items()} for clock, scores in clocks.items()}
            identity[grade] = median(voices[trial]["enrollment_cosine"] - voices[stock]["enrollment_cosine"]
                                     for trial, stock in zip(grouped[CANDIDATE], grouped["stock"], strict=True))
        unit = strengths.index("100") + 1
        error = mean(abs(row["changes"][unit] - row["target"]) for row in measured_dynamics) if measured_dynamics else None
        baseline_error = mean(abs(row["target"]) for row in measured_dynamics) if measured_dynamics else None
        steps = sum(row["ordered"] for row in measured_dynamics)
        planned = len(comparisons) * len(strengths)
        word_pass = all(len({row["words"] for row in items.values()}) == 1
                        and items[CANDIDATE]["edits"] <= min(items[BASELINE]["edits"], items["stock"]["edits"])
                        for grade in lexical.values() for items in grade.values())
        gates = {"dynamics_coverage": len(measured_dynamics) >= len(comparisons) * MIN_TIMING_COVERAGE,
                 "dynamics_order": steps >= planned * MIN_ORDERED,
                 "dynamics_unit_error": error is not None and error < baseline_error, "word_retention": word_pass,
                 "clone": min(identity.values()) >= MIN_CLONE_DELTA}
        by_style[style] = {"cases": len(comparisons), "cases_with_dynamics": len(measured_dynamics), "ordered_steps": steps,
                           "planned_steps": planned, "unit_dynamics_mae": error, "unchanged_dynamics_mae": baseline_error,
                           "median_clone_delta": identity, "word_clocks": lexical, "gates": gates,
                           "passed": all(gates.values()), "rows": measured_dynamics}
        print(f"Affect dynamics waveform scores {len(by_style)}/{len(plan['styles'])} {style}", flush=True)
    write_json(args.root / "dynamics-decision.json", {"scope": "Fitting check of level dynamics on exact original Talker PCM",
              "search_sha256": args.search_sha256, "render_sha256": args.render_sha256,
              "limited_samples": sum(row.get("limited_samples", 0) for row in takes.values()), "by_style": by_style,
              "passed": all(row["passed"] for row in by_style.values())})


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
