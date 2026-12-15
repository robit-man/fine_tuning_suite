"""Score a learned pitch change from its matched pronunciation-guarded capture."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from math import log
from pathlib import Path
from statistics import mean, median

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, write_json
from confirm_four_affect_strength import clock_transcripts
from score_affect_pitch_range import BASELINE, CANDIDATE, read_panel, track, word_range
from score_native_cadence_mask import MIN_CLONE_DELTA, MIN_ORDERED, MIN_TIMING_COVERAGE
from training_suite.evals.transcription import word_error_counts


def panel(args):
    plan, captures = read_panel(args.root, args.search_sha256, args.render_sha256)
    if plan.get("pitch_reference") != BASELINE:
        raise ValueError("The replay must start from the matched guarded captures")
    waveform = plan.get("pitch_render_mode") == "voiced-pcm"
    if waveform and digest(args.root / "render.json") != plan["waveform_replay_sha256"]:
        raise ValueError("The fixed-clock PCM replay has a different waveform receipt")
    for case in plan["cases"]:
        stock, zero = (captures[case[field]] for field in ("stock", "zero"))
        if zero["fixed_stock"] != stock["id"] or zero["waveform_sha256"] != stock["waveform_sha256"]:
            raise ValueError("Zero strength must reproduce the neutral original")
        for grade, trial in case["arms"][CANDIDATE].items():
            candidate, guard = captures[trial], captures[case["arms"][BASELINE][grade]]
            if (candidate["fixed_stock"] != guard["id"] or candidate["latent_sha256"] != guard["latent_sha256"]
                    or candidate["replay_samples"] != guard["replay_samples"]):
                raise ValueError("The candidate changed the matched guarded frames or sample count")
            if waveform and candidate.get("pcm_repeat_exact") is not True:
                raise ValueError("A PCM pitch edit must reproduce its exact original-length waveform")
    return plan, captures


def catalog(args):
    plan, captures = panel(args)
    identities = {case["stock"]: "stock" for case in plan["cases"]}
    for case in plan["cases"]:
        for arm, entries in case["arms"].items():
            for key in entries.values():
                if identities.setdefault(key, arm) != arm:
                    raise ValueError("A waveform identity cannot appear in competing arms")
    clips = []
    for key, arm in sorted(identities.items()):
        take = captures[key]
        path = f"render/{key}.wav"
        replay_exact = (take.get("pcm_repeat_exact") is True if arm == CANDIDATE and plan.get("pitch_render_mode") == "voiced-pcm"
                        else take["native_replay_exact"])
        if digest(args.root / path) != take["waveform_sha256"] or not replay_exact:
            raise ValueError("The scored audio must match its repeated native replay receipt")
        clips.append({"id": key, "arm": arm, "file": path, "text": take["tagged_text"], "language": take["language"],
                      "waveform_sha256": take["waveform_sha256"], "samples": take["replay_samples"],
                      "sample_rate_hz": 24000, "max_arrival_gap_ms": None})
    pins = {"search_sha256": args.search_sha256, "render_sha256": args.render_sha256}
    for name in ("whisper-catalog.json", "speaker-catalog.json"):
        write_json(args.root / name, {**pins, "cases": clips})
    write_json(args.root / "ctc-input.json", {**pins, "review": [
        {"parent": clip["id"], "annotation": clip["text"], "speaker": "phosphor-default", "review_stratum": "fitting-only",
         "playback": {"file": clip["file"], "sha256": clip["waveform_sha256"]}} for clip in clips]})


def score(args):
    plan, _ = panel(args)
    paths = {"ctc": "ctc-input.json", "whisper": "whisper-catalog.json", "speaker": "speaker-catalog.json"}
    pins = {name: digest(args.root / path) for name, path in paths.items()}
    catalogs = {name: read_pinned(args.root / path, pins[name]) for name, path in paths.items()}
    if any(item["search_sha256"] != args.search_sha256 or item["render_sha256"] != args.render_sha256 for item in catalogs.values()):
        raise ValueError("The scoring catalogs refer to a different replay")
    ctc, whisper, speaker = (read_pinned(getattr(args, name), getattr(args, name + "_sha256")) for name in paths)
    if (ctc["input_sha256"] != pins["ctc"] or ctc["aligner_sha256"] != args.aligner_sha256 or ctc["device"] != "cpu"
            or whisper["catalog_sha256"] != pins["whisper"] or whisper["asr_model_sha256"] != args.asr_sha256
            or whisper["temperature_fallback"] or whisper["device"] != "cpu" or speaker["catalog_sha256"] != pins["speaker"]
            or speaker["speaker_model_sha256"] != args.speaker_model_sha256 or speaker["voice_sha256"] != plan["voice_sha256"]):
        raise ValueError("Use the frozen word clocks and pinned voice enrollment")
    clips = {row["id"]: row for row in catalogs["whisper"]["cases"]}
    counts = {name: {key: word_error_counts(clips[key]["text"], value) for key, value in clock_transcripts(clock, clips, name).items()}
              for name, clock in (("ctc", ctc), ("whisper", whisper))}
    voices = {row["id"]: row for row in speaker["rows"]}
    if (voices.keys() != clips.keys() or len(voices) != len(speaker["rows"])
            or any(row["waveform_sha256"] != clips[key]["waveform_sha256"] for key, row in voices.items())):
        raise ValueError("The speaker receipt must cover the same pinned waveforms")
    anchors, observations = ({row[key]: row for row in receipt["rows"]} for receipt, key in ((ctc, "parent"), (whisper, "id")))
    required = sorted(key for key, clip in clips.items() if clip["arm"] != "stock")
    spans = {key: supported_words(clips[key]["text"], anchors[key], observations[key]) for key in required}
    tracks = {}
    with ProcessPoolExecutor(max_workers=3) as workers:
        for number, (key, pitch, voiced) in enumerate(workers.map(track, ((args.root, clips[key]) for key in required)), 1):
            tracks[key] = pitch, voiced
            print(f"Affect pitch replay tracks {number}/{len(required)} {key}", flush=True)

    strengths = list(map(str, plan["strengths"]))
    by_style = {}
    for style, target in plan["pitch_targets"].items():
        cases = [row for row in plan["cases"] if row["style"] == style]
        lexical, identity, shifts = {}, {}, []
        for grade in strengths:
            groups = {"stock": [row["stock"] for row in cases], **{
                arm: [row["arms"][arm][grade] for row in cases] for arm in (BASELINE, CANDIDATE)}}
            lexical[grade] = {clock: {arm: {"edits": sum(items[key][0] for key in keys), "words": sum(items[key][1] for key in keys)}
                                      for arm, keys in groups.items()} for clock, items in counts.items()}
            identity[grade] = {arm: median(voices[candidate]["enrollment_cosine"] - voices[anchor]["enrollment_cosine"]
                                           for candidate, anchor in zip(groups[CANDIDATE], groups[arm], strict=True))
                               for arm in ("stock", BASELINE)}
        for case in cases:
            pairs = [(case["arms"][BASELINE][grade], case["arms"][CANDIDATE][grade]) for grade in strengths]
            common = sorted(set.intersection(*(set(spans[key]) for pair in pairs for key in pair)))
            if len(common) < 2:
                continue
            measured = [[word_range(tracks[key], [spans[key][index] for index in common]) for key in pair] for pair in pairs]
            if all(None not in pair for pair in measured):
                shifts.append({"id": case["id"], "common_words": len(common),
                               "grade_log_ratios": [0., *(log(changed / guard) for guard, changed in measured)]})
        steps = sum((after - before) * target > 0 for row in shifts
                    for before, after in zip(row["grade_log_ratios"], row["grade_log_ratios"][1:]))
        unit = strengths.index("100") + 1
        error = mean(abs(row["grade_log_ratios"][unit] - target) for row in shifts) if shifts else None
        word_pass = all(len({row["words"] for row in items.values()}) == 1
                        and items[CANDIDATE]["edits"] <= min(items[BASELINE]["edits"], items["stock"]["edits"])
                        for grade in lexical.values() for items in grade.values())
        gates = {"pitch_coverage": len(shifts) >= len(cases) * MIN_TIMING_COVERAGE,
                 "pitch_order": steps >= len(cases) * len(strengths) * MIN_ORDERED,
                 "unit_pitch_error": error is not None and error < abs(target), "word_retention": word_pass,
                 "clone": min(value for grade in identity.values() for value in grade.values()) >= MIN_CLONE_DELTA}
        by_style[style] = {"cases": len(cases), "pitch_cases": len(shifts), "ordered_steps": steps,
                           "planned_steps": len(cases) * len(strengths), "unit_pitch_log_range_mae": error,
                           "target_log_range": target, "median_clone_delta": identity, "word_clocks": lexical,
                           "rows": shifts, "gates": gates, "passed": all(gates.values())}
    scope = ("Fitting pitch range on original guarded Talker waveforms" if plan.get("pitch_render_mode") == "voiced-pcm"
             else "Fitting pitch range on matched guarded Talker frames")
    write_json(args.root / "pitch-range-decision.json", {"scope": scope,
               "search_sha256": args.search_sha256, "render_sha256": args.render_sha256,
               "by_style": by_style, "passed": all(row["passed"] for row in by_style.values())})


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
