"""Measure learned level changes on the matched pronunciation-guarded waveforms."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, median
import os

import numpy as np

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, write_json
from fit_affect_dynamics_context import predict
from fit_human_affect_dynamics import level_track, word_levels
from replay_affect_dynamics import AXIS, level_gain, read_pcm
from score_native_cadence_mask import MIN_ORDERED, MIN_TIMING_COVERAGE
from search_native_effort import BASELINE
from training_suite.training.sophon_voice.latent_targets import _wav


def levels(pcm, spans):
    return word_levels(*level_track(pcm.astype(np.float64) / 32768.), spans)


def compare(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("The fixed-clock waveform comparison requires an explicit CPU scope")
    plan = read_pinned(args.root / "search.json", args.search_sha256)
    if plan["optimizer_validation_audio_opened"] is not False:
        raise ValueError("Use the fitting panel without opening held recordings")
    render = read_pinned(args.root / "render/summary.json", args.render_sha256)
    takes = {item["id"]: item for item in render["rows"]}
    ctc = read_pinned(args.root / "ctc/summary.json", args.ctc_sha256)
    whisper = read_pinned(args.root / "whisper.json", args.whisper_sha256)
    if (ctc["input_sha256"] != digest(args.root / "ctc-input.json")
            or whisper["catalog_sha256"] != digest(args.root / "whisper-catalog.json")):
        raise ValueError("Both word clocks must come from the same waveform panel")
    ctc_rows = {item["parent"]: item for item in ctc["rows"]}
    whisper_rows = {item["id"]: item for item in whisper["rows"]}
    strengths = plan["strengths"]
    unit = strengths.index(100)
    args.out.mkdir(mode=0o700)
    output = args.out / "render"
    output.mkdir(mode=0o700)
    waveforms, results = {}, {}

    def read_original(ident):
        if ident not in waveforms:
            take = takes[ident]
            path = args.root / "render" / f"{ident}.wav"
            checksum = take["waveform_sha256"]
            if (digest(path) != checksum or not take["native_replay_exact"]
                    or ctc_rows[ident]["hash"] != checksum or whisper_rows[ident]["input_sha256"] != checksum):
                raise ValueError(f"Unverified original waveform {ident}")
            spans = supported_words(take["tagged_text"], ctc_rows[ident], whisper_rows[ident])
            pcm = read_pcm(path)
            waveforms[ident] = pcm, spans, levels(pcm, spans)
        return waveforms[ident]

    for style, profile in plan["dynamics_profiles"].items():
        cases = [case for case in plan["cases"] if case["style"] == style]
        rows = []
        for case in cases:
            _, _, neutral_levels = read_original(case["stock"])
            members = []
            for grade in strengths:
                guard = case["arms"][BASELINE][str(grade)]
                pcm, spans, before = read_original(guard)
                altered, limited = level_gain(pcm, profile, grade / 100.)
                repeated, repeated_limited = level_gain(pcm, profile, grade / 100.)
                if len(altered) != len(pcm) or not np.array_equal(altered, repeated) or limited != repeated_limited:
                    raise ValueError("The guard and dynamics replay must use the same fixed PCM clock")
                candidate = output / f"{case['id']}-{grade}.wav"
                _wav(candidate, altered.tobytes())
                members.append((before, levels(altered, spans), {
                    "grade": grade, "guard": guard, "file": str(candidate.relative_to(args.out)),
                    "waveform_sha256": digest(candidate), "samples": len(altered), "limited_samples": limited,
                }))
            common = sorted(set.intersection(set(neutral_levels), *(set(level) for pair in members for level in pair[:2])))
            row = {"id": case["id"], "words": len(common), "members": [pair[2] for pair in members]}
            if len(common) >= 2:
                neutral_range = median(neutral_levels[index][1] for index in common)
                measured = [[median(level[index][1] for index in common) for level in pair[:2]] for pair in members]
                if neutral_range >= .5 and min(value for pair in measured for value in pair) >= .5:
                    target = float(predict([{"neutral_level_ranges_db": {AXIS: neutral_range}}], AXIS, profile)[0])
                    changes = [float(np.log(edited / guard)) for guard, edited in measured]
                    row.update(target=target, changes=changes,
                               ordered=sum((after - before) * target > 0.
                                           for before, after in zip([0., *changes[:-1]], changes, strict=True)))
            rows.append(row)
        measured = [row for row in rows if "changes" in row]
        ordered = sum(row["ordered"] for row in measured)
        planned = len(cases) * len(strengths)
        error = mean(abs(row["changes"][unit] - row["target"]) for row in measured) if measured else None
        baseline = mean(abs(row["target"]) for row in measured) if measured else None
        gates = {"coverage": len(measured) >= len(cases) * MIN_TIMING_COVERAGE,
                 "order": ordered >= planned * MIN_ORDERED,
                 "unit_error": error is not None and error < baseline}
        results[style] = {"cases": len(cases), "measured": len(measured), "ordered": ordered, "planned": planned,
                          "unit_mae": error, "unchanged_mae": baseline, "gates": gates, "rows": rows}
        print(f"{style}: {len(measured)}/{len(cases)} measured, {ordered}/{planned} ordered", flush=True)
    write_json(args.out / "guarded-dynamics.json", {
        "scope": "Fixed original pronunciation-guarded word intervals before and after the level edit",
        "search_sha256": args.search_sha256, "render_sha256": args.render_sha256,
        "ctc_sha256": args.ctc_sha256, "whisper_sha256": args.whisper_sha256, "by_style": results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    for name in ("search", "render", "ctc", "whisper"):
        parser.add_argument(f"--{name}-sha256", required=True)
    compare(parser.parse_args())
