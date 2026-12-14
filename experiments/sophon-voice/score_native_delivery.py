"""Score words, clone identity and acoustic control on fixed native delivery renders."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import re

import numpy as np
import soundfile

from audit_opening_breath import digest, read_pinned, write_json
from score_shared_talker import WaveformScorer


SETTINGS = ("audit_sha256", "model", "upstream_commit", "seed", "voice_sha256", "decoder_steps",
            "sample_rate_hz", "waveform_seed", "capture_code_sha256")
ARMS = {"stock": ("stock",), "candidate": ("100", "0", "50", "150")}
LEVELS = ("0", "50", "100", "150")


def delivery_strength(registration, style, arm):
    schedule = registration.get("effective_percent_by_direction")
    effective = int(arm) if schedule is None else schedule[style][LEVELS.index(arm)]
    return effective / 100


def capture_rows(root, registration, phase, voice_sha256, fit_pin=None, condition_pin=None, *, arms=None):
    records, pins, setting_sets = {}, {}, []
    selected = ARMS[phase] if arms is None else tuple(arms)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(ARMS[phase]):
        raise ValueError("Specify distinct native capture strengths for the requested phase")
    for style, item in registration["by_style"].items():
        panel = read_pinned(root / item["panel"], item["sha256"])
        subset = read_pinned(root / item["level_panel"], item["level_sha256"])
        if subset != panel[:item["level_count"]] or len(panel) != item["count"]:
            raise ValueError(f"strength samples must keep the full panel's seed order: {style}")
        for arm in selected:
            full = arm in ("stock", "100")
            expected = panel if full else subset
            directory = root / phase / style / arm
            summary_path = directory / "summary.json"
            summary = json.loads(summary_path.read_bytes())
            source = json.loads((directory / "source.json").read_bytes())
            raw = summary["rows"]
            panel_sha = item["sha256"] if full else item["level_sha256"]
            if (summary["completed"] != len(expected) or summary["replay_exact"] != len(expected)
                    or [[row["id"], row["language"], row["tagged_text"]] for row in raw] != expected
                    or source["panel_sha256"] != panel_sha or source["seed"] != registration["seed"]
                    or source["voice_sha256"] != voice_sha256):
                raise ValueError(f"incomplete or mismatched native render: {style}/{arm}")
            if arm == "stock":
                if source["arm"] != "stock" or source["overlay_sha256"] is not None:
                    raise ValueError("a modified condition appeared in the original Talker arm")
            else:
                strength = delivery_strength(registration, style, arm)
                if (source["delivery_fit_sha256"] != fit_pin or source["overlay_sha256"] != condition_pin
                        or source["delivery_style"] != style or source["delivery_strength"] != strength
                        or source["arm"] != f"{style}-{round(strength * 100)}"):
                    raise ValueError(f"native render used a different fitted condition: {style}/{arm}")
            setting_sets.append({key: source[key] for key in SETTINGS})
            pins[f"{style}/{arm}"] = {"summary_sha256": digest(summary_path),
                                     "source_sha256": digest(directory / "source.json")}
            for row in raw:
                identifier = row["id"]
                records[(style, identifier, arm)] = {**row, "path": directory / f"{identifier}.wav"}
    if not setting_sets or any(item != setting_sets[0] for item in setting_sets[1:]):
        raise ValueError("the native setting or capture code changed between arms")
    return records, setting_sets[0], pins


def lexical(args):
    from training_suite.sophon_speech import MARKUP

    registration = read_pinned(args.registration, args.registration_sha256)
    condition_pin = None
    if args.phase == "candidate":
        fit = read_pinned(args.fit, args.fit_sha256)
        condition_pin = fit["best"]["condition_sha256"]
    items, settings, pins = capture_rows(args.registration.parent, registration, args.phase, args.voice_sha256,
                                         args.fit_sha256, condition_pin)
    scorer = WaveformScorer(args)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    rows = []
    cache = {}
    for index, ((style, case, arm), item) in enumerate(items.items(), 1):
        reference = MARKUP.sub("", item["tagged_text"])
        count = len(re.findall(r"\w+", reference.casefold()))
        key = (item["waveform_sha256"], reference, item["language"])
        if key not in cache:
            cache[key] = scorer.score(item["path"], key[0], reference, count, item["language"],
                                      item["audio_seconds"], timestamps=True)
        elif digest(item["path"]) != key[0]:
            raise ValueError(f"waveform changed after native replay: {item['path']}")
        rows.append({"style": style, "case": case, "arm": arm, "reference": reference, "reference_words": count,
                     **cache[key]})
        print(f"{index}/{len(items)} {style}/{case}/{arm}", flush=True)
    write_json(args.out / "summary.json", {
        "scope": "Independent Whisper word and CAM++ clone scores on exact native component waveforms",
        "registration_sha256": args.registration_sha256, "fit_sha256": args.fit_sha256,
        "condition_sha256": condition_pin, "phase": args.phase, "native_settings": settings, "captures": pins,
        "asr_sha256": args.asr_sha256, "speaker_model_sha256": args.speaker_model_sha256,
        "asr_device": args.asr_device, "asr_compute_type": scorer.compute_type, "rows": rows,
    })


def measure(item):
    from probe_perceived_strength import features

    waveform, expected = item
    if digest(waveform) != expected:
        raise ValueError(f"waveform digest changed: {waveform}")
    audio, rate = soundfile.read(waveform, dtype="float32")
    if rate != 24_000:
        raise ValueError(f"comparison needs native 24 kHz audio: {waveform}")
    shape, level = features(audio, rate)
    return np.r_[shape, level]


def paired_change(before, after, scale):
    before, after = np.asarray(before), np.asarray(after)
    keep = (scale > 0)
    # Zero log-pitch encodes missing pitch. Voiced fraction remains informative.
    if any(value[2] == 0 for value in (before, after)):
        keep[2:4] = False
    delta = np.zeros(len(before))
    delta[keep] = (after[keep] - before[keep]) / scale[keep]
    return delta, keep


def measure_contrast(style, case, truth, renders, measured, scale):
    actual = {arm: measured[renders[style, case, arm]["path"]] for arm in ("stock", *LEVELS)
              if (style, case, arm) in renders}
    reference, use = paired_change(*truth, scale)
    shifts = {}
    for name, vector in actual.items():
        change, available = paired_change(actual["stock"], vector, scale)
        shifts[name] = change
        use &= available
    ref = reference[use]
    length = float(ref @ ref)
    arms = {}
    for name, vector in actual.items():
        delta = shifts[name][use]
        arms[name] = {"target_fraction": float(delta @ ref / length) if length else None,
                      "distance_to_human": float(np.linalg.norm(delta - ref)),
                      "feature_delta": (vector - actual["stock"]).tolist()}
    ordered = [arms[arm]["target_fraction"] for arm in LEVELS if arm in arms]
    comparisons = [bool(before is not None and after is not None and after > before)
                   for before, after in zip(ordered, ordered[1:])] if len(ordered) == len(LEVELS) else []
    return arms, comparisons


def paired_summary(rows):
    counts = np.array([[row["word_delta"], row["word_total"]] for row in rows])
    groups = defaultdict(lambda: np.zeros(2))
    for row, pair in zip(rows, counts, strict=True):
        groups[row["script"]] += pair
    sample = np.array(list(groups.values()))
    rng = np.random.default_rng(20261211)
    totals = sample[rng.integers(0, len(sample), size=(4000, len(sample)))].sum(axis=1)
    ordered = [result for row in rows for result in row["adjacent_levels"]]
    levels = {}
    graded = [row for row in rows if row["adjacent_levels"]]
    for arm in ("stock", *LEVELS):
        measures = [row["acoustics"][arm] for row in graded]
        projections = [row["target_fraction"] for row in measures if row["target_fraction"] is not None]
        levels[arm] = {"cases": len(graded), "projected_cases": len(projections),
                       "median_target_fraction": float(np.median(projections)) if projections else None,
                       "median_distance_to_human": (float(np.median([row["distance_to_human"] for row in measures]))
                                                    if measures else None),
                       "word_edits": sum(row["lexical"][arm]["word_edits"] for row in graded),
                       "reference_words": sum(row["word_total"] for row in graded)}
    return {
        "cases": len(rows), "script_clusters": len(sample), "reference_words": int(counts[:, 1].sum()),
        "stock_word_edits": sum(row["lexical"]["stock"]["word_edits"] for row in rows),
        "candidate_word_edits": sum(row["lexical"]["100"]["word_edits"] for row in rows),
        "word_error_delta_pp": float(100 * counts[:, 0].sum() / counts[:, 1].sum()),
        "word_error_delta_ci95_pp": (100 * np.quantile(totals[:, 0] / totals[:, 1], [.025, .975])).tolist(),
        "median_clone_cosine_delta": float(np.median([row["clone_delta"] for row in rows])),
        "stock_first_word_matches": sum(row["first_word"]["stock"] for row in rows),
        "candidate_first_word_matches": sum(row["first_word"]["100"] for row in rows),
        "median_fixed_strength_distance_delta": float(np.median([
            row["acoustics"]["100"]["distance_to_human"] - row["acoustics"]["stock"]["distance_to_human"]
            for row in rows])),
        "adjacent_levels_ordered": sum(ordered), "adjacent_levels_total": len(ordered),
        "zero_pcm_matches": sum(row["zero_pcm_match"] is True for row in rows),
        "zero_pcm_cases": sum(row["zero_pcm_match"] is not None for row in rows),
        "levels": levels,
    }


def report(args):
    from probe_perceived_strength import FEATURE_NAMES

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("the native comparison report requires explicit CPU scope")
    plan = read_pinned(args.registration, args.registration_sha256)
    human = read_pinned(args.human_targets, plan["target_source_sha256"])
    manifest = read_pinned(args.corpus, plan["source_manifest_sha256"])
    names = (*FEATURE_NAMES, "rms_p90_dbfs")
    if human["feature_names"] != list(names):
        raise ValueError("the human acoustic feature definition changed")
    samples = {item["id"]: item for item in manifest["samples"]}
    scale = np.quantile(np.abs([item["acoustic_target"] for item in human["pairs"]["train"]]), .75, axis=0)
    scale[-1] = 0  # Evaluation treats absolute gain as a separate observation.
    scores = {phase: read_pinned(path, pin) for phase, path, pin in
              (("stock", args.stock_score, args.stock_score_sha256),
               ("candidate", args.candidate_score, args.candidate_score_sha256))}
    renders, lexical_items = {}, {}
    for phase, score in scores.items():
        items, settings, pins = capture_rows(args.registration.parent, plan, phase, args.voice_sha256,
                                             score["fit_sha256"], score["condition_sha256"])
        if (score["registration_sha256"] != args.registration_sha256 or score["captures"] != pins
                or score["native_settings"] != settings or score["phase"] != phase):
            raise ValueError(f"the independent scorer used a different {phase} capture")
        indexed = {(row["style"], row["case"], row["arm"]): row for row in score["rows"]}
        if (set(indexed) != set(items) or len(indexed) != len(score["rows"])
                or any(indexed[key]["waveform_sha256"] != item["waveform_sha256"] for key, item in items.items())):
            raise ValueError(f"unexpected {phase} word score case or waveform digest")
        renders.update(items)
        lexical_items.update(indexed)
    for field in ("native_settings", "asr_sha256", "speaker_model_sha256", "asr_device", "asr_compute_type"):
        if scores["stock"][field] != scores["candidate"][field]:
            raise ValueError(f"the evaluation arms disagree on {field}")
    human_audio = {}
    for item in plan["by_style"].values():
        for case in item["links"].values():
            for role in ("neutral", "directed"):
                recorded = samples[case[role]]
                entry = recorded["audio"]
                if recorded["speaker_id"] != case["actor"] or recorded["split"] != plan.get("human_split", "dev"):
                    raise ValueError("timing correspondence used a different human reference actor")
                human_audio[case[role]] = (args.corpus.parent / entry["path"], entry["sha256"])
    inputs = {**{path: sha for path, sha in human_audio.values()},
              **{item["path"]: item["waveform_sha256"] for item in renders.values()}}
    measured = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for index, (path, result) in enumerate(zip(inputs, pool.map(measure, inputs.items()), strict=True), 1):
            measured[path] = result
            print(f"{index}/{len(inputs)} {path.name}", flush=True)
    rows = []
    for style, group in plan["by_style"].items():
        for case, link in group["links"].items():
            truth = [measured[human_audio[link[role]][0]] for role in ("neutral", "directed")]
            acoustics, orders = measure_contrast(style, case, truth, renders, measured, scale)
            speech = {arm: lexical_items[style, case, arm] for arm in acoustics}
            stock, learned = speech["stock"], speech["100"]
            if any(row["reference"] != stock["reference"] for row in speech.values()):
                raise ValueError("the score changed the shared lexical reference")
            prefix = re.findall(r"\w+", stock["reference"].casefold())[:1]
            first_word = {arm: re.findall(r"\w+", row["transcript"].casefold())[:1] == prefix
                          for arm, row in speech.items()}
            rows.append({"style": style, "case": case, "script": link["text_sha256"], "lexical": speech,
                         "first_word": first_word,
                         "acoustics": acoustics, "adjacent_levels": orders, "word_total": stock["reference_words"],
                         "word_delta": learned["word_edits"] - stock["word_edits"],
                         "clone_delta": learned["baked_voice_cosine"] - stock["baked_voice_cosine"],
                         "zero_pcm_match": (speech["0"]["waveform_sha256"] == stock["waveform_sha256"]
                                            if "0" in speech else None)})
    write_json(args.out, {"scope": "Actor-disjoint acoustic development, without human preference or live-route claims",
                          "registration_sha256": args.registration_sha256,
                          "stock_score_sha256": args.stock_score_sha256,
                          "candidate_score_sha256": args.candidate_score_sha256,
                          "fit_sha256": scores["candidate"]["fit_sha256"], "feature_names": names,
                          "training_feature_scale": scale.tolist(), "overall": paired_summary(rows),
                          "by_style": {style: paired_summary([row for row in rows if row["style"] == style])
                                       for style in plan["by_style"]}, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    recognize = commands.add_parser("lexical")
    recognize.set_defaults(run=lexical)
    compare = commands.add_parser("report")
    compare.set_defaults(run=report)
    for command in (recognize, compare):
        command.add_argument("--registration", required=True, type=Path)
        command.add_argument("--registration-sha256", required=True)
        command.add_argument("--voice-sha256", required=True)
        command.add_argument("--out", required=True, type=Path)
    for name in ("asr", "voice", "speaker-model", "fit"):
        recognize.add_argument(f"--{name}", required=name != "fit", type=Path)
    for name in ("asr-sha256", "speaker-model-sha256", "fit-sha256"):
        recognize.add_argument(f"--{name}", required=name != "fit-sha256")
    recognize.add_argument("--asr-device", choices=("cuda", "cpu"), default="cuda")
    recognize.add_argument("--phase", choices=tuple(ARMS), required=True)
    for name in ("corpus", "human-targets", "stock-score", "candidate-score"):
        compare.add_argument(f"--{name}", required=True, type=Path)
    compare.add_argument("--stock-score-sha256", required=True)
    compare.add_argument("--candidate-score-sha256", required=True)
    args = parser.parse_args()
    if args.command == "lexical" and (bool(args.fit) != bool(args.fit_sha256)
                                     or bool(args.fit) != (args.phase == "candidate")):
        parser.error("candidate scoring requires its exact fit summary and digest")
    args.run(args)
