"""Fit a strength schedule from emitted training audio and check its held-fold response."""

from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path
import os
import re

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from score_native_delivery import SETTINGS, measure, paired_change
from score_shared_talker import WaveformScorer
from training_suite.sophon_speech import MARKUP


def lexical_delta(row, schedule):
    return row["arms"][schedule[2]]["word_edits"] - row["arms"]["stock"]["word_edits"]


def ordered_steps(row, schedule):
    fractions = [row["arms"][arm]["target_fraction"] for arm in schedule]
    return sum(left is not None and right is not None and left < right
               for left, right in zip(fractions, fractions[1:]))


def select_schedule(rows, schedules):
    words = sum(row["words"] for row in rows)
    candidates = [(sum(ordered_steps(row, schedule) for row in rows),
                   -sum(lexical_delta(row, schedule) for row in rows), schedule) for schedule in schedules]
    eligible = [item for item in candidates if -100 * item[1] <= words]
    if not eligible:
        return None
    return max(eligible, key=lambda item: (item[0], item[1], -int(item[2][2]), -int(item[2][1])))[2]


def report_group(rows, schedules):
    changes = np.array([lexical_delta(row, schedule) for row, schedule in zip(rows, schedules, strict=True)])
    words = np.array([row["words"] for row in rows])
    indexes = np.random.default_rng(20261212).integers(len(rows), size=(4000, len(rows)))
    word_delta = 100 * changes.sum() / words.sum()
    upper = np.quantile(100 * changes[indexes].sum(axis=1) / words[indexes].sum(axis=1), .975)
    first_words = np.array([int(row["arms"][schedule[2]]["first_word"]) - int(row["arms"]["stock"]["first_word"])
                            for row, schedule in zip(rows, schedules, strict=True)])
    identity = [row["arms"][schedule[2]]["baked_voice_cosine"] - row["arms"]["stock"]["baked_voice_cosine"]
                for row, schedule in zip(rows, schedules, strict=True)]
    ordered = sum(ordered_steps(row, schedule) for row, schedule in zip(rows, schedules, strict=True))
    return {"cases": len(rows), "ordered_steps": ordered, "registered_steps": 3 * len(rows),
            "middle_strength_word_delta": int(changes.sum()), "reference_words": int(words.sum()),
            "word_error_delta_pp": float(word_delta), "word_error_delta_upper_95_pp": float(upper),
            "middle_strength_first_word_delta": int(first_words.sum()),
            "middle_strength_median_clone_delta": float(np.median(identity)),
            "zero_pcm_matches": sum(row["zero_pcm_matches"] is True for row in rows),
            "zero_pcm_cases": sum(row["zero_pcm_matches"] is not None for row in rows)}


def calibrate(rows, arm_names, previous_schedule):
    levels = arm_names[2:]
    schedules = [("0", low, middle, levels[-1]) for low, middle in combinations(levels[:-1], 2)]
    fold_names = sorted({row["fold"] for row in rows})
    if len(fold_names) != 4 or len({row["script"] for row in rows}) != len(rows):
        raise ValueError("Strength calibration expects four folds with one row per distinct script")
    folds, held_schedules = [], {}
    for fold in fold_names:
        training = [row for row in rows if row["fold"] != fold]
        chosen = select_schedule(training, schedules)
        folds.append({"fold": fold, "training_cases": len(training), "schedule": chosen})
        held_schedules[fold] = chosen or previous_schedule
    baseline = report_group(rows, [previous_schedule] * len(rows))
    out_of_fold = report_group(rows, [held_schedules[row["fold"]] for row in rows])
    proposal = select_schedule(rows, schedules)
    admitted = (proposal is not None and all(fold["schedule"] for fold in folds)
                and out_of_fold["ordered_steps"] * 4 >= out_of_fold["registered_steps"] * 3
                and out_of_fold["ordered_steps"] > baseline["ordered_steps"]
                and out_of_fold["word_error_delta_upper_95_pp"] <= 1
                and out_of_fold["zero_pcm_matches"] == len(rows))
    return {"folds": folds, "baseline": baseline, "out_of_fold": out_of_fold,
            "proposal_for_independent_test": proposal if admitted else None, "training_gate_passed": bool(admitted)}


def capture_index(registered, root, sources, voice_sha256):
    rows, captures = [], {}
    settings = None
    for style, group in registered["panels"].items():
        panel = read_pinned(Path(group["panel"]["path"]), group["panel"]["sha256"])
        indexed = {case: {"style": style, "id": case, "language": language, "text": text,
                          "script": group["cases"][case]["text_sha256"], "fold": group["cases"][case].get("fold"),
                          "neutral": group["cases"][case]["neutral"], "directed": group["cases"][case]["directed"],
                          "arms": {}} for case, language, text in panel}
        for arm in registered["arms"]:
            folder = root / style / arm
            source_path, summary_path = folder / "source.json", folder / "summary.json"
            source = json.loads(source_path.read_bytes())
            summary = json.loads(summary_path.read_bytes())
            captures[f"{style}/{arm}"] = {"source_sha256": digest(source_path), "summary_sha256": digest(summary_path)}
            observed = [[item["id"], item["language"], item["tagged_text"]] for item in summary["rows"]]
            if (observed != panel or summary["completed"] != len(panel) or summary["replay_exact"] != len(panel)
                    or source["panel_sha256"] != group["panel"]["sha256"] or source["seed"] != registered["seed"]
                    or source["voice_sha256"] != voice_sha256 or source["audit_sha256"] != sources["native_audit"]["sha256"]):
                raise ValueError(f"Incomplete or mismatched calibration capture for {style}/{arm}")
            if arm == "stock":
                valid = source["arm"] == "stock" and source["overlay_sha256"] is None
            else:
                valid = (source["arm"] == f"{style}-{arm}" and source["delivery_style"] == style
                         and source["delivery_strength"] == int(arm) / 100
                         and source["delivery_fit_sha256"] == sources["fit"]["sha256"]
                         and source["overlay_sha256"] == sources["conditions"]["sha256"])
            current = {key: source[key] for key in SETTINGS}
            if not valid or (settings is not None and settings != current):
                raise ValueError(f"Mismatched Talker or strength at {style}/{arm}")
            settings = current
            for item in summary["rows"]:
                indexed[item["id"]]["arms"][arm] = {**item, "waveform": folder / f'{item["id"]}.wav'}
        rows.extend(indexed.values())
    return rows, settings, captures


def score_capture_rows(args, registration, scale, reference_features):
    records, settings, captures = capture_index(registration, args.capture, registration["sources"], args.voice_sha256)
    return score_waveforms(args, registration, records, settings, captures, scale, reference_features)


def score_waveforms(args, registration, records, settings, captures, scale, reference_features):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Strength calibration scoring uses CPU")
    if {row["id"] for row in records} != reference_features.keys() or len(records) != len(reference_features):
        raise ValueError("The reference features must match all registered acoustic cases")
    scorer = WaveformScorer(args)
    rows, cache, decoded = [], {}, 0
    expected = sum(len(row["arms"]) for row in records)
    for row in records:
        reference = MARKUP.sub("", row["text"])
        words = re.findall(r"\w+", reference.casefold())
        measurements, arms = {}, {}
        for arm, take in row["arms"].items():
            file, checksum = take["waveform"], take["waveform_sha256"]
            measurements[arm] = measure((file, checksum))
            key = checksum, reference
            if key not in cache:
                cache[key] = scorer.score(file, checksum, reference, len(words), row["language"],
                                          take["audio_seconds"], timestamps=False)
            record = cache[key]
            arms[arm] = {**record, "first_word": re.findall(r"\w+", record["transcript"].casefold())[:1] == words[:1]}
            decoded += 1
            print(f'{decoded}/{expected} {row["style"]}/{row["id"]}/{arm}', flush=True)
        guide, use = paired_change(*reference_features[row["id"]], scale)
        deltas = {}
        for arm, values in measurements.items():
            deltas[arm], available = paired_change(measurements["stock"], values, scale)
            use &= available
        direction = guide[use]
        length = direction @ direction
        for arm, delta in deltas.items():
            arms[arm]["target_fraction"] = float(delta[use] @ direction / length) if length else None
        zero_pcm_matches = None
        if "0" in arms:
            zero_pcm_matches = arms["0"]["waveform_sha256"] == arms["stock"]["waveform_sha256"]
        rows.append({key: row[key] for key in ("style", "id", "script", "fold")} |
                    {"words": len(words), "arms": arms, "zero_pcm_matches": zero_pcm_matches})
    return {"scope": registration["scope"], "registration_sha256": args.registration_sha256,
            "native_settings": settings, "captures": captures, "asr_sha256": args.asr_sha256,
            "asr_compute_type": scorer.compute_type, "speaker_model_sha256": args.speaker_model_sha256,
            "training_feature_scale": scale.tolist(), "waveforms": decoded, "rows": rows}


def training_reference_features(registration):
    pins = registration["sources"]
    human = read_pinned(Path(pins["human_targets"]["path"]), pins["human_targets"]["sha256"])
    optimizer = read_pinned(Path(pins["optimizer"]["path"]), pins["optimizer"]["sha256"])
    corpus_path = Path(pins["corpus"]["path"])
    corpus = read_pinned(corpus_path, pins["corpus"]["sha256"])
    samples = {item["id"]: item for item in corpus["samples"]}
    targets = {(row["neutral"], row["directed"]) for row in human["pairs"]["train"]}
    training = [optimizer["links"][name]["acoustic_target"] for name in optimizer["groups"]["train"]]
    scale = np.quantile(np.abs(training), .75, axis=0)
    scale[-1] = 0
    reference_features = {}
    for group in registration["panels"].values():
        for name, row in group["cases"].items():
            pair = row["neutral"], row["directed"]
            if pair not in targets:
                raise ValueError(f"Calibration case {name} is outside the training pairs")
            audio = [samples[identifier]["audio"] for identifier in pair]
            reference_features[name] = tuple(measure((corpus_path.parent / item["path"], item["sha256"])) for item in audio)
    return scale, reference_features


def score(args):
    registration = read_pinned(args.registration, args.registration_sha256)
    scale, reference_features = training_reference_features(registration)
    result = score_capture_rows(args, registration, scale, reference_features)
    previous = tuple(str(arm) for arm in registration["existing_strength_schedule"])
    result.update(calibrate(result["rows"], registration["arms"], previous))
    write_json(args.out, result)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("registration", "capture", "asr", "voice", "speaker-model", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("registration", "asr", "voice", "speaker-model"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.set_defaults(asr_device="cpu")
    score(cli.parse_args())
