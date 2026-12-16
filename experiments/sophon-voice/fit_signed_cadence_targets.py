"""Fit signed word pacing targets and score them on reserved readers and scripts."""

from argparse import ArgumentParser
from collections import defaultdict
from math import log, log1p
from pathlib import Path
from statistics import mean, median

from audit_opening_breath import digest, read_pinned, words, write_json
from compare_native_expression import verified_word_clocks, word_catalog
from fit_native_cadence_targets import fit


DIRECTIONS = ("slow", "fast")


def calibration_examples(panel):
    for group in panel["rows"]:
        for pace in DIRECTIONS:
            pair = group["paired_directions"][pace]
            if not pair["eligible_for_word_fit"]:
                continue
            for word in pair["word_targets"]:
                start, stop = word["regular_window_s"]
                identity = group["text_sha256"], pace, group["takes"][pace]["id"], word["index"]
                features = {"style": pace, "word_characters": log1p(len(word["word"])),
                            "stock_word_duration": log(stop - start), "initial_word": float(word["index"] == 0)}
                yield identity, features, word["log_duration_change"]


def train(source_path, source_pin, out):
    source = read_pinned(source_path, source_pin)
    if source["split"] != "fit":
        raise ValueError("Train only on the registered fitting readers and scripts")
    observations = [(key, features, mean(target.values())) for key, features, target in calibration_examples(source)]
    if len({key[0] for key, _, _ in observations}) < 4:
        raise ValueError("The existing four-fold cadence fit requires four supported fitting scripts")
    trained = fit(observations)
    write_json(out, {"scope": "Human timing target fit with four script-disjoint optimizer folds.",
                     "fit_sha256": source_pin, "registration_sha256": source["registration_sha256"],
                     "fitting_readers": sorted({row["reader"] for row in source["rows"]}),
                     "fitting_scripts": sorted({row["text_sha256"] for row in source["rows"]}),
                     "fitting_groups": source["counts"], **trained})


def prediction(model, features):
    spec = model["parameters"]
    if model["selected"] == "stock":
        return 0.
    if model["selected"] == "style":
        return spec["medians"][features["style"]]
    if model["selected"] != "context":
        raise ValueError("Unknown cadence target fit")
    values = {f"style={features['style']}": 1., **{key: val for key, val in features.items() if key != "style"}}
    return spec["intercept"] + sum(coef * values.get(name, 0.)
                                   for name, coef in zip(spec["features"], spec["coefficients"], strict=True))


def score(model_path, model_pin, source_path, source_pin, out):
    model = read_pinned(model_path, model_pin)
    held = read_pinned(source_path, source_pin)
    if (held["split"] != "held" or held["registration_sha256"] != model["registration_sha256"]
            or set(model["fitting_readers"]) & {row["reader"] for row in held["rows"]}
            or set(model["fitting_scripts"]) & {row["text_sha256"] for row in held["rows"]}):
        raise ValueError("Evaluation requires the registered disjoint scripts and readers")
    errors = defaultdict(list)
    wrong_direction = defaultdict(int)
    results = []
    for (script, pace, take, index), features, target in calibration_examples(held):
        predicted = prediction(model, features)
        if (pace == "slow" and predicted <= 0) or (pace == "fast" and predicted >= 0):
            wrong_direction[pace] += 1
        for clock, value in target.items():
            errors["stock", pace, clock, script].append(abs(value))
            errors["fitted", pace, clock, script].append(abs(predicted - value))
        results.append({"script_sha256": script, "pace": pace, "take": take, "word_index": index,
                        "observed": target, "predicted": predicted})
    scores = defaultdict(dict)
    for mode in ("stock", "fitted"):
        for pace in DIRECTIONS:
            for clock in ("ctc", "whisper"):
                script_errors = [mean(values) for (arm, direction, name, _), values in errors.items()
                                 if (arm, direction, name) == (mode, pace, clock)]
                scores[mode][f"{pace}_{clock}"] = mean(script_errors) if script_errors else None
    write_json(out, {"scope": "Reserved human word-duration target prediction. Native generated audio requires separate verification.",
                     "model_sha256": model_pin, "held_sha256": source_pin, "selected": model["selected"],
                     "groups": held["counts"], "script_mean_absolute_error": scores,
                     "word_checks_with_wrong_requested_direction": {pace: wrong_direction[pace] for pace in DIRECTIONS},
                     "rows": results})


def bind_native(args):
    model = read_pinned(args.model, args.model_sha256)
    source = read_pinned(args.source, args.source_sha256)
    native = read_pinned(args.native / "registration.json", args.native_registration_sha256)
    capture = read_pinned(args.native / "capture/summary.json", args.capture_sha256)
    if (source["split"] != "fit" or args.source_sha256 != model["fit_sha256"]
            or native["initial_target_registration"] != model["registration_sha256"]):
        raise ValueError("Bind native targets only for the signed cadence fitting scripts")
    clock_root = args.native / "clock"
    clock_audio = word_catalog(clock_root)
    timings = verified_word_clocks(clock_root, clock_audio)
    captures = {row["id"]: row for row in capture["rows"]}
    registration = {row["text_sha256"]: row for row in native["rows"]}
    if (set(captures) != set(clock_audio) or set(registration) != set(model["fitting_scripts"])
            or len(registration) != len(captures) or capture["replay_exact"] != len(registration)):
        raise ValueError("The original Talker capture must match the exact fitting-only script set")
    validated = {}
    for text_sha, row in registration.items():
        identifier = row["id"]
        selected = captures[identifier]
        if (row["split"] != "train" or selected["tagged_text"] != row["text"] or not selected["native_replay_exact"]
                or selected["replay_sha256"] != clock_audio[identifier]["waveform_sha256"]
                or selected["latent_sha256"] != digest(args.native / f"capture/{identifier}.safetensors")):
            raise ValueError(f"Original Talker replay and independent word clocks disagree on {identifier}")
        edits, spans, local = timings[identifier]
        admitted = local if any(edits) else spans.keys()
        validated[text_sha] = (row, selected, edits, {index: spans[index] for index in admitted})

    combined = defaultdict(list)
    for (text_sha, pace, take, index), _, target in calibration_examples(source):
        combined[text_sha, pace, index].append((take, target))
    rows = []
    for (text_sha, pace, index), human in sorted(combined.items()):
        row, take, edits, spans = validated[text_sha]
        if index not in spans:
            continue
        span = spans[index]
        rows.append({"text_sha256": text_sha, "pace": pace, "word_index": index, "word": words(row["text"])[index],
                     "native": {"id": take["id"], "waveform_sha256": take["waveform_sha256"],
                                "latent_sha256": take["latent_sha256"], "span": span,
                                "utterance_word_edits": edits},
                     "signed_target_log_ratio": {clock: median(value[clock] for _, value in human)
                                                 for clock in ("ctc", "whisper")},
                     "human_takes": [key for key, _ in human]})
    write_json(args.out, {"scope": "Verified frozen native word clocks joined to original human duration ratios for native training.",
                          "signed_fit_sha256": args.model_sha256, "source_sha256": args.source_sha256,
                          "native_capture_sha256": args.capture_sha256,
                          "native_registration_sha256": args.native_registration_sha256,
                          "native_clock_sha256": digest(clock_root / "clock-evidence.sha256"),
                          "unique_fit_observations": len(combined), "bound_fit_observations": len(rows), "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    training = commands.add_parser("fit")
    evaluation = commands.add_parser("score")
    binding = commands.add_parser("bind-native")
    for command in (training, evaluation, binding):
        command.add_argument("--source", required=True, type=Path)
        command.add_argument("--source-sha256", required=True)
        command.add_argument("--out", required=True, type=Path)
    evaluation.add_argument("--model", type=Path, required=True)
    evaluation.add_argument("--model-sha256", required=True)
    binding.add_argument("--model", type=Path, required=True)
    binding.add_argument("--model-sha256", required=True)
    binding.add_argument("--native", type=Path, required=True)
    binding.add_argument("--native-registration-sha256", required=True)
    binding.add_argument("--capture-sha256", required=True)
    args = parser.parse_args()
    if args.action == "fit":
        train(args.source, args.source_sha256, args.out)
    elif args.action == "score":
        score(args.model, args.model_sha256, args.source, args.source_sha256, args.out)
    else:
        bind_native(args)
