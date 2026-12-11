"""Freeze learned local controls for the independent original-Talker replay."""

from argparse import ArgumentParser
import importlib.util
import math
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from tokenizers import Tokenizer

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_axis_targets import AXES as TARGET_AXES, expression_features
from register_native_word_control import spans
from replay_native_decoder_control import AXES, SETTINGS, read_replay_panel


def commands(predicted, strengths, calibration):
    """Translate learned acoustic increments into the measured actuator range."""
    target_level, target_pitch = (value * scale for value, scale in zip(predicted, strengths, strict=True))
    arms = calibration["arms"]
    pitch_bounds = arms["compensated-down"][1], arms["compensated-up"][1]
    raw_pitch = target_pitch / calibration["linear_pitch_response"]
    pitch = min(pitch_bounds[1], max(pitch_bounds[0], raw_pitch))
    compensation = 0.
    if pitch:
        endpoint = arms["compensated-up" if pitch > 0 else "compensated-down"]
        compensation = endpoint[0] * pitch / endpoint[1]
    limit = calibration["level_actuator_limit_db"]
    raw_level = target_level / calibration["level_gain"] + compensation
    level = min(limit, max(-limit, raw_level))
    return {"pitch_st": pitch, "level_db": level, "pitch_limited": pitch != raw_pitch,
            "level_limited": level != raw_level}


def register(args):
    registration, evaluation, _, _, rows, cases = read_replay_panel(args)
    clocks = read_pinned(args.training_clocks, evaluation["training_clock_sha256"])
    calibration = read_pinned(args.calibration, args.calibration_sha256)
    check = read_pinned(args.calibration_check, args.calibration_check_sha256)
    targets = read_pinned(args.target_fit, args.target_fit_sha256)
    target_weights = args.target_fit.parent / "weights.npz"
    bindings = calibration["bindings"]
    if "expansion_sha256" in targets:
        trainer = "fit_native_direction_targets.py" if "folds_sha256" in targets else "fit_expanded_native_axis_targets.py"
        fit_source = Path(__file__).with_name(trainer)
        if (targets["evaluation_sha256"] != registration["evaluation_sha256"]
                or targets["calibration_sha256"] != args.calibration_sha256
                or not targets["admitted_axes"]
                or digest(fit_source) != targets["fit_source_sha256"]):
            raise ValueError("Expanded target fit must use the same independent panel, calibration and approved axes")
    if (check["compensation_sha256"] != args.calibration_sha256 or check["cohort"] != "check"
            or any(check["bindings"][key] != bindings[key] for key in ("clocks_sha256", "split_sha256", "mel_pitch_source_sha256", "mel_filter_sha256"))
            or targets["labels_sha256"] != evaluation["training_clock_sha256"]
            or bindings["split_sha256"] != targets["split_sha256"]
            or calibration["selected_mode"] not in ("mel", "coupled")
            or not all(math.isfinite(calibration[key]) and calibration[key] > 0 for key in
                       ("linear_pitch_response", "level_gain", "level_actuator_limit_db"))
            or digest(target_weights) != targets["weight_sha256"]
            or digest(Path(__file__).with_name("fit_native_axis_targets.py")) != targets["source_sha256"]
            or digest(args.tag_parser) != clocks["tag_parser_sha256"] or digest(args.tokenizer) != clocks["tokenizer_sha256"]):
        raise ValueError("The replay requires the frozen acoustic fit, verified command response and matching native feature sources")
    spec = importlib.util.spec_from_file_location("native_calibrated_tags", args.tag_parser)
    tags = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tags)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    windows = {name: case["estimated_s"] for name, case in cases.items()}
    clock_fit_sha = registration["clock_fit_sha256"]
    if args.clock_predictions:
        frozen_clock = read_pinned(args.clock_predictions, args.clock_predictions_sha256)
        if (frozen_clock["registration_sha256"] != args.registration_sha256 or len(frozen_clock["rows"]) != len(cases)
                or {row["id"] for row in frozen_clock["rows"]} != set(cases)):
            raise ValueError("Clock predictions must cover the same registered stock panel")
        for row in frozen_clock["rows"]:
            if row["waveform_sha256"] != cases[row["id"]]["waveform_sha256"] or row["available_window"] is None:
                raise ValueError("Each prediction must bind to the original stock waveform and an available window")
            windows[row["id"]] = row["available_window"]
        clock_fit_sha = frozen_clock["fit_sha256"]
    controlled = {}
    with np.load(target_weights, allow_pickle=False) as weights:
        for index, row in enumerate((row for row in rows if row["id"] in cases), 1):
            name, text = row["id"], row["tagged_text"]
            clock = row["text_alignment"]
            ids, marked = spans(tags, tokenizer, text)
            cursors = clock["pre_step_cursors"]
            if ids != clock["token_ids"] or not marked or clock["text_context_length"] or not any(pos in marked for pos in cursors):
                raise ValueError(f"Recorded native token clock cannot supply the causal target features for {name}")
            native = load_file(args.stock / f"{name}.safetensors")
            memory, frames = (native[key].float().numpy() for key in ("text_memory", "frames"))
            if len(memory) != len(ids) or len(frames) != len(cursors):
                raise ValueError(f"Native control features were not captured for the full {name} sequence")
            numeric, embedding = expression_features(text, marked, memory, frames, cursors)
            features = np.concatenate(((numeric - weights["center"]) / weights["scale"] / np.sqrt(len(numeric)), embedding))
            predicted = []
            for axis in TARGET_AXES:
                profile = targets["axes"][axis]
                limit = profile["fit_absolute_maximum"]
                predicted.append(float(np.clip(profile["selected_bias"] + features @ weights[axis], -limit, limit)))
            start, end = windows[name]
            if (not all(map(math.isfinite, (*predicted, start, end))) or not 0 <= start < end <= row["audio_seconds"] + .02
                    or start >= row["replay_samples"] / 24000):
                raise ValueError(f"A finite signed target and causal window are required for {name}")
            controlled[name] = {"targets": dict(zip(TARGET_AXES, predicted, strict=True)),
                                "commands": {arm: commands(predicted, gain, calibration) for arm, gain in SETTINGS.items()},
                                "window_s": windows[name]}
            print(f"progress {index}/{len(cases)} pin calibrated targets {name}", flush=True)

    write_json(args.out, {"scope": "Independent fixed-frame word-control replay with causal timing and learned signed targets",
                          "registration_sha256": args.registration_sha256, "clock_fit_sha256": clock_fit_sha,
                          "clock_predictions_sha256": args.clock_predictions_sha256,
                          "stock_source_sha256": args.stock_source_sha256, "evaluation_sha256": registration["evaluation_sha256"],
                          "calibration_sha256": args.calibration_sha256, "calibration_check_sha256": args.calibration_check_sha256,
                          "target_fit_sha256": args.target_fit_sha256, "target_weights_sha256": targets["weight_sha256"],
                          "control_axes": list(AXES), "gauges": SETTINGS, "selected_mode": calibration["selected_mode"],
                          "mel_filter_sha256": bindings["mel_filter_sha256"], "mel_pitch_source_sha256": bindings["mel_pitch_source_sha256"],
                          "signed_vocoder_source_sha256": digest(Path(__file__).with_name("render_native_axis_control.py")),
                          "registration_source_sha256": digest(Path(__file__)), "cases": controlled})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "stock", "evaluation", "audit", "training-clocks", "calibration", "calibration-check",
                 "target-fit", "tag-parser", "tokenizer", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration", "stock-source", "calibration", "calibration-check", "target-fit"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--clock-predictions", type=Path)
    parser.add_argument("--clock-predictions-sha256")
    args = parser.parse_args()
    if bool(args.clock_predictions) != bool(args.clock_predictions_sha256):
        parser.error("Specify both --clock-predictions and --clock-predictions-sha256")
    register(args)
