"""Freeze adaptive upward compensation from the independent ready mel context."""

from argparse import ArgumentParser
import math
from pathlib import Path

import numpy as np
import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_causal_loudness_compensation import features, predict
from native_mel_pitch import MelPitch
from replay_native_decoder_control import SETTINGS


def register(args):
    parent = read_pinned(args.parent, args.parent_sha256)
    mel = read_pinned(args.context, args.context_sha256)
    fitted = read_pinned(args.fitted, args.fitted_sha256)
    model = read_pinned(args.predictions, fitted["predictions_sha256"])
    fixed = read_pinned(args.fixed_gain, parent["emitted_loudness"]["gain_plan_sha256"])
    lexical = read_pinned(args.held_recognition, args.held_recognition_sha256)
    held_plan = read_pinned(args.held_plan, lexical["plan_sha256"])
    trainer = Path(__file__).with_name("fit_causal_loudness_compensation.py")
    params = model["results"]["up"]["weights"]
    if (mel["replay_plan_sha256"] != args.parent_sha256 or mel["stock_sha256"] != parent["stock_source_sha256"]
            or mel["mel_filter_sha256"] != parent["mel_filter_sha256"] or parent["gauges"] != SETTINGS
            or model["gain_fit_sha256"] != parent["emitted_loudness"]["gain_plan_sha256"]
            or model["source_sha256"] != digest(trainer) or model["results"]["down"]["selected"] != "constant"
            or not params or fitted["directions"]["up"]["held"]["median_paired_change_db"] >= 0
            or digest(Path(__file__).with_name("native_mel_pitch.py")) != parent["mel_pitch_source_sha256"]):
        raise ValueError("Independent compensation requires the frozen original windows, fixed and adaptive evidence")
    recognized = {(row["case"], row["arm"]): row for row in lexical["rows"]}
    fitted_cases = {row["id"] for row in fitted["directions"]["up"]["held"]["cases"]}
    arms = ("pcm-pitch-up", "adaptive-pitch-up", "stock")
    if (held_plan["predictions_sha256"] != fitted["predictions_sha256"]
            or len(recognized) != len(lexical["rows"]) or set(recognized) != {(name, arm) for name in fitted_cases for arm in arms}
            or sum(recognized[name, arms[1]]["word_edits"] for name in fitted_cases)
            > sum(recognized[name, arms[0]]["word_edits"] for name in fitted_cases)):
        raise ValueError("Adaptive gain requires complete held recognition and lexical retention")
    rows = {row["id"]: row for row in mel["rows"]}
    if set(rows) != set(parent["cases"]) or len(rows) != mel["replay_exact"] or len(rows) != len(mel["rows"]):
        raise ValueError("Every original independent case requires a verified ready-mel observation")
    transform = MelPitch("cpu")
    if transform.filter_sha256 != mel["mel_filter_sha256"]:
        raise ValueError("The current filterbank differs from the original captured one")
    parameters = {name: np.asarray(value, dtype=float) for name, value in params.items()}
    limit = fixed["level_limit_db"]
    fixed_up, up_anchor = fixed["arms"]["pcm-pitch-up"]
    result = {}
    for index, (name, case) in enumerate(parent["cases"].items(), 1):
        record = rows[name]
        if case["window_s"] != record["window_s"]:
            raise ValueError(f"The causal clock changed for {name}")
        full_gain = fixed_up
        if "mel" in record:
            path = args.context.parent / record["mel"]
            if digest(path) != record["mel_sha256"]:
                raise ValueError(f"The original mel prefix changed for {name}")
            native = np.load(path, allow_pickle=False)
            with torch.no_grad():
                context = features(transform, native, record, up_anchor)
            full_gain = float(predict(context[None], parameters, limit)[0])
        commands = {}
        for arm, previous in case["commands"].items():
            pitch = previous["pitch_st"]
            command = previous
            if pitch > 0:
                raw = case["targets"]["relative_power_db"] * SETTINGS[arm][0] + full_gain * pitch / up_anchor
                if not math.isfinite(raw):
                    raise ValueError(f"The adaptive level command is invalid for {name}")
                level = max(-limit, min(limit, raw))
                command = previous | {"level_db": level, "level_limited": raw != level}
            commands[arm] = command
        result[name] = case | {"commands": commands, "upward_gain_at_anchor_db": full_gain}
        print(f"progress {index}/{len(rows)} frozen adaptive upward gain {name}", flush=True)
    write_json(args.out, parent | {"scope": "Independent native replay with ready-mel adaptive upward gain",
                                   "parent_plan_sha256": args.parent_sha256, "context_sha256": args.context_sha256,
                                   "adaptive_gain_fit_sha256": args.fitted_sha256,
                                   "adaptive_held_recognition_sha256": args.held_recognition_sha256,
                                   "registration_source_sha256": digest(Path(__file__)), "cases": result})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("parent", "context", "fitted", "predictions", "fixed-gain", "held-recognition", "held-plan", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("parent-sha256", "context-sha256", "fitted-sha256", "held-recognition-sha256"):
        cli.add_argument(f"--{name}", required=True)
    register(cli.parse_args())
