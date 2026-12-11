"""Freeze calibrated output gain with the previous signed targets and pitch commands."""

from argparse import ArgumentParser
import math
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from replay_native_decoder_control import SETTINGS


def register(args):
    parent = read_pinned(args.parent, args.parent_sha256)
    gain = read_pinned(args.gain_plan, args.gain_plan_sha256)
    score = read_pinned(args.score, args.score_sha256)
    source = digest(Path(__file__).with_name("emitted_loudness.py"))
    if (parent["calibration_sha256"] != gain["compensation_fit_sha256"] or parent["gauges"] != SETTINGS
            or score["plan_sha256"] != args.gain_plan_sha256 or not score["admit_for_independent_replay"]
            or score["stock_exact"] != gain["check_cases"] or gain["actuator_sha256"] != source
            or not 0 < gain["level_limit_db"] <= 12):
        raise ValueError("Independent output gain requires validated held probes and the same native pitch calibration")
    limit = gain["level_limit_db"]
    cases = {}
    for identifier, case in parent["cases"].items():
        commands = {}
        for arm, scales in SETTINGS.items():
            previous = case["commands"][arm]
            pitch = previous["pitch_st"]
            desired = case["targets"]["relative_power_db"] * scales[0]
            correction = 0.
            if pitch:
                sign = "up" if pitch > 0 else "down"
                anchor = gain["arms"][f"pcm-pitch-{sign}"]
                correction = anchor[0] * pitch / anchor[1]
            raw = desired + correction
            if not math.isfinite(raw):
                raise ValueError(f"Invalid output level command for {identifier}")
            bounded = max(-limit, min(limit, raw))
            commands[arm] = previous | {"level_db": bounded, "level_limited": bounded != raw}
        cases[identifier] = case | {"commands": commands}
        print(f"progress {len(cases)}/{len(parent['cases'])} frozen output gain {identifier}", flush=True)
    output = parent | {"scope": "Independent original-Talker replay with post-vocoder loudness",
                       "parent_plan_sha256": args.parent_sha256,
                       "emitted_loudness": {"gain_plan_sha256": args.gain_plan_sha256, "score_sha256": args.score_sha256,
                                            "source_sha256": source, "limit_db": limit},
                       "registration_source_sha256": digest(Path(__file__)), "cases": cases}
    if output["signed_vocoder_source_sha256"] != digest(Path(__file__).with_name("render_native_axis_control.py")):
        raise ValueError("Independent output loudness must preserve the signed pitch mechanism")
    write_json(args.out, output)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("parent", "gain-plan", "score", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("parent-sha256", "gain-plan-sha256", "score-sha256"):
        cli.add_argument(f"--{name}", required=True)
    register(cli.parse_args())
