"""Freeze pitch method and level compensation from optimizer waveforms."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from audit_opening_breath import digest, read_pinned, write_json


def fit(args):
    optimizer = read_pinned(args.score, args.score_sha256)
    observed = read_pinned(args.score.with_name("observations.json"), optimizer["observations_sha256"])
    bindings = optimizer["bindings"]
    labels = read_pinned(args.labels, bindings["clocks_sha256"])
    split = read_pinned(args.split, bindings["split_sha256"])
    held = set(split["optimizer_check_scripts"])
    expected = {Path(row["directed"]).name for row in labels["rows"] if row["script_sha256"] not in held}
    if (optimizer["cohort"] != "fit" or optimizer["cases"] != len(expected)
            or {row["case"] for row in observed} != expected or any(row["optimizer_check"] for row in observed)):
        raise ValueError("Level compensation requires the complete optimizer cohort with independent scripts excluded")

    prior = read_pinned(args.level_fit, args.level_fit_sha256)
    if (prior["actuator_order"][0] != "log_mel_level_db" or prior["measured_order"][0] != "relative_power_db"
            or prior["fit_cases"] != len(expected)):
        raise ValueError("Use the signed level calibration from the same optimizer partition")
    axis_capture = read_pinned(args.level_capture, prior["capture_sha256"])
    if any(axis_capture[key] != bindings[key] for key in ("clocks_sha256", "split_sha256")):
        raise ValueError("The pitch and level calibrations use different clocks or optimizer partitions")
    level_gain = prior["response_matrix"][0][0]
    if level_gain <= 0:
        raise ValueError("The measured level actuator must respond in the requested direction")
    energy_limit = max(abs(probe[0]) for probe in axis_capture["probe_controls"].values() if probe[1] == 0)

    def rank(mode):
        row = optimizer["scores"][mode]
        return (row["same_sign"] / row["registered"],
                -row["median_absolute_pitch_error"] if row["scorable"] else float("-inf"),
                -row["median_relative_level_movement"])

    mode = max(optimizer["scores"], key=rank)
    if mode == "excitation":
        raise RuntimeError("The mel-conditioned pitch methods did not improve the measured optimizer response")
    arms, cross_effects = {"stock": [0., 0.]}, {}
    rows = [row for row in observed if row["mode"] == mode]
    for direction, sign in (("down", -1), ("up", 1)):
        takes = [row for row in rows if sign * row["commanded_semitones"] > 0]
        sizes = {row["commanded_semitones"] for row in takes}
        if len(sizes) != 1 or {row["case"] for row in takes} != expected:
            raise ValueError(f"The selected {mode} method needs one matched magnitude for each {direction} probe")
        shift, = sizes
        cross_effect = median(row["relative_level_delta"] for row in takes)
        compensation = min(energy_limit, max(-energy_limit, -cross_effect / level_gain))
        arms[f"{mode}-{direction}"] = [0., shift]
        arms[f"compensated-{direction}"] = [compensation, shift]
        cross_effects[direction] = cross_effect
    write_json(args.out, {"scope": "Frozen original HiFT pitch method and polarity-specific log-mel level compensation",
                          "selected_mode": mode, "selection": "Registered pitch direction, then pitch error, then level drift",
                          "bindings": bindings, "optimizer_score_sha256": args.score_sha256,
                          "level_fit_sha256": args.level_fit_sha256, "level_capture_sha256": prior["capture_sha256"],
                          "fit_source_sha256": digest(Path(__file__)), "fit_cases": len(expected),
                          "check_cases": len(labels["rows"]) - len(expected),
                          "linear_pitch_response": optimizer["linear_response"][mode], "level_gain": level_gain,
                          "level_cross_effect_db": cross_effects, "level_actuator_limit_db": energy_limit, "arms": arms})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("score", "labels", "split", "level-fit", "level-capture", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("score-sha256", "level-fit-sha256"):
        parser.add_argument(f"--{name}", required=True)
    fit(parser.parse_args())
