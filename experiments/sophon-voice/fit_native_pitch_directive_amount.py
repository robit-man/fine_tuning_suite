"""Learn how much native pitch control is needed for an explicit signed request."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_ready_pitch import group_coverage
from screen_native_pitch_protection import ready_features


KNOTS = np.array([0., 1.5, 3.])
REVIEW_AMOUNTS = {"down-2.25": -2.25, "down-0.75": -.75, "up-0.75": .75, "up-2.25": 2.25}
MODES = ("identity", "fixed_response", "ready_pitch_response")


def read_data(args):
    score = read_pinned(args.score, args.score_sha256)
    probe = score["directive_pitch_probe"]
    plan = read_pinned(args.directives, probe["registration_sha256"])
    trajectories = read_pinned(args.trajectories, plan["trajectories_sha256"])
    ready = read_pinned(args.ready, args.ready_sha256)
    if (ready["trajectories_sha256"] != plan["trajectories_sha256"] or ready["native_pcm_exact"] != len(plan["cases"])
            or score["native_pcm_matches"] != len(plan["cases"]) or probe["commands_st"] != plan["commands_st"]
            or ready["sample_rate_hz"] != plan["sample_rate_hz"] or ready["hop_samples"] != plan["hop_samples"]):
        raise ValueError("amount fitting requires the matching registered clock and verified stock replays")
    candidates = {name: row for name, row in plan["cases"].items() if row["focus"]}
    scored = {row["case"]: row for row in score["rows"]}
    if scored.keys() != candidates.keys() or len(scored) != len(score["rows"]):
        raise ValueError("the amount fit lost or duplicated a registered word")

    cases, features, observations = [], [], []
    for name, case in candidates.items():
        focus, row, native = case["focus"], scored[name], ready["trajectories"][name]
        if (focus["word_index"] != row["word_index"] or case["cohort"] != row["cohort"]
                or case["stock_sha256"] != native["waveform_sha256"]):
            raise ValueError(f"the amount fit changed an original stock word: {name}")
        windows = focus["windows_s"]
        width = trajectories["trajectories"][name]["samples"] // ready["hop_samples"]
        coverage = group_coverage(windows, width, native["calls"])
        available, usable = ready_features(coverage, native["calls"], windows, width, ready["voiced_floor_hz"])
        features.append((float(usable), focus["stop_frame"] - focus["start_frame"], *available))
        cases.append({"case": name, "cohort": case["cohort"], "script_sha256": case["script_sha256"],
                      "word_index": focus["word_index"], "voiced_pitch_ready": usable})
        pitch = row["recognized_absolute"]
        observations.append({arm: pitch[arm][1] - pitch["stock"][1]
                             for arm in plan["commands_st"] if {"stock", arm} <= pitch.keys()})
    return probe["registration_sha256"], plan, cases, np.asarray(features), observations


def design(features, widths):
    return (widths[:, :, None] * features[:, None, :]).reshape(len(widths), 2 * features.shape[1])


def response_curves(mode, features, commands, measured, training):
    if mode == "identity":
        return np.tile(KNOTS, (len(features), 2, 1)), {}
    transforms = {}
    if mode == "ready_pitch_response":
        scaler = StandardScaler().fit(features[training])
        transforms = {"feature_mean": scaler.mean_.tolist(), "feature_scale": scaler.scale_.tolist()}
        features = np.c_[np.ones(len(features)), scaler.transform(features) / np.sqrt(features.shape[1])]
    else:
        features = np.ones((len(features), 1))
    curves, coefficients = [], []
    for sign in (-1, 1):
        columns = np.flatnonzero(commands * sign > 0)
        signed = sign * measured[:, columns]
        row, column = np.where(np.isfinite(signed[training]))
        if len(row) < 4:
            raise ValueError("response calibration needs observed speech in both training directions")
        width = np.minimum(np.maximum(abs(commands[columns[column], None]) - KNOTS[:-1], 0.), np.diff(KNOTS))
        weight = Counter(row)
        fitted = Ridge(alpha=3., fit_intercept=False).fit(design(features[training[row]], width), signed[training[row], column],
                                                         sample_weight=np.array([1 / weight[index] for index in row]))
        beta = fitted.coef_.reshape(2, -1)
        # Keep the zero command exact and both learned segments monotone and bounded.
        gain = np.clip(features @ beta.T, .05, 2.25)
        curves.append(np.c_[np.zeros(len(features)), np.cumsum(gain * np.diff(KNOTS), axis=1)])
        coefficients.append(beta.tolist())
    return np.stack(curves, axis=1), {**transforms, "negative_positive_slopes": coefficients}


def forward(curves, commands):
    predictions = np.empty((len(curves), len(commands)))
    for column, amount in enumerate(commands):
        side = int(amount > 0)
        predictions[:, column] = np.sign(amount) * np.array([np.interp(abs(amount), KNOTS, row[side]) for row in curves])
    return predictions


def metrics(predicted, measured):
    finite = np.isfinite(measured)
    error = np.abs(predicted - measured)
    count = int(finite.sum())
    return {"registered": measured.size, "measured": count,
            "mean_absolute_error_st": float(error[finite].mean()) if count else None,
            "median_absolute_error_st": float(np.median(error[finite])) if count else None}


def run(args):
    registration, plan, cases, features, observations = read_data(args)
    arm_names = list(plan["commands_st"])
    commands = np.asarray([plan["commands_st"][key] for key in arm_names])
    measured = np.asarray([[row.get(key, np.nan) for key in arm_names] for row in observations])
    script = np.asarray([case["script_sha256"] for case in cases])
    train = np.flatnonzero([case["cohort"] == "train" for case in cases])
    check = np.flatnonzero([case["cohort"] == "validation" for case in cases])
    if set(script[train]) & set(script[check]):
        raise ValueError("amount training crossed reserved scripts")
    folds = list(GroupKFold(n_splits=4).split(train, groups=script[train]))
    reports, fitted = {}, {}
    for step, mode in enumerate(MODES, 1):
        curves, params = response_curves(mode, features, commands, measured, train)
        predictions = forward(curves, commands)
        for fit, held in folds:
            training_curves, _ = response_curves(mode, features, commands, measured, train[fit])
            predictions[train[held]] = forward(training_curves[train[held]], commands)
        reports[mode] = {"training_oof": metrics(predictions[train], measured[train]),
                         "reserved": metrics(predictions[check], measured[check]),
                         "parameters": params}
        fitted[mode] = curves
        for i, row in enumerate(cases):
            row.setdefault("predictions_st", {})[mode] = dict(zip(arm_names, predictions[i].tolist(), strict=True))
        print(f"progress {step}/{len(MODES)} {mode}", flush=True)
    selected = min(MODES, key=lambda mode: reports[mode]["training_oof"]["mean_absolute_error_st"])
    review = {}
    for i in check:
        requested = {}
        for arm, amount in REVIEW_AMOUNTS.items():
            curve = fitted[selected][i, int(amount > 0)]
            requested[arm] = {"desired_st": amount,
                              "calibrated_command_st": float(np.sign(amount) * np.interp(abs(amount), curve, KNOTS)),
                              "saturated": bool(abs(amount) > curve[-1])}
        review[cases[i]["case"]] = requested
    write_json(args.out, {"scope": "Fit measured explicit pitch response on optimizer scripts, with script-isolated amount review.",
                          "source_sha256": digest(Path(__file__)), "score_sha256": args.score_sha256,
                          "ready_sha256": args.ready_sha256, "registration_sha256": registration,
                          "magnitude_knots_st": KNOTS.tolist(), "selected": selected, "reports": reports,
                          "reserved_interpolation": review, "rows": [{**case, "observed_st": observed}
                                                                       for case, observed in zip(cases, observations, strict=True)]})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("score", "directives", "trajectories", "ready", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("score", "ready"):
        cli.add_argument(f"--{name}-sha256", required=True)
    run(cli.parse_args())
