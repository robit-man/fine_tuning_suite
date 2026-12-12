"""Fit a monotone pitch policy subject to measured spoken-word and neighbor costs."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_pitch_directive_amount import KNOTS, REVIEW_AMOUNTS


WEIGHTS = (0., .25, .5, .75, 1.)
RECOGNIZERS = ("whisper", "ctc")


def interpolate(values, commands):
    return np.asarray([np.interp(amount, KNOTS, levels) for levels, amount in zip(values, commands, strict=True)])


def curve_anchors(fit, score, audit, resolution):
    prefix, sign = resolution
    first, second = (f"{prefix}-{label}" for label in ("1.5", "3"))
    values, acoustic, neighbor, lexical = [], [], [], {name: [] for name in RECOGNIZERS}
    training = [row for row in fit["rows"] if row["cohort"] == "train"]
    prediction_rows = {row["case"]: row for row in score["rows"]}
    for row in training:
        name = row["case"]
        arms = audit[name]["arms"]
        pitch = prediction_rows[name]["recognized_absolute"]
        predicted = row["predictions_st"][fit["selected"]]
        if any(arms[arm]["sha256"] != score["speech"][name][arm]["waveform_sha256"] for arm in ("stock", first, second)):
            raise ValueError(f"retention cost changed the scored waveform at {name}")
        values.append([0., sign * predicted[first], sign * predicted[second]])
        if {"stock", first, second} <= pitch.keys():
            acoustic.append([0., *[sign * (pitch[arm][1] - pitch["stock"][1]) for arm in (first, second)]])
            neighbor.append([0., *[max(abs(pitch[arm][position] - pitch["stock"][position]) for position in (0, 2))
                                   for arm in (first, second)]])
        else:
            acoustic.append([0., np.nan, np.nan])
            neighbor.append([0., np.nan, np.nan])
        for model in RECOGNIZERS:
            stock_edits = arms["stock"]["normalized"][model]["word_edits"]
            lexical[model].append([0., *[arms[arm]["normalized"][model]["word_edits"] - stock_edits for arm in (first, second)]])
    return np.asarray(values), np.asarray(acoustic), np.asarray(neighbor), {k: np.asarray(v) for k, v in lexical.items()}


def select_side(fit, score, audit, prefix, sign):
    curves, acoustic, neighbor, lexical = curve_anchors(fit, score, audit, (prefix, sign))
    voiced = np.isfinite(acoustic[:, 1:]).all(axis=1)
    if not voiced.any():
        raise ValueError(f"no training waveform has both measured pitch commands for {prefix}")
    if np.any(np.diff(curves, axis=1) <= 0):
        raise ValueError(f"original out-of-fold response curves must be monotone for {prefix}")
    rows = []
    for requested in (abs(amount) for amount in REVIEW_AMOUNTS.values() if amount * sign > 0):
        inverse = np.asarray([np.interp(requested, response, KNOTS) for response in curves])
        for weight in WEIGHTS:
            adjusted = requested + weight * (inverse - requested)
            response = interpolate(acoustic[voiced], adjusted[voiced])
            rows.append({"requested_st": requested * sign, "weight": weight, "acoustic_pairs": int(voiced.sum()),
                         "registered": len(curves), "mean_absolute_pitch_error_st": float(np.abs(response - requested).mean()),
                         "mean_max_neighbor_shift_st": float(interpolate(neighbor[voiced], adjusted[voiced]).mean()),
                         "normalized_excess_word_edits": {name: float(interpolate(costs, adjusted).sum())
                                                           for name, costs in lexical.items()}})
    baseline = {row["requested_st"]: row for row in rows if not row["weight"]}
    reports = []
    for weight in WEIGHTS:
        settings = [row for row in rows if row["weight"] == weight]
        # Guard each request and each independent recognizer against the same raw-command baseline.
        accepted = all(row["mean_max_neighbor_shift_st"] <= baseline[row["requested_st"]]["mean_max_neighbor_shift_st"] + 1e-9
                       and all(cost <= baseline[row["requested_st"]]["normalized_excess_word_edits"][name] + 1e-9
                               for name, cost in row["normalized_excess_word_edits"].items()) for row in settings)
        reports.append({"weight": weight, "accepted": accepted,
                        "mean_pitch_error_st": float(np.mean([row["mean_absolute_pitch_error_st"] for row in settings])),
                        "requested_levels": settings})
    chosen = min((row for row in reports if row["accepted"]), key=lambda row: (row["mean_pitch_error_st"], row["weight"]))
    return chosen["weight"], reports


def run(args):
    fit = read_pinned(args.fit, args.fit_sha256)
    score = read_pinned(args.score, fit["score_sha256"])
    audit = read_pinned(args.audit, args.audit_sha256)
    audited_cases = audit["cases"][args.audit_dataset]
    if score["directive_pitch_probe"].get("review_fit_sha256"):
        raise ValueError("the retention fit requires the measured command grid from training")
    weights, reports = {}, {}
    for step, (key, sign) in enumerate((("down", -1), ("up", 1)), 1):
        weights[key], reports[key] = select_side(fit, score, audited_cases, key, sign)
        print(f"progress {step}/2 {key}", flush=True)
    review = {}
    for key, requests in fit["reserved_interpolation"].items():
        review[key] = {}
        for name, original in requests.items():
            want = original["desired_st"]
            weight = weights["down" if want < 0 else "up"]
            review[key][name] = {"desired_st": want, "calibrated_command_st": want + weight * (original["calibrated_command_st"] - want),
                                 "saturated": bool(original["saturated"] and weight == 1.)}
    write_json(args.out, {"scope": "Training-only interpolation of actual spoken retention and acoustic response. Estimates require waveform confirmation.",
                          "source_sha256": digest(Path(__file__)), "response_fit_sha256": args.fit_sha256,
                          "retention_audit_sha256": args.audit_sha256,
                          "retention_audit_dataset": args.audit_dataset,
                          "registration_sha256": fit["registration_sha256"], "weights": weights, "reports": reports,
                          "reserved_interpolation": review})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("fit", "score", "audit", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fit", "audit"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--audit-dataset", default="calibration",
                     help="Dataset key in the pinned transcript audit (default: calibration)")
    run(cli.parse_args())
