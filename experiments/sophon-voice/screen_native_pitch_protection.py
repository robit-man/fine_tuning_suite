"""Calibrate a script-robust protection threshold for the frozen signed pitch fit."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_signed_pitch_policy import MAX_PROTECTED_ACTION_RATE, command_policy, report
from prepare_delivery_word_pitch import MATERIAL_SEMITONES
from register_native_pitch_support import word_frames


BOOTSTRAP_REPEATS = 1500
PROTECTION_CONFIDENCE = .9
ELIGIBILITY_QUANTILES = (.25, .5, .6, .7, .8, .9, .95)


def bind(fit, eligibility):
    if (fit["sources"]["trajectories"] != eligibility["trajectories_sha256"]
            or fit["sources"]["support"] != eligibility["support_sha256"]
            or fit["sources"]["tokenizer"] != eligibility["tokenizer_sha256"]
            or fit["registered"] != eligibility["registered"] or eligibility["excluded"]):
        raise ValueError("probabilities and signed predictions must use the same full registration")
    key = lambda row: (row["case"], row["word_index"])
    labels = {key(row): row for row in eligibility["rows"]}
    if len(labels) != len(eligibility["rows"]) or labels.keys() != {key(row) for row in fit["rows"]}:
        raise ValueError("protection calibration requires one probability for each registered fit row")
    probabilities = []
    for row in fit["rows"]:
        source = labels[key(row)]
        if any(row[field] != source[field] for field in ("cohort", "script_sha256", "style", "status")):
            raise ValueError("protection calibration changed the fit cohort or target label")
        probabilities.append(source["scores"]["observed_stock"])
    return np.asarray(probabilities)


def ready_features(summary, calls, windows, count, floor):
    available = summary.get("call")
    if available is None:
        return (0.,) * 11, False
    clock = [word_frames([window], count) for window in windows]
    f0 = {}
    for call in calls[:available + 1]:
        f0.update(enumerate(call["pitch_hz"], start=call["offset_frame"]))
    voiced = [np.asarray([12 * np.log2(f0[i]) for i in sorted(word) if f0.get(i, 0.) > floor]) for word in clock]
    left, focus, right = voiced
    neighbors = np.concatenate((left, right))
    coverage = [len(word & f0.keys()) / max(1, len(word)) for word in clock]
    voicing = [len(pitch) / max(1, len(word & f0.keys())) for pitch, word in zip(voiced, clock, strict=True)]
    relative = float(np.median(focus) - np.median(neighbors)) if len(focus) and len(neighbors) else 0.
    spread = float(np.quantile(focus, .8) - np.quantile(focus, .2)) if len(focus) else 0.
    slope = float(focus[-1] - focus[0]) if len(focus) else 0.
    return (*coverage, *voicing, relative, abs(relative), spread, slope,
            float(summary["mutable_focus_frames"] / summary["focus_frames"])), bool(len(focus) and len(neighbors))


def readiness_scores(args, fit, rows, training, reserved, scripts, status):
    ready = read_pinned(args.ready, args.ready_sha256)
    plan = read_pinned(args.trajectories, fit["sources"]["trajectories"])
    if (ready["trajectories_sha256"] != fit["sources"]["trajectories"]
            or ready["native_pcm_exact"] != len(plan["trajectories"]) or ready["sample_rate_hz"] != 24000
            or ready["hop_samples"] != 480):
        raise ValueError("eligibility must use exact native vocoder observations on the registered trajectories")
    features, usable = [], []
    for row in rows:
        key, position = row["case"], str(row["word_index"])
        example = plan["examples"][key]
        source = plan["trajectories"][example["trajectory"]]
        captured = ready["trajectories"][example["trajectory"]]
        if captured["waveform_sha256"] != source["waveform_sha256"]:
            raise ValueError(f"ready pitch comes from a different original waveform: {key}")
        values, observed = ready_features(ready["coverage"][key][position], captured["calls"],
                                          example["contexts"][position]["windows_s"],
                                          source["samples"] // ready["hop_samples"], ready["voiced_floor_hz"])
        features.append(values)
        usable.append(observed)
    features = np.asarray(features)
    usable = np.asarray(usable)
    styles = np.asarray([[row["style"] == style for style in fit["styles"]] for row in rows])
    labels = status == "available"

    def estimate(indices):
        scaler = StandardScaler().fit(features[indices])
        design = np.c_[styles, usable, scaler.transform(features)]
        return LogisticRegression(C=.25, max_iter=200).fit(design[indices], labels[indices]).predict_proba(design)[:, 1]

    scores = estimate(training)
    for learn, check in GroupKFold(n_splits=4).split(training, groups=scripts[training]):
        scores[training[check]] = estimate(training[learn])[training[check]]
    scores[~usable] = 0.
    return scores, {"observed_training": int(usable[training].sum()), "observed_reserved": int(usable[reserved].sum()),
                    "training_oof_roc_auc": float(roc_auc_score(labels[training], scores[training])),
                    "reserved_roc_auc": float(roc_auc_score(labels[reserved], scores[reserved]))}


def calibrate(requested, eligibility, status, scripts, residual, responses):
    thresholds = np.unique(np.r_[0., np.abs(requested)])
    initial = command_policy(requested, responses)
    amount_candidates = (np.abs(requested)[:, None] > thresholds[None, :]) & (initial[:, None] != 0)
    eligible_cutoffs = np.unique(np.r_[0., np.quantile(eligibility, ELIGIBILITY_QUANTILES)])
    protected = status != "available"
    material = np.abs(residual) >= MATERIAL_SEMITONES
    protected_scripts = np.unique(scripts[protected])
    groups = np.equal(protected_scripts[:, None], scripts[None, :]) & protected[None, :]
    groups = groups.astype(int)
    rng = np.random.default_rng(20261211)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=BOOTSTRAP_REPEATS)
    denominators = weights @ groups.sum(axis=1)
    change = np.abs(residual - responses[initial]) - np.abs(residual)
    candidates = []
    for cutoff in eligible_cutoffs:
        actions = amount_candidates & (eligibility[:, None] > cutoff)
        misses = weights @ (groups @ actions)
        upper = np.quantile(misses / denominators[:, None], PROTECTION_CONFIDENCE, axis=0)
        clean = np.flatnonzero(upper <= MAX_PROTECTED_ACTION_RATE)
        deltas = change[material] @ actions[material] / material.sum()
        selected = min(clean, key=lambda i: (deltas[i], actions[:, i].sum()))
        candidates.append({"minimum_amount_st": float(thresholds[selected]), "minimum_eligibility": float(cutoff),
                           "training_error_change_st": float(deltas[selected]), "training_actions": int(actions[:, selected].sum()),
                           "training_protected_commands": int((actions[:, selected] & protected).sum()),
                           "protected_rate_upper": float(upper[selected])})
    return min(candidates, key=lambda row: (row["training_error_change_st"], row["training_actions"])), candidates


def run(args):
    fit = read_pinned(args.fit, args.fit_sha256)
    eligibility = read_pinned(args.eligibility, args.eligibility_sha256)
    probabilities = bind(fit, eligibility)
    rows = fit["rows"]
    selected = fit["training_selected"]
    status = np.array([row["status"] for row in rows])
    scripts = np.array([row["script_sha256"] for row in rows])
    training = np.flatnonzero([row["cohort"] == "train" for row in rows])
    reserved = np.flatnonzero([row["cohort"] == "validation" for row in rows])
    if set(scripts[training]) & set(scripts[reserved]):
        raise ValueError("the protection calibration shares reserved scripts")
    readiness = None
    if args.ready:
        probabilities, readiness = readiness_scores(args, fit, rows, training, reserved, scripts, status)
    residual = np.asarray([row["human_st"] - row["stock_st"] for row in rows])
    levels = fit["levels"]
    responses = np.asarray([arm["median_response_st"] for arm in levels])
    reports = {}
    for step, name in enumerate(("neutral_target", selected), 1):
        requested = np.asarray([row["predictions"][name]["requested_st"] for row in rows])
        threshold, candidates = calibrate(requested[training], probabilities[training], status[training], scripts[training],
                                          residual[training], responses)
        action = command_policy(requested, responses, threshold["minimum_amount_st"])
        action[probabilities <= threshold["minimum_eligibility"]] = 0
        reports[name] = {"threshold": threshold, "threshold_comparisons": candidates,
                         "training_oof": report(residual[training], status[training], action[training], responses),
                         "reserved": report(residual[reserved], status[reserved], action[reserved], responses)}
        for index, row in enumerate(rows):
            row.setdefault("screened_actions", {})[name] = levels[action[index]]
            row["eligibility"] = float(probabilities[index])
        print(f"progress {step}/2 {name}", flush=True)
    guarded = reports[selected]["reserved"]
    protected = [guarded[name] for name in ("near_target", "protected_overlap")]
    material_error = guarded["material"]["mean_absolute_error_st"]
    stock_error = guarded["material"]["stock_mean_absolute_error_st"]
    neutral_error = fit["reports"]["neutral_target"]["reserved"]["material"]["mean_absolute_error_st"]
    admission = {"material_gain_against_stock": material_error < stock_error,
                 "material_gain_against_neutral": material_error < neutral_error,
                 "directional_coverage": all(guarded[sign]["intended_actions"] > guarded[sign]["opposite_actions"]
                                             for sign in ("rise", "fall")),
                 "protected_action_limit": (sum(group["commands"] for group in protected)
                                            <= MAX_PROTECTED_ACTION_RATE * sum(group["rows"] for group in protected))}
    write_json(args.out, {"scope": "Simulated held-script signed control with eligibility and amount thresholds fixed on training folds.",
                          "source_sha256": digest(Path(__file__)), "fit_sha256": args.fit_sha256,
                          "eligibility_sha256": args.eligibility_sha256, "selected": selected, "reports": reports,
                          "bootstrap_repeats": BOOTSTRAP_REPEATS, "bootstrap_protection_confidence": PROTECTION_CONFIDENCE,
                          "ready_sha256": args.ready_sha256, "readiness": readiness,
                          "original_neutral_material_error_st": neutral_error, "reserved_admission": admission,
                          "admitted": all(admission.values()), "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("fit", "eligibility"):
        cli.add_argument(f"--{name}", type=Path, required=True)
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--ready", type=Path)
    cli.add_argument("--ready-sha256")
    cli.add_argument("--trajectories", type=Path)
    args = cli.parse_args()
    ready = (args.ready, args.ready_sha256, args.trajectories)
    if any(ready) and not all(ready):
        cli.error("evaluating original vocoder readiness requires the observation digest and trajectory registration")
    run(args)
