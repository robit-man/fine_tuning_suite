"""Learn a causal two-state voicing filter on the pinned Whisper fitting speech."""

from argparse import ArgumentParser
from dataclasses import dataclass
from math import exp, log
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import read_pinned, write_json
from compare_whisper_guard_history import native_examples
from fit_whisper_voicing_guard import MIN_VOICED_RECALL, voicing_counts
from whisper_guard_features import MEL_FRAME_MS, EnvelopeState, band_texture, difference, with_history


SYMMETRIC = {str(value): (value, value) for value in (0., .25, .5, 1.)}
ASYMMETRIC = {"0.0": (0., 0.), "0.125/0.25": (.125, .25), "0.125/0.5": (.125, .5),
              "0.25/0.5": (.25, .5), "0.25/1.0": (.25, 1.)}


@dataclass
class Frames:
    features: np.ndarray
    truth: np.ndarray
    eligible: np.ndarray
    active: np.ndarray
    start: np.ndarray
    steady: np.ndarray
    scripts: np.ndarray
    voices: np.ndarray

    def subset(self, mask):
        return Frames(*(column[mask] for column in vars(self).values()))


def samples(registry, anchor):
    columns = [[] for _ in range(8)]
    floor, margin = anchor["activity_floor_log_mel"], anchor["inactive_log_mel_margin"]
    decay = np.exp(-MEL_FRAME_MS / anchor["selected_time_ms"])
    for voice, group, context, levels, truth, eligible in native_examples(registry):
        texture, _ = with_history(band_texture(context), anchor["history_frames"])
        envelope = difference(context[:, :80], levels, decay, floor, margin, EnvelopeState())
        features = np.column_stack((texture, envelope))
        active = levels >= np.maximum(floor, np.maximum.accumulate(levels) - margin)
        start = np.r_[True, ~active[:-1]] | ~active
        steady = np.r_[False, eligible[1:] & eligible[:-1] & (truth[1:] == truth[:-1])]
        rows = (features, truth, eligible, active, start, steady, np.full(len(truth), group), np.full(len(truth), voice))
        for destination, value in zip(columns, rows, strict=True):
            destination.append(value)
    return Frames(*(np.concatenate(column) for column in columns))


def learn(frames):
    data = frames.subset(frames.eligible)
    _, cells = np.unique(np.column_stack((data.scripts, data.voices)), axis=0, return_inverse=True)
    weights = 1 / np.bincount(cells)[cells]
    scale = StandardScaler().fit(data.features, sample_weight=weights)
    model = LogisticRegression(C=.5, max_iter=300)
    model.fit(scale.transform(data.features), data.truth, sample_weight=weights / weights.mean())
    coefficients = model.coef_[0] / scale.scale_
    intercept = float(model.intercept_[0] - scale.mean_ @ coefficients)
    previous = np.r_[False, frames.truth[:-1]]
    retained_pair = ~frames.start & frames.eligible & np.r_[False, frames.eligible[:-1]]
    probabilities = {}
    for label, key in ((False, "enter"), (True, "retain")):
        observed = retained_pair & (previous == label)
        probabilities[key] = float((1 + frames.truth[observed].sum()) / (2 + observed.sum()))
    probabilities["prior"] = float((1 + data.truth.sum()) / (2 + len(data.truth)))
    return coefficients, intercept, probabilities


def continuity(scores, active, start, probabilities, amount, unvoiced_amount=None):
    unvoiced_amount = amount if unvoiced_amount is None else unvoiced_amount
    if amount == unvoiced_amount == 0.:
        return scores
    result = scores.copy()
    prior, enter, retain = (probabilities[key] for key in ("prior", "enter", "retain"))
    prior_odds = log(prior / (1. - prior))
    belief = prior
    for index, (emission, live, reset) in enumerate(zip(scores, active, start, strict=True)):
        if not live:
            belief = prior
            continue
        if not reset:
            predict = enter + (retain - enter) * belief
            adjustment = log(predict / (1. - predict)) - prior_odds
            weight = amount if adjustment >= 0. else unvoiced_amount
            result[index] = emission + weight * adjustment
        belief = 1. / (1. + exp(-max(-60., min(60., result[index]))))
    return result


def predict(data, model, profiles):
    weights, bias, probabilities = model
    scores = np.einsum("fi,i->f", data.features, weights, dtype=np.float64) + bias
    return {name: continuity(scores, data.active, data.start, probabilities, *weights)
            for name, weights in profiles.items()}


def calibrate(data, profiles):
    predicted = {name: np.empty(len(data.truth), dtype=np.float64) for name in profiles}
    eligible = data.subset(data.eligible)
    for learn_idx, test_idx in GroupKFold(n_splits=4).split(eligible.features, eligible.truth, groups=eligible.scripts):
        train = np.isin(data.scripts, eligible.scripts[learn_idx])
        test = np.isin(data.scripts, eligible.scripts[test_idx])
        model = learn(data.subset(train))
        for name, scores in predict(data.subset(test), model, profiles).items():
            predicted[name][test] = scores
    thresholds = {}
    for amount, scores in predicted.items():
        positives = [np.sort(scores[data.eligible & data.truth & (data.voices == name)]) for name in np.unique(data.voices)]
        if any(not len(voice) for voice in positives):
            raise ValueError("Each fitting voice needs measurable voiced frames")
        thresholds[amount] = min(float(voice[-int(np.ceil(len(voice) * MIN_VOICED_RECALL))]) for voice in positives)
    return thresholds, learn(data)


def counts(data, retained):
    eligible = data.eligible
    selected = retained[eligible]
    result = voicing_counts(data.truth[eligible], selected)
    steady = data.steady[eligible]
    stable_pairs = int(steady.sum())
    guard_changes = int((steady & np.r_[False, selected[1:] != selected[:-1]]).sum())
    return {**result, "stable_label_pairs": stable_pairs, "guard_changes": guard_changes,
            "voiced_recall": result["voiced_retained"] / result["voiced_frames"],
            "unvoiced_protection": result["unvoiced_protected"] / result["unvoiced_frames"]}


def fit(args):
    registry = read_pinned(args.registration, args.registration_sha256)
    anchor = read_pinned(args.envelope, args.envelope_sha256)
    if anchor["registration_sha256"] != args.registration_sha256 or not anchor["selected_time_ms"]:
        raise ValueError("Use the previous sealed envelope result from the same fitting inventory")
    data = samples(registry, anchor)
    if np.count_nonzero(data.eligible) != anchor["frames"]:
        raise ValueError("Preserve the exact acoustic fitting frame denominator")
    profiles = ASYMMETRIC if args.asymmetric else SYMMETRIC
    omitted = {profile: {} for profile in profiles}
    for name in np.unique(data.voices):
        testing = data.voices == name
        threshold, model = calibrate(data.subset(~testing), profiles)
        held = data.subset(testing)
        for profile, scores in predict(held, model, profiles).items():
            omitted[profile][str(name)] = counts(held, scores >= threshold[profile])
        print(f"Completed continuity fits omitting {name}", flush=True)
    reference = anchor["results"][str(anchor["selected_time_ms"])]
    if omitted["0.0"] != reference["omitted"]:
        raise ValueError("The exact relative-envelope reference did not reproduce")
    result = {amount: {
        "omitted": values,
        "worst_voiced_recall": min(row["voiced_recall"] for row in values.values()),
        "worst_unvoiced_protection": min(row["unvoiced_protection"] for row in values.values()),
        "stable_guard_change_rate": sum(row["guard_changes"] for row in values.values())
        / sum(row["stable_label_pairs"] for row in values.values()),
    } for amount, values in omitted.items()}
    eligible = [name for name in profiles if name != "0.0"
                and result[name]["worst_voiced_recall"] >= reference["worst_voiced_recall"]
                and result[name]["worst_unvoiced_protection"] >= reference["worst_unvoiced_protection"]
                and result[name]["stable_guard_change_rate"] < reference["stable_guard_change_rate"]]
    chosen = min(eligible, key=lambda name: (result[name]["stable_guard_change_rate"], profiles[name]), default=None)
    parameters = None
    if chosen is not None:
        threshold, (weights, bias, probabilities) = calibrate(data, profiles)
        if (weights.tolist() != reference["gate"]["coef"] or bias != reference["gate"]["intercept"]
                or threshold["0.0"] != reference["gate"]["threshold"]):
            raise ValueError("Full fitting control did not reproduce the sealed relative-envelope coefficients")
        positive, negative = profiles[chosen]
        parameters = {"coef": weights.tolist(), "intercept": bias, "threshold": threshold[chosen],
                      "probabilities": probabilities, "voiced_amount": positive, "unvoiced_amount": negative}
    write_json(args.out, {
        "scope": "Causal voicing persistence from original fitting mels and stock labels. Omit each conditioning voice entirely.",
        "inputs": {"envelope_sha256": args.envelope_sha256, "registration_sha256": args.registration_sha256},
        "frames": anchor["frames"], "profiles": profiles, "selected_continuity": chosen, "results": result, "parameters": parameters,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("registration", "envelope"):
        cli.add_argument(f"--{name}", type=Path, required=True)
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--asymmetric", action="store_true")
    fit(cli.parse_args())
