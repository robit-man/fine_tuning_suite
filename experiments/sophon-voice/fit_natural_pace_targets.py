"""Fit ordinary sentence-gap timing from registered original human recordings."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from sklearn.model_selection import GroupKFold

from audit_opening_breath import read_pinned, write_json
from fit_native_cadence_targets import fit_context
from fit_native_segment_pause import CLOCKS, gap_at, keyed_word_spans
from training_suite.sophon_segment_pacing import STOCK_GAP_S, boundary_features, context_offset


def observations(panel, ctc, whisper, registration):
    planned = registration["groups"][panel["cohort"]]
    expected = {(reader, row["script_sha256"]): row for reader in planned["readers"] for row in planned["scripts"]}
    received = {(row["speaker"], row["script_sha256"]): row for row in panel["review"]}
    if expected.keys() != received.keys() or len(received) != len(panel["review"]):
        raise ValueError("The ordinary-pacing clocks need the exact registered cohort")
    for key, source in expected.items():
        row = received[key]
        if source["text"] != row["annotation"] or source["boundaries"] != row["boundaries"]:
            raise ValueError("Original timing text or boundary positions changed")
    clocks = keyed_word_spans(panel, ctc, whisper)
    found, missing = [], []
    for row in panel["review"]:
        for cut in row["boundaries"]:
            identity = {key: row[key] for key in ("parent", "speaker", "script_sha256")}
            gaps = {name: gap_at(clocks[row["parent"]][name], cut["right_word"]) for name in CLOCKS}
            record = {**identity, "boundary": cut, "observed_seconds": gaps}
            if any(gap is None for gap in gaps.values()):
                missing.append(record)
                continue
            descriptors = boundary_features("ordinary", cut["kind"], cut["segment_words"], cut["number"])
            found.append({**record, "features": descriptors})
    return found, missing


def train(rows):
    script = [row["script_sha256"] for row in rows]
    targets = np.asarray([np.mean(list(row["observed_seconds"].values())) - STOCK_GAP_S for row in rows])
    features = [row["features"] for row in rows]
    by_script = defaultdict(list)
    for key, target in zip(script, targets, strict=True):
        by_script[key].append(target)
    constant = median(median(values) for values in by_script.values())
    vectorizer, model = fit_context(features, targets, script)
    return {
        "ordinary_median": {"features": [], "coefficients": [], "intercept": float(constant)},
        "text_context": {"features": vectorizer.get_feature_names_out().tolist(),
                         "coefficients": model.coef_.tolist(), "intercept": float(model.intercept_)},
    }


def predict(row, parameters):
    return STOCK_GAP_S + context_offset(row["features"], parameters)


def crossfit(rows):
    scripts = [row["script_sha256"] for row in rows]
    predictions = {"stock": np.full(len(rows), STOCK_GAP_S),
                   "ordinary_median": np.zeros(len(rows)), "text_context": np.zeros(len(rows))}
    for fitting, held in GroupKFold(n_splits=4).split(rows, groups=scripts):
        fitted = train([rows[index] for index in fitting])
        for index in held:
            for name, parameters in fitted.items():
                predictions[name][index] = predict(rows[index], parameters)
    return predictions


def errors(rows, predictions):
    results = {}
    for name, predictions in predictions.items():
        results[name] = {}
        for scope in ("all", "later"):
            errors_by_script = defaultdict(list)
            for row, predicted in zip(rows, predictions, strict=True):
                if scope == "all" or row["boundary"]["number"] > 0:
                    errors_by_script[row["script_sha256"]].append(
                        [abs(predicted - row["observed_seconds"][clock]) for clock in CLOCKS])
            if not errors_by_script:
                raise ValueError("The paced reading cohort contains no later timing observations")
            script_means = [np.mean(values, axis=0) for values in errors_by_script.values()]
            results[name][scope] = dict(zip(CLOCKS, np.mean(script_means, axis=0).tolist(), strict=True))
    return results


def advancement(metrics):
    baseline = [metrics["stock"][scope][clock] for scope in ("all", "later") for clock in CLOCKS]
    ranks = []
    for name, measured in metrics.items():
        if name == "stock":
            continue
        candidate = [measured[scope][clock] for scope in ("all", "later") for clock in CLOCKS]
        if all(new < old for new, old in zip(candidate, baseline, strict=True)):
            ranks.append((max(new / old for new, old in zip(candidate, baseline, strict=True)), name))
    return min(ranks)[1] if ranks else None


def fit(args):
    plan, panel, ctc, whisper = (read_pinned(getattr(args, name), getattr(args, f"{name}_sha256"))
                                 for name in ("registration", "manifest", "ctc", "whisper"))
    cohort = "held" if args.fit_evidence else "fit"
    if (panel["cohort"] != cohort or panel["registration_sha256"] != args.registration_sha256
            or ctc["input_sha256"] != args.manifest_sha256 or whisper["ctc_sha256"] != args.ctc_sha256):
        raise ValueError("Use the registered original clocks for the selected cohort")
    rows, missing = observations(panel, ctc, whisper, plan)
    scripts = {row["script_sha256"] for row in rows}
    later = [row for row in rows if row["boundary"]["number"] > 0]
    minimum_scripts, minimum_later = (4, 12) if cohort == "fit" else (3, 8)
    if (len(scripts) < minimum_scripts or len(later) < minimum_later
            or len({row["script_sha256"] for row in later}) < minimum_scripts):
        raise ValueError("Insufficient original timing coverage for the registered pacing comparison")
    parameters = None
    if args.fit_evidence:
        trained = read_pinned(args.fit_evidence, args.fit_evidence_sha256)
        name, parameters = trained["selected"], trained["parameters"]
        if (trained["inputs"]["registration"] != args.registration_sha256 or trained["cohort"] != "fit"
                or not name or not parameters):
            raise ValueError("Held scoring requires the frozen passing fit from the same registration")
        predictions = {"stock": np.full(len(rows), STOCK_GAP_S), name: [predict(row, parameters) for row in rows]}
    else:
        predictions = crossfit(rows)
    metrics = errors(rows, predictions)
    selected = advancement(metrics)
    if selected is None:
        parameters = None
    elif cohort == "fit":
        parameters = train(rows)[selected]
    write_json(args.out, {
        "scope": "Absolute human timing on recorded regular speech. Style and native replay gates are evaluated separately.",
        "cohort": cohort, "fit_evidence_sha256": args.fit_evidence_sha256,
        "inputs": {name: getattr(args, f"{name}_sha256") for name in ("registration", "manifest", "ctc", "whisper")},
        "selection": "Advance only when both clocks improve against stock on all and later boundaries. Select by worst relative error.",
        "recordings": len(panel["review"]), "scripts": len(scripts), "later_measured": len(later),
        "readers": sorted({row["speaker"] for row in rows}), "metrics_seconds": metrics, "selected": selected,
        "parameters": parameters, "omitted": missing,
        "predictions": [{**row, "predicted_seconds": {name: float(values[index]) for name, values in predictions.items()}}
                        for index, row in enumerate(rows)],
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "manifest", "ctc", "whisper"):
        parser.add_argument(f"--{name}", required=True, type=Path)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--fit-evidence", type=Path)
    parser.add_argument("--fit-evidence-sha256")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if bool(args.fit_evidence) != bool(args.fit_evidence_sha256):
        parser.error("Provide both --fit-evidence and --fit-evidence-sha256 for the held comparison")
    fit(args)
