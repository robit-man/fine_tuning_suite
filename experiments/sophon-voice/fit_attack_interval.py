"""Estimate a human attack range from held-script residuals and verify transfer on prior provider pairs."""

from argparse import ArgumentParser
from pathlib import Path

import fit_transition_context as point
import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from fit_interior_attacks import mass


def quantile(values, weights, q):
    x, w = np.asarray(values), np.asarray(weights)
    if (
        not len(x)
        or x.shape != w.shape
        or x.ndim != 1
        or not np.isfinite(x).all()
        or not np.isfinite(w).all()
        or np.any(w <= 0)
        or not 0 < q < 1
    ):
        raise ValueError("Invalid observations or probability")
    order = np.argsort(x)
    cumulative = w[order].cumsum()
    return float(x[order[np.searchsorted(cumulative, q * cumulative[-1])]])


def train(rows, penalty):
    groups = sorted({r["family"] for r in rows})
    if len(groups) < 3:
        raise ValueError("Need at least three calibration families")
    models = {name: point.regress([r for r in rows if r["family"] != name], [], 1.0, penalty) for name in groups}
    errors = [r["reference"] - point.predict(models[r["family"]], r) for r in rows]
    weights = mass(rows)
    interval = [quantile(errors, weights, q) for q in (0.25, 0.75)]
    strong = quantile([r["reference"] for r in rows], weights, 0.75)
    return {"model": point.regress(rows, [], 1.0, penalty), "residual_quartiles": interval, "strong_cut": strong}


def project(raw, center, quartiles):
    low, high = quartiles
    if low > high or not np.isfinite([raw, center, low, high]).all():
        raise ValueError("Invalid calibrated interval")
    return min(center + high, max(center + low, raw))


def sample(row, fit, previous=None):
    if row["family"] in fit["model"]["families"]:
        raise ValueError("Scoring a training family")
    original = row["native"]["high_delta_db"]
    center = point.predict(fit["model"], row)
    observed = row["reference"]
    if previous is not None and (
        previous["observed"] != observed
        or previous["native"] != original
        or previous["family"] != row["family"]
        or not np.isclose(center, previous["estimate"], atol=1e-10, rtol=0)
    ):
        raise ValueError("Original point prediction changed")
    return {
        **{k: row[k] for k in ("pair", "family", "word", "position")},
        "observed": observed,
        "initial": row["context"]["initial"],
        "native": original,
        "point": center,
        "strong": previous["strong"] if previous is not None else observed >= fit["strong_cut"],
        "constant": previous["constant"] if previous is not None else fit["model"]["intercept"],
        "estimate": project(original, center, fit["residual_quartiles"]),
    }


def nested(human, penalty):
    groups = sorted({r["family"] for r in human})
    models, predictions = {}, []
    for i, name in enumerate(groups, 1):
        model = train([r for r in human if r["family"] != name], penalty)
        models[name] = model
        predictions.extend(sample(r, model) for r in human if r["family"] == name)
        print(f"{i}/{len(groups) + 1} outer family {name}", flush=True)
    return models, predictions


def stats(rows):
    result = point.evaluate(rows)
    result["changed"] = sum(r["native"] != r["estimate"] for r in rows)
    result["point_mae_db"] = point.errors([{**r, "estimate": r["point"]} for r in rows])["estimate"]
    result["point_strong_db"] = point.errors([{**r, "estimate": r["point"]} for r in rows if r["strong"]])[
        "estimate"
    ]
    return result


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    labels = read_pinned(args.labels, plan["training"])
    baseline = read_pinned(args.baseline, plan["baseline"])
    if (
        baseline["labels_sha256"] != plan["training"]
        or baseline["code_sha256"] != plan["source"]
        or digest(Path(point.__file__)) != plan["source"]
        or plan["model"] != "human"
        or plan["quantiles"] != [0.25, 0.75]
    ):
        raise ValueError("Changed model or comparison")
    human = labels["human"]
    models, held = nested(human, plan["penalty"])
    model = train(human, plan["penalty"])
    old = baseline["predictions"]["human"]
    index = {(r["pair"], r["position"]): r for r in old}
    if len(index) != len(old):
        raise ValueError("Duplicate baseline")
    transferred = []
    for row in labels["diagnostic"]:
        if row["position"]:
            transferred.append(
                sample(
                    {**row, "reference": row["provider"]["high_delta_db"]},
                    model,
                    index.pop((row["pair"], row["position"])),
                )
            )
    if index or len(held) != len(human):
        raise ValueError("Incomplete evaluation")
    local = stats(held)
    evaluation = stats(transferred)
    tests = {
        **evaluation["gates"],
        "nested_human_improvement": local["gates"]["beats_native_mae"],
        "nested_human_strong": local["gates"]["preserve_strong_mae"],
        "observed_changes": min(local["changed"], evaluation["changed"]) > 0,
    }
    if list(tests) != plan["gates"]:
        raise ValueError("Different gates")
    write_json(
        args.out,
        {
            "scope": plan["scope"],
            "plan_sha256": args.plan_sha256,
            "code_sha256": digest(Path(__file__)),
            "model": model,
            "human": local,
            "provider": evaluation,
            "gates": tests,
            "passes": all(tests.values()),
            "folds": models,
            "human_predictions": held,
            "provider_predictions": transferred,
        },
    )
    print(f"{len(models) + 1}/{len(models) + 1} full training and transfer", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("plan", "labels", "baseline", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    run(cli.parse_args())
