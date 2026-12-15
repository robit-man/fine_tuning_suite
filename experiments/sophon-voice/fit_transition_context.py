"""Check if native periodicity and phone context transfer to training-only provider attack labels."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from fit_interior_attacks import FEATURES, errors, features, mass
from label_transition_context import CLASSES

CONTEXT_FEATURES = [
    "periodicity_before",
    "periodicity_after",
    "vowel_share_before",
    "vowel_share_after",
    "tilt_before",
    "tilt_after",
    "previous_phone_class",
    "initial_phone_class",
]
CATEGORIES = (*CLASSES, "unknown")


def predictors(row):
    context = row["context"]
    values = features(row)
    for name in ("periodicity", "vowel_share", "tilt"):
        values.extend(context[side][name] for side in ("before", "after"))
    for key in ("previous", "initial"):
        if context[key] not in CATEGORIES:
            raise ValueError("Invalid phone class for interior prediction")
        values.extend(float(context[key] == label) for label in CATEGORIES)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite native context")
    return np.array(values)


def regress(human, synthetic, human_share, penalty):
    rows = human if human_share == 1 else human + synthetic
    weights = (
        mass(human) if human_share == 1 else np.r_[mass(human) * human_share, mass(synthetic) * (1 - human_share)]
    )
    x = np.stack([predictors(row) for row in rows])
    y = np.array([r["reference"] for r in rows])
    if not 0 < human_share <= 1 or not np.isclose(weights.sum(), 1) or not np.isfinite(y).all() or penalty <= 0:
        raise ValueError("Invalid weights, reference, or regularization")
    mean = weights @ x
    scale = np.sqrt(weights @ (x - mean) ** 2).clip(min=1e-8)
    z = (x - mean) / scale
    a = z.T * weights
    beta = np.linalg.solve(a @ z + penalty * np.eye(z.shape[1]), a @ (y - weights @ y))
    return {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "intercept": float(weights @ y),
        "weights": beta.tolist(),
        "human_examples": len(human),
        "synthetic_examples": len(rows) - len(human),
        "families": sorted({r["family"] for r in rows}),
    }


def predict(model, row):
    return float(model["intercept"] + (predictors(row) - model["mean"]) / model["scale"] @ model["weights"])


def crossfit(human, samples, plan):
    if {r["family"] for r in human} & {r["family"] for r in samples}:
        raise ValueError("Overlapping training families")
    folds = {name: {} for name in plan["arms"]}
    predictions = {name: [] for name in plan["arms"]}
    groups = sorted({r["family"] for r in samples})
    for i, group in enumerate(groups, 1):
        train = [r for r in samples if r["family"] != group]
        test = [r for r in samples if r["family"] == group]
        for name, share in plan["arms"].items():
            model = regress(human, train, share, plan["penalty"])
            folds[name][group] = model
            for row in test:
                predictions[name].append(
                    {
                        **{k: row[k] for k in ("family", "word", "position", "pair", "constant", "strong")},
                        "observed": row["reference"],
                        "native": row["native"]["high_delta_db"],
                        "estimate": predict(model, row),
                        "initial": row["context"]["initial"],
                    }
                )
        print(f"{i}/{len(groups)} family {group} held separately", flush=True)
    return predictions, folds


def evaluate(rows):
    full = errors(rows)
    strong = [r for r in rows if r["strong"]]
    loud = errors(strong)
    w = mass(rows)
    obs = np.array([r["observed"] for r in rows])
    pred = np.array([r["estimate"] for r in rows])
    x, y = obs - w @ obs, pred - w @ pred
    norm = float(np.sqrt((w @ x**2) * (w @ y**2)))
    corr = float(w @ (x * y) / norm) if norm > 1e-12 else None

    def group(key):
        return {label: errors([r for r in rows if r[key] == label]) for label in sorted({r[key] for r in rows})}

    families = group("family")
    worse = [name for name, d in families.items() if d["estimate"] > d["native"]]
    gates = {
        "beats_native_mae": full["estimate"] < full["native"],
        "beats_constant_mae": full["estimate"] < full["constant"],
        "positive_association": corr is not None and corr > 0,
        "preserve_strong_mae": loud["estimate"] <= loud["native"],
        "no_family_regression": not worse,
    }
    return {
        "n": len(rows),
        "strong_n": len(strong),
        "mae_db": full,
        "strong_mae_db": loud,
        "correlation": corr,
        "family_mae_db": families,
        "initial_mae_db": group("initial"),
        "worse": worse,
        "gates": gates,
        "passes": all(gates.values()),
    }


def bind(data, old):
    # Protect against a changed denominator or a shifted strong-example threshold.
    prior = {(r["pair"], r["position"]): r for r in old["predictions"]}
    if len(prior) != len(old["predictions"]):
        raise ValueError("Duplicate prior prediction")
    selected = []
    for r in data["diagnostic"]:
        if r["position"] == 0:
            continue
        ref = prior.pop((r["pair"], r["position"]))
        if (
            ref["family"] != r["family"]
            or ref["word"] != r["word"]
            or ref["observed"] != r["provider"]["high_delta_db"]
            or ref["native"] != r["native"]["high_delta_db"]
        ):
            raise ValueError("Changed native or provider values")
        selected.append({**r, "reference": ref["observed"], "constant": ref["constant"], "strong": ref["strong"]})
    if prior:
        raise ValueError("Missing original observations")
    return selected


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    if (
        plan["features"] != FEATURES + CONTEXT_FEATURES
        or plan["arms"] != {"human": 1.0, "mixed": 0.5}
        or plan["primary"] != "mixed"
    ):
        raise ValueError("Unsupported experiment")
    files = read_pinned(args.inputs, plan["inputs_sha256"])
    data = read_pinned(args.labels, args.labels_sha256)
    if data["plan_sha256"] != args.plan_sha256:
        raise ValueError("Changed label plan")
    source = files["previous"]
    previous = read_pinned(Path(source["path"]), source["sha256"])
    samples = bind(data, previous)
    predictions, folds = crossfit(data["human"], samples, plan)
    stats = {key: evaluate(rows) for key, rows in predictions.items()}
    ref = plan["reference"]
    for result in stats.values():
        if (
            result["n"] != ref["interior"]
            or result["strong_n"] != ref["strong"]
            or len(result["family_mae_db"]) != ref["folds"]
            or list(result["gates"]) != plan["gates"]
        ):
            raise ValueError("Missing evaluation cases or checks")
        for metric in ("mae_db", "strong_mae_db"):
            for anchor in ("constant", "native"):
                if not np.isclose(result[metric][anchor], previous[metric][anchor], atol=1e-10, rtol=0):
                    raise ValueError("Reference comparison changed")
    write_json(
        args.out,
        {
            "plan_sha256": args.plan_sha256,
            "labels_sha256": args.labels_sha256,
            "code_sha256": digest(Path(__file__)),
            "scope": plan["scope"],
            "primary": plan["primary"],
            "passes": stats[plan["primary"]]["passes"],
            "results": stats,
            "predictions": predictions,
            "folds": folds,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("inputs", "plan", "labels", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    for key in ("plan-sha256", "labels-sha256"):
        cli.add_argument("--" + key, required=True)
    run(cli.parse_args())
