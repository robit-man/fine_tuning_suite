"""Test whether native attack measurements predict natural high-band prominence on unseen training scripts."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from audit_opening_breath import digest, read_pinned, write_json

FEATURES = ["high_delta_db", "log_burst_ms", "log_step_ratio", "post_minus_pre_db"]


def mass(rows):
    """Avoid counting repeated variants of an individual word as independent words."""
    counts = Counter((row["family"], row["position"]) for row in rows)
    widths = Counter(group for group, _ in counts)
    if not counts:
        raise ValueError("Missing observations")
    return np.array([1 / (len(widths) * widths[r["family"]] * counts[r["family"], r["position"]]) for r in rows])


def features(row):
    x = row["native"]
    return [x["high_delta_db"], np.log(x["burst_ms"]), np.log(x["step_ratio"]), x["post_dbfs"] - x["pre_dbfs"]]


def fit(rows, penalty):
    w = mass(rows)
    x = np.array([features(r) for r in rows])
    y = np.array([r["provider"]["high_delta_db"] for r in rows])
    if not (np.isfinite(x).all() and np.isfinite(y).all() and penalty > 0):
        raise ValueError("Invalid observations or penalty")
    mean = w @ x
    scale = np.sqrt(w @ (x - mean) ** 2).clip(min=1e-8)
    z = (x - mean) / scale
    a = z.T * w
    coefs = np.linalg.solve(a @ z + penalty * np.eye(z.shape[1]), a @ (y - w @ y))
    # Training-only weighted empirical percentile, fixed independently of held targets.
    order = np.argsort(y)
    threshold = y[order[np.searchsorted(np.cumsum(w[order]), 0.75)]]
    return {
        "center": mean.tolist(),
        "scale": scale.tolist(),
        "weights": coefs.tolist(),
        "intercept": float(w @ y),
        "strong_db": float(threshold),
        "families": sorted({r["family"] for r in rows}),
    }


def predict(model, row):
    return float(
        model["intercept"] + (np.array(features(row)) - model["center"]) / model["scale"] @ model["weights"]
    )


def errors(rows):
    w = mass(rows)
    return {k: float(w @ [abs(r["observed"] - r[k]) for r in rows]) for k in ("native", "constant", "estimate")}


def evaluate(rows, penalty):
    groups = sorted({r["family"] for r in rows})
    if len(groups) < 3:
        raise ValueError("Need at least three independent families")
    folds = {}
    predictions = []
    for i, group in enumerate(groups, 1):
        model = fit([r for r in rows if r["family"] != group], penalty)
        held = []
        for row in rows:
            if row["family"] != group:
                continue
            target = row["provider"]["high_delta_db"]
            held.append(
                {
                    **{k: row[k] for k in ("family", "word", "position", "pair")},
                    "observed": target,
                    "strong": target >= model["strong_db"],
                    "native": row["native"]["high_delta_db"],
                    "constant": model["intercept"],
                    "estimate": predict(model, row),
                }
            )
        predictions.extend(held)
        folds[group] = {"model": model, "mae_db": errors(held)}
        print(f"{i}/{len(groups)} held family {group}, {len(held)} paired readings", flush=True)
    full = errors(predictions)
    strong = [r for r in predictions if r["strong"]]
    loud = errors(strong) if strong else None
    w = mass(predictions)
    obs = np.array([r["observed"] for r in predictions])
    pred = np.array([r["estimate"] for r in predictions])
    x, y = obs - w @ obs, pred - w @ pred
    norm = float(np.sqrt((w @ x**2) * (w @ y**2)))
    corr = float((w @ (x * y)) / norm) if norm > 1e-12 else None
    worse = [k for k, d in folds.items() if d["mae_db"]["estimate"] > d["mae_db"]["native"]]
    gates = {
        "beats_native_mae": full["estimate"] < full["native"],
        "beats_constant_mae": full["estimate"] < full["constant"],
        "positive_association": corr is not None and corr > 0,
        "preserve_strong_mae": loud is not None and loud["estimate"] <= loud["native"],
        "no_family_regression": not worse,
    }
    return {
        "n": len(rows),
        "families": len(folds),
        "strong_n": len(strong),
        "mae_db": full,
        "strong_mae_db": loud,
        "correlation": corr,
        "worse": worse,
        "gates": gates,
        "passes": all(gates.values()),
        "folds": folds,
        "predictions": predictions,
    }


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    data = read_pinned(args.source, plan["input_sha256"])
    if (
        plan["features"] != FEATURES
        or plan["subset"] != "internal"
        or plan["fold"] != "family"
        or plan["target"] != "provider_high_delta_db"
        or plan["strong_quantile"] != 0.75
        or plan["baselines"] != ["native", "training_mean"]
    ):
        raise ValueError("Unexpected target plan")
    rows = [r for r in data["observations"] if r["position"] > 0]
    if (
        len(rows) != len({(r["pair"], r["position"]) for r in rows})
        or len(rows) != data["result"]["interior"]["words"]
    ):
        raise ValueError("Duplicate or missing interior word")
    result = evaluate(rows, plan["penalty"])
    if list(result["gates"]) != plan["gates"]:
        raise ValueError("Incomplete gate registration")
    write_json(
        args.out,
        {"plan_sha256": args.plan_sha256, "code_sha256": digest(Path(__file__)), "scope": plan["scope"], **result},
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("plan", "source", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    run(cli.parse_args())
