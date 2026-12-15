"""Test whether separately learning complete gaps improves safe acoustic coverage."""

import os
from argparse import ArgumentParser
from pathlib import Path

import fit_pause_window as window
import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from fit_pause_cursor import predict, tokenizer_for


def combine(gap, target):
    if gap.shape != target.shape or gap.ndim != 1 or not len(gap):
        raise ValueError("Incompatible supports")
    if any(not np.isfinite(x).all() or x.min() < 0 or x.max() > 1 for x in (gap, target)):
        raise ValueError("Invalid probabilities")
    return {"gap": gap, "joint": np.sqrt(gap * target)}


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    root = args.plan.parent
    parent = read_pinned(args.parent_fit, plan["parent"])
    protocol = read_pinned(root / "window-plan.json", parent["plan_sha256"])
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or plan["kind"] != "pause_support_v1"
        or plan["primary"] != "joint"
        or plan["folds"] != 4
        or parent["code_sha256"] != digest(Path(window.__file__))
        or any(plan[k] != v for k, v in protocol.items() if k not in ("kind", "primary", "scope"))
    ):
        raise ValueError("Changed training protocol")
    tok = tokenizer_for(plan)
    args.out.mkdir(mode=0o700)
    xs, masks = window.matrix(plan, "train", tok)
    scores, weights = {}, {}
    for i, name in enumerate(("target", "gap")):
        scores[name], weights[name] = window.fit_export(
            plan, xs["available"], masks, masks[name], args.out, name, i * 5
        )
    prior = parent["arms"]["available"]
    raw = scores["target"]
    reproduced = window.calibrate(raw, masks)
    if (
        weights["target"] != prior["weight_sha256"]
        or reproduced != prior["threshold"]
        or window.assess(raw, reproduced, masks) != prior["crossfit"]
    ):
        raise ValueError("Prior classifier or training decisions changed")
    result = {}
    for name, prob in combine(**scores).items():
        threshold = window.calibrate(prob, masks)
        result[name] = {"threshold": threshold, "crossfit": window.assess(prob, threshold, masks)}
    allowed = all(result["joint"]["crossfit"]["checks"].values())
    if allowed:
        print("validation started", flush=True)
        val, labels = window.matrix(plan, "validation", tok)
        fresh = {}
        for name in scores:
            with np.load(args.out / (name + ".npz"), allow_pickle=False) as f:
                fresh[name] = predict(dict(f), val["available"])
        for name, prob in combine(**fresh).items():
            result[name]["validation"] = window.assess(prob, result[name]["threshold"], labels)
    write_json(
        args.out / "fit.json",
        {
            "code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
            "weights": weights,
            "reproduced_threshold": reproduced,
            "arms": result,
            "opened_validation": allowed,
            "passes": allowed and all(result["joint"]["validation"]["checks"].values()),
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--parent-fit", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
