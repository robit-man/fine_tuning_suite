"""Measure the vowel and consonant trade-off when protecting each manner of articulation."""

from argparse import ArgumentParser
from pathlib import Path

import fit_paired_mel as fit
import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, write_json
from safetensors.torch import save_file


def categories(folder, settings, masks):
    profile = read_pinned(folder / "profile/summary.json", settings["profile"])
    plan = read_pinned(folder / "profile-plan.json", profile["plan_sha256"])
    targets = read_pinned(Path(plan["previous"]) / "targets.json", settings["targets"])
    labels = np.full(len(masks["take"]), "", dtype="U32")
    offsets = {}
    for i, r in enumerate(targets["rows"]):
        idx = np.flatnonzero(masks["take"] == i)
        if r["sha256"] in offsets or len(idx) != r["frames"]:
            raise ValueError("Changed training positions")
        offsets[r["sha256"]] = idx
    for r in profile["rows"]:
        if r["class"] != "consonant":
            continue
        idx = offsets[r["native_sha256"]][r["frame"]]
        if labels[idx] not in ("", r["category"]):
            raise ValueError("Ambiguous phone")
        labels[idx] = r["category"]
    if not np.array_equal(labels != "", masks["consonant"] | masks["other_consonant"]):
        raise ValueError("Unmatched consonants")
    return labels


def balance(labels):
    """Give each represented consonant group equal total mass."""
    weights = np.zeros(len(labels), np.float32)
    for label in set(labels) - {""}:
        mask = labels == label
        weights[mask] = 1 / mask.sum()
    if not weights.any():
        raise ValueError("Missing consonant classes")
    return torch.from_numpy(weights / weights.sum())


def contrast_weights(centers):
    matrix = np.zeros((19, 80))
    matrix[:, fit.geometry(centers)] = np.eye(19)
    return torch.tensor(
        fit.audit.contrast(matrix / fit.LEVEL, centers), dtype=torch.float32
    )


def changes(change, labels, centers):
    absolute = np.abs(
        change.astype(np.float64) @ contrast_weights(centers).double().numpy()
    )
    if not np.isfinite(absolute).all():
        raise ValueError("Nonfinite contrast")

    def summary(values):
        return {
            "positions": len(values),
            "affected": int((values >= 0.5).sum()),
            "p90_db": float(np.quantile(values, 0.9)),
        }

    result = {k: summary(absolute[labels == k]) for k in sorted(set(labels) - {""})}
    return {"groups": result, "all": summary(absolute[labels != ""])}


def checks(before, after):
    if before["groups"].keys() != after["groups"].keys() or any(
        before["groups"][k]["positions"] != r["positions"]
        for k, r in after["groups"].items()
    ):
        raise ValueError("Changed class inventory")
    return {
        "halved": 2 * after["all"]["affected"] <= before["all"]["affected"],
        "count": all(
            r["affected"] <= before["groups"][k]["affected"]
            for k, r in after["groups"].items()
        ),
        "p90": all(
            r["p90_db"] <= before["groups"][k]["p90_db"]
            for k, r in after["groups"].items()
        ),
    }


def train(x, y, masks, centers, settings, labels, fold, strength):
    torch.manual_seed(settings["seed"] + fold)
    keep = masks["fold"] != fold
    vowels = keep & (masks["first"] | masks["later"])
    protected = keep & np.logical_or.reduce(
        [masks[k] for k in (*fit.GUARDS, "other_consonant")]
    )
    rows = vowels | protected
    inputs = x[rows]
    target = y[rows]
    pos = torch.from_numpy(vowels[rows])
    initial = torch.from_numpy(masks["first"][rows])
    guard = torch.from_numpy(protected[rows])
    weights = balance(labels[rows])
    bands = contrast_weights(centers)
    quiet = x[keep & masks["quiet"], :80].max() * 4 - 5
    model = fit.MelResidual(
        centers, settings["limit_db"], quiet, True, settings["quiet_margin"]
    )
    opt = torch.optim.AdamW(model.parameters(), lr=settings["lr"])
    curve = []
    for step in range(settings["epochs"]):
        out = model.response(inputs)
        residual = fit.change_in_contrast(out) - target
        error = residual.square().mean(1) + 0.15 * (out - target).square().mean(1)
        cost = error[pos].mean() + 0.4 * error[initial].mean()
        prices = out[guard].abs().amax(1).square()
        loss = cost + 0.25 * prices.mean() + 0.12 * prices.topk(32).values.mean()
        if strength:
            loss = loss + strength * ((out @ bands).square() @ weights)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == settings["epochs"] - 1:
            curve.append([step + 1, float(loss.detach())])
    with torch.no_grad():
        held = ~keep if fold < settings["folds"] else keep
        prediction = model.eval().response(x[held]).numpy()
    return model, prediction, curve


def run(args):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    folder = args.plan.parent
    plan = read_pinned(args.plan, args.plan_sha256)
    old = read_pinned(folder / "reserve/fit.json", plan["baseline"])
    settings = read_pinned(folder / "reserve-plan.json", old["plan_sha256"])
    source = folder / "reserve/predictions.npz"
    if (
        plan["kind"] != "paired_mel_articulation_v1"
        or plan["strengths"] != [0.2, 0.6, 1.8]
        or settings["kind"] != "paired_mel_signed_v1"
        or settings["folds"] != 5
        or old["code_sha256"] != digest(Path(fit.__file__))
        or old["predictions_sha256"] != digest(source)
    ):
        raise ValueError("Changed training reference")
    raw, y, masks, centers, folds = fit.dataset(folder, settings)
    labels = categories(folder, settings, masks)
    if folds != old["families"]:
        raise ValueError("Changed folds")
    x = fit.history(torch.from_numpy(raw), torch.from_numpy(masks["take"]))
    args.out.mkdir(mode=0o700)
    results = []
    for i, strength in enumerate([0, *plan["strengths"]]):
        dest = args.out / str(i)
        dest.mkdir()
        omitted = np.full_like(y, np.nan)
        runs = []
        for fold in range(6):
            model, prediction, curve = train(
                x, torch.from_numpy(y), masks, centers, settings, labels, fold, strength
            )
            path = dest / f"model-{fold}.safetensors"
            save_file(model.state_dict(), path)
            if not i and digest(path) != old["fits"][fold]["sha256"]:
                raise ValueError("Original weight file changed")
            runs.append({"sha256": digest(path), "fold": fold, "curve": curve})
            if fold < 5:
                omitted[masks["fold"] == fold] = prediction
            print(
                f"{i * 6 + fold + 1}/24 strength={strength} fold={fold} loss={curve[-1][1]:.5f}",
                flush=True,
            )
        print(f"validation started {i}", flush=True)
        if not i:
            with np.load(source, allow_pickle=False) as f:
                if not np.array_equal(f["omitted"], omitted) or not np.array_equal(
                    f["full"], prediction
                ):
                    raise ValueError("Original predictions changed")
        for take in np.unique(masks["take"]):
            mel = torch.from_numpy(raw[masks["take"] == take].T[None])
            if not torch.equal(mel, model(mel, 0)):
                raise ValueError("Disabled mismatch")
        scores = fit.evaluate(raw, omitted, masks, centers)
        full = fit.evaluate(raw, prediction, masks, centers)
        classes = changes(omitted, labels, centers)
        extra = checks(results[0]["changes"], classes) if i else {}
        path = dest / "predictions.npz"
        np.savez_compressed(
            path, omitted=omitted, full=prediction, labels=labels, **masks
        )
        row = {
            "strength": strength,
            "held_out": scores,
            "train": full,
            "changes": classes,
            "checks": extra,
            "fits": runs,
            "predictions_sha256": digest(path),
            "passes": bool(
                i and scores["passes"] and full["passes"] and all(extra.values())
            ),
        }
        results.append(row)
        write_json(dest / "fit.json", row)
        print(
            f"validation done {i} affected={classes['all']['affected']} passes={row['passes']}",
            flush=True,
        )
    selected = next((i for i, r in enumerate(results) if r["passes"]), None)
    write_json(
        args.out / "summary.json",
        {
            "code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
            "scope": plan["scope"],
            "results": results,
            "selected": selected,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
