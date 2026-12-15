"""Refine frozen training folds with a loss on the relative spectral shape of vowels."""

from argparse import ArgumentParser
from pathlib import Path

import fit_mel_articulation as art
import fit_paired_mel as fit
import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, write_json
from safetensors.torch import load_file, save_file


def parent(folder, plan):
    training = read_pinned(folder / "articulation/summary.json", plan["parent"])
    registration = read_pinned(
        folder / "articulation-plan.json", training["plan_sha256"]
    )
    baseline = read_pinned(folder / "reserve/fit.json", registration["baseline"])
    settings = read_pinned(folder / "reserve-plan.json", baseline["plan_sha256"])
    index = next((i for i, x in enumerate(training["results"]) if x["passes"]), None)
    if (
        not index
        or index != training["selected"]
        or digest(Path(art.__file__)) != plan["parent_source"]
        or plan["parent_source"] != training["code_sha256"]
        or digest(Path(fit.__file__)) != plan["base_source"]
        or plan["base_source"] != baseline["code_sha256"]
        or settings["kind"] != "paired_mel_signed_v1"
        or settings["folds"] != 5
        or training["results"][index]["strength"] != 0.2
        or training["results"][0]["changes"]["all"]["positions"] != 408
        or (plan["kind"], plan["penalties"])
        not in (
            ("paired_mel_vowel_refinement_v1", [0.5, 1.5, 4.5]),
            ("paired_mel_vowel_balanced_v1", [0.5, 1, 2]),
            ("paired_mel_vowel_robust_v1", [0.5, 1, 2]),
        )
        or plan["lr"] != 0.0006
        or plan["epochs"] != 80
    ):
        raise ValueError("Unverified articulation training or fold source")
    return (
        settings,
        baseline,
        training["results"][index],
        training["results"][0]["changes"],
        folder / "articulation" / str(index),
    )


def symbols(folder, settings, masks):
    profile = read_pinned(folder / "profile/summary.json", settings["profile"])
    plan = read_pinned(folder / "profile-plan.json", profile["plan_sha256"])
    targets = read_pinned(Path(plan["previous"]) / "targets.json", settings["targets"])
    positions = {
        r["sha256"]: np.flatnonzero(masks["take"] == i)
        for i, r in enumerate(targets["rows"])
    }
    labels = np.full(len(masks["take"]), "", dtype="U16")
    for r in profile["rows"]:
        if r["category"] != "vowel":
            continue
        t = positions[r["native_sha256"]][r["frame"]]
        if labels[t] not in ("", r["symbol"]):
            raise ValueError("Inconsistent vowel label")
        labels[t] = r["symbol"]
    if not np.array_equal(labels != "", masks["first"] | masks["later"]):
        raise ValueError("Missing vowel positions")
    return labels


def grouping(labels):
    """Linear averages over labeled positions, including only this training fold."""
    names = sorted(set(labels) - {""})
    if len(names) < 2:
        raise ValueError("Need multiple distinct vowel classes")
    rows = np.array([labels == name for name in names], dtype=np.float32)
    return names, torch.from_numpy(rows / rows.sum(axis=1, keepdims=True))


def vowel_loss(response, bands, groups):
    # A common spectral shift leaves the class differences unchanged.
    means = groups @ response
    movement = (means - means.mean(0)).square().mean()
    contrast = response @ bands
    excess = torch.relu(contrast.abs() - 0.8).square()
    return (groups @ excess).mean() + movement


def measure(response, labels, centers):
    selected = labels != ""
    names, g = grouping(labels[selected])
    values = response[selected].astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite acoustic change")
    contrast = np.abs(values @ art.contrast_weights(centers).double().numpy())
    means = g.double().numpy() @ values
    relative = np.sqrt(np.mean((means[:, None] - means[None, :]) ** 2, axis=2))

    def describe(v):
        return {
            "n": len(v),
            "large": int((v >= 1).sum()),
            "p90_db": float(np.quantile(v, 0.9)),
            "max_db": float(v.max()),
        }

    return {
        "all": describe(contrast),
        "worst_pair_rms_db": float(relative.max()),
        "classes": {key: describe(contrast[labels[selected] == key]) for key in names},
    }


def compare(before, after):
    if {k: r["n"] for k, r in before["classes"].items()} != {
        k: r["n"] for k, r in after["classes"].items()
    }:
        raise ValueError("Changed vowel inventory")
    return {
        "halved": 2 * after["all"]["large"] <= before["all"]["large"],
        "p90": after["all"]["p90_db"] < before["all"]["p90_db"],
        "relative": after["worst_pair_rms_db"] <= before["worst_pair_rms_db"],
    }


def balanced_error(prediction, target, first, later, robust=False):
    if not first.any() or not later.any() or (first & later).any():
        raise ValueError("Distinct initial and later vowels required")
    errors = (
        torch.nn.functional.smooth_l1_loss(prediction, target, reduction="none")
        if robust
        else (prediction - target.clamp(-0.8, 0.8)).square()
    )
    return (errors[first].mean() + errors[later].mean()) / 2


def refine(model, x, y, labels, vowels, masks, centers, plan, fold, penalty):
    keep = masks["fold"] != fold
    guarded = np.logical_or.reduce([masks[k] for k in (*fit.GUARDS, "other_consonant")])
    rows = keep & (guarded | (vowels != ""))
    inputs = x[rows]
    target = y[rows]
    pos = torch.from_numpy(vowels[rows] != "")
    initial = torch.from_numpy(masks["first"][rows])
    guard = torch.from_numpy(guarded[rows])
    weights = art.balance(labels[rows])
    bands = art.contrast_weights(centers)
    robust = plan["kind"] == "paired_mel_vowel_robust_v1"
    balanced = robust or plan["kind"] == "paired_mel_vowel_balanced_v1"
    center = int(torch.nonzero(bands > 0).flatten()[1])
    later = torch.from_numpy(masks["later"][rows])
    _, groups = grouping(vowels[rows][pos.numpy()])
    opt = torch.optim.AdamW(model.parameters(), lr=plan["lr"])
    curve = []
    for step in range(plan["epochs"]):
        out = model.response(inputs)
        residual = fit.change_in_contrast(out) - target
        error = residual.square().mean(1) + 0.15 * (out - target).square().mean(1)
        cost = error[pos].mean() + 0.4 * error[initial].mean()
        prices = out[guard].abs().amax(1).square()
        loss = cost + 0.25 * prices.mean() + 0.12 * prices.topk(32).values.mean()
        loss = (
            loss
            + 0.2 * ((out @ bands).square() @ weights)
            + (4.5 if balanced else penalty) * vowel_loss(out[pos], bands, groups)
        )
        if balanced:
            loss = loss + penalty * balanced_error(
                out @ bands, target[:, center], initial, later, robust
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == plan["epochs"] - 1:
            curve.append([step + 1, float(loss.detach())])
    return curve


def choose(rows):
    return min(
        (i for i, r in enumerate(rows) if r["passes"]),
        key=lambda i: rows[i]["vowels"]["omitted"]["worst_pair_rms_db"],
        default=None,
    )


def run(args):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    folder = args.plan.parent
    plan = read_pinned(args.plan, args.plan_sha256)
    settings, base, prior, control, path = parent(folder, plan)
    raw, y, masks, centers, folds = fit.dataset(folder, settings)
    labels = art.categories(folder, settings, masks)
    vowels = symbols(folder, settings, masks)
    if (
        folds != base["families"]
        or digest(path / "predictions.npz") != prior["predictions_sha256"]
    ):
        raise ValueError("Wrong training families")
    x = fit.history(torch.from_numpy(raw), torch.from_numpy(masks["take"]))
    with np.load(path / "predictions.npz", allow_pickle=False) as f:
        predictions = {k: f[k] for k in ("omitted", "full")}
        if any(not np.array_equal(f[k], v, equal_nan=True) for k, v in masks.items()):
            raise ValueError("Prior masks changed")
    before = {k: measure(t, vowels, centers) for k, t in predictions.items()}
    args.out.mkdir(mode=0o700)
    results = []
    for i, penalty in enumerate(plan["penalties"]):
        dest = args.out / str(i)
        dest.mkdir()
        omitted = np.full_like(y, np.nan)
        fits = []
        for fold in range(6):
            torch.manual_seed(settings["seed"] + fold)
            model = fit.MelResidual(
                centers, settings["limit_db"], 0, True, settings["quiet_margin"]
            )
            weights = path / f"model-{fold}.safetensors"
            if digest(weights) != prior["fits"][fold]["sha256"]:
                raise ValueError("Wrong parent fold")
            model.load_state_dict(load_file(weights))
            held = masks["fold"] == fold if fold < 5 else np.ones(len(x), bool)
            expected = predictions["omitted" if fold < 5 else "full"][held]
            with torch.no_grad():
                if not np.array_equal(model.response(x[held]).numpy(), expected):
                    raise ValueError("Wrong parent predictions")
            curve = refine(
                model,
                x,
                torch.from_numpy(y),
                labels,
                vowels,
                masks,
                centers,
                plan,
                fold,
                penalty,
            )
            out = dest / weights.name
            save_file(model.state_dict(), out)
            fits.append({"fold": fold, "sha256": digest(out), "curve": curve})
            with torch.no_grad():
                values = model.eval().response(x[held]).numpy()
                if fold < 5:
                    omitted[held] = values
            print(
                f"{6 * i + fold + 1}/18 penalty={penalty} fold={fold} loss={curve[-1][1]:.5f}",
                flush=True,
            )
        print(f"validation started {i}", flush=True)
        for take in np.unique(masks["take"]):
            mel = torch.from_numpy(raw[masks["take"] == take].T[None])
            if not torch.equal(mel, model(mel, 0)):
                raise ValueError("Disabled mismatch")
        scores = fit.evaluate(raw, omitted, masks, centers)
        full = fit.evaluate(raw, values, masks, centers)
        change = art.changes(omitted, labels, centers)
        consonant = art.checks(control, change)
        groups = {
            k: measure(v, vowels, centers)
            for k, v in (("omitted", omitted), ("full", values))
        }
        checks = {k: compare(before[k], v) for k, v in groups.items()}
        out = dest / "predictions.npz"
        np.savez_compressed(
            out, omitted=omitted, full=values, labels=labels, vowels=vowels, **masks
        )
        passed = (
            scores["passes"]
            and full["passes"]
            and all(consonant.values())
            and all(all(m.values()) for m in checks.values())
        )
        row = {
            "penalty": penalty,
            "fits": fits,
            "held_out": scores,
            "train": full,
            "changes": change,
            "consonant_checks": consonant,
            "vowels": groups,
            "vowel_checks": checks,
            "predictions_sha256": digest(out),
            "passes": passed,
        }
        results.append(row)
        write_json(dest / "fit.json", row)
        print(
            f"validation done {i} large={groups['omitted']['all']['large']} affected={change['all']['affected']} passes={passed}",
            flush=True,
        )
    write_json(
        args.out / "summary.json",
        {
            "code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
            "parent": before,
            "scope": plan["scope"],
            "results": results,
            "selected": choose(results),
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
