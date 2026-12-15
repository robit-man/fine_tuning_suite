"""Verify the frozen signed speech correction on the auxiliary scripts, without paired teachers."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import audit_phone_repeat as repeat
import fit_paired_mel as fit
import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, write_json
from audit_pause_context import energy
from build_attack_targets import guards
from safetensors.torch import load_file


def articulation_settings(folder, plan, receipt):
    import fit_mel_articulation as training

    run = read_pinned(folder / "articulation/summary.json", plan["articulation"])
    registration = read_pinned(folder / "articulation-plan.json", run["plan_sha256"])
    old = read_pinned(folder / "reserve/fit.json", registration["baseline"])
    index = next((i for i, item in enumerate(run["results"]) if item["passes"]), None)
    if (
        run["code_sha256"] != digest(Path(training.__file__))
        or old["code_sha256"] != digest(Path(fit.__file__))
        or registration["kind"] != "paired_mel_articulation_v1"
        or not index
        or run["selected"] != index
        or run["results"][index] != receipt
        or receipt["strength"] != registration["strengths"][index - 1]
        or not all(
            training.checks(run["results"][0]["changes"], receipt["changes"]).values()
        )
    ):
        raise ValueError("Unqualified articulation candidate")
    return read_pinned(folder / "reserve-plan.json", old["plan_sha256"]), old["centers"]


def vowel_settings(folder, plan, receipt):
    import fit_mel_vowels as training

    name = plan["vowel_run"]
    if name not in ("refined", "balanced", "robust"):
        raise ValueError("Unknown vowel run")
    run = read_pinned(folder / name / "summary.json", plan["vowels"])
    stem = "vowels" if name == "refined" else name
    registration = read_pinned(folder / (stem + "-plan.json"), run["plan_sha256"])
    settings, baseline, _, control, _ = training.parent(folder, registration)
    index = training.choose(run["results"])
    if (
        run["code_sha256"] != digest(Path(training.__file__))
        or index is None
        or index != run["selected"]
        or run["results"][index] != receipt
        or registration["penalties"][index] != receipt["penalty"]
        or not all(training.art.checks(control, receipt["changes"]).values())
        or not all(
            all(training.compare(run["parent"][k], receipt["vowels"][k]).values())
            for k in ("omitted", "full")
        )
    ):
        raise ValueError("Unqualified vowel refinement")
    return settings, baseline["centers"]


def load_model(folder, plan):
    name = plan["model"]
    if plan["kind"] != "mel_residual_transfer_v1" or Path(name).name != name:
        raise ValueError("Unexpected fit")
    receipt = read_pinned(folder / name / "fit.json", plan["fit"])
    if "vowels" in plan:
        settings, bins = vowel_settings(folder, plan, receipt)
    elif "articulation" in plan:
        settings, bins = articulation_settings(folder, plan, receipt)
    else:
        if receipt["code_sha256"] != digest(Path(fit.__file__)):
            raise ValueError("Changed training code")
        settings = read_pinned(folder / (name + "-plan.json"), receipt["plan_sha256"])
        bins = receipt["centers"]
    if (
        settings["kind"] != "paired_mel_signed_v1"
        or not receipt["held_out"]["passes"]
        or not receipt["train"]["passes"]
    ):
        raise ValueError("Unqualified acoustic fit")
    path = folder / name / "model-5.safetensors"
    if len(receipt["fits"]) != 6 or receipt["fits"][-1]["sha256"] != digest(path):
        raise ValueError("Unverified weight file")
    centers = np.asarray(bins)
    model = fit.MelResidual(
        centers, settings["limit_db"], 0, True, settings["quiet_margin"]
    )
    model.load_state_dict(load_file(path))
    if not np.array_equal(model.bins.numpy(), fit.geometry(centers)):
        raise ValueError("Unexpected correction bands")
    return model.eval(), centers, settings


def predict(model, mel, ends):
    x = torch.from_numpy(mel[None])
    if not torch.equal(x, model(x, 0)):
        raise ValueError("Nonzero change when disabled")
    full = model(x)
    half = model(x, 0.5)
    untouched = torch.ones(80, dtype=torch.bool)
    untouched[model.bins] = False
    if (
        not torch.isfinite(full).all()
        or not torch.equal(x[:, untouched], full[:, untouched])
        or not torch.allclose(half, (x + full) / 2, rtol=0, atol=2e-6)
    ):
        raise ValueError("Unexpected strength response")
    errors = []
    if min(ends) < 1 or max(ends) != x.shape[2] or np.any(np.diff(ends) < 0):
        raise ValueError("Incomplete decoder schedule")
    for stop in np.unique(ends):
        prefix = x[:, :, :stop]
        errors.append(float((model(prefix) - full[:, :, :stop]).abs().max()))
    if max(errors) > 2e-6:
        raise ValueError("Correction depends on future frames")
    return full[0].numpy(), max(errors)


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    folder = args.plan.parent
    plan = read_pinned(args.plan, args.plan_sha256)
    model, centers, settings = load_model(folder, plan)
    summary = read_pinned(folder / "profile/summary.json", settings["profile"])
    origin = read_pinned(folder / "profile-plan.json", summary["plan_sha256"])
    root = Path(origin["previous"])
    prior = read_pinned(root / "within/repeat.json", origin["repeat"])
    original = read_pinned(root / "within/repeat-plan.json", prior["plan_sha256"])
    auxiliary = read_pinned(root / "extra/summary.json", original["extra"])
    other = read_pinned(root / "extra-plan.json", auxiliary["plan_sha256"])
    path = Path(other["context"]) / "capture"
    specs = read_pinned(path / "summary.json", other["context_capture"])
    files = {r["id"]: r for r in specs["records"] if r["split"] == "train"}
    results = []
    change, protected = defaultdict(list), defaultdict(list)
    for i, ((key, labels, x, wave), ref) in enumerate(
        zip(repeat.inputs(root, original), prior["records"], strict=True), 1
    ):
        source = path / (key + ".npz")
        if ref["id"] != key or digest(source) != files[key]["sha256"]:
            raise ValueError("Wrong take")
        with np.load(source, allow_pickle=False) as z:
            ends = z["windows"][:, 1]
        corrected, error = predict(model, x, ends)
        local = fit.audit.contrast(x.T, centers) - fit.audit.contrast(
            corrected.T, centers
        )
        amount = fit.LEVEL * np.abs(x - corrected).max(0)
        frication, uncertain = guards(
            len(amount), {"status": "aligned", "words": labels}, 0.5, 1
        )
        quiet = energy(wave)["speech_band"] < -50
        masks = {"frication": frication, "uncertain": uncertain, "quiet": quiet}
        positions = {}
        for k in ("first", "later", "consonant"):
            frames = [r["frame"] for r in ref["rows"] if r["class"] == k]
            change[k].extend(local[frames].tolist())
            positions[k] = local[frames].tolist()
            if k == "consonant":
                protected[k].extend(amount[frames].tolist())
        for k, mask in masks.items():
            protected[k].extend(amount[mask].tolist())
        results.append(
            {
                "id": key,
                "clock_error": error,
                "prefixes": len(np.unique(ends)),
                "reduction": positions,
                "frames": len(amount),
                "max_db": float(amount.max()),
            }
        )
        if i % 10 == 0 or i == 53:
            print(f"{i}/53 {key}", flush=True)
    guard = {
        k: {
            "count": len(v),
            "max": max(v),
            "p99": float(np.quantile(v, 0.99)),
            "above_0.3": sum(x > 0.3 for x in v),
        }
        for k, v in protected.items()
    }
    gains = {
        k: {
            "count": len(v),
            "median": float(np.median(v)),
            "mean": float(np.mean(v)),
            "reduced": sum(x >= 0.5 for x in v),
            "increased": sum(x <= -0.5 for x in v),
        }
        for k, v in change.items()
    }
    checks = {
        k: t["max"] <= (0.3 if k == "quiet" else 2) and t["p99"] <= 1
        for k, t in guard.items()
    }
    for k, n in (("first", 165), ("later", 984)):
        checks[k] = gains[k]["count"] == n and gains[k]["median"] >= 0.5
    write_json(
        args.out,
        {
            "plan_sha256": args.plan_sha256,
            "code_sha256": digest(Path(__file__)),
            "scope": plan["scope"],
            "profiles": gains,
            "protected": guard,
            "checks": checks,
            "passes": all(checks.values()),
            "records": results,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
