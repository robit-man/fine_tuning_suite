"""Train timing, excess energy and protected-speech estimates on the available frame history."""

import os
from argparse import ArgumentParser
from pathlib import Path

import fit_attack_selector as base
import fit_attack_transfer as transfer
import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, write_json
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F


def history(take, width):
    if take.ndim != 1 or not len(take) or width < 0 or (take[1:] < take[:-1]).any():
        raise ValueError("Need ordered recordings")
    positions = np.arange(len(take))
    first = np.maximum.accumulate(np.where(np.r_[True, take[1:] != take[:-1]], positions, 0))
    return np.maximum(first[:, None], positions[:, None] - np.arange(width, -1, -1))


def supervision(rows, mask):
    value = np.full(len(mask["take"]), np.nan, dtype=np.float32)
    for i, row in enumerate(rows):
        positions = np.flatnonzero(mask["take"] == i)
        if len(positions) != row["frames"]:
            raise ValueError("Different reference length")
        for event in row["events"]:
            at = positions[event["frame"]]
            if np.isfinite(value[at]) or not mask["paired"][at]:
                raise ValueError("Repeated or unregistered position")
            value[at] = min(event["excess_db"])
    if not np.array_equal(np.isfinite(value), mask["paired"]):
        raise ValueError("Incomplete paired differences")
    return value


class LocalHeads(nn.Module):
    def __init__(self, width, history_size):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.frame = nn.Sequential(nn.Linear(width, 48), nn.SiLU())
        self.combine = nn.Sequential(nn.Linear(48 * (history_size + 1), 64), nn.SiLU(), nn.Dropout(0.2))
        self.outputs = nn.Linear(64, 3)

    def forward(self, x):
        z = self.frame(((x - self.center) / self.scale).clamp(-6, 6))
        return self.outputs(self.combine(z.flatten(1)))


def assemble(features, masks, aux, excess, train, width):
    count = int(train.sum())
    x = np.concatenate([features[train], aux["x"]])
    which = np.r_[masks["take"][train], aux["take"] + int(masks["take"].max()) + 1]
    at = history(which, width)
    guard = np.r_[masks["guard"][train], aux["guard"]]
    vowel = np.r_[masks["vowel"][train], aux["positive"]] & ~guard
    y = base.adjacent(vowel, which) & ~guard
    binary = np.column_stack((y, guard)).astype(np.float32)
    weight = np.ones_like(binary)
    weight[vowel, 0] = 3.0
    weight[guard, 0] = 2.0
    for j in range(2):
        for state in (0, 1):
            group = binary[:, j] == state
            if not group.any():
                raise ValueError("Missing supervised class")
            weight[group, j] /= 2 * weight[group, j].sum() / len(y)
    regression = np.zeros((len(x), 2), np.float32)
    observed = np.flatnonzero(np.isfinite(excess[train]))
    if not len(observed):
        raise ValueError("No paired supervision")
    regression[observed, 0] = (excess[train][observed] / 10).clip(-3, 3)
    regression[observed, 1] = len(x) / len(observed)
    if regression[count:, 1].any():
        raise ValueError("Auxiliary examples cannot supply spectral targets")
    return tuple(torch.from_numpy(v) for v in (x, at, binary, weight, regression))


def objective(pred, binary, weight, regression):
    loss = F.binary_cross_entropy_with_logits(pred[:, :2], binary, weight=weight, reduction="none")
    delta = F.smooth_l1_loss(pred[:, 2], regression[:, 0], reduction="none") * regression[:, 1]
    return loss[:, 0].mean() + 0.5 * loss[:, 1].mean() + 0.25 * delta.mean()


@torch.inference_mode()
def predict(model, x, ids):
    model.eval()
    raw = torch.cat([model(x[b]) for b in ids.split(512)])
    if not torch.isfinite(raw).all():
        raise ValueError("Nonfinite detector")
    timing, guard = raw[:, :2].sigmoid().unbind(1)
    excess = raw[:, 2] * 10
    plain = timing * torch.sigmoid((excess - 3) / 6)
    return {
        k: v.numpy().astype(float)
        for k, v in {
            "protected": plain * (1 - guard),
            "plain": plain,
            "timing": timing,
            "guard_score": guard,
            "estimated_db": excess,
        }.items()
    }


def fit(x, mask, aux, excess, plan, fold, out):
    full = fold == 5
    inside = np.ones(len(x), bool) if full else (mask["fold"] != fold) & (mask["fold"] != (fold + 1) % 5)
    data, at, binary, weight, regression = assemble(x, mask, aux, excess, inside, plan["history"])
    torch.manual_seed(plan["seed"])
    model = LocalHeads(x.shape[1], plan["history"])
    model.center.copy_(data.mean(0))
    model.scale.copy_(data.std(0).clamp_min(1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for i in range(plan["epochs"]):
        for b in torch.randperm(len(data)).split(512):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(data[at[b]]), binary[b], weight[b], regression[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3, error_if_nonfinite=True)
            optimizer.step()
        print(f"{fold * plan['epochs'] + i + 1}/144 fold={fold} epoch={i + 1}", flush=True)
    values = torch.from_numpy(x)
    ids = torch.from_numpy(history(mask["take"], plan["history"]))
    scores = predict(model, values, ids)
    if full:
        save_file(model.state_dict(), str(out))
        clone = LocalHeads(x.shape[1], plan["history"])
        clone.load_state_dict(load_file(str(out)))
        copied = predict(clone, values, ids)
        for k, v in scores.items():
            np.testing.assert_array_equal(v, copied[k])
    return scores


def run(args):
    root = args.root
    plan = read_pinned(root / "local-plan.json", args.plan_sha256)
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or plan["kind"] != "attack_local_v1"
        or plan["primary"] != "protected"
        or (plan["epochs"], plan["history"]) != (24, 4)
    ):
        raise ValueError("Use the registered training protocol")
    torch.set_num_threads(4)
    previous = read_pinned(root / "transfer/fit.json", plan["transfer"])
    review = read_pinned(root / "review.json", plan["review"])
    if review["second_sha256"] != plan["transfer"] or previous["code_sha256"] != digest(Path(transfer.__file__)):
        raise ValueError("Different transfer experiment")
    prior = read_pinned(root / "transfer-plan.json", previous["plan_sha256"])
    original = read_pinned(root / "fit/fit.json", prior["prior"])
    inputs = read_pinned(root / "fit-plan.json", original["plan_sha256"])
    targets = read_pinned(root / "targets.json", inputs["targets"])
    features, mask, splits = base.load(root, inputs)
    if (
        splits != previous["folds"]
        or inputs["folds"] != 5
        or original["code_sha256"] != digest(Path(base.__file__))
    ):
        raise ValueError("Changed folds or input representation")
    aux = transfer.auxiliary(root, prior)
    excess = supervision(targets["rows"], mask)
    x = features["joint"]
    args.out.mkdir(mode=0o700)
    file = args.out / "weights.safetensors"
    details = {k: [] for k in ("protected", "plain")}
    outputs = {k + "_selected": np.zeros(len(x), bool) for k in details}
    for fold in range(5):
        scores = fit(x, mask, aux, excess, plan, fold, file)
        test = mask["fold"] == fold
        cal = mask["fold"] == (fold + 1) % 5
        for k, v in scores.items():
            outputs.setdefault(k, np.full(len(x), np.nan))[test] = v[test]
        for k, records in details.items():
            cut = base.cutoff(scores[k][cal], mask["guard"][cal], mask["near"][cal])
            outputs[k + "_selected"][test] = scores[k][test] > cut
            records.append({"test": fold, "calibration": (fold + 1) % 5, "cutoff": cut})
    fit(x, mask, aux, excess, plan, 5, file)
    arms = {
        k: {
            "folds": v,
            "threshold": base.cutoff(outputs[k], mask["guard"], mask["near"]),
            "crossfit": base.report(outputs[k + "_selected"], mask),
        }
        for k, v in details.items()
    }
    path = args.out / "predictions.npz"
    np.savez_compressed(path, **mask, **outputs)
    errors = {}
    for key in ("vowel", "consonant"):
        keep = mask[key]
        err = excess[keep] - outputs["estimated_db"][keep]
        errors[key] = {
            "n": int(keep.sum()),
            "mae": float(abs(err).mean()),
            "zero_mae": float(abs(excess[keep]).mean()),
        }
    write_json(
        args.out / "fit.json",
        {
            "code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
            "scope": plan["scope"],
            "folds": splits,
            "arms": arms,
            "passes": arms["protected"]["crossfit"]["passes"],
            "weights": digest(file),
            "predictions_sha256": digest(path),
            "error_db": errors,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
