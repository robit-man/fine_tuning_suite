"""Fit local acoustic controls for low-frequency energy in unvoiced word gaps."""

import os
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, write_json
from audit_pause_context import energy, read_clip, regions
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

LAGS = 3


class PauseContext(nn.Module):
    """Use bounded context inside one ready vocoder window."""

    def __init__(self, joint, ahead=0):
        super().__init__()
        self.joint = joint
        if ahead not in (0, 3):
            raise ValueError("Invalid context")
        self.ahead = ahead
        width = 80 * (1 + int(joint))
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.net = nn.Sequential(nn.Linear(width * (LAGS + ahead), 48), nn.SiLU(), nn.Linear(48, 1))

    def inputs(self, clip):
        mel = torch.from_numpy(clip["mel"].T).float()
        x = torch.cat([mel, torch.from_numpy(clip["features"].T).float()], 1) if self.joint else mel
        if x.shape[1] != len(self.mean) or not torch.isfinite(x).all():
            raise ValueError("Invalid incoming sequence")
        # Repeat the first frame only at the true utterance boundary.
        padded = torch.cat((x[:1].expand(LAGS - 1, -1), x, x[-1:].expand(self.ahead, -1)))
        return padded.unfold(0, LAGS + self.ahead, 1).transpose(1, 2)

    def forward(self, x):
        z = ((x - self.mean) / self.scale).clamp(-6, 6)
        return self.net(z.flatten(1)).flatten()


def reference(clip, wave):
    gap, core, speech = regions(clip["labels"], clip["sites"])
    unvoiced = core & (clip["pitch"] <= 10)
    target = unvoiced & (energy(wave)["peak_hz"] <= 125)
    return {"gap": gap, "speech": speech, "target": target, "sites": clip["sites"][::2], "unvoiced": unvoiced}


def evidence(plan, split):
    root = Path(plan["capture"])
    source = read_pinned(root / "summary.json", plan["summary"])
    if source["plan_sha256"] != plan["source_plan"] or source["exact"] != 128:
        raise ValueError("Unverified native schedule")
    records = [r for r in source["records"] if r["split"] == split]
    if len(records) != {"train": 64, "validation": 32, "held": 32}[split]:
        raise ValueError("Incomplete split")
    return records


def dataset(plan, split):
    if split not in ("train", "validation"):
        raise ValueError("Reserve the final group")
    items = []
    for row in evidence(plan, split):
        clip, wave = read_clip(Path(plan["capture"]), row)
        items.append((row["id"], clip, reference(clip, wave)))
    return items


def flatten(model, items):
    x = torch.cat([model.inputs(clip) for _, clip, _ in items])
    masks = {k: np.concatenate([r[k] for _, _, r in items]) for k in items[0][-1]}
    masks["utterance"] = np.concatenate([np.full(len(r["gap"]), i) for i, (_, _, r) in enumerate(items)])
    return x, masks


def cutoff(scores, protected, limit):
    values = np.sort(scores[protected])[::-1]
    if not len(values) or not 0 <= limit < 1 or not np.isfinite(values).all():
        raise ValueError("Invalid calibration scores")
    # Use strict greater-than at inference so ties cannot exceed the budget.
    return float(values[int(len(values) * limit)])


def report(scores, threshold, masks):
    active = scores > threshold
    valid = masks["target"]

    def groups(mask):
        return set(zip(masks["utterance"][mask].tolist(), masks["sites"][mask].tolist(), strict=True))

    sites = len(groups(valid))
    found = len(groups(active & valid))
    result = {
        "frames": len(scores),
        "active": int(active.sum()),
        "sites": sites,
        "found": found,
        "targets": int(valid.sum()),
        "correct": int((valid & active).sum()),
    }
    for tag, mask in (("speech", masks["speech"]), ("outside", ~masks["gap"])):
        result[tag] = {
            "frames": int(mask.sum()),
            "hits": int((active & mask).sum()),
            "fraction": float(active[mask].mean()),
        }
    result["checks"] = {
        "speech": result["speech"]["fraction"] <= 0.001,
        "outside": result["outside"]["fraction"] <= 0.005,
        "coverage": sites > 0 and found >= 0.25 * sites,
    }
    return result


def load_detector(folder, summary, arm):
    path = folder / (arm + ".safetensors")
    if digest(path) != summary["weights"][arm] or summary["code_sha256"] != digest(Path(__file__)):
        raise ValueError("Changed detector")
    model = PauseContext(arm == "joint", summary.get("ahead", 0))
    model.load_state_dict(load_file(path))
    return model.eval(), summary["cutoffs"][arm]


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Use CPU only")
    plan = read_pinned(args.plan, args.plan_sha256)
    if plan["kind"] != "pause_detector_v1" or plan["primary"] != "joint" or plan["lags"] != LAGS:
        raise ValueError("Unknown detector")
    torch.set_num_threads(2)
    torch.manual_seed(plan["seed"])
    args.out.mkdir(mode=0o700)
    items = dataset(plan, "train")
    calibration = set(plan["calibration"])
    train = [r for r in items if r[0] not in calibration]
    calibrate = [r for r in items if r[0] in calibration]
    if len(train) != 48 or len(calibrate) != 16:
        raise ValueError("Unknown calibration scripts")
    models = {k: PauseContext(k == "joint", plan.get("ahead", 0)) for k in ("mel", "joint")}
    batches = {}
    for key, m in models.items():
        x, masks = flatten(m, train)
        m.mean.copy_(x[:, LAGS - 1].mean(0))
        m.scale.copy_(x[:, LAGS - 1].std(0).clamp_min(0.05))
        batches[key] = x
    y = torch.tensor(masks["target"], dtype=torch.float32)
    optimizer = torch.optim.AdamW([p for m in models.values() for p in m.parameters()], lr=plan["lr"])
    pos = (y == 1).nonzero().flatten()
    neg = (y == 0).nonzero().flatten()
    for step in range(plan["steps"]):
        idx = torch.cat((pos[torch.randint(len(pos), (64,))], neg[torch.randint(len(neg), (448,))]))
        optimizer.zero_grad(set_to_none=True)
        losses = [F.binary_cross_entropy_with_logits(m(batches[k][idx]), y[idx]) for k, m in models.items()]
        sum(losses).backward()
        optimizer.step()
        print(f"{step + 1}/{plan['steps']} mel={losses[0].item():.5f} joint={losses[1].item():.5f}", flush=True)
    weights, thresholds, calibration_metrics = {}, {}, {}
    with torch.no_grad():
        for k, m in models.items():
            x, mask = flatten(m.eval(), calibrate)
            scores = m(x).numpy()
            threshold = max(cutoff(scores, mask["speech"], 0.00025), cutoff(scores, ~mask["gap"], 0.0025), 0.0)
            thresholds[k] = threshold
            calibration_metrics[k] = report(scores, threshold, mask)
            path = args.out / (k + ".safetensors")
            save_file(m.state_dict(), path)
            weights[k] = digest(path)
        print("validation started", flush=True)
        validation = dataset(plan, "validation")
        results = {}
        for k, m in models.items():
            x, mask = flatten(m, validation)
            results[k] = report(m(x).numpy(), thresholds[k], mask)
    write_json(
        args.out / "fit.json",
        {
            "plan_sha256": args.plan_sha256,
            "code_sha256": digest(Path(__file__)),
            "weights": weights,
            "ahead": plan.get("ahead", 0),
            "cutoffs": thresholds,
            "training_ids": [r[0] for r in train],
            "calibration": calibration_metrics,
            "validation": results,
            "primary": plan["primary"],
        },
    )
    print("validation complete", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
