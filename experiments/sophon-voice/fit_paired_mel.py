"""Fit a streaming acoustic residual on matched synthetic and human speech features."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import audit_paired_mel as audit
import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, write_json
from safetensors.torch import save_file
from torch import nn

GUARDS = ("frication", "consonant", "uncertain", "quiet")
LEVEL = audit.LEVEL


def geometry(centers):
    bins = np.flatnonzero((centers >= 3000) & (centers < 7000))
    if (
        len(centers) != 80
        or len(bins) != 19
        or not np.all(np.diff(centers) > 0)
        or bins[0] < 4
        or bins[-1] + 4 >= 80
    ):
        raise ValueError("Unsupported filterbank")
    return bins


def curvature(levels, bins):
    """Log amplitude in three channels relative to the two adjacent groups of three."""
    x = np.asarray(levels, dtype=np.float64)
    if x.shape[-1] != 80 or not np.isfinite(x).all():
        raise ValueError("Expected finite log mel values")
    region = bins[:, None] + np.arange(-1, 2)
    return LEVEL * (
        x[..., region] - (x[..., region - 3] + x[..., region + 3]) / 2
    ).mean(-1)


def supervision(levels, bins, limit, signed=False):
    measured = curvature(levels, bins)
    # Allow natural peaks. Only reduce a local peak where the two bandwidths agree.
    excess = measured[:, :2].min(1) - measured[:, 2:].max(1)
    target = np.minimum(excess - 1, measured[:, 0]).clip(0, limit)
    if signed:
        shortfall = measured[:, 2:].min(1) - measured[:, :2].max(1)
        target -= np.minimum(shortfall - 1, -measured[:, 0]).clip(0, limit)
    return target


def history(x, take):
    if x.ndim != 2 or x.shape[1] != 80 or take.shape != (len(x),) or not len(x):
        raise ValueError("Invalid frame clock")
    previous = torch.cat((x[:1], x[:-1]))
    same = torch.cat((take[:1], take[:-1])) == take
    return torch.cat(((x + 5) / 4, (x - previous) * same[:, None] / 2), dim=1)


class MelResidual(nn.Module):
    def __init__(self, centers, limit, quiet=None, signed=False, margin=0.25):
        super().__init__()
        self.register_buffer("bins", torch.tensor(geometry(centers), dtype=torch.long))
        self.register_buffer(
            "quiet",
            None if quiet is None else torch.as_tensor(quiet, dtype=torch.float32),
        )
        self.limit = limit
        self.net = nn.Sequential(
            nn.Linear(160, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, len(self.bins)),
        )
        self.signed = signed
        self.margin = margin
        nn.init.constant_(self.net[-1].bias, 0 if signed else -3.0)

    def response(self, x):
        logits = self.net(x)
        output = (logits.tanh() if self.signed else logits.sigmoid()) * self.limit
        if self.quiet is None:
            return output
        peak = 4 * x[:, :80].amax(1, keepdim=True) - 5
        return output * torch.sigmoid((peak - self.quiet - self.margin) * 8)

    def forward(self, mel, strength=1.0):
        if (
            mel.ndim != 3
            or mel.shape[1] != 80
            or not mel.shape[2]
            or not 0 <= strength <= 1
        ):
            raise ValueError("Expected a valid mel sequence and strength")
        if strength == 0:
            return mel
        x = mel.transpose(1, 2).reshape(-1, 80).float()
        take = torch.arange(len(mel), device=x.device).repeat_interleave(mel.shape[2])
        db = self.response(history(x, take))
        change = torch.zeros_like(x).index_copy(1, self.bins, db)
        return (
            (x - change * (strength / LEVEL))
            .view(len(mel), -1, 80)
            .transpose(1, 2)
            .to(mel)
        )


def dataset(folder, plan):
    record = read_pinned(folder / "profile/summary.json", plan["profile"])
    origin = read_pinned(folder / "profile-plan.json", record["plan_sha256"])
    root = Path(origin["previous"])
    targets = read_pinned(root / "targets.json", plan["targets"])
    path = folder / "profile/profiles.npz"
    if (
        record["code_sha256"] != digest(Path(audit.__file__))
        or not record["passes"]
        or tuple(record["channels"]) != audit.CHANNELS
        or digest(path) != record["profiles_sha256"]
    ):
        raise ValueError("Unsupported paired features")
    with np.load(path, allow_pickle=False) as profiles:
        centers = profiles["centers"]
        levels = profiles["levels"]
    bins = geometry(centers)
    teacher = supervision(
        levels, bins, plan["max_db"], plan["kind"] == "paired_mel_signed_v1"
    )
    reference = audit.contrast(levels[:, 2], centers)
    paired = defaultdict(list)
    for i, r in enumerate(record["rows"]):
        paired[r["native_sha256"], r["frame"]].append(i)
    if len(levels) != len(record["rows"]):
        raise ValueError("Unmatched reference observations")
    families = sorted({r["family"] for r in targets["rows"]})
    folds = {
        k: i % plan["folds"]
        for i, k in enumerate(
            np.random.default_rng(plan["seed"]).permutation(families).tolist()
        )
    }
    features, goals, labels = [], [], defaultdict(list)
    for i, item in enumerate(targets["rows"]):
        n, pin = item["frames"], item["sha256"]
        path = root / "native" / (pin + ".npz")
        if digest(path) != item["mel_sha256"]:
            raise ValueError("Changed mel")
        with np.load(path, allow_pickle=False) as f:
            x = f["mel"].T.copy()
        if x.shape != (n, 80) or not np.isfinite(x).all():
            raise ValueError("Invalid training take")
        features.append(x)
        y = np.zeros((n, len(bins)), np.float32)
        flags = {
            k: np.zeros(n, bool)
            for k in (*GUARDS, "positive", "first", "later", "other_consonant")
        }
        for k, indices in item["masks"].items():
            if k in flags:
                flags[k][indices] = True
        ref = np.full(n, np.nan)
        for j in range(n):
            ids = paired.pop((pin, j), [])
            if not ids:
                continue
            rows = [record["rows"][q] for q in ids]
            if (
                len(
                    {
                        (r["family"], r["index"], r["phone"], r["symbol"], r["class"])
                        for r in rows
                    }
                )
                != 1
                or rows[0]["family"] != item["family"]
                or not np.all(levels[ids, 0] == x[j])
            ):
                raise ValueError("Inconsistent repeated label")
            key = rows[0]["class"]
            ref[j] = np.median(reference[ids])
            if key == "consonant":
                flags["other_consonant"][j] = not flags["consonant"][j]
            else:
                flags[key][j] = True
                if not any(flags[k][j] for k in GUARDS):
                    y[j] = np.median(teacher[ids], axis=0)
        for key, mask in flags.items():
            labels[key].append(mask)
        labels["take"].append(np.full(n, i))
        labels["fold"].append(np.full(n, folds[item["family"]]))
        labels["reference"].append(ref)
        goals.append(y)
    if paired:
        raise ValueError("Unused supervision")
    masks = {k: np.concatenate(v) for k, v in labels.items()}
    if (masks["positive"] & ~masks["first"]).any() or masks["positive"].sum() != 22:
        raise ValueError("Changed onset supervision")
    return np.vstack(features), np.vstack(goals), masks, centers, folds


def evaluate(x, change, masks, centers):
    if not np.isfinite(change).all() or change.shape != (
        len(x),
        len(geometry(centers)),
    ):
        raise ValueError("Invalid predicted change")
    candidate = x.astype(np.float64)
    candidate[:, geometry(centers)] -= change / LEVEL
    before = np.abs(audit.contrast(x, centers) - masks["reference"])
    after = np.abs(audit.contrast(candidate, centers) - masks["reference"])
    scores, protected, checks = {}, {}, {}
    for k in ("positive", "first", "later"):
        m = masks[k]
        if not m.any() or not np.isfinite(before[m]).all():
            raise ValueError("Missing target")
        diff = before[m] - after[m]
        scores[k] = {
            "n": int(m.sum()),
            "before": float(before[m].mean()),
            "after": float(after[m].mean()),
            "gain": float(diff.mean()),
            "improved": int((diff >= 0.5).sum()),
            "worse": int((diff <= -0.5).sum()),
        }
        checks[k] = (
            scores[k]["improved"] * 2 >= scores[k]["n"]
            if k == "positive"
            else scores[k]["gain"] >= 0.5
        )
    for k in (*GUARDS, "other_consonant"):
        v = np.abs(change[masks[k]]).max(1)
        stats = {
            "n": len(v),
            "max": float(v.max()),
            "p99": float(np.quantile(v, 0.99)),
            "above_1": int((v > 1).sum()),
        }
        protected[k] = stats
        checks[k] = stats["p99"] <= 1 and stats["max"] <= (0.3 if k == "quiet" else 2)
    return {
        "vowels": scores,
        "protected": protected,
        "checks": checks,
        "passes": all(checks.values()),
    }


def change_in_contrast(prediction):
    """Translate predicted channel reductions into log contrast reductions."""
    extended = nn.functional.pad(prediction, (4, 4))
    mean = extended.unfold(1, 3, 1).mean(-1)
    return mean[:, 3:-3] - (mean[:, :-6] + mean[:, 6:]) * 0.5


def train(x, y, masks, centers, plan, fold):
    torch.manual_seed(plan["seed"] + fold)
    keep = masks["fold"] != fold
    positive = keep & (masks["first"] | masks["later"])
    guarded = keep & np.logical_or.reduce(
        [masks[k] for k in (*GUARDS, "other_consonant")]
    )
    train_rows = positive | guarded
    x_train = x[train_rows]
    pos = torch.from_numpy(positive[train_rows])
    guard = torch.from_numpy(guarded[train_rows])
    initial = torch.from_numpy(masks["first"][train_rows])
    target = y[train_rows]
    signed = plan["kind"] == "paired_mel_signed_v1"
    bounded = signed or plan["kind"] == "paired_mel_bounded_v1"
    quiet = (x[keep & masks["quiet"], :80].max() * 4 - 5) if bounded else None
    model = MelResidual(
        centers,
        plan.get("limit_db", plan["max_db"]),
        quiet,
        signed,
        plan.get("quiet_margin", 0.25),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=plan["lr"])
    curve = []
    for step in range(plan["epochs"]):
        out = model.response(x_train)
        if bounded:
            residual = change_in_contrast(out) - target
            error = residual.square().mean(1) + 0.15 * (out - target).square().mean(1)
        else:
            error = (out - target).square().mean(1)
        cost = error[pos].mean() + 0.4 * error[initial].mean()
        prices = out[guard].abs().amax(1).square()
        loss = cost + 0.25 * prices.mean() + 0.12 * prices.topk(32).values.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == plan["epochs"] - 1:
            curve.append([step + 1, float(loss.detach())])
    with torch.no_grad():
        held = ~keep if fold < plan["folds"] else keep
        predictions = model.eval().response(x[held]).numpy()
    return (
        model,
        predictions,
        {
            "fold": fold,
            "curve": curve,
            "train": int(train_rows.sum()),
            "scored": int(held.sum()),
        },
    )


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    if (
        (plan["kind"], plan.get("limit_db"))
        not in (
            ("paired_mel_fit_v1", None),
            ("paired_mel_bounded_v1", 1),
            ("paired_mel_signed_v1", 1),
            ("paired_mel_signed_v1", 0.9),
        )
        or plan["folds"] != 5
        or plan["max_db"] != 4
        or plan["epochs"] != 160
    ):
        raise ValueError("Unregistered model")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    raw, target, masks, centers, folds = dataset(args.plan.parent, plan)
    x = history(torch.from_numpy(raw), torch.from_numpy(masks["take"]))
    predictions = np.full_like(target, np.nan)
    args.out.mkdir(mode=0o700)
    history_rows = []
    for fold in range(plan["folds"] + 1):
        model, out, metrics = train(
            x, torch.from_numpy(target), masks, centers, plan, fold
        )
        path = args.out / f"model-{fold}.safetensors"
        save_file(model.state_dict(), path)
        history_rows.append({**metrics, "sha256": digest(path)})
        if fold < plan["folds"]:
            predictions[masks["fold"] == fold] = out
        print(
            f"{fold + 1}/{plan['folds'] + 1} fold {fold} loss {metrics['curve'][-1][1]:.6f}",
            flush=True,
        )
    print("validation started", flush=True)
    for take in np.unique(masks["take"]):
        mel = torch.from_numpy(raw[masks["take"] == take].T[None])
        if not torch.equal(mel, model(mel, 0)):
            raise ValueError("Zero mismatch")
    score = evaluate(raw, predictions, masks, centers)
    path = args.out / "predictions.npz"
    np.savez_compressed(path, omitted=predictions, full=out, target=target, **masks)
    write_json(
        args.out / "fit.json",
        {
            "plan_sha256": args.plan_sha256,
            "code_sha256": digest(Path(__file__)),
            "scope": plan["scope"],
            "label_counts": {
                k: int(m.sum()) for k, m in masks.items() if m.dtype == bool
            },
            "families": folds,
            "fits": history_rows,
            "held_out": score,
            "train": evaluate(raw, out, masks, centers),
            "predictions_sha256": digest(path),
            "centers": centers.tolist(),
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
