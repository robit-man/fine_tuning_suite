"""Transfer position supervision from disjoint native training scripts to paired excess detection."""

import os
from argparse import ArgumentParser
from pathlib import Path

import extend_attack_training as extra
import fit_attack_selector as detector
import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, write_json
from safetensors.torch import load_file, save_file
from sklearn.ensemble import ExtraTreesClassifier
from torch import nn


def auxiliary(root, plan):
    source = read_pinned(root / "extra/summary.json", plan["auxiliary"])
    registration = read_pinned(root / "extra-plan.json", source["plan_sha256"])
    if source["code_sha256"] != digest(Path(extra.__file__)) or registration["prior"] != plan["prior"]:
        raise ValueError("Auxiliary training inputs changed")
    rows = []
    for i, item in enumerate(source["records"]):
        path = root / "extra" / (item["id"] + ".npz")
        if digest(path) != item["pin"]:
            raise ValueError("Changed auxiliary feature matrix")
        with np.load(path, allow_pickle=False) as f:
            rows.append({**dict(f), "take": np.full(item["frames"], i)})
    batch = {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}
    batch["near"] = detector.adjacent(batch["positive"], batch["take"])
    if len(batch["x"]) != source["counts"]["frames"] or batch["positive"].sum() != source["counts"]["positives"]:
        raise ValueError("Different auxiliary sample counts")
    return batch


def weights(positive, guard, near):
    if (guard & positive).any() or not np.all(~positive | near):
        raise ValueError("Conflicting training masks")
    support = near & ~guard
    if not support.any() or support.all():
        raise ValueError("Both classes are required")
    weight = np.where(positive | guard, 3.0, 1.0)
    for label in (support, ~support):
        weight[label] /= weight[label].sum()
    return support, weight


def training(x, masks, auxiliary, idx):
    samples = np.vstack((x[idx], auxiliary["x"]))
    a = weights(*(masks[k][idx] for k in ("positive", "guard", "near")))
    b = weights(*(auxiliary[k] for k in ("positive", "guard", "near")))
    y, w = (np.concatenate((u, v)) for u, v in zip(a, b, strict=True))
    return samples, y, w / w.mean()


class Network(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.register_buffer("center", torch.zeros(size))
        self.register_buffer("scale", torch.ones(size))
        self.net = nn.Sequential(
            nn.Linear(size, 96), nn.SiLU(), nn.Dropout(0.2), nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(((x - self.center) / self.scale).clamp(-6, 6)).flatten()


def train_net(train, y, w, x, plan, path):
    torch.manual_seed(plan["seed"])
    tensor = torch.from_numpy(train)
    label = torch.from_numpy(y.astype(np.float32))
    weight = torch.from_numpy(w.astype(np.float32))
    model = Network(x.shape[1])
    model.center.copy_(tensor.mean(0))
    model.scale.copy_(tensor.std(0).clamp_min(1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(plan["epochs"]):
        model.train()
        for batch in torch.randperm(len(tensor)).split(512):
            optimizer.zero_grad(set_to_none=True)
            values = model(tensor[batch])
            loss = nn.functional.binary_cross_entropy_with_logits(values, label[batch], weight=weight[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3, error_if_nonfinite=True)
            optimizer.step()
    with torch.inference_mode():
        examples = torch.from_numpy(x)
        p = model.eval()(examples).sigmoid().numpy()
        if path is not None:
            save_file(model.state_dict(), path)
            clone = Network(x.shape[1])
            clone.load_state_dict(load_file(path))
            np.testing.assert_array_equal(clone.eval()(examples).sigmoid().numpy(), p)
    return p.astype(float)


def train_trees(train, y, w, x, plan, path):
    model = ExtraTreesClassifier(
        n_estimators=plan["trees"], random_state=plan["seed"], max_depth=18, min_samples_leaf=3, n_jobs=3
    ).fit(train, y, sample_weight=w)
    state = detector.cursor.forest_state(model)
    if path is not None:
        np.savez_compressed(path, **state)
        with np.load(path, allow_pickle=False) as f:
            state = dict(f)
    p = detector.cursor.predict(state, x)
    np.testing.assert_allclose(p, model.predict_proba(x)[:, 1], rtol=1e-12, atol=1e-12)
    return p


def run(args):
    plan = read_pinned(args.root / "transfer-plan.json", args.plan_sha256)
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or plan["kind"] != "onset_transfer_v1"
        or plan["primary"] != "mlp"
    ):
        raise ValueError("Use the registered CPU experiment")
    torch.set_num_threads(4)
    before = read_pinned(args.root / "fit/fit.json", plan["prior"])
    base = read_pinned(args.root / "fit-plan.json", before["plan_sha256"])
    if before["code_sha256"] != digest(Path(detector.__file__)):
        raise ValueError("Changed feature extractor")
    features, masks, folds = detector.load(args.root, base)
    if folds != before["folds"]:
        raise ValueError("Changed assessment split")
    prior = args.root / "fit/predictions.npz"
    if digest(prior) != before["predictions_sha256"]:
        raise ValueError("Unverified baseline")
    with np.load(prior, allow_pickle=False) as f:
        if any(not np.array_equal(v, f[k]) for k, v in masks.items()):
            raise ValueError("Changed target or guard")
    x = features["joint"]
    aux = auxiliary(args.root, plan)
    args.out.mkdir(mode=0o700)
    models, outputs = {}, {}
    for j, (key, train, suffix) in enumerate((("mlp", train_net, ".safetensors"), ("trees", train_trees, ".npz"))):
        scores = np.full(len(x), np.nan)
        chosen = np.zeros(len(x), bool)
        fold_stats = []
        for i in range(base["folds"]):
            test = masks["fold"] == i
            cal = masks["fold"] == (i + 1) % base["folds"]
            p = train(*training(x, masks, aux, ~(test | cal)), x, plan, None)
            cut = detector.cutoff(p[cal], masks["guard"][cal], masks["near"][cal])
            scores[test] = p[test]
            chosen[test] = p[test] > cut
            fold_stats.append(
                {
                    "test": i,
                    "calibration": (i + 1) % base["folds"],
                    "cutoff": cut,
                    "selected": int(chosen[test].sum()),
                }
            )
            print(f"{j * 6 + i + 1}/12 {key} test fold {i}", flush=True)
        path = args.out / (key + suffix)
        cut = detector.cutoff(scores, masks["guard"], masks["near"])
        train(*training(x, masks, aux, np.ones(len(x), bool)), x, plan, str(path))
        models[key] = {
            "folds": fold_stats,
            "crossfit": detector.report(chosen, masks),
            "threshold": cut,
            "weights": digest(path),
        }
        outputs[key] = scores
        outputs[key + "_selected"] = chosen
        print(f"{j * 6 + 6}/12 {key} all families", flush=True)
    file = args.out / "predictions.npz"
    np.savez_compressed(file, **masks, **outputs)
    write_json(
        args.out / "fit.json",
        {
            "code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
            "folds": folds,
            "arms": models,
            "passes": models[plan["primary"]]["crossfit"]["passes"],
            "predictions_sha256": digest(file),
            "scope": plan["scope"],
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
