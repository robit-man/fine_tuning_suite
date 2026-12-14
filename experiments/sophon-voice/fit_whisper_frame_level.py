"""Learn a causal relative mel frame-level correction on same-take speech."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from audit_opening_breath import digest, write_json
from fit_whisper_same_take import batch, input_rows


STEPS = 160


def labels(row):
    difference = row.measured.mean(0) - row.stock.mean(0)
    # A constant recorder gain supplies no utterance timing information.
    return difference - difference[row.supported].median()


class FrameLevel(nn.Module):
    def __init__(self, average, scale, limit):
        super().__init__()
        self.register_buffer("average", average)
        self.register_buffer("scale", scale)
        self.register_buffer("limit", limit)
        self.causal = nn.Conv1d(average.numel(), 16, 5)
        self.level = nn.Conv1d(16, 1, 1)
        nn.init.zeros_(self.level.weight)
        nn.init.zeros_(self.level.bias)

    def forward(self, mel, native, strength):
        if strength == 0:
            return mel
        state = mel if native is None else torch.cat((mel, native), dim=1)
        value = ((state - self.average) / self.scale).clamp(-5., 5.)
        learned = self.level(F.silu(self.causal(F.pad(value, (4, 0), mode="replicate"))))
        return mel + strength * self.limit * learned.tanh()


def pack(rows):
    mel, native, _, mask = batch(rows)
    target = torch.stack(
        [F.pad(labels(row), (0, mel.shape[-1] - row.stock.shape[-1])) for row in rows]
    )
    return mel, native, mask, target


def error(predicted, target, support):
    loss = (predicted - target).abs() * support
    return (loss.sum(1) / support.sum(1)).mean()


def fit(takes, seed, joint):
    torch.manual_seed(seed)
    per_actor = Counter(row.actor for row in takes)
    weights = torch.tensor([1 / np.sqrt(per_actor[row.actor]) for row in takes], dtype=torch.float32)
    native = torch.cat([
        torch.cat((row.stock[:, row.supported], row.native[:, row.supported])) if joint
        else row.stock[:, row.supported] for row in takes
    ], dim=1)
    shift = torch.cat([labels(row)[row.supported] for row in takes])
    model = FrameLevel(native.mean(1)[None, :, None], native.std(1).clamp_min(.1)[None, :, None],
                       shift.abs().quantile(.95).clamp_min(.1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    for _ in range(STEPS):
        indices = torch.multinomial(weights, 10, replacement=True)
        source, state, mask, target = pack([takes[i] for i in indices])
        changed = model(source, state if joint else None, 1.)
        relative = (changed - source).mean(1)
        continuity = mask[..., 1:] & mask[..., :-1]
        penalty = (relative.diff().abs() * continuity).sum() / mask.sum()
        objective = error(relative, target, mask) + .03 * penalty
        if not objective.isfinite():
            raise ValueError("Nonfinite causal level objective")
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def measure(model, held, joint):
    result = []
    for row in held:
        source, state, mask, desired = pack([row])
        condition = state if joint else None
        prediction = model(source, condition, 1.)
        if model(source, condition, 0.) is not source:
            raise ValueError("Zero-strength level control changed the native mel")
        cut = max(1, source.shape[-1] // 2)
        truncated = model(source[..., :cut], state[..., :cut] if joint else None, 1.)
        torch.testing.assert_close(prediction[..., :cut], truncated, atol=2e-6, rtol=1e-5)
        delta = (prediction - source).mean(1)
        torch.testing.assert_close(prediction - source, delta[:, None].expand_as(prediction),
                                   atol=2e-6, rtol=1e-6)
        result.append({
            "key": row.key,
            "stock": float(error(torch.zeros_like(delta), desired, mask)),
            "learned": float(error(delta, desired, mask)),
        })
    return {key: float(np.mean([row[key] for row in result])) for key in ("stock", "learned")}, result


def run(root, longer, out, banks):
    torch.set_num_threads(2)
    seed, sources = input_rows(root, longer, banks)
    rows = [row for row in sources if row.role == "whisper"]
    actors = sorted({row.actor for row in rows})
    out.mkdir(mode=0o700)
    folds = {}
    cache = {}
    for actor in actors:
        held = [row for row in rows if row.actor == actor]
        held_scripts = {row.script for row in held}
        training = [row for row in rows if row.actor != actor and row.script not in held_scripts]
        if not training:
            raise ValueError(f"No actor- and transcript-disjoint level training data for {actor}")
        key = tuple(row.key for row in training)
        if key not in cache:
            cache[key] = {arm: fit(training, seed, arm == "joint") for arm in ("mel", "joint")}
        metrics = {}
        weights = {}
        detail = {}
        for name, model in cache[key].items():
            metrics[name], detail[name] = measure(model, held, name == "joint")
            path = out / f"{actor}-{name}.safetensors"
            save_file(model.state_dict(), path, metadata={"effect": "within-utterance causal frame level"})
            weights[name] = {"file": path.name, "sha256": digest(path)}
        folds[actor] = {
            "held_takes": [row.key for row in held],
            "training_takes": [row.key for row in training],
            "metrics": metrics, "weights": weights, "takes": detail,
            "passes": {name: row["learned"] < row["stock"] for name, row in metrics.items()},
        }
        print(f"Separate level fits {len(folds)}/{len(actors)}", flush=True)
    write_json(out / "fit.json", {
        "scope": "Same-take causal relative frame-level fitting, diagnostic weights only",
        "takes": len(rows), "folds": folds, "updates": STEPS,
        "passing_arms": {
            name: all(row["passes"][name] for row in folds.values()) for name in ("mel", "joint")
        },
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "extended", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ears", nargs=2, type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.extended, args.out, args.ears)
