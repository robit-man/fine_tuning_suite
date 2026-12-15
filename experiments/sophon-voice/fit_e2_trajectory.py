"""Fit a bounded, block-local log-mel correction against original full-context E2."""

from argparse import ArgumentParser
from pathlib import Path
from random import Random

import torch
from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_block_pulse import read_mels
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

SEED = 20261215


class Trajectory(nn.Module):
    """Each block uses only its own mels and the decoder's final flag."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(16, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(48, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(32, 80, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def block(self, mel, *, final, strength=1.0):
        if not 0 <= strength <= 1.0:
            raise ValueError("Strength must be in the unit interval")
        if final or strength == 0:
            return mel
        batch, channels, width = mel.shape
        if channels != 80 or width < 2:
            raise ValueError("Need full nonterminal E2 blocks")
        average = (mel.reshape(batch, 10, 8, width).mean(dim=2) + 6.0) / 4.0
        distance = torch.arange(width, dtype=mel.dtype, device=mel.device)
        phase = torch.stack(
            [torch.exp(-edge / scale) for edge in (distance, distance.flip(0)) for scale in (1.0, 4.0, 10.0)]
        )
        inputs = torch.cat((average, phase.unsqueeze(0).expand(batch, -1, -1)), 1)
        return mel + 3.0 * strength * self.net(inputs).tanh()

    def forward(self, mel, width, strength=1.0):
        # Batch the complete non-final blocks for training. Inference can call block() directly.
        n = (mel.shape[-1] - 1) // width
        if n == 0:
            return mel
        batch = torch.cat(mel[..., : n * width].split(width, -1), dim=0)
        adjusted = self.block(batch, final=False, strength=strength)
        return torch.cat((*adjusted.split(mel.shape[0], dim=0), mel[..., n * width :]), dim=-1)


class HistoryTrajectory(Trajectory):
    """A rolling four-frame input history. The final block has no artificial right edge."""

    def __init__(self):
        super().__init__()
        self.net[0].padding = self.net[2].padding = (0,)

    @staticmethod
    def features(mel, width, *, final):
        batch, _, length = mel.shape
        average = (mel.reshape(batch, 10, 8, length).mean(dim=2) + 6.0) / 4.0
        left = torch.arange(length, dtype=mel.dtype, device=mel.device) % width
        right = width - 1 - left
        if final:
            right[-((length - 1) % width + 1) :] = float("inf")
        phase = torch.stack([torch.exp(-edge / scale) for edge in (left, right) for scale in (1.0, 4.0, 10.0)])
        return torch.cat((average, phase.unsqueeze(0).expand(batch, -1, -1)), 1)

    def advance(self, mel, width, previous=None, *, final, strength=1.0):
        if not 0 <= strength <= 1.0 or width < 2 or mel.shape[-1] == 0:
            raise ValueError("Invalid trajectory shape or strength")
        inputs = self.features(mel, width, final=final)
        window = F.pad(inputs, (4, 0)) if previous is None else torch.cat((previous, inputs), -1)
        change = 3.0 * strength * self.net(window).tanh()
        return mel + change, window[..., -4:].clone()

    def forward(self, mel, width, strength=1.0):
        return self.advance(mel, width, final=True, strength=strength)[0]


class CorrectionStream:
    """Per-utterance state. Never share history across speakers or turns."""

    def __init__(self, model, width):
        self.model = model
        self.width = width
        self.history = None
        self.closed = False

    def push(self, mel, *, final):
        if self.closed or not 0 < mel.shape[-1] <= self.width or (not final and mel.shape[-1] != self.width):
            raise ValueError("Invalid block or closed trajectory")
        if isinstance(self.model, HistoryTrajectory):
            result, self.history = self.model.advance(mel, self.width, self.history, final=final)
        else:
            result = self.model.block(mel, final=final)
        self.closed = final
        if final:
            self.history = None
        return result


def streamed(model, mel, width):
    stream = CorrectionStream(model, width)
    pieces = mel.split(width, dim=-1)
    return torch.cat([stream.push(x, final=i == len(pieces) - 1) for i, x in enumerate(pieces)], -1)


def pairs(panel, stock, teacher):
    rows = panel["rows"]
    keys = {row["id"] for row in rows}
    if (
        len(keys) != len(rows)
        or len({row["script_sha256"] for row in rows}) != len(rows)
        or set(stock) != keys
        or set(teacher) != keys
        or {row["split"] for row in rows} != {"train", "development"}
    ):
        raise ValueError("Require complete, script-disjoint train and development sets")
    result = {"train": [], "development": []}
    for row in rows:
        key = row["id"]
        if set(stock[key]) != {16, 20} or len(teacher[key]) != 1:
            raise ValueError("Need both registered clocks and a single teacher")
        ((length, gold),) = teacher[key].items()
        for width, base in stock[key].items():
            if length != gold.shape[-1] or gold.shape != base.shape or length <= width:
                raise ValueError("Teacher must solve the entire matching utterance in one pass")
            result[row["split"]].append((key, width, torch.from_numpy(base)[None], torch.from_numpy(gold)[None]))
    return result


def spectral_loss(predicted, target):
    # Match absolute spectral shape and first differences across every frame,
    # including each transition between consecutive blocks.
    error = predicted - target
    return error.abs().mean() + 0.6 * error.diff(dim=-1).abs().mean()


def median_teacher(training, offsets):
    """Take the median log mel across synchronized solves at the whole solve's level."""
    groups = {}
    for key, width, base, whole in training:
        variants = groups.setdefault(key, {})
        if width in variants or base.shape != whole.shape:
            raise ValueError("Expected unique paired widths and matching mel shapes")
        variants[width] = base - offsets[key][str(width)]
    targets = {}
    for key, _, _, whole in training:
        if set(groups[key]) != {16, 20}:
            raise ValueError("Require both streaming widths for the median teacher")
        if key not in targets:
            targets[key] = torch.stack([whole, *groups[key].values()]).median(dim=0).values
    return [(key, width, base, targets[key]) for key, width, base, _ in training]


def fit(model, examples, epochs, rate, wave_loss=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    model.train()
    for epoch in range(epochs):
        order = list(examples)
        Random(SEED + epoch).shuffle(order)
        for index, (key, width, base, gold) in enumerate(order, 1):
            optimizer.zero_grad(set_to_none=True)
            result = model(base, width)
            loss = spectral_loss(result, gold)
            if wave_loss is not None:
                loss = loss + wave_loss(result, key, width)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            print(f"{epoch * len(order) + index}/{epochs * len(order)} loss={loss.item():.6f}", flush=True)
    return model.eval()


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    panel = read_pinned(args.panel, args.panel_sha256)
    inputs = []
    for file, pin in ((args.stock, args.stock_sha256), (args.teacher, args.teacher_sha256)):
        receipt = read_pinned(file, pin)
        if receipt["source_sha256"] != args.panel_sha256:
            raise ValueError("Unexpected panel for paired conditioning")
        inputs.append(read_mels(file.parent, receipt))
    folds = pairs(panel, *inputs)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(mode=0o700)
    model = HistoryTrajectory() if args.history else Trajectory()
    offsets = {}
    if args.history:
        # Supervise level in log-mel space during training only. Nothing touches output PCM.
        import numpy as np
        from audit_chunk_seams import pcm16

        ids = {key for key, _, _, _ in folds["train"]}

        def levels(file, pin):
            records = read_pinned(file, pin)
            result = {}
            for row in records["rows"]:
                if row["id"] not in ids:
                    continue
                if Path(row["file"]).name != row["file"]:
                    raise ValueError("Require WAVs beside the paired render receipt")
                samples = pcm16(file.parent / row["file"], row["sha256"])
                if len(samples) != row["samples"] or not samples.any():
                    raise ValueError("Expect complete, non-silent training audio")
                result[row["id"], row["width"]] = float(np.sqrt(np.mean(samples**2)))
            return result

        original = levels(args.stock, args.stock_sha256)
        reference = {key: level for (key, _), level in levels(args.teacher, args.teacher_sha256).items()}
        for key, width, _, _ in folds["train"]:
            offsets.setdefault(key, {})[str(width)] = float(np.log(original[key, width] / reference[key]))
        if args.median_teacher:
            folds["train"] = median_teacher(folds["train"], offsets)
        folds["train"] = [(key, w, base, gold + offsets[key][str(w)]) for key, w, base, gold in folds["train"]]
    model = fit(model, folds["train"], args.epochs, args.rate)
    path = args.out / "spectral.safetensors"
    save_file(model.state_dict(), path)
    rows = []
    with torch.no_grad():
        for key, width, base, target in folds["development"]:
            if not torch.equal(model(base, width, 0.0), base):
                raise RuntimeError("Zero strength changed speech")
            result = model(base, width)
            online = streamed(model, base, width)
            torch.testing.assert_close(online, result, rtol=1e-5, atol=2e-6)
            rows.append(
                {
                    "id": key,
                    "width": width,
                    "stock_mae": (base - target).abs().mean().item(),
                    "student_mae": (result - target).abs().mean().item(),
                }
            )
    write_json(
        args.out / "fit.json",
        {
            "panel_sha256": args.panel_sha256,
            "teacher_sha256": args.teacher_sha256,
            "stock_sha256": args.stock_sha256,
            "seed": SEED,
            "epochs": args.epochs,
            "rate": args.rate,
            "history": args.history,
            **({"median_teacher": True} if args.median_teacher else {}),
            "log_level_offsets": offsets,
            "weights_sha256": digest(path),
            "train_pairs": len(folds["train"]),
            "development": rows,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("panel", "stock", "teacher", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
        if name != "out":
            cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--epochs", type=int, default=12)
    cli.add_argument("--rate", type=float, default=0.002)
    cli.add_argument("--history", action="store_true")
    cli.add_argument("--median-teacher", action="store_true")
    args = cli.parse_args()
    if args.median_teacher and not args.history:
        cli.error("The three-solve teacher requires the level-calibrated history fit")
    if args.epochs < 1 or args.rate <= 0.0:
        cli.error("Choose a positive epoch count and learning rate")
    run(args)
