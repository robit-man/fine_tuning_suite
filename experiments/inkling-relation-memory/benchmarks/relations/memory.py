"""Learned entity addressing over relations and differentiable recurrent execution."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from data import MAX_HOPS, ROW_COUNT


def by_token(hidden, positions):
    rows = torch.arange(hidden.shape[0], device=hidden.device)
    if positions.ndim == 2:
        rows = rows[:, None]
    return hidden[rows, positions]


class RelationMemory(nn.Module):
    def __init__(self, hidden_width: int, width: int = 256):
        super().__init__()

        def project(outputs):
            return nn.Sequential(nn.LayerNorm(hidden_width), nn.Linear(hidden_width, width),
                                 nn.GELU(), nn.Linear(width, outputs))

        self.source = project(ROW_COUNT)
        self.destination = project(ROW_COUNT)
        self.start = project(ROW_COUNT)
        self.budget = project(MAX_HOPS)
        self.write = nn.Linear(ROW_COUNT, hidden_width, bias=False)
        nn.init.normal_(self.write.weight, std=0.08)

    def extract(self, hidden, batch):
        src = self.source(by_token(hidden, batch["sources"]).float())
        dst = self.destination(by_token(hidden, batch["destinations"]).float())
        start = self.start(by_token(hidden, batch["start"]).float())
        budget = self.budget(by_token(hidden, batch["hop_positions"]).float())
        reads = src.transpose(1, 2).softmax(dim=-1)
        transitions = reads @ dst.softmax(dim=-1)
        return src, dst, start, budget, transitions

    def execute(self, start, budget, transition, mode, forced_steps=None, teacher_fraction=0.0):
        current = start.softmax(dim=-1)
        hard_budget = budget.argmax(dim=-1) + 1
        if mode == "jump":
            for bit in range(MAX_HOPS.bit_length()):
                advanced = (current.unsqueeze(1) @ transition).squeeze(1)
                current = torch.where(((hard_budget >> bit) & 1).bool()[:, None], advanced, current)
                if bit + 1 < MAX_HOPS.bit_length():
                    transition = transition @ transition
            return current, None
        trajectory = [current]
        steps = MAX_HOPS if mode == "train" else int(hard_budget.max().item())
        for step in range(steps):
            if teacher_fraction and forced_steps is not None:
                gold = forced_steps[:, step]
                forced = (torch.rand_like(gold, dtype=torch.float32) < teacher_fraction) & (gold >= 0)
                encoded = F.one_hot(gold.clamp_min(0), ROW_COUNT).to(current.dtype)
                current = torch.where(forced[:, None], encoded, current)
            current = (current.unsqueeze(1) @ transition).squeeze(1)
            trajectory.append(current)
        trajectory = torch.stack(trajectory, dim=1)
        if mode == "train":
            current = (budget.softmax(dim=-1).unsqueeze(1) @ trajectory[:, 1:]).squeeze(1)
        else:
            current = trajectory[torch.arange(current.shape[0], device=current.device), hard_budget]
        return current, trajectory

    def forward(self, hidden, batch, mode="serial", teacher_fraction=0.0):
        src, dst, start, budget, transition = self.extract(hidden, batch)
        current, trajectory = self.execute(start, budget, transition, mode,
                                           batch.get("steps"), teacher_fraction)
        return {"residual": self.write(current), "prediction": current,
                "trajectory": trajectory, "source": src, "destination": dst,
                "start": start, "budget": budget}

    @staticmethod
    def auxiliary(result, batch):
        start = F.cross_entropy(result["start"], batch["steps"][:, 0])
        budget = F.cross_entropy(result["budget"], batch["counts"] - 1)
        edges = (F.cross_entropy(result["source"].flatten(0, 1), batch["edges"][..., 0].flatten())
                 + F.cross_entropy(result["destination"].flatten(0, 1), batch["edges"][..., 1].flatten())) / 2
        trace = F.nll_loss(result["trajectory"][:, 1:].clamp_min(1e-9).log().flatten(0, 1),
                           batch["steps"][:, 1:].flatten())
        return start + budget + edges + trace
