"""Compact learned turn probabilities over the original DuplexJev encoder."""
from __future__ import annotations

import torch
from torch import nn


TURN_STATES = ("finished", "continuing", "backchannel", "waiting")


class DuplexTurnReadout(nn.Module):
    """Use the observed acoustic prefix, retaining its temporal order.

    The original acoustic encoder is frozen. A small recurrent readout is
    trained against the original four-way language-head distribution and
    independent conversational floor labels. Padding never contributes to
    the final or pooled representation.
    """

    def __init__(self, input_size: int, hidden_size: int = 64, dropout: float = 0.0):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(input_size), nn.Linear(input_size, hidden_size), nn.GELU(), nn.Dropout(dropout))
        self.recurrent = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size * 2, len(TURN_STATES))

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.recurrent(self.projection(features))
        indices = torch.arange(hidden.shape[0], device=hidden.device)
        last = hidden[indices, lengths - 1]
        mask = torch.arange(hidden.shape[1], device=hidden.device)[None, :] < lengths[:, None]
        average = (hidden * mask.unsqueeze(-1)).sum(1) / lengths.unsqueeze(-1)
        return self.output(self.dropout(torch.cat((last, average), dim=-1)))


class DuplexPooledReadout(nn.Module):
    """A regularized alternative using contextual encoder frames at several spans."""

    def __init__(self, input_size: int, hidden_size: int = 64, dropout: float = 0.0):
        super().__init__()
        self.output = nn.Sequential(nn.LayerNorm(input_size * 3), nn.Linear(input_size * 3, hidden_size),
                                    nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_size, len(TURN_STATES)))

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(features.shape[1], device=features.device)[None, :]
        valid = positions < lengths[:, None]
        pooled = []
        for span in (None, 16, 4):
            mask = valid if span is None else valid & (positions >= (lengths[:, None] - span))
            pooled.append((features * mask.unsqueeze(-1)).sum(1) / mask.sum(1).unsqueeze(-1))
        return self.output(torch.cat(pooled, dim=-1))


def make_turn_readout(architecture: str, input_size: int, hidden_size: int = 64, dropout: float = 0.0):
    classes = {"DuplexTurnReadout": DuplexTurnReadout, "DuplexPooledReadout": DuplexPooledReadout}
    if architecture not in classes:
        raise ValueError(f"unknown duplex readout architecture: {architecture}")
    return classes[architecture](input_size, hidden_size, dropout)
