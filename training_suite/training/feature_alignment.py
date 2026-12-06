"""Paired representation alignment for frozen donor and target towers."""

from __future__ import annotations


def fit_affine_ridge(inputs, outputs, *, relative_penalty: float):
    """Return the weight and bias for a centered affine fit in the target space."""
    import torch

    if inputs.shape[:-1] != outputs.shape[:-1] or inputs.ndim < 2 or relative_penalty <= 0:
        raise ValueError("paired features require matching sample axes and positive regularization")
    inputs = inputs.reshape(-1, inputs.shape[-1]).float()
    outputs = outputs.reshape(-1, outputs.shape[-1]).float()
    center, target = inputs.mean(0), outputs.mean(0)
    x, y = inputs - center, outputs - target
    gram = x.T @ x
    penalty = gram.diagonal().mean() * relative_penalty
    gram.diagonal().add_(penalty)
    weights = torch.linalg.solve(gram, x.T @ y)
    return weights, target - center @ weights
