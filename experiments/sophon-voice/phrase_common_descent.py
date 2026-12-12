"""Combine the original phrase objectives without averaging opposing gradients."""

from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch

from audit_opening_breath import read_pinned


def verify_registration(args):
    registration = read_pinned(args.phrase_balance, args.phrase_balance_sha256)
    if registration["phrase_inputs"]["sha256"] != args.phrase_fit_sha256:
        raise ValueError("The common-descent registration belongs to a different phrase fit")
    evidence = {}
    for key in ("prior_optimizer_result", "gradient_diagnostic", "geometry"):
        item = registration[key]
        evidence[key] = read_pinned(Path(item["path"]), item["sha256"])
    prior, diagnostic, geometry = (evidence[key] for key in ("prior_optimizer_result", "gradient_diagnostic", "geometry"))
    if (prior["best"] is not None or prior["phrase_fit_sha256"] != args.phrase_fit_sha256
            or prior["groups"] != {"train": 303, "validation": 51}
            or diagnostic["contract"]["phrase_fit_sha256"] != args.phrase_fit_sha256
            or geometry["diagnostic_sha256"] != registration["gradient_diagnostic"]["sha256"]
            or geometry["cases"] != 12 or geometry["common_descent_cases"] != 12):
        raise ValueError("Common-descent retry needs the registered missed fit and complete training-only gradient evidence")


def common_direction(gradients):
    """Find the shortest convex combination of unit gradients using their Gram matrix."""
    vectors = gradients.detach().double().flatten(1)
    if not torch.isfinite(vectors).all():
        raise ValueError("Common-descent gradients must be finite")
    norms = vectors.norm(dim=1)
    usable = norms > 0
    active = int(usable.sum())
    stats = {"objectives": len(vectors), "nonstationary": active}
    if not active:
        return None, {**stats, "decision": "stationary"}
    unit = vectors[usable] / norms[usable, None]
    gram = (unit @ unit.T).cpu().numpy()
    fractions = np.full(active, 1 / active)
    if active == 1:
        weights = fractions
    else:
        solution = minimize(lambda x: .5 * x @ gram @ x, fractions, jac=lambda x: gram @ x,
                            bounds=[(0., 1.)] * active,
                            constraints={"type": "eq", "fun": lambda x: x.sum() - 1., "jac": lambda x: np.ones(active)},
                            method="SLSQP", options={"ftol": 1e-12, "maxiter": 100})
        if not solution.success or not np.isfinite(solution.x).all():
            return None, {**stats, "decision": "solver_failed"}
        weights = solution.x.clip(min=0.)
        weights /= weights.sum()
    direction = unit.T @ unit.new_tensor(weights)
    minimum = float((unit @ direction).min())
    stats.update(minimum_normalized_descent=minimum, direction_norm=float(direction.norm()))
    if minimum <= 1e-5:
        return None, {**stats, "decision": "no_shared_descent"}
    return direction.reshape_as(gradients[0]).to(gradients), {**stats, "decision": "apply"}


def gradient_vectors(terms, condition, axes, *, additional=()):
    labels = ("native_loss", "replay_code_loss", *axes)
    if "pitch_loss" in terms:
        labels += ("pitch_loss",)
    labels += tuple(additional)
    return {label: torch.autograd.grad(terms[label], condition, retain_graph=index + 1 < len(labels))[0]
            for index, label in enumerate(labels)}


def objective_gradients(terms, condition, axes):
    return common_direction(torch.stack(list(gradient_vectors(terms, condition, axes).values())))
