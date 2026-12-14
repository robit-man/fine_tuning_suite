"""Diagnose whether the signed native packet grid supports a joint spectral direction."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from sklearn.model_selection import GroupKFold

from audit_opening_breath import read_pinned, write_json
from fit_whisper_phone_objective import MAX_NORM_SHIFT


def equal_actor_weights(actors):
    _, inverse = np.unique(actors, return_inverse=True)
    counts = np.bincount(inverse)
    return 1. / (len(counts) * counts[inverse])


def central_responses(directions, relative):
    width = directions.shape[1]
    positive, negative = [], []
    for axis in np.eye(width):
        direct = np.flatnonzero(np.all(directions == axis, axis=1))
        reverse = np.flatnonzero(np.all(directions == -axis, axis=1))
        if len(direct) != 1 or len(reverse) != 1:
            raise ValueError("Each spectral axis requires one measured positive and negative direction")
        positive.append(direct[0])
        negative.append(reverse[0])
    plus, minus = relative[:, positive, :], relative[:, negative, :]
    return (plus - minus) * .5, abs(plus + minus) * .5


def minimax_direction(slopes, curvature):
    """Minimize the worst relative loss under an L1 radius and unsigned curvature bound."""
    width, objectives = slopes.shape
    bounds = np.column_stack(((slopes + curvature).T, (-slopes + curvature).T, -np.ones(objectives)))
    budget = np.r_[np.ones(2 * width), 0.][None, :]
    result = linprog(np.r_[np.zeros(2 * width), 1.], A_ub=np.vstack((bounds, budget)),
                     b_ub=np.r_[np.zeros(objectives), 1.], bounds=[(0., None)] * (2 * width) + [(None, None)],
                     method="highs")
    if not result.success:
        raise ValueError(f"The joint direction solver did not converge: {result.message}")
    return result.x[:width] - result.x[width:2 * width]


def predict(slopes, curvature, direction):
    return np.einsum("ias,a->is", slopes, direction) + np.einsum("ias,a->is", curvature, abs(direction))


def audit(args):
    source = read_pinned(args.fit, args.fit_sha256)
    grid = source["grid"]
    directions = np.asarray(grid["directions"])
    rows = grid["script_scores"]
    actors = np.array([row["actor"] for row in rows])
    scripts = [row["script"] for row in rows]
    baseline = np.asarray([row["parent"] for row in rows])
    measured = np.asarray([row["candidates"] for row in rows])
    if (len(rows) != source["original_pcm_exact"] or measured.shape != (*baseline.shape[:1], len(directions), baseline.shape[1])
            or not np.isfinite(measured).all() or not np.all(baseline > 0.)):
        raise ValueError("Use the complete, finite native packet grid with exact stock anchors")
    normalized = (measured - baseline[:, None, :]) / baseline[:, None, :]
    slopes, curvature = central_responses(directions, normalized)
    folds = []
    for learning, held in GroupKFold(4).split(rows, groups=scripts):
        learn_weights = equal_actor_weights(actors[learning])
        check_weights = equal_actor_weights(actors[held])
        direction = minimax_direction(np.einsum("i,ias->as", learn_weights, slopes[learning]),
                                      np.einsum("i,ias->as", learn_weights, curvature[learning]))
        scores = predict(slopes, curvature, direction)
        folds.append({"training": (learn_weights @ scores[learning]).tolist(),
                      "held": (check_weights @ scores[held]).tolist(), "direction": direction.tolist()})
    pairs = [{"direction": index, "mean_abs_error": np.mean(abs(normalized[:, index] -
                                                              predict(slopes, np.zeros_like(curvature), direction)),
                                                             axis=0).tolist()}
             for index, direction in enumerate(directions) if np.count_nonzero(direction) > 1]
    pooled = np.mean([fold["held"] for fold in folds], axis=0)
    all_weights = equal_actor_weights(actors)
    full = minimax_direction(np.einsum("i,ias->as", all_weights, slopes),
                             np.einsum("i,ias->as", all_weights, curvature))
    fits = np.asarray(grid["candidates"]) < np.asarray(grid["parent"])
    fits &= np.asarray(grid["norm_shifts"])[:, None] <= MAX_NORM_SHIFT
    write_json(args.out, {
        "scope": "Training-only local response estimates. No mixture was rendered or selected for deployment.",
        "fit_sha256": args.fit_sha256, "metrics": source["metrics"], "recordings": len(rows), "folds": folds,
        "full_direction": full.tolist(), "full_estimated_changes": (all_weights @ predict(slopes, curvature, full)).tolist(),
        "pooled_held_estimated_changes": pooled.tolist(), "paired_direction_checks": pairs,
        "measured_directions_with_all_objectives": int(fits.all(axis=1).sum()),
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True, type=Path)
    parser.add_argument("--fit-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    audit(parser.parse_args())
