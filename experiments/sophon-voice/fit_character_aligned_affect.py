"""Fit the original decoder effort residual after aligning CTC character centers within words."""

from functools import partial

import numpy as np
import torch

from fit_fixed_effort_decoder import HOP_S, KNOTS, arguments, centered_knots, errors, fit, ridge, run, sample, word_spans
from fit_whisper_phone_aligned_mels import character_centers


def matched_word_clocks(word, spans, clocks):
    centers = [character_centers(clock, word, {**span, "ctc": span})
               for span, clock in zip(spans, clocks, strict=True)]
    shared = sorted(set.intersection(*(set(items) for items in centers)))
    if not shared:
        return None
    knots = [np.asarray([span["start_s"], *(items[index] for index in shared), span["end_s"]])
             for span, items in zip(spans, centers, strict=True)]
    if any(np.any(np.diff(values) <= 0) for values in knots):
        return None
    return knots


def paired_targets(native, neutral, directed, reference, clocks):
    spans = [word_spans(reference, clock) for clock in clocks]
    shared = sorted(set.intersection(*(set(items) for items in spans)))
    times = (torch.arange(native.shape[-1], dtype=torch.float64) + .5) * HOP_S
    controls, anchored, relative = [], [], []
    for index in shared:
        word_clocks = matched_word_clocks(reference[index], [items[index] for items in spans], clocks)
        if word_clocks is None:
            continue
        native_clock, *human_clocks = word_clocks
        low, high = native_clock[0], native_clock[-1]
        inside = (times - HOP_S / 2 >= low) & (times + HOP_S / 2 <= high)
        if not inside.any():
            continue
        native_times = times[inside]
        progress = (native_times - low) / (high - low)
        aligned, baseline = [], []
        for mel, human_clock in zip((neutral, directed), human_clocks, strict=True):
            aligned_times = torch.from_numpy(np.interp(native_times.numpy(), native_clock, human_clock))
            ratio_times = human_clock[0] + progress * (human_clock[-1] - human_clock[0])
            aligned.append(centered_knots(sample(mel, aligned_times)))
            baseline.append(centered_knots(sample(mel, ratio_times)))
        controls.append(native[:, inside])
        anchored.append(aligned[1] - aligned[0])
        relative.append(baseline[1] - baseline[0])
    if not controls:
        return None, None, 0
    return torch.cat(controls, dim=1), {"anchored": torch.cat(anchored), "relative": torch.cat(relative)}, len(controls)


def smooth_envelope(coefficients):
    """Retain broad spectral slope and curvature and discard every finer mel-band mode."""
    bands = (torch.arange(KNOTS, device=coefficients.device, dtype=coefficients.dtype) + .5) / KNOTS
    orders = bands.new_tensor([1., 2.])
    basis = (torch.pi * bands[:, None] * orders).cos() * (2. / KNOTS) ** .5
    return (coefficients @ basis) @ basis.T


def envelope_ridge(rows, contextual):
    weights = ridge(rows, contextual)
    return {**weights, "coefficients": smooth_envelope(weights["coefficients"])}


def fit_character_targets(rows, *, spectral_envelope):
    anchored = [{**row, "target": row["target"]["anchored"]} for row in rows]
    relative = [{**row, "target": row["target"]["relative"]} for row in rows]
    solve = envelope_ridge if spectral_envelope else ridge
    folds, method, weights = fit(anchored, solve)
    for actor, fold in folds.items():
        validation = [row for row in anchored if row["actor"] == actor]
        training = [row for row in relative if row["actor"] != actor]
        fold["relative_constant_on_anchored"] = errors(validation, solve(training, False))
        fold["relative_contextual_on_anchored"] = errors(validation, solve(training, True))
    return folds, method, weights


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--spectral-envelope", action="store_true", help="Restrict the residual to broad slope and curvature")
    args = parser.parse_args()
    run(args, pair_targets=paired_targets, fit_style=partial(fit_character_targets, spectral_envelope=args.spectral_envelope),
        alignment="ctc-character-centers", residual="spectral-envelope" if args.spectral_envelope else "full-band")
