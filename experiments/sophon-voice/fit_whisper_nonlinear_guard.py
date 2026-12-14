"""Fit small nonlinear causal mel guards on the pinned Whisper fitting frames."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from audit_whisper_voice_calibration import logits_on, threshold_for_scores
from fit_whisper_fourth_voice import summary
from fit_whisper_voicing_continuity import Frames, counts


WIDTHS = (8, 32)
TRAINING_SEED = 181
EPOCHS = 20
BATCH_SIZE = 512


class VoicingNet(nn.Module):
    def __init__(self, features, width):
        super().__init__()
        self.linear = nn.Linear(features, 1)
        self.hidden = nn.Linear(features, width)
        self.output = nn.Linear(width, 1, bias=False)

    def forward(self, inputs):
        return (self.linear(inputs) + self.output(torch.tanh(self.hidden(inputs)))).squeeze(-1)


def portable_parameters(model, scaler):
    linear, hidden, output = (layer.weight.detach().numpy().astype(np.float64)
                              for layer in (model.linear, model.hidden, model.output))
    linear = linear[0] / scaler.scale_
    hidden = hidden / scaler.scale_
    return {
        "linear_coef": linear.tolist(), "linear_bias": float(model.linear.bias.item() - scaler.mean_ @ linear),
        "hidden_coef": hidden.tolist(),
        "hidden_bias": (model.hidden.bias.detach().numpy() - hidden @ scaler.mean_).tolist(),
        "output_coef": output[0].tolist(),
    }


def portable_logits(features, model):
    linear = np.einsum("fi,i->f", features, model["linear_coef"], dtype=np.float64) + model["linear_bias"]
    hidden = np.einsum("fi,hi->fh", features, model["hidden_coef"], dtype=np.float64) + model["hidden_bias"]
    residual = np.einsum("fh,h->f", np.tanh(hidden), model["output_coef"], dtype=np.float64)
    return linear + residual


def train(frames, width):
    _, cells = np.unique(np.column_stack((frames.scripts, frames.voices)), axis=0, return_inverse=True)
    sample_weight = 1. / np.bincount(cells)[cells]
    scale = StandardScaler().fit(frames.features, sample_weight=sample_weight)
    features = torch.tensor(scale.transform(frames.features), dtype=torch.float32)
    labels = torch.tensor(frames.truth, dtype=torch.float32)
    weights = torch.tensor(sample_weight / sample_weight.mean(), dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(TRAINING_SEED)
        model = VoicingNet(features.shape[1], width)
    batches = torch.Generator().manual_seed(TRAINING_SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.02)
    for _ in range(EPOCHS):
        for rows in torch.randperm(len(labels), generator=batches).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(features[rows]), labels[rows], weight=weights[rows])
            loss.backward()
            optimizer.step()
    return portable_parameters(model, scale)


def calibrate(frames, width):
    scores = np.empty(len(frames.truth), dtype=np.float64)
    for fit, held in GroupKFold(4).split(frames.features, frames.truth, groups=frames.scripts):
        scores[held] = portable_logits(frames.features[held], train(frames.subset(fit), width))
    return threshold_for_scores(scores, frames.truth, frames.voices), train(frames, width)


def fit(args):
    attribution = read_pinned(args.attribution, args.attribution_sha256)
    if digest(args.frames) != attribution["feature_cache_sha256"]:
        raise ValueError("Use the exact registered acoustic fitting features")
    with np.load(args.frames, allow_pickle=False) as saved:
        frames = Frames(**{name: saved[name] for name in Frames.__dataclass_fields__})
    control = summary({name: row["earlier"] for name, row in attribution["results"].items()})
    omitted = {width: {} for width in WIDTHS}
    calibration = {width: {} for width in WIDTHS}
    auc = {width: {} for width in WIDTHS}
    for voice, original in attribution["results"].items():
        test = frames.voices == voice
        learning, held = frames.subset(~test), frames.subset(test)
        linear, linear_thresholds = logits_on(learning, held)
        if counts(held, linear >= min(linear_thresholds.values())) != original["expanded"]:
            raise ValueError(f"The registered linear comparison drifted for {voice}")
        for width in WIDTHS:
            thresholds, model = calibrate(learning, width)
            logits = portable_logits(held.features, model)
            if not np.isfinite(logits).all():
                raise ValueError("Nonlinear fit produced invalid scores")
            omitted[width][voice] = counts(held, logits >= min(thresholds.values()))
            calibration[width][voice] = thresholds
            auc[width][voice] = float(roc_auc_score(held.truth, logits))
            print(f"Completed width {width} omitting {voice}", flush=True)
    results = {width: summary(voices) for width, voices in omitted.items()}
    candidates = [width for width, result in results.items()
                  if result["worst_voiced_recall"] >= control["worst_voiced_recall"]
                  and result["worst_unvoiced_protection"] >= control["worst_unvoiced_protection"]
                  and result["stable_guard_change_rate"] < control["stable_guard_change_rate"]]
    selected = min(candidates, key=lambda width: (results[width]["stable_guard_change_rate"], width), default=None)
    guard = None
    if selected is not None:
        thresholds, model = calibrate(frames, selected)
        guard = {**model, "threshold": min(thresholds.values())}
    write_json(args.out, {
        "scope": "Fixed causal mel input and stock thresholds. An omitted voice supplies neither parameters nor calibration.",
        "attribution_sha256": args.attribution_sha256, "frames_sha256": attribution["feature_cache_sha256"],
        "frames": len(frames.truth), "widths": WIDTHS, "seed": TRAINING_SEED, "epochs": EPOCHS,
        "control": control, "results": results, "omitted": omitted, "calibration_by_fold": calibration,
        "area_under_roc": auc, "selected": selected, "guard": guard,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--attribution", type=Path, required=True)
    parser.add_argument("--attribution-sha256", required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    fit(parser.parse_args())
