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
from fit_whisper_voicing_guard import MIN_VOICED_RECALL


WIDTHS = (8, 32)
TAIL_ALIGNMENT = (.1, .3)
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
        return self.score_and_features(inputs)[0]

    def score_and_features(self, inputs):
        hidden = torch.tanh(self.hidden(inputs))
        return (self.linear(inputs) + self.output(hidden)).squeeze(-1), hidden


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


def voiced_tail_penalty(logits, voiced, speakers):
    tails = []
    for speaker in torch.unique(speakers):
        scores = logits[voiced & (speakers == speaker)]
        if scores.numel() >= 8:
            tails.append(torch.quantile(scores, 1. - MIN_VOICED_RECALL))
    if len(tails) < 2:
        return logits.new_zeros(())
    quantiles = torch.stack(tails)
    return F.smooth_l1_loss(quantiles, quantiles.mean().expand_as(quantiles))


def train(frames, width, alignment=0., *, onset_targets=None, onset_weight=0.):
    _, cells = np.unique(np.column_stack((frames.scripts, frames.voices)), axis=0, return_inverse=True)
    sample_weight = 1. / np.bincount(cells)[cells]
    scale = StandardScaler().fit(frames.features, sample_weight=sample_weight)
    features = torch.tensor(scale.transform(frames.features), dtype=torch.float32)
    labels = torch.tensor(frames.truth, dtype=torch.float32)
    speakers = torch.from_numpy(np.unique(frames.voices, return_inverse=True)[1])
    weights = torch.tensor(sample_weight / sample_weight.mean(), dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(TRAINING_SEED)
        model = VoicingNet(features.shape[1], width)
        auxiliary = nn.Linear(width, 3) if onset_weight else None
    parameters = list(model.parameters())
    if auxiliary is not None:
        targets = torch.as_tensor(onset_targets, dtype=torch.long)
        frequencies = np.bincount(onset_targets, weights=sample_weight, minlength=3)
        if np.any(frequencies <= 0.):
            raise ValueError("The training split must contain unvoiced, onset, and established frames")
        balanced = sample_weight / frequencies[onset_targets]
        onset_weights = torch.as_tensor(balanced / balanced.mean(), dtype=torch.float32)
        parameters.extend(auxiliary.parameters())
    batches = torch.Generator().manual_seed(TRAINING_SEED)
    optimizer = torch.optim.AdamW(parameters, lr=.002, weight_decay=.02)
    for _ in range(EPOCHS):
        for rows in torch.randperm(len(labels), generator=batches).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            logits, hidden = model.score_and_features(features[rows])
            voiced = labels[rows]
            loss = F.binary_cross_entropy_with_logits(logits, voiced, weight=weights[rows])
            if alignment:
                loss = loss + alignment * voiced_tail_penalty(logits, voiced.bool(), speakers[rows])
            if auxiliary is not None:
                onset_loss = F.cross_entropy(auxiliary(hidden), targets[rows], reduction="none")
                loss = loss + onset_weight * (onset_weights[rows] * onset_loss).mean()
            loss.backward()
            optimizer.step()
    return portable_parameters(model, scale)


def calibrate(frames, width, alignment):
    scores = np.empty(len(frames.truth), dtype=np.float64)
    for fit, held in GroupKFold(4).split(frames.features, frames.truth, groups=frames.scripts):
        scores[held] = portable_logits(frames.features[held], train(frames.subset(fit), width, alignment))
    return threshold_for_scores(scores, frames.truth, frames.voices), train(frames, width, alignment)


def fit(args):
    attribution = read_pinned(args.attribution, args.attribution_sha256)
    if digest(args.frames) != attribution["feature_cache_sha256"]:
        raise ValueError("Use the exact registered acoustic fitting features")
    with np.load(args.frames, allow_pickle=False) as saved:
        frames = Frames(**{name: saved[name] for name in Frames.__dataclass_fields__})
    profiles = ({str(weight): (32, weight) for weight in TAIL_ALIGNMENT} if args.align_tail
                else {str(width): (width, 0.) for width in WIDTHS})
    control = summary({name: row["earlier"] for name, row in attribution["results"].items()})
    omitted = {name: {} for name in profiles}
    calibration = {name: {} for name in profiles}
    auc = {name: {} for name in profiles}
    for voice, original in attribution["results"].items():
        test = frames.voices == voice
        learning, held = frames.subset(~test), frames.subset(test)
        linear, linear_thresholds = logits_on(learning, held)
        if counts(held, linear >= min(linear_thresholds.values())) != original["expanded"]:
            raise ValueError(f"The registered linear comparison drifted for {voice}")
        for name, profile in profiles.items():
            thresholds, model = calibrate(learning, *profile)
            logits = portable_logits(held.features, model)
            if not np.isfinite(logits).all():
                raise ValueError("Nonlinear fit produced invalid scores")
            omitted[name][voice] = counts(held, logits >= min(thresholds.values()))
            calibration[name][voice] = thresholds
            auc[name][voice] = float(roc_auc_score(held.truth, logits))
            print(f"Completed guard profile {name} omitting {voice}", flush=True)
    results = {name: summary(voices) for name, voices in omitted.items()}
    candidates = [name for name, result in results.items()
                  if result["worst_voiced_recall"] >= control["worst_voiced_recall"]
                  and result["worst_unvoiced_protection"] >= control["worst_unvoiced_protection"]
                  and result["stable_guard_change_rate"] < control["stable_guard_change_rate"]]
    selected = min(candidates, key=lambda name: (results[name]["stable_guard_change_rate"], name), default=None)
    guard = None
    if selected is not None:
        thresholds, model = calibrate(frames, *profiles[selected])
        guard = {**model, "threshold": min(thresholds.values())}
    write_json(args.out, {
        "scope": "Fixed causal mel input and stock thresholds. An omitted voice supplies neither parameters nor calibration.",
        "attribution_sha256": args.attribution_sha256, "frames_sha256": attribution["feature_cache_sha256"],
        "frames": len(frames.truth), "profiles": {name: {"width": width, "tail_alignment": weight}
                                                   for name, (width, weight) in profiles.items()},
        "seed": TRAINING_SEED, "epochs": EPOCHS,
        "control": control, "results": results, "omitted": omitted, "calibration_by_fold": calibration,
        "area_under_roc": auc, "selected": selected, "guard": guard,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--attribution", type=Path, required=True)
    parser.add_argument("--attribution-sha256", required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--align-tail", action="store_true")
    fit(parser.parse_args())
