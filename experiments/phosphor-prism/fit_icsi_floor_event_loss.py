"""Compare window and event supervision for the same causal floor classifier."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fit_icsi_stream_floor import CAUSAL_FRAME_MS, WAIT_MS, collect, counts, digest, partitions, threshold, verified_assets
from score_tool_horizon import cluster_interval
from tool_horizon_recording import write_json


HISTORY_FRAMES = 10
EPOCHS = 80
SEED = 20261207
ARM_NAMES = ("window_loss", "event_loss")


def caller_prefix(frames, stop, proposal):
    if not HISTORY_FRAMES <= proposal <= stop <= len(frames):
        raise ValueError("the current floor prefix requires ten completed audio frames")
    window = frames[stop - HISTORY_FRAMES:stop]
    baseline = frames[proposal - HISTORY_FRAMES:proposal].mean(axis=0)
    return np.concatenate((window, window - baseline, np.broadcast_to(baseline, window.shape)), axis=1)


class FloorClassifier(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.features = nn.Sequential(nn.Conv1d(channels, 12, 3), nn.SiLU(), nn.Conv1d(12, 12, 3), nn.SiLU())
        self.output = nn.Linear(36, 1)

    def forward(self, frames):
        encoded = self.features(frames.transpose(1, 2))
        pooled = torch.cat((encoded.mean(dim=2), encoded.amax(dim=2), encoded[:, :, -1]), dim=1)
        return self.output(pooled).squeeze(1)


def peak_scores(logits, owners, size):
    undiscovered = logits.new_full((size,), -torch.inf)
    return undiscovered.scatter_reduce(0, owners, logits, reduce="amax")


def fit_arm(name, frames, event_labels, owners):
    torch.manual_seed(SEED)
    model = FloorClassifier(frames.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
    cardinality = torch.bincount(owners, minlength=len(event_labels))
    balance = len(event_labels) / (2 * torch.bincount(event_labels.long(), minlength=2))
    event_weights = balance[event_labels.long()]
    window_weights = event_weights[owners] / cardinality[owners]
    losses = []
    for _ in range(EPOCHS):
        logits = model(frames)
        if name == "event_loss":
            loss = F.binary_cross_entropy_with_logits(peak_scores(logits, owners, len(event_labels)), event_labels,
                                                      weight=event_weights, reduction="sum")
        else:
            loss = F.binary_cross_entropy_with_logits(logits, event_labels[owners], weight=window_weights, reduction="sum")
        loss = loss / len(event_labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return model.eval(), optimizer.state_dict(), losses


def summarize(rows, outcome):
    truth = np.asarray([row["target"] for row in rows])
    result = counts(outcome, truth)
    detected = np.isfinite(outcome)
    for label, cohort, verdict in (
        ("recall", truth, detected),
        ("false_cut_rate", ~truth, detected),
        ("recall_from_onset_to_150ms", truth, (outcome >= 0) & (outcome <= 150)),
    ):
        events = [{"template_cluster": row["meeting"], "passed": bool(observed)}
                  for row, include, observed in zip(rows, cohort, verdict, strict=True) if include]
        result[label] = {"count": sum(row["passed"] for row in events), "denominator": len(events),
                         "meeting_bootstrap_95": cluster_interval(events)}
    result["detected_before_onset"] = int((outcome < 0).sum())
    return result


def compare(rows, prefixes, owners, times, prior, output):
    prefixes = prefixes.reshape(len(prefixes), HISTORY_FRAMES, -1)
    split = np.asarray([row["split"] for row in rows])
    truth = np.asarray([row["target"] for row in rows])
    training = split[owners] == "train"
    calibration = split == "calibration"
    train_ids, train_owners = np.unique(owners[training], return_inverse=True)
    train_labels = torch.from_numpy(truth[train_ids]).float()
    train_owners = torch.from_numpy(train_owners).long()
    if len(train_labels.unique()) != 2:
        raise ValueError("both floor labels must be present among the streaming training proposals")
    mean = prefixes[training].mean(axis=(0, 1))
    scale = np.maximum(prefixes[training].std(axis=(0, 1)), 1e-6)
    frames = torch.from_numpy(((prefixes - mean) / scale).astype(np.float32))
    opinions = {
        "stock_128ms": [row["stock_128ms_ms"] for row in rows],
        "prior_temporal_tree": [prior[row["id"]]["decision_ms"]["temporal"] for row in rows],
    }
    decisions = {name: np.asarray([np.inf if value is None else value for value in values]) for name, values in opinions.items()}
    training_log = {}
    all_owners = torch.from_numpy(owners).long()
    for arm in ARM_NAMES:
        model, optimizer, losses = fit_arm(arm, frames[training], train_labels, train_owners)
        with torch.inference_mode():
            scores = model(frames)
            peaks = peak_scores(scores, all_owners, len(rows)).numpy()
            probability = scores.sigmoid().numpy()
        cutoff = threshold(peaks[calibration], truth[calibration])
        accepted = scores.numpy() >= cutoff
        onset = np.full(len(rows), np.inf)
        np.minimum.at(onset, owners[accepted], times[accepted])
        decisions[arm] = onset
        for owner, time_ms, chance in zip(owners, times, probability, strict=True):
            rows[owner].setdefault("proposals", {}).setdefault(arm, []).append(
                {"milliseconds_from_annotated_onset": float(time_ms), "floor_grab_score": float(chance)})
        torch.save({"model": model.state_dict(), "optimizer": optimizer, "seed": SEED,
                    "normalization_mean": torch.from_numpy(mean), "normalization_scale": torch.from_numpy(scale),
                    "cutoff_logit": cutoff, "history_frames": HISTORY_FRAMES}, output / f"{arm}.pt")
        training_log[arm] = {"loss": losses, "cutoff_logit": cutoff}
    for name, onset in decisions.items():
        for row, detected in zip(rows, onset, strict=True):
            row.setdefault("decisions_ms", {})[name] = float(detected) if np.isfinite(detected) else None

    result = {}
    for phase in ("calibration", "test"):
        mask = split == phase
        selected = [row for row, eligible in zip(rows, mask, strict=True) if eligible]
        result[phase] = {name: summarize(selected, outcome[mask]) for name, outcome in decisions.items()}
    return {"training_events_with_vad_proposal": len(train_ids), "training_windows": int(training.sum()),
            "training": training_log, "results": result}


def match_cohort(rows, prior_report):
    prior = {row["id"]: row for row in prior_report["rows"]}
    if (len(rows) != len(prior) or set(prior) != {row["id"] for row in rows}
            or any((row["actor_pcm_sha256"], row["floor_pcm_sha256"], row["split"], row["target"], row["stock_128ms_ms"])
                   != (prior[row["id"]]["caller_pcm_sha256"], prior[row["id"]]["floor_pcm_sha256"], prior[row["id"]]["split"],
                       prior[row["id"]]["target"], prior[row["id"]]["stock"]) for row in rows)):
        raise ValueError("the event-loss trial differs from its pinned acoustic cohort")
    return prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "split", "inventory", "vad", "prior", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    pins = {key: digest(getattr(args, key)) for key in ("index", "split", "inventory", "vad")}
    prior = json.loads(args.prior.read_text())
    if pins != prior["inputs"]:
        raise ValueError("use the same headset inventory, annotations, split and VAD as the prior comparison")
    acts, assignments = partitions(args.index, args.split)
    assets = verified_assets(args.index, args.inventory)
    rows, prefixes, _, owners, times, excluded = collect(acts, assignments, assets, args.vad, caller_prefix=caller_prefix)
    reference = match_cohort(rows, prior)
    args.out.mkdir(mode=0o700)
    comparison = compare(rows, prefixes, owners, times, reference, args.out)
    write_json(args.out / "result.json", {
        "scope": "paired offline workstation ICSI floor control, with labels used to associate streaming proposals",
        "prior_report_sha256": digest(args.prior), "inputs": pins, "excluded": excluded,
        "frame_ms": CAUSAL_FRAME_MS, "decision_wait_ms": WAIT_MS, "history_frames": HISTORY_FRAMES,
        "device": "CPU", "torch_version": torch.__version__, "seed": SEED, "epochs": EPOCHS,
        "model": "shared temporal convolution with 12 channels in each of two layers",
        "threshold_selection": "match the fixed five-percent false-cut target on speaker-disjoint calibration only",
        **comparison, "rows": rows})
    print(json.dumps(comparison["results"], indent=2))


if __name__ == "__main__":
    main()
