"""Distill the original Sophon acoustic turn model on fixed meeting partitions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from safetensors.torch import save_file

from training_suite.models.duplex_turn_readout import make_turn_readout, TURN_STATES


class Prefixes(Dataset):
    def __init__(self, receipts, partition):
        self.examples = []
        for receipt in receipts:
            for line in receipt.read_text().splitlines():
                row = json.loads(line)
                if row["partition"] != partition:
                    raise ValueError(f"wrong partition in {receipt}")
                directory = receipt.parent / ("train-features" if receipt.name == "full-train.jsonl" else receipt.stem + "-features")
                feature = directory / row["feature_file"]
                if hashlib.sha256(feature.read_bytes()).hexdigest() != row["feature_sha256"]:
                    raise ValueError(f"changed encoder feature: {feature}")
                values = np.load(feature, allow_pickle=False).astype(np.float32)
                if values.ndim != 2 or not values.shape[0] or not np.isfinite(values).all():
                    raise ValueError(f"invalid acoustic feature: {feature}")
                probs = [row["teacher_probabilities"][key] for key in TURN_STATES]
                label = {"speaker_handoff": 1, "within_act_pause": 0, "backchannel": 2}.get(row["label"], -1)
                self.examples.append((row, torch.from_numpy(values), torch.tensor(probs), label))
        if not self.examples or len({row[0]["id"] for row in self.examples}) != len(self.examples):
            raise ValueError("empty or duplicate teacher inventory")
        self.meetings = {row[0]["meeting"] for row in self.examples}
        self.input_size = self.examples[0][1].shape[1]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        _, values, probs, label = self.examples[index]
        return values, probs, label


def collate(rows):
    features, probs, labels = zip(*rows)
    lengths = torch.tensor([value.shape[0] for value in features])
    return (torch.nn.utils.rnn.pad_sequence(features, batch_first=True), lengths,
            torch.stack(probs), torch.tensor(labels))


def loss_fn(logits, teacher, labels, *, teacher_weight=1.0, ranking_weight=0.0):
    soft = teacher_weight * F.kl_div(F.log_softmax(logits, -1), teacher, reduction="batchmean")
    endpoint = (labels == 0) | (labels == 1)
    if endpoint.any():
        log_odds = logits[endpoint, 0] - torch.logsumexp(logits[endpoint, 1:], -1)
        soft = soft + F.binary_cross_entropy_with_logits(log_odds, labels[endpoint].float())
    backchannels = labels == 2
    if backchannels.any():
        soft = soft + F.cross_entropy(logits[backchannels], labels[backchannels])
    if ranking_weight:
        # The deployment threshold is set by the most confident annotated
        # holds, so penalize incorrectly ordered handoff/hold pairs directly.
        # Unreviewed teacher-only windows never enter the categorical ranking.
        release = labels == 1
        hold = (labels == 0) | backchannels
        if release.any() and hold.any():
            odds = logits[:, 0] - torch.logsumexp(logits[:, 1:], -1)
            ranking = F.softplus(odds[hold, None] - odds[None, release]).mean()
            soft = soft + ranking_weight * ranking
    return soft


@torch.inference_mode()
def predict(model, dataset):
    model.eval()
    probabilities, teachers, labels = [], [], []
    for features, lengths, teacher, label in DataLoader(dataset, batch_size=64, collate_fn=collate):
        probabilities.append(model(features, lengths).softmax(-1))
        teachers.append(teacher)
        labels.append(label)
    return tuple(torch.cat(rows).numpy() for rows in (probabilities, teachers, labels))


def event_probabilities(probabilities, labels, dataset):
    """Use the maximum release probability over every observed prefix of an event."""
    grouped = {}
    for index, (record, *_other) in enumerate(dataset.examples):
        event = ":".join(record["id"].split(":")[:2])
        key = (record["meeting"], event)
        existing = grouped.get(key)
        if existing is not None and labels[existing] != labels[index]:
            raise ValueError("one conversational event has conflicting annotations")
        if existing is None or probabilities[index, 0] > probabilities[existing, 0]:
            grouped[key] = index
    indices = list(grouped.values())
    return probabilities[indices], labels[indices]


def threshold_for(probabilities, labels, limit):
    holds = [probabilities[labels == label, 0] for label in (0, 2) if (labels == label).any()]
    if not holds:
        raise ValueError("calibration requires independent hold examples")
    # Preserve the existing false-fast-release budget separately for pauses
    # and backchannels. The different family sizes must not dilute either gate.
    candidates = np.unique(np.r_[0., *(np.nextafter(values, np.inf) for values in holds), 1.])
    return float(next(value for value in candidates if all((values >= value).mean() <= limit for values in holds)))


def metrics(probs, labels, threshold):
    selected = probs[:, 0] >= threshold
    result = {"threshold": threshold}
    for label, name in ((0, "within_pause"), (1, "handoff"), (2, "backchannel")):
        mask = labels == label
        result[name] = {"count": int(mask.sum()), "releases": int((selected & mask).sum()),
                        "release_rate": float(selected[mask].mean()) if mask.any() else None}
    return result


def causal_schedule(probabilities, labels, dataset, limit=0., delays=(200, 350, 500, 800), *, handoff_deadline_ms=None):
    """Calibrate monotone release thresholds under an event-level premature-release budget."""
    if handoff_deadline_ms is not None and (not np.isfinite(handoff_deadline_ms)
                                            or not delays[0] <= handoff_deadline_ms <= delays[-1]):
        raise ValueError("handoff deadline must fit the registered causal schedule")
    observed = np.array([row.get("checkpoint_delay_ms", 200) for row, *_ in dataset.examples])
    buckets = np.clip(np.searchsorted(delays, observed + 10, side="right") - 1, 0, len(delays) - 1)
    holds = labels != 1
    backchannels = probabilities[labels == 2, 0]
    backchannel_floor = float(backchannels.max()) if backchannels.size else 0.
    thresholds = []
    for index in range(len(delays)):
        values = probabilities[holds & (buckets == index), 0]
        floor = max(backchannel_floor, float(values.max()) if values.size else 0.)
        thresholds.append(min(1., float(np.nextafter(np.float32(floor), np.float32(np.inf)))))
    # A later check must never demand a stronger confidence than an earlier one.
    thresholds = np.maximum.accumulate(thresholds[::-1])[::-1]
    if limit > 0:
        events, group_indices, event_labels = {}, [], []
        for index, (record, *_other) in enumerate(dataset.examples):
            key = (record["meeting"], ":".join(record["id"].split(":")[:2]))
            if key not in events:
                events[key] = len(events)
                event_labels.append(labels[index])
            group_indices.append(events[key])
        event_labels = np.asarray(event_labels)
        group_indices = np.asarray(group_indices)
        maxima = np.full((len(events), len(delays)), -np.inf)
        np.maximum.at(maxima, (group_indices, buckets), probabilities[:, 0])
        pause = event_labels == 0
        handoff = event_labels == 1
        pause_budget = int(limit * pause.sum())
        strictly_above_backchannels = float(np.nextafter(np.float32(backchannel_floor), np.float32(np.inf)))

        def quality(schedule):
            releases = maxima >= schedule
            false_pauses = int(releases[pause].any(axis=1).sum())
            if false_pauses > pause_budget or releases[event_labels == 2].any():
                return None
            by_delay = releases[handoff]
            released = by_delay.any(axis=1)
            earliest = np.argmax(by_delay[released], axis=1)
            if handoff_deadline_ms is not None:
                # Optimize the observed causal check time, including off-grid
                # prefixes. The final fallback already releases silent turns,
                # so prioritize handoffs before the registered timing target.
                observed_release = (labels == 1) & (probabilities[:, 0] >= schedule[buckets])
                event_delays = np.full(len(events), np.inf)
                np.minimum.at(event_delays, group_indices[observed_release], observed[observed_release])
                early = event_delays[handoff] <= handoff_deadline_ms
                saved = np.maximum(0, delays[-1] - event_delays[handoff]).sum()
                return int(early.sum()), float(saved), int(released.sum()), -false_pauses
            return int(released.sum()), -int(np.asarray(delays)[earliest].sum()), -false_pauses

        # Search the finite confidence breakpoints of calibration handoffs.
        # Coordinate descent retains monotonicity and evaluates the union of
        # premature releases across all checks of each annotated event.
        best = quality(thresholds)
        if best is None:
            raise ValueError("initial causal schedule cannot fit the calibration release budget")
        while True:
            improved = False
            for index in reversed(range(len(delays))):
                lower_bound = max(strictly_above_backchannels, thresholds[index + 1] if index + 1 < len(delays) else 0.)
                candidates = np.unique(maxima[handoff, index])
                for value in candidates[(candidates >= lower_bound) & (candidates < thresholds[index])]:
                    proposal = thresholds.copy()
                    proposal[index] = value
                    score = quality(proposal)
                    if score is not None and score > best:
                        thresholds, best = proposal, score
                        improved = True
            if not improved:
                break
    margin = probabilities.copy()
    margin[:, 0] = probabilities[:, 0] - thresholds[buckets]
    event_probs, event_labels = event_probabilities(margin, labels, dataset)
    scores = metrics(event_probs, event_labels, 0.)
    earliest = {}
    for index, (record, *_other) in enumerate(dataset.examples):
        if labels[index] != 1 or margin[index, 0] < 0:
            continue
        key = (record["meeting"], ":".join(record["id"].split(":")[:2]))
        earliest[key] = min(earliest.get(key, float("inf")), observed[index])
    scores["handoff"]["earliest_release_p50_ms"] = float(np.median(list(earliest.values()))) if earliest else None
    scores["handoff"]["earliest_release_p95_ms"] = float(np.percentile(list(earliest.values()), 95)) if earliest else None
    if handoff_deadline_ms is not None:
        scores["handoff"]["deadline_ms"] = handoff_deadline_ms
        scores["handoff"]["releases_by_deadline"] = int(sum(delay <= handoff_deadline_ms for delay in earliest.values()))
        scores["handoff"]["time_saved_before_fallback_ms"] = float(sum(max(0, delays[-1] - delay) for delay in earliest.values()))
    schedule = [{"silence_ms": delay, "threshold": float(value)} for delay, value in zip(delays, thresholds)]
    return schedule, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--calibration", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--false-release-limit", type=float, default=.025)
    parser.add_argument("--calibration-release-limit", type=float)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--dropout", type=float, default=0.)
    parser.add_argument("--teacher-weight", type=float, default=1.)
    parser.add_argument("--ranking-weight", type=float, default=0.)
    parser.add_argument("--architecture", choices=("DuplexTurnReadout", "DuplexPooledReadout"), default="DuplexTurnReadout")
    parser.add_argument("--causal-schedule", action="store_true")
    parser.add_argument("--causal-checkpoints", type=int, nargs="+", default=[200, 350, 500, 800])
    parser.add_argument("--native-projector-sha256")
    args = parser.parse_args()
    calibration_limit = args.false_release_limit if args.calibration_release_limit is None else args.calibration_release_limit
    if not 0 <= calibration_limit <= args.false_release_limit:
        parser.error("calibration budget must fit the registered false-release gate")
    if not np.isfinite(args.ranking_weight) or args.ranking_weight < 0:
        parser.error("ranking weight must be finite and nonnegative")
    if args.causal_checkpoints[0] != 200 or any(a >= b for a, b in zip(args.causal_checkpoints, args.causal_checkpoints[1:])):
        parser.error("causal checkpoints must increase from 200 milliseconds")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    train, calibration = Prefixes(args.train, "train"), Prefixes(args.calibration, "calibration")
    if args.native_projector_sha256 and any(row.get("projector_sha256") != args.native_projector_sha256
            for dataset in (train, calibration) for row, *_ in dataset.examples):
        raise ValueError("projected feature receipt does not match original native projector")
    if train.meetings & calibration.meetings:
        raise ValueError("teacher training and calibration meetings overlap")
    args.output.mkdir(parents=True, exist_ok=True)
    model = make_turn_readout(args.architecture, train.input_size, dropout=args.dropout)
    loader = DataLoader(train, batch_size=48, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.01)
    best = None
    for epoch in range(args.epochs):
        model.train()
        losses = []
        start = time.monotonic()
        for features, lengths, teacher, label in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(features, lengths), teacher, label, teacher_weight=args.teacher_weight,
                           ranking_weight=args.ranking_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
        probs, teacher, labels = predict(model, calibration)
        event_probs, event_labels = event_probabilities(probs, labels, calibration)
        cutoff = threshold_for(event_probs, event_labels, calibration_limit)
        scores = metrics(event_probs, event_labels, cutoff)
        schedule = None
        if args.causal_schedule:
            schedule, scores = causal_schedule(probs, labels, calibration, args.calibration_release_limit or 0.,
                                               args.causal_checkpoints)
        # Choose only on calibration data, retaining the existing false-release gate.
        divergence = float(np.sum(teacher * (np.log(np.maximum(teacher, 1e-9)) - np.log(np.maximum(probs, 1e-9))), axis=1).mean())
        release_delay = scores["handoff"].get("earliest_release_p50_ms")
        score = (scores["handoff"]["releases"], -release_delay if release_delay is not None else -float("inf"), -divergence)
        if best is None or score > best[0]:
            best = (score, cutoff, scores, divergence, epoch + 1, schedule)
            save_file({name: tensor.detach().contiguous() for name, tensor in model.state_dict().items()},
                      args.output / "readout.safetensors")
        print(json.dumps({"epoch": epoch + 1, "total": args.epochs, "loss": float(np.mean(losses)),
                          "calibration": scores, "causal_schedule": schedule, "kl": divergence,
                          "elapsed_s": time.monotonic() - start}), flush=True)
    teacher_events, teacher_labels = event_probabilities(teacher, labels, calibration)
    teacher_cutoff = threshold_for(teacher_events, teacher_labels, calibration_limit)
    descriptor = {"schema": 1, "architecture": args.architecture, "input_size": train.input_size, "hidden_size": 64,
                  "states": list(TURN_STATES), "finished_threshold": best[1], "false_release_limit": args.false_release_limit,
                  "calibration_release_limit": calibration_limit,
                  "calibration": best[2], "calibration_kl": best[3], "selected_epoch": best[4],
                  "original_teacher_calibration": metrics(teacher_events, teacher_labels, teacher_cutoff),
                  "training_count": len(train), "calibration_count": len(calibration),
                  "training_options": {"learning_rate": args.learning_rate, "dropout": args.dropout,
                                       "teacher_weight": args.teacher_weight, "ranking_weight": args.ranking_weight},
                  "training_receipts": [hashlib.sha256(path.read_bytes()).hexdigest() for path in args.train],
                  "calibration_receipts": [hashlib.sha256(path.read_bytes()).hexdigest() for path in args.calibration],
                  "readout_sha256": hashlib.sha256((args.output / "readout.safetensors").read_bytes()).hexdigest()}
    if best[5] is not None:
        descriptor["causal_schedule"] = best[5]
    if args.native_projector_sha256:
        descriptor.update(feature_space="native_projector", projector_sha256=args.native_projector_sha256)
    (args.output / "readout.json").write_text(json.dumps(descriptor, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
