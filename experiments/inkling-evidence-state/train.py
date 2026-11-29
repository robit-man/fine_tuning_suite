"""Distill verified diagnostic updates into a small recurrent frozen-backbone head."""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean

import torch
from torch import nn
from torch.nn import functional as F


class EvidenceReader(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(2304), nn.Linear(2304, width), nn.GELU())
        self.attend = nn.Linear(width, 1)
        self.update = nn.GRUCell(width, width)
        self.receipt = nn.Linear(width, 3)
        self.decision = nn.Linear(width, 3)

    def forward(self, events):
        segments = self.project(events.float())
        weight = self.attend(segments).softmax(dim=-2)
        encoded = (segments * weight).sum(dim=-2)
        state = encoded.new_zeros((events.size(0), encoded.size(-1)))
        decisions = []
        for observation in encoded.unbind(1):
            state = self.update(observation, state)
            decisions.append(self.decision(state))
        return torch.stack(decisions, dim=1), self.receipt(encoded)


class LastToken(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.head = nn.Sequential(nn.LayerNorm(2304), nn.Linear(2304, width), nn.GELU(),
                                  nn.Linear(width, width), nn.GELU(), nn.Linear(width, 3))

    def forward(self, context):
        return self.head(context.float())


def decision_targets(batch):
    end = (batch["state"] != -100).sum(dim=1) - 1
    rows = torch.arange(len(end))
    return rows, end, batch["state"][rows, end]


def objective(model, arm, batch):
    rows, end, gold = decision_targets(batch)
    if arm == "pooled":
        return F.cross_entropy(model(batch["context"]), gold)
    states, observations = model(batch["events"])
    if arm == "final":
        return F.cross_entropy(states[rows, end], gold)
    return (F.cross_entropy(states.transpose(1, 2), batch["state"]) +
            0.35 * F.cross_entropy(observations.transpose(1, 2), batch["observation"]))


@torch.no_grad()
def outputs(model, arm, batch):
    rows, end, gold = decision_targets(batch)
    if arm == "pooled":
        final, states, observations = model(batch["context"]), None, None
    else:
        states, observations = model(batch["events"])
        final = states[rows, end]
    certainty, predictions = final.softmax(dim=1).max(dim=1)
    return predictions, certainty, gold, states, observations


def calibrate(predictions, confidence, gold):
    best = None
    for threshold in (0.0, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95):
        chosen = predictions.masked_fill(confidence < threshold, 2)
        correct = (chosen == gold).float()
        supported = gold != 2
        # Balance the purpose of the route with the abstention controls.
        score = (mean((correct[supported].mean().item(), correct[~supported].mean().item())),
                 correct.mean().item(), threshold)
        if best is None or score > best:
            best = score
    return best


def train(arm, train_set, dev_set, epochs, seed):
    torch.manual_seed(seed)
    model = LastToken() if arm == "pooled" else EvidenceReader()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.015)
    best = None
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(train_set["ids"])).split(32):
            focused = {key: train_set[key][idx] for key in ("events", "context", "state", "observation")}
            opt.zero_grad(set_to_none=True)
            loss = objective(model, arm, focused)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        model.eval()
        predicted, confidence, truth, _, _ = outputs(model, arm, dev_set)
        score = calibrate(predicted, confidence, truth)
        if best is None or score > best[0]:
            best = (score, epoch + 1, deepcopy(model.state_dict()))
    score, epoch, state = best
    model.load_state_dict(state)
    return model, score[-1], epoch, score[0]


def measure(model, arm, batch, threshold):
    prediction, confidence, truth, states, observations = outputs(model, arm, batch)
    selected = prediction.masked_fill(confidence < threshold, 2)
    pairs = defaultdict(list)
    rows = []
    for index, case in enumerate(batch["ids"]):
        row = {"id": case, "scope": batch["families"][index], "expected": int(truth[index]),
               "chosen": int(selected[index]), "raw": int(prediction[index]),
               "confidence": float(confidence[index]), "correct": bool(selected[index] == truth[index])}
        if row["expected"] != 2:
            pairs[case.rsplit("-", 1)[0]].append(row["correct"])
        rows.append(row)
    count = len(rows)
    scored = [row for row in rows if row["expected"] != 2]
    controls = [row for row in rows if row["expected"] == 2]
    stats = {"cases": count, "correct": sum(row["correct"] for row in rows),
             "supported": sum(row["correct"] for row in scored), "supported_n": len(scored),
             "unwanted": sum(not row["correct"] for row in controls), "controls": len(controls),
             "both_pair_members_correct": sum(len(group) == 2 and all(group) for group in pairs.values()),
             "pairs": len(pairs)}
    if states is not None and arm == "trace":
        valid = batch["state"] != -100
        stats["intermediate_correct"] = int(((states.argmax(-1) == batch["state"]) & valid).sum())
        stats["event_role_correct"] = int(((observations.argmax(-1) == batch["observation"]) & valid).sum())
        stats["observations"] = int(valid.sum())
    return stats, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("activations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=34)
    parser.add_argument("--seed", type=int, default=72521)
    args = parser.parse_args()
    torch.set_num_threads(4)
    sets = {split: torch.load(args.activations / f"{split}.pt", weights_only=True)
            for split in ("train", "development", "test")}
    result = {"seed": args.seed, "epochs": args.epochs,
              "splits": {split: {"cases": len(data["ids"]), "fingerprint": data["fingerprint"],
                                "median_native_ms": data["captured_ms"]} for split, data in sets.items()},
              "arms": {}}
    for arm in ("pooled", "final", "trace"):
        model, threshold, epoch, dev_score = train(arm, sets["train"], sets["development"], args.epochs, args.seed)
        stats, rows = measure(model, arm, sets["test"], threshold)
        item = {"threshold": threshold, "selected_epoch": epoch, "dev_balanced": dev_score,
                "trainable_parameters": sum(t.numel() for t in model.parameters()), **stats}
        with (args.output / f"{arm}.pt").open("xb") as path:
            torch.save({"state": model.state_dict(), "threshold": threshold, "type": arm}, path)
        with (args.output / f"{arm}.jsonl").open("x") as path:
            for row in rows:
                print(json.dumps(row), file=path)
        result["arms"][arm] = item
        print(json.dumps({arm: item}), flush=True)
    with (args.output / "adapter-summary.json").open("x") as stream:
        print(json.dumps(result, indent=2), file=stream)


if __name__ == "__main__":
    main()
