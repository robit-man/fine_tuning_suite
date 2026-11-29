"""Retest the evidence updater with tool-attached revision and assertion facts."""

import argparse
import json
from pathlib import Path

import torch

from cases import fingerprint, make
from train import EvidenceReader, measure, train


def metadata(data, split, pairs):
    cases = make(split, pairs)
    if fingerprint(cases) != data["fingerprint"] or [item.key for item in cases] != data["ids"]:
        raise ValueError(f"tool metadata does not match the captured messages for {split}")
    return cases


def current_events(data, cases):
    """Scope by actual tool execution revision. Historical findings stay in the prompt."""
    result = dict(data)
    event_rows, state_rows, obs_rows = [], [], []
    for index, case in enumerate(cases):
        active = [j for j, observation in enumerate(case.observations) if not observation.old]
        event_rows.append(data["events"][index, active])
        state_rows.append(data["state"][index, active])
        obs_rows.append(data["observation"][index, active])
    result["events"] = torch.nn.utils.rnn.pad_sequence(event_rows, batch_first=True)
    result["state"] = torch.nn.utils.rnn.pad_sequence(state_rows, batch_first=True, padding_value=-100)
    result["observation"] = torch.nn.utils.rnn.pad_sequence(obs_rows, batch_first=True, padding_value=-100)
    return result


def gate_rows(rows, cases):
    """Require an actual failed current assertion before asserting a defect."""
    result = []
    for raw, case in zip(rows, cases):
        active_failure = any(not receipt.old and receipt.defect for receipt in case.observations)
        chosen = raw["chosen"] if active_failure else 2
        result.append({**raw, "chosen": chosen, "correct": chosen == raw["expected"]})
    return result


def summarize(rows):
    given = [row for row in rows if row["expected"] != 2]
    control = [row for row in rows if row["expected"] == 2]
    pairs = {row["id"]: row["correct"] for row in given}
    return {"correct": sum(row["correct"] for row in rows), "cases": len(rows),
            "supported": sum(row["correct"] for row in given), "supported_n": len(given),
            "unwanted": sum(not row["correct"] for row in control), "controls": len(control),
            "both_pair_members_correct": sum(value and pairs[name[:-1] + "1"] for name, value in pairs.items()
                                              if name.endswith("-0")),
            "pairs": len(given) // 2}


def load(path):
    return torch.load(path, weights_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("activations", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pairs", type=int, default=48)
    args = parser.parse_args()
    torch.set_num_threads(4)
    training = load(args.activations / "train.pt")
    validation = load(args.activations / "development.pt")
    audit = load(args.audit)
    audit_cases = metadata(audit, "audit", args.pairs)
    for data, name, pairs in ((training, "train", 144), (validation, "development", 24)):
        metadata(data, name, pairs)
    old = load(args.previous / "trace.pt")
    previous = EvidenceReader()
    previous.load_state_dict(old["state"])
    previous.eval()
    _, raw = measure(previous, "trace", audit, old["threshold"])
    baseline = gate_rows(raw, audit_cases)
    train_cases = metadata(training, "train", 144)
    dev_cases = metadata(validation, "development", 24)
    model, threshold, epoch, dev_score = train(
        "trace", current_events(training, train_cases), current_events(validation, dev_cases), 34, 72521)
    _, revision_aware = measure(model, "trace", current_events(audit, audit_cases), threshold)
    gated = gate_rows(revision_aware, audit_cases)
    receipt = [
        {"id": row["id"], "expected": row["expected"], "chosen": case.trace()[-1][0],
         "correct": case.trace()[-1][0] == row["expected"]}
        for row, case in zip(raw, audit_cases)
    ]
    arms = {"trace": raw, "trace+assertion-gate": baseline, "typed-trace": revision_aware,
            "typed-trace+assertion-gate": gated, "exact-typed-receipt": receipt}
    result = {"audit_fingerprint": audit["fingerprint"], "families": sorted(set(audit["families"])),
              "revision_aware_fit": {"selected_epoch": epoch, "threshold": threshold, "dev_balanced": dev_score},
              "arms": {name: summarize(rows) for name, rows in arms.items()}}
    with (args.output / "provenance-summary.json").open("x") as out:
        print(json.dumps(result, indent=2), file=out)
    with (args.output / "provenance.jsonl").open("x") as out:
        for name, rows in arms.items():
            for row in rows:
                print(json.dumps({"arm": name, **row}), file=out)
    with (args.output / "typed-trace.pt").open("xb") as out:
        torch.save({"state": model.state_dict(), "threshold": threshold, "type": "typed-trace"}, out)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
