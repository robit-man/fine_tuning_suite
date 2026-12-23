"""Select a causal floor schedule using the registered handoff timing target."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from fit_duplex_turn_readout import Prefixes, causal_schedule, predict
from training_suite.models.duplex_turn_readout import make_turn_readout


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, nargs="+", required=True)
    parser.add_argument("--handoff-deadline-ms", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    descriptor = json.loads((args.checkpoint / "readout.json").read_text())
    weights = args.checkpoint / "readout.safetensors"
    if digest(weights) != descriptor["readout_sha256"]:
        raise ValueError("floor readout checkpoint differs from its descriptor")
    if [digest(path) for path in args.calibration] != descriptor["calibration_receipts"]:
        raise ValueError("floor timing calibration requires the original registered calibration partition")
    torch.set_num_threads(args.threads)
    data = Prefixes(args.calibration, "calibration")
    if data.input_size != descriptor["input_size"]:
        raise ValueError("floor timing calibration feature width changed")
    model = make_turn_readout(descriptor["architecture"], descriptor["input_size"], descriptor["hidden_size"])
    model.load_state_dict(load_file(weights, device="cpu"), strict=True)
    probabilities, _, labels = predict(model, data)
    delays = tuple(row["silence_ms"] for row in descriptor["causal_schedule"])
    schedule, calibrated = causal_schedule(probabilities, labels, data, descriptor["calibration_release_limit"], delays,
                                           handoff_deadline_ms=args.handoff_deadline_ms)
    original = descriptor["calibration"]
    descriptor.update(calibration=calibrated, causal_schedule=schedule,
                      timing_calibration={"deadline_ms": args.handoff_deadline_ms,
                                          "prior_readout_descriptor_sha256": digest(args.checkpoint / "readout.json"),
                                          "prior_calibration": original})
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "readout.safetensors").symlink_to(weights.resolve())
    (args.output / "readout.json").write_text(json.dumps(descriptor, indent=2) + "\n")
    print(json.dumps({"scope": "calibration only, unchanged floor readout tensors", "prior": original,
                      "selected": calibrated, "causal_schedule": schedule}, indent=2))


if __name__ == "__main__":
    main()
