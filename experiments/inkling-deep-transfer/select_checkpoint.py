"""Freeze a development-selected adapter before running any held-out candidate."""

import argparse
import hashlib
import json
from pathlib import Path


def hash_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    options = []
    for epoch in range(1, args.epochs + 1):
        directory = args.fit / f"epoch-{epoch:02d}"
        received = json.loads((directory / "receipt.json").read_text())
        assert received["epoch"] == epoch
        options.append((received["dev_loss"], epoch, directory, received))
    minimum, epoch, directory, selected = min(options)
    if minimum >= selected["baseline_dev_loss"]:
        raise RuntimeError("no checkpoint beat baseline on development loss")
    decision = {"criterion": "minimum macro-average held-out development completion loss",
                "cohort_sha256": hash_file(args.cohort), "selected_epoch": epoch,
                "checkpoint": str(directory.resolve()),
                "checkpoint_sha256": hash_file(directory / "adapter_model.safetensors"),
                "results": [details for _, _, _, details in options]}
    with args.output.open("x") as result:
        print(json.dumps(decision, indent=2), file=result)
    print(json.dumps(decision))


if __name__ == "__main__":
    main()
