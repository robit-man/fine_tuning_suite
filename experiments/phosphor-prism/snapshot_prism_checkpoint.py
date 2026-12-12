"""Seal a Prism checkpoint for evaluation without modifying the running fit."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from safetensors import safe_open


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_steps(fit):
    try:
        with (fit / "steps.jsonl").open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.endswith("\n")]
    except FileNotFoundError:
        return []


def snapshot(fit, destination, first_update, *, completed_fit=None):
    """Copy one verified candidate once its validation row is durable."""
    if destination.exists():
        raise FileExistsError(destination)
    recipe_path = fit / "recipe.json"
    recipe = json.loads(recipe_path.read_text())
    if not 0 < first_update <= recipe["updates"]:
        raise ValueError("first validation update is outside the fit schedule")
    steps = read_steps(fit)
    row = next((step for step in steps if step["step"] == first_update), None)
    if row is None:
        if steps and steps[-1]["step"] >= first_update:
            raise ValueError("the requested validation row is missing")
        return None
    if not math.isfinite(row.get("validation_loss", math.nan)) or not row.get("validation_groups"):
        raise ValueError("the first validation needs a finite loss and cohort results")

    source = fit / "attention.safetensors"
    recipe_digest = digest(recipe_path)
    with TemporaryDirectory(prefix=".checkpoint-", dir=destination.parent) as tmp:
        staging = Path(tmp) / "snapshot"
        staging.mkdir(mode=0o700)
        artifact = staging / source.name
        shutil.copyfile(source, artifact)
        with safe_open(artifact, framework="numpy") as weights:
            metadata = weights.metadata() or {}
        if metadata.get("recipe_sha256") != recipe_digest:
            raise ValueError("adapter belongs to a different fit recipe")
        if published := metadata.get("checkpoint_update"):
            if int(published) != first_update:
                raise ValueError("adapter belongs to a different validation update")
        elif completed_fit is None and first_update < recipe["updates"]:
            next_update = min(2 * first_update, recipe["updates"])
            # A legacy fit may replace its adapter before it appends the next validation row.
            if read_steps(fit)[-1]["step"] >= next_update - 1:
                raise ValueError("a later validation could already have replaced the unlabelled adapter")
        receipt = {"update": first_update, "adapter_sha256": digest(artifact), "recipe_sha256": recipe_digest,
                   "parent_profile_sha256": recipe["profile_sha256"], "validation": row}
        if completed_fit is not None:
            if receipt["adapter_sha256"] != completed_fit["adapter_sha256"]:
                raise ValueError("adapter digest differs from the complete fit summary")
            receipt["completed_fit"] = completed_fit
        (staging / "checkpoint.json").write_text(json.dumps(receipt, indent=2) + "\n")
        staging.rename(destination)
    return receipt


def snapshot_best(fit, destination):
    """Seal the lowest-loss published adapter after all scheduled updates."""
    summary_path = fit / "summary.json"
    try:
        summary_bytes = summary_path.read_bytes()
    except FileNotFoundError:
        return None
    summary = json.loads(summary_bytes)
    recipe_path = fit / "recipe.json"
    recipe = json.loads(recipe_path.read_text())
    updates = recipe["updates"]
    steps = read_steps(fit)
    if (summary.get("completed_updates") != updates or not steps or steps[-1]["step"] != updates
            or summary.get("recipe_sha256") != digest(recipe_path)):
        raise ValueError("fit summary and optimizer journal do not establish a completed fit")
    validations = [row for row in steps if "validation_loss" in row]
    if not validations or validations[-1]["step"] != updates:
        raise ValueError("completed fit needs its final validation")
    qualifying = [row for row in validations if math.isfinite(row["validation_loss"])]
    if not qualifying:
        raise ValueError("completed fit has no finite validation loss")
    winner = min(qualifying, key=lambda row: (row["validation_loss"], row["step"]))
    if winner["validation_loss"] != summary.get("best_validation_loss"):
        raise ValueError("fit summary and optimizer journal disagree on the selected loss")
    return snapshot(fit, destination, winner["step"], completed_fit={
        "updates": updates, "summary_sha256": hashlib.sha256(summary_bytes).hexdigest(),
        "adapter_sha256": summary["adapter_sha256"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-output", type=Path, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--first-update", type=int)
    choice.add_argument("--best-after-fit", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.best_after_fit:
        result = snapshot_best(args.fit_output, args.out)
    else:
        result = snapshot(args.fit_output, args.out, args.first_update)
    if result is None:
        raise SystemExit(75)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
