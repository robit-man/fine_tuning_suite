"""Preserve the first validated Prism candidate while its fit continues."""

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


def snapshot(fit, destination, first_update):
    """Copy one verified candidate once its first validation row is durable."""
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
        elif first_update < recipe["updates"]:
            next_update = min(2 * first_update, recipe["updates"])
            # A legacy fit may replace its adapter before it appends the next validation row.
            if read_steps(fit)[-1]["step"] >= next_update - 1:
                raise ValueError("a later validation could already have replaced the unlabelled adapter")
        receipt = {"update": first_update, "adapter_sha256": digest(artifact), "recipe_sha256": recipe_digest,
                   "parent_profile_sha256": recipe["profile_sha256"], "validation": row}
        (staging / "checkpoint.json").write_text(json.dumps(receipt, indent=2) + "\n")
        staging.rename(destination)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-output", type=Path, required=True)
    parser.add_argument("--first-update", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = snapshot(args.fit_output, args.out, args.first_update)
    if result is None:
        raise SystemExit(75)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
