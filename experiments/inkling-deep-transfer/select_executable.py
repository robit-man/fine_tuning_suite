"""Select the checkpoint using executed development outputs."""

import argparse
import hashlib
import json
from pathlib import Path


def read_screen(path):
    result = json.loads(path.read_text())
    expected = {(arm, kind): 8 for arm in ("stock", "adapted") for kind in ("code", "grid")}
    cases = {}
    for trial in result["trials"]:
        group = (trial["arm"], trial["kind"])
        key = (group, trial["id"])
        if group not in expected or key in cases or trial["http"] != 200 or trial["error"]:
            raise ValueError(f"invalid or failed checkpoint screen trial: {key}")
        cases[key] = trial["pass"]
    for (arm, kind), size in expected.items():
        outcomes = [outcome for ((label, domain), _), outcome in cases.items() if (label, domain) == (arm, kind)]
        if len(outcomes) != size or sum(outcomes) != result["pass_counts"][f"{arm}/{kind}"]:
            raise ValueError(f"incomplete or inconsistent checkpoint screen: {arm}/{kind}")
    return result, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("screens", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    options = []
    identities = set()
    matched = []
    for epoch in (1, 2):
        file = args.screens / f"screen-{epoch:02d}.json"
        result, cases = read_screen(file)
        identities.add(json.dumps(result["identity"], sort_keys=True))
        matched.append({key for key in cases})
        counts = result["pass_counts"]
        options.append((counts["adapted/code"], counts["adapted/grid"], -epoch, result["candidate_digest"]))
    if len(identities) != 1 or matched[0] != matched[1]:
        raise ValueError("checkpoint screens have different stocks or task cohorts")
    selected = max(options)
    epoch = -selected[2]
    directory = (args.fit / f"epoch-{epoch:02d}").resolve()
    with (directory / "adapter_model.safetensors").open("rb") as file:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
    receipt = {"criterion": "verified development code solves, grid solves, then earlier epoch",
               "selected_epoch": epoch, "checkpoint": str(directory),
               "checkpoint_sha256": sha, "screen_candidate_digest": selected[3],
               "screen_tasks": 16, "comparisons": [
                   {"epoch": -row[2], "code": row[0], "grid": row[1], "digest": row[3]} for row in options]}
    with args.output.open("x") as out:
        print(json.dumps(receipt, indent=2), file=out)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
