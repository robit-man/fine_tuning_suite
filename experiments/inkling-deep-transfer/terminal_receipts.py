"""Collect official Harbor verifier results without opening the test files."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("harbor_job", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-digest", required=True)
    args = parser.parse_args()
    raw = args.cohort.read_bytes()
    expected = json.loads(raw)["cohorts"]["terminal"]
    trials = {}
    for child in args.harbor_job.glob("*/result.json"):
        record = json.loads(child.read_text())
        identity = record.get("task_id") or {}
        task = Path(record.get("task_name") or str(identity.get("path", ""))).name
        if task not in expected:
            continue
        if task in trials:
            raise ValueError(f"multiple test results for {task}")
        results = record.get("verifier_result") or {}
        rewards = results.get("rewards") or {}
        errors = record.get("exception_info")
        reward = rewards.get("reward")
        valid = isinstance(reward, (int, float))
        trials[task] = {"suite": "terminal", "id": task, "reward": reward,
                        "passes": valid and reward == 1.0, "error": errors,
                        "http": 200 if valid else 0, "verifier_missing": not valid}
    if set(expected) != set(trials):
        raise ValueError(f'incomplete Harbor cohort, missing {sorted(set(expected) - set(trials))}')
    manifest = {"cohort_sha256": hashlib.sha256(raw).hexdigest(), "model_digest": args.model_digest}
    with args.output.open("x") as out:
        print(json.dumps({"manifest": manifest}), file=out)
        for name in expected:
            print(json.dumps(trials[name]), file=out)


if __name__ == "__main__":
    main()
