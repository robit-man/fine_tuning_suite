"""Record the predeclared executable development gate before fresh confirmation."""

import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = json.loads(args.development.read_text())
    scores = result["pass_counts"]
    sizes = result["tasks_by_domain"]
    reasoning = result["median_reasoning_chars"]
    code_gain = scores["adapted/code"] - scores["stock/code"]
    grid_gain = scores["adapted/grid"] - scores["stock/grid"]
    complete = len(result["trials"]) == 2 * sum(sizes.values()) and all(x["http"] == 200 for x in result["trials"])
    required = math.ceil(sizes["code"] * 0.05)
    preserved = reasoning["adapted/code"] >= 0.5 * reasoning["stock/code"]
    checks = {"complete": complete, "direct_dev_gain_at_least_5pp": code_gain >= required,
              "grid_dev_nondecreasing": grid_gain >= 0}
    data = {"passes": all(checks.values()), "checks": checks, "code_gain": code_gain,
            "grid_gain": grid_gain, "minimum_code_gain": required, "denominators": sizes,
            "median_reasoning_chars": reasoning, "reasoning_retention_diagnostic": preserved}
    with args.output.open("x") as out:
        print(json.dumps(data, indent=2), file=out)
    print(json.dumps(data))


if __name__ == "__main__":
    main()
