"""Score the paired non-inferiority gate for one capability and runtime variant."""

import argparse
from collections import defaultdict
from hashlib import file_digest as hash_file, sha256
import json
from math import ceil, log, sqrt
from pathlib import Path
from random import Random
import re


SAMPLES = 10_000
SEED = 3127
VARIANTS = {"full_precision", "deployed"}


def file_digest(path):
    with path.open("rb") as stream:
        return hash_file(stream, "sha256").hexdigest()


def verify_ref(value, root):
    path = root / value["path"]
    if file_digest(path) != value["sha256"]:
        raise ValueError(f"changed evidence: {path}")
    return value["sha256"]


def read_registration(path, gate_path):
    raw = path.read_bytes()
    registration = json.loads(raw)
    gates = json.loads(gate_path.read_text())
    gate = gates["gates"]["capability_retention"]
    scope = registration["scope"]
    variant = registration["variant"]
    if (registration["gates_sha256"] != file_digest(gate_path) or registration["model"] not in gates["models"]
            or registration["family"] not in gate["families"] or scope not in {"development", "qualification"}
            or (variant not in VARIANTS and (scope, variant) != ("development", "development_probe"))):
        raise ValueError("unregistered retention model, family, gate or variant")
    rows = registration["cases"]
    cases = {row["id"]: row for row in rows}
    if (not cases or len(cases) != len(rows)
            or any(not row["id"].strip() or not row["cluster"].strip()
                   or not re.fullmatch(r"[0-9a-f]{64}", row["input_sha256"]) for row in rows)):
        raise ValueError("the registered cases need unique IDs, independent clusters and fixed input digests")
    configurations = {arm: verify_ref(registration["configurations"][arm], path.parent) for arm in ("parent", "candidate")}
    if configurations["parent"] == configurations["candidate"]:
        raise ValueError("parent and candidate must identify distinct configurations")
    for source in registration.get("source_evidence", {}).values():
        verify_ref(source, path.parent)
    return registration, sha256(raw).hexdigest(), gate, cases, configurations


def read_arm(path, registration_sha256, configuration_sha256, cases):
    raw = path.read_bytes()
    report = json.loads(raw)
    if (report["registration_sha256"], report["configuration_sha256"]) != (
            registration_sha256, configuration_sha256):
        raise ValueError(f"capture does not use the registered configuration and inputs: {path}")
    rows = {}
    for row in report["cases"]:
        identity = row["id"]
        if (identity in rows or identity not in cases
                or cases[identity]["input_sha256"] != row["input_sha256"] or type(row["passed"]) is not bool):
            raise ValueError(f"duplicate, foreign or unbound case in {path}: {identity}")
        verify_ref(row["receipt"], path.parent)
        rows[identity] = row["passed"]
    return rows, sha256(raw).hexdigest()


def interval(groups, confidence):
    """Resample whole clusters and preserve the number of cases in each draw."""
    totals = [(len(values), sum(values)) for values in groups.values()]
    random = Random(SEED)
    draws = []
    for _ in range(SAMPLES):
        selected = random.choices(totals, k=len(totals))
        draws.append(sum(value for _, value in selected) / sum(size for size, _ in selected))
    draws.sort()
    alpha = 1.0 - confidence
    lower, upper = draws[int(SAMPLES * alpha / 2)], draws[ceil(SAMPLES * (1 - alpha / 2)) - 1]
    method = "paired_cluster_bootstrap"
    if lower == upper:
        # A constant resample distribution does not establish zero uncertainty.
        size = sum(count for count, _ in totals)
        if all(change == 0 for values in groups.values() for change in values):
            # Bound the probability of an unseen discordant cluster, with a
            # worst-case allowance for unequal cluster sizes.
            radius = (1 - alpha ** (1 / len(totals))) * len(totals) * max(count for count, _ in totals) / size
            method = "zero_discordant_cluster_bound"
        else:
            radius = sqrt(2 * log(2 / alpha) * sum((count / size) ** 2 for count, _ in totals))
            method = "bounded_cluster_interval_for_constant_bootstrap"
        lower, upper = max(-1., lower - radius), min(1., upper + radius)
    return [lower, upper], method


def summarize(cases, parent, candidate, gate):
    groups = defaultdict(list)
    rows = []
    low_count = high_count = 0
    for identity, case in cases.items():
        left, right = parent.get(identity), candidate.get(identity)
        if left is not None and right is not None:
            groups[case["cluster"]].append(int(right) - int(left))
        low_count += int(right is True) - int(left is not False)
        high_count += int(right is not False) - int(left is True)
        rows.append({"id": identity, "cluster": case["cluster"], "parent_passed": left, "candidate_passed": right})
    registered = len(rows)
    possible = [low_count / registered, high_count / registered]
    margin = gate["paired_non_inferiority_margin_percentage_points"] / 100
    confidence = gate["confidence_level"]
    complete = len(parent) == registered and len(candidate) == registered
    bounds, method = interval(groups, confidence) if complete and len(groups) >= 2 else (None, None)
    if bounds is None:
        result = "missing_paired_evidence" if not complete else "insufficient_independent_clusters"
    elif bounds[0] >= -margin:
        result = "non_inferiority_established"
    elif bounds[1] < -margin:
        result = "regression_beyond_margin"
    else:
        result = "non_inferiority_unproven"
    parent_passes, candidate_passes = sum(parent.values()), sum(candidate.values())
    return {"result": result, "registered": registered,
            "registered_clusters": len({case["cluster"] for case in cases.values()}),
            "observed_pairs": len(parent.keys() & candidate.keys()), "paired_clusters": len(groups),
            "parent_passes": parent_passes, "candidate_passes": candidate_passes,
            "parent_missing": sorted(cases.keys() - parent.keys()), "candidate_missing": sorted(cases.keys() - candidate.keys()),
            "parent_pass_rate": parent_passes / registered, "candidate_pass_rate": candidate_passes / registered,
            "paired_delta": possible[0] if complete else None, "possible_delta": possible,
            "confidence_level": confidence, "interval_method": method, "confidence_interval": bounds,
            "required_delta_lower_bound": -margin, "rows": rows}


def score(registration_path, gates, parent, candidate):
    registration, identity, gate, cases, configs = read_registration(registration_path, gates)
    before, before_sha = read_arm(parent, identity, configs["parent"], cases)
    after, after_sha = read_arm(candidate, identity, configs["candidate"], cases)
    verdict = summarize(cases, before, after, gate)
    return {"scope": registration["scope"], "model": registration["model"], "family": registration["family"],
            "variant": registration["variant"], "registration_sha256": identity, "configurations": configs,
            "arm_reports_sha256": {"parent": before_sha, "candidate": after_sha}, **verdict}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registration", "gates", "parent", "candidate", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    report = score(args.registration, args.gates, args.parent, args.candidate)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
