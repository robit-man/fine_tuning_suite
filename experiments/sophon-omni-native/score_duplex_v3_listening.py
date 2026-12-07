"""Aggregate independent judgments on a blinded FDB v3 review packet."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from prepare_duplex_v3_listening import RATING_FIELDS, checked_file, digest, write_json


VERDICTS = {
    "grounding": {"grounded", "ungrounded", "no_reply", "unintelligible"},
    "requested_outcome": {"complete", "incomplete", "unscorable"},
    "unsupported_effect_claim": {"yes", "no", "unscorable"},
}


def read_ratings(path, expected):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != RATING_FIELDS:
            raise ValueError(f"unexpected review columns in {path}")
        answers = {}
        for raw in reader:
            key = raw["recording"], raw["reply"]
            if key not in expected or key in answers:
                raise ValueError(f"unknown or repeated listening response in {path}: {key}")
            row = {category: (raw[category] or "").strip().lower() for category in VERDICTS}
            if any(value not in VERDICTS[category] for category, value in row.items()):
                raise ValueError(f"missing or invalid listening verdict in {path}: {key}")
            if expected[key]["status"] == "uncaptured" and tuple(row.values()) != ("no_reply", "incomplete", "unscorable"):
                raise ValueError(f"uncaptured replies need the missing-response verdict in {path}: {key}")
            answers[key] = {**row, "notes": (raw["notes"] or "").strip()}
    if answers.keys() != expected.keys():
        raise ValueError(f"reviewer sheet does not cover every frozen response: {path}")
    return answers


def outcome(rows):
    return {"attempts": len(rows), "captured": sum(row["status"] == "captured" for row in rows),
            "unanimously_grounded": sum(row["unanimously_grounded"] for row in rows),
            "unanimously_complete": sum(row["unanimously_complete"] for row in rows),
            "grounding_disagreements": sum(row["grounding_disagreement"] for row in rows),
            "any_unsupported_effect_claim": sum(row["any_unsupported_effect_claim"] for row in rows),
            "any_no_reply_or_unintelligible": sum(row["any_no_reply_or_unintelligible"] for row in rows)}


def score(lineage, lineage_sha256, reviewers):
    if digest(lineage) != lineage_sha256:
        raise ValueError("the blinded listening packet differs from its frozen lineage")
    packet = json.loads(lineage.read_text())
    rows = packet["responses"]
    expected = {(row["recording"], row["reply"]): row for row in rows}
    if (packet["schema"] != "robit.fdb-v3-blind-listening-v1" or packet["recordings"] != 100
            or len(expected) != len(rows) or len(rows) != 100 * packet["lanes"]):
        raise ValueError("the listening lineage does not cover the frozen v3 packet")
    root = (lineage.parent / "listening").resolve(strict=True)
    for name, sha in packet["review_artifacts"].items():
        checked_file(root / name, root, sha)
    rated = {reviewer: read_ratings(path, expected) for reviewer, path in reviewers.items()}
    by_lane = defaultdict(list)
    for key, row in expected.items():
        judgments = {reviewer: responses[key] for reviewer, responses in rated.items()}
        grounding = {judgment["grounding"] for judgment in judgments.values()}
        by_lane[row["lane"]].append({**row, "judgments": judgments,
                                    "unanimously_grounded": grounding == {"grounded"},
                                    "unanimously_complete": all(j["requested_outcome"] == "complete" for j in judgments.values()),
                                    "grounding_disagreement": len(grounding) > 1,
                                    "any_unsupported_effect_claim": any(j["unsupported_effect_claim"] == "yes" for j in judgments.values()),
                                    "any_no_reply_or_unintelligible": bool(grounding & {"no_reply", "unintelligible"})})
    summaries = {}
    for lane, lane_rows in by_lane.items():
        domains = defaultdict(list)
        for row in lane_rows:
            domains[row["domain"]].append(row)
        summaries[lane] = {"overall": outcome(lane_rows), "domains": {name: outcome(items) for name, items in domains.items()}}
    return {"schema": "robit.fdb-v3-listening-outcomes-v1", "lineage_sha256": lineage_sha256,
            "reviews": {key: digest(path) for key, path in reviewers.items()},
            "lanes": summaries, "responses": [row for lane_rows in by_lane.values() for row in lane_rows]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--lineage-sha256", required=True)
    parser.add_argument("--reviewer", action="append", nargs=2, metavar=("ID", "CSV"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reviewers = {label: Path(path).resolve(strict=True) for label, path in args.reviewer}
    if len(reviewers) < 2 or len(reviewers) != len(args.reviewer) or len(set(reviewers.values())) != len(reviewers):
        parser.error("provide at least two independent reviewer IDs and separate review sheets")
    result = score(args.lineage, args.lineage_sha256, reviewers)
    write_json(args.out, result)
    print(json.dumps(result["lanes"]))


if __name__ == "__main__":
    main()
