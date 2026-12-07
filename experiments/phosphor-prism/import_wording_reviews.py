"""Verify the frozen wording worksheet and import independent review copies.

Complete decision, latest_turn_grounded, behavior, reason, and reviewer.
Use approve, reject, or revise for decision and yes or no for grounding.
The reviewer must match the ID supplied with the review copy. Leave all
judgment fields blank on unreviewed rows. The ordered dialogue and reply
are fixed. Source permissions and split integrity remain part of fit admission.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import unicodedata

from score_capability_retention import file_digest, verify_ref
from tool_horizon_recording import write_json


IDENTITY = ("id", "source", "stratum", "group")
JUDGMENTS = ("decision", "latest_turn_grounded", "behavior", "reason", "reviewer")
COLUMNS = (*IDENTITY, "ordered_context_json", "proposed_reply", *JUDGMENTS)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_worksheet(path, candidates):
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"unrecognized wording worksheet columns: {path}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"incomplete wording worksheet row: {path}")
            name = row["id"]
            candidate = candidates.get(name)
            if (candidate is None or name in seen
                    or any(row[field] != candidate[field] for field in IDENTITY)
                    or json.loads(row["ordered_context_json"]) != candidate["context"]
                    or row["proposed_reply"] != candidate["reply"][1]):
                raise ValueError(f"duplicate, foreign, or changed wording row: {name}")
            seen.add(name)
            yield name, {key: row[key].strip() for key in JUDGMENTS}


def normalized_dialogue(row):
    def normalize(text):
        return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

    return tuple((normalize(role), normalize(text)) for role, text in (*row["context"], row["reply"]))


def verify_draft(draft):
    manifest = json.loads((draft / "MANIFEST.json").read_text())
    worksheet = draft / "review-worksheet.tsv"
    if manifest["worksheet_sha256"] != file_digest(worksheet):
        raise ValueError("the frozen wording worksheet changed")
    pending = read_jsonl(draft / "wording-candidates.jsonl")
    candidates = {row["id"]: row for row in pending}
    if (len(candidates) != len(pending) or len(candidates) != manifest["rows"]
            or Counter(row["source"] for row in pending) != manifest["rows_by_source"]):
        raise ValueError("the draft wording inventory has changed")
    baseline = dict(read_worksheet(worksheet, candidates))
    if baseline.keys() != candidates.keys() or any(any(row.values()) for row in baseline.values()):
        raise ValueError("the frozen draft must have one empty judgment row per candidate")

    per_source_group = defaultdict(set)
    dialogue_splits = defaultdict(set)
    for source, registered in manifest["sources"].items():
        path = Path(registered["queue_file"])
        verify_ref({"path": str(path), "sha256": registered["queue_sha256"]}, draft)
        rows = read_jsonl(draft / path)
        if file_digest(draft / path) != registered["queue_sha256"]:
            raise ValueError(f"{source} queue changed during intake")
        originals = {row["id"]: row for row in rows}
        if len(originals) != len(rows):
            raise ValueError(f"duplicate identity in the {source} source queue")
        for row in rows:
            if row["source"] != source:
                raise ValueError(f"source queue contains a foreign source: {source}")
            per_source_group[source, row["group"]].add(row["split"])
            dialogue_splits[normalized_dialogue(row)].add(row["split"])
        for name, row in candidates.items():
            if row["source"] == source and (originals.get(name) != row or row["split"] != registered["split"]
                                               or row["split"] != "train"):
                raise ValueError(f"draft candidate copied a foreign source or split: {name}")
    if not {row["source"] for row in pending} <= manifest["sources"].keys():
        raise ValueError("draft source receipts are incomplete")

    duplicate_drafts = Counter(normalized_dialogue(row) for row in pending)
    integrity = {
        "draft_groups_spanning_source_partitions": sum(
            len(per_source_group[key]) > 1 for key in {(row["source"], row["group"]) for row in pending}),
        "draft_rows_matching_nontraining_context_and_reply": sum(
            dialogue_splits[normalized_dialogue(row)] != {"train"} for row in pending),
        "draft_rows_sharing_normalized_context_and_reply": sum(count for count in duplicate_drafts.values() if count > 1),
        "published_source_scopes": manifest["sources"],
    }
    return candidates, integrity


def import_copies(sheets, candidates):
    reviewers, fingerprints = set(), set()
    by_candidate = defaultdict(list)
    receipt = []
    for reviewer, path in sheets:
        fingerprint = file_digest(path)
        if not reviewer.strip() or reviewer in reviewers or fingerprint in fingerprints:
            raise ValueError("each copy must identify a distinct reviewer and contain distinct review evidence")
        reviewers.add(reviewer)
        fingerprints.add(fingerprint)
        imported = 0
        for name, fields in read_worksheet(path, candidates):
            if not any(fields.values()):
                continue
            if (fields["reviewer"] != reviewer or fields["decision"] not in {"approve", "reject", "revise"}
                    or fields["latest_turn_grounded"] not in {"yes", "no"}
                    or not fields["behavior"] or not fields["reason"]):
                raise ValueError(f"incomplete or unbound wording judgment: {name}")
            by_candidate[name].append(fields)
            imported += 1
        if file_digest(path) != fingerprint:
            raise ValueError(f"wording review changed during import: {path}")
        receipt.append({"reviewer": reviewer, "sha256": fingerprint, "judgments": imported})
    return by_candidate, receipt


def run(draft, gates_path, sheets, output):
    candidates, integrity = verify_draft(draft)
    gates = json.loads(gates_path.read_text())["intake"]
    reviews, sources = import_copies(sheets, candidates)
    outcomes = Counter()
    output.mkdir(mode=0o700)
    with (output / "reviewed-wording.jsonl").open("x", encoding="utf-8") as stream:
        for name, candidate in candidates.items():
            votes = reviews[name]
            if not votes:
                outcomes["unreviewed"] += 1
                continue
            choices = {(row["decision"], row["latest_turn_grounded"]) for row in votes}
            if len(votes) < 2:
                status = "one_review"
            elif len(choices) != 1:
                status = "needs_adjudication"
            elif choices == {("approve", "yes")}:
                status = "wording_approved"
            else:
                status = "wording_not_approved"
            outcomes[status] += 1
            stream.write(json.dumps({"id": name, "source": candidate["source"], "group": candidate["group"],
                                     "split": candidate["split"], "review_result": status, "reviews": votes}) + "\n")
    summary = {"draft_rows": len(candidates), "required_reviewed_wording_targets": gates["first_reviewed_supervised_targets_min"],
               "gates_sha256": file_digest(gates_path), "source_and_split_checks": integrity,
               "wording_review_counts": outcomes, "submitted_copies": sources,
               "draft_manifest_sha256": file_digest(draft / "MANIFEST.json"),
               "output_sha256": file_digest(output / "reviewed-wording.jsonl")}
    write_json(output / "MANIFEST.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--gates", type=Path, required=True)
    parser.add_argument("--review", nargs=2, metavar=("REVIEWER", "WORKSHEET"), action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.draft, args.gates, [(reviewer, Path(path)) for reviewer, path in args.review], args.out)


if __name__ == "__main__":
    main()
