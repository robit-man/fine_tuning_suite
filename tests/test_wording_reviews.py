import csv
from hashlib import sha256
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1] / "experiments" / "phosphor-prism"


@pytest.fixture
def review_draft(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    import import_wording_reviews as wording

    draft = tmp_path / "draft"
    draft.mkdir()
    rows = [
        {"id": key, "source": "taskmaster", "group": key, "stratum": "test", "split": "train",
         "context": [["USER", f"Could you explain {key}?"]], "reply": ["ASSISTANT", f"Here's {key}."]}
        for key in ("first", "second", "third")
    ]

    def write_sheet(path, reviewer=None, decisions=None):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(wording.COLUMNS)
            for row in rows:
                vote = (decisions or {}).get(row["id"])
                judgments = (vote, "yes", "latest turn", "The reply addresses the request.", reviewer) if vote else ("",) * 5
                writer.writerow([*(row[field] for field in wording.IDENTITY), json.dumps(row["context"]), row["reply"][1],
                                 *judgments])
        return path

    worksheet = write_sheet(draft / "review-worksheet.tsv")
    candidates = draft / "wording-candidates.jsonl"
    candidates.write_text("".join(json.dumps(row) + "\n" for row in rows))
    queue = draft / "source.jsonl"
    heldout = {**rows[0], "id": "heldout-first", "group": "heldout-group", "split": "test"}
    queue.write_text(candidates.read_text() + json.dumps(heldout) + "\n")
    (draft / "MANIFEST.json").write_text(json.dumps({
        "worksheet_sha256": sha256(worksheet.read_bytes()).hexdigest(), "rows": len(rows),
        "rows_by_source": {"taskmaster": len(rows)}, "sources": {"taskmaster": {
            "queue_file": queue.name, "queue_sha256": sha256(queue.read_bytes()).hexdigest(), "split": "train",
        }},
    }))
    return wording, draft, write_sheet


def test_wording_reviews_keep_agreement_disagreement_and_split_evidence(review_draft, tmp_path):
    wording, draft, write_sheet = review_draft
    first = write_sheet(tmp_path / "first.tsv", "reader-1", {"first": "approve", "second": "approve", "third": "approve"})
    second = write_sheet(tmp_path / "second.tsv", "reader-2", {"first": "approve", "second": "revise"})
    output = tmp_path / "results"
    wording.run(draft, ROOT / "CONVERSATION_GATES.json", [("reader-1", first), ("reader-2", second)], output)
    result = json.loads((output / "MANIFEST.json").read_text())
    assert result["wording_review_counts"] == {"wording_approved": 1, "needs_adjudication": 1, "one_review": 1}
    assert result["source_and_split_checks"]["draft_rows_matching_nontraining_context_and_reply"] == 1
    assert [row["review_result"] for row in wording.read_jsonl(output / "reviewed-wording.jsonl")] == [
        "wording_approved", "needs_adjudication", "one_review",
    ]


def test_wording_reviews_reject_changed_context_and_reused_review_copy(review_draft, tmp_path):
    wording, draft, write_sheet = review_draft
    candidates, _ = wording.verify_draft(draft)
    first = write_sheet(tmp_path / "first.tsv", "reader-1", {"first": "approve"})
    with pytest.raises(ValueError, match="distinct reviewer"):
        wording.import_copies([("reader-1", first), ("reader-2", first)], candidates)

    first.write_text(first.read_text().replace("Could you explain first?", "Changed caller context."))
    with pytest.raises(ValueError, match="changed wording row"):
        wording.import_copies([("reader-1", first)], candidates)
