"""Build an offline, blind review page for a verified conversation pack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from verify_open_yap_archive import sha


def build(pack: Path) -> Path:
    summary = json.loads((pack / "summary.json").read_text())
    queue = pack / "review.jsonl"
    digest = sha(queue)
    if digest != summary["review_sha256"]:
        raise ValueError("the review queue differs from its receipt")
    rows = [json.loads(line) for line in queue.read_text().splitlines()]
    if len(rows) != summary["review_windows"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("the pack has missing or duplicate review windows")
    for row in rows:
        valid_id = len(row["id"]) == 24 and all(char in "0123456789abcdef" for char in row["id"])
        if (not valid_id or row["audio"] != f"clips/{row['id']}.flac" or row["annotations"] is not None
                or row["channels"] != ["a", "b"] or type(row["samples"]) is not int or row["samples"] <= 0
                or type(row["sample_rate"]) is not int or row["sample_rate"] <= 0
                or sha(pack / row["audio"]) != row["audio_sha256"]):
            raise ValueError(f"invalid blind review data for {row['id']}")
    labels = [name for name in summary["candidate_review_labels"] if name not in {"no_event", "uncertain"}]
    payload = json.dumps({"queue_sha256": digest, "labels": labels, "clips": rows}).replace("<", "\\u003c")
    template = Path(__file__).with_name("open_yap_review_page.html").read_text()
    target = pack / "review.html"
    with target.open("x") as file:
        file.write(template.replace("__REVIEW_PACK_JSON__", payload))
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path, help="folder containing review.jsonl, clips/ and summary.json")
    print(build(parser.parse_args().pack))
