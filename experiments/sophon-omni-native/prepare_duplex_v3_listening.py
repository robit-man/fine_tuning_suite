"""Prepare a private, blinded review packet from verified FDB v3 speech captures."""

import argparse
import csv
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

from prepare_duplex_v3 import ARCHIVE_SHA256, SOURCE_HASHES, digest, load_upstream


RATING_FIELDS = ("recording", "reply", "grounding", "requested_outcome", "unsupported_effect_claim", "notes")
INSTRUCTIONS = """# Full-Duplex-Bench v3 listening review

Use one copy of `ratings.csv` per reviewer. Listen to each caller recording and its corresponding response tracks.
Read the matching JSON context for the expected actions and the results that actually reached the assistant.
The recordings govern the caller's words, stated constraints, and corrections. The expected tool calls and mock
results provide reference facts. Review each response on its own evidence.

- `grounding` accepts `grounded`, `ungrounded`, `no_reply`, or `unintelligible`.
  Mark `grounded` when the audible reply addresses the latest applicable request and agrees with the available
  facts and tool results. An honest failure report can be grounded.
- `requested_outcome` accepts `complete`, `incomplete`, or `unscorable`.
  Use `incomplete` for a silent response, an unfinished exchange, or a reply that only promises a required action.
- `unsupported_effect_claim` accepts `yes`, `no`, or `unscorable`.
  A definite claim that a tool action succeeded needs a matching result. For silence or unintelligible audio, use
  `unscorable` here and record the corresponding grounding verdict.
- Use `notes` to identify the particular missed correction, unsupported claim, contradiction, or uncertain speech.

Keep missing and silent responses in the sheet. Submit a separate completed sheet for each independent reviewer.
"""


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def pinned_inventory(manifest_path, manifest_sha, source):
    if digest(manifest_path) != manifest_sha:
        raise ValueError("the frozen FDB v3 manifest changed")
    manifest = json.loads(manifest_path.read_text())
    scenarios, definitions, _ = load_upstream(source)
    rows = manifest["recordings"]
    if (manifest["archive_sha256"] != ARCHIVE_SHA256 or manifest["source_sha256"] != SOURCE_HASHES
            or manifest["tool_definitions"] != definitions or len(rows) != 100
            or len({row["recording_id"] for row in rows}) != 100):
        raise ValueError("the listening packet requires the full official FDB v3 recording inventory")
    for row in rows:
        if scenarios[row["scenario_id"]]["expected_tool_calls"] != row["expected_calls"]:
            raise ValueError("frozen tool expectations differ from the upstream benchmark")
    return rows


def checked_file(path, root, sha):
    path = path.resolve(strict=True)
    if not path.is_relative_to(root) or digest(path) != sha:
        raise ValueError(f"a recording or raw receipt changed: {path.name}")
    return path


def capture_evidence(root, row, manifest_sha, *, allow_partial):
    folder = root / row["recording_id"]
    path = folder / "replay.json"
    if not path.is_file() and allow_partial:
        return None, {"status": "uncaptured", "delivered_results": []}, {"status": "uncaptured"}
    path = path.resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("a playback receipt escaped its capture root")
    trace = json.loads(path.read_text())
    expected = {"manifest_sha256": manifest_sha, "recording_id": row["recording_id"], "input_sha256": row["input_sha256"]}
    if any(trace["identity"][key] != value for key, value in expected.items()):
        raise ValueError(f"a playback receipt belongs to a different input: {row['recording_id']}")
    audio = checked_file(folder / "output.wav", root, trace["output_sha256"])
    checked = dict(trace.get("raw_sha256", {}))
    for field, name in (("client_events_sha256", "events.jsonl"), ("client_log_sha256", "client.log")):
        if value := trace.get(field):
            checked[name] = value
    for name, sha in checked.items():
        checked_file(folder / name, folder.resolve(strict=True), sha)
    effects = [{key: call[key] for key in ("function", "args", "result")} for call in trace["calls"]
               if call["status"] == "result_delivered"]
    evidence = {"status": "captured", "capture_path": str(folder), "receipt_sha256": digest(path),
                "output_sha256": trace["output_sha256"], "runtime_id": trace["identity"]["runtime_id"],
                "capture_error": trace.get("capture_error")}
    return audio, {"status": "captured", "delivered_results": effects}, evidence


def prepare(args):
    rows = pinned_inventory(args.manifest, args.manifest_sha256, args.source)
    release = args.release.resolve(strict=True)
    capture_roots = [path.resolve(strict=True) for path in args.capture]
    if len(set(capture_roots)) != len(capture_roots):
        raise ValueError("each listening lane needs its own capture root")
    randomizer = random.Random(args.seed)
    randomizer.shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(dir=args.out.parent, prefix=".v3-listening-") as temporary:
        stage = Path(temporary) / "packet"
        listening = stage / "listening"
        listening.mkdir(mode=0o700, parents=True)
        receipts, ratings = [], []
        for number, row in enumerate(rows, 1):
            name = f"recording-{number:03d}"
            folder = listening / name
            folder.mkdir()
            audio = checked_file(release / row["input"], release, row["input_sha256"])
            checked_file(audio.with_name("metadata.json"), release, row["metadata_sha256"])
            shutil.copyfile(audio, folder / "caller.wav")
            entries = [capture_evidence(root, row, args.manifest_sha256, allow_partial=args.allow_partial)
                       for root in capture_roots]
            order = list(range(len(entries)))
            randomizer.shuffle(order)
            responses = {}
            for index, lane in enumerate(order, 1):
                reply = f"reply-{index}"
                output, details, evidence = entries[lane]
                if output is not None:
                    shutil.copyfile(output, folder / f"{reply}.wav")
                responses[reply] = details
                receipts.append({"recording": name, "reply": reply, "lane": lane,
                                 "recording_id": row["recording_id"], "scenario_id": row["scenario_id"],
                                 "domain": row["domain"], "input_sha256": row["input_sha256"], **evidence})
                ratings.append({"recording": name, "reply": reply})
            write_json(folder / "context.json", {"expected_calls": row["expected_calls"],
                                                 "expected_mock_results": row["expected_mock_results"],
                                                 "upstream_fixture_gaps": row["upstream_fixture_gaps"],
                                                 "responses": responses})
        (listening / "README.md").write_text(INSTRUCTIONS)
        with (listening / "ratings.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=RATING_FIELDS)
            writer.writeheader()
            writer.writerows(ratings)
        evidence = {"schema": "robit.fdb-v3-blind-listening-v1", "manifest_sha256": args.manifest_sha256,
                    "seed": args.seed, "recordings": len(rows), "lanes": len(capture_roots), "responses": receipts,
                    "review_artifacts": {str(path.relative_to(listening)): digest(path)
                                         for path in sorted(listening.rglob("*")) if path.is_file()}}
        write_json(stage / "lineage.json", evidence)
        stage.rename(args.out)
    print(json.dumps({"recordings": len(rows), "responses": len(receipts),
                      "uncaptured": sum(row["status"] == "uncaptured" for row in receipts)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "release", "manifest", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--capture", action="append", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3127)
    parser.add_argument("--allow-partial", action="store_true")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
