"""Check local Talker handoff targets against independently scored stock speech."""

import argparse
from collections import Counter
from pathlib import Path

from audit_guarded_openings import opening
from audit_opening_breath import digest, read_pinned, words, write_json
from inspect_talker_lexical_edits import min_edits


def stage(root, manifest):
    whisper, ctc = [], []
    for row in manifest["rows"]:
        reference = row["reference"]
        for arm, audio in row["arms"].items():
            if arm == "stock":
                continue
            key = f"{row['id']}-{arm}"
            path = root / "render" / audio["file"]
            if path.parent != root / "render" or digest(path) != audio["sha256"]:
                raise ValueError(f"incorrect target waveform for {key}")
            relative = str(path.relative_to(root))
            whisper.append({"id": key, "file": relative, "text": reference, "language": "en",
                            "waveform_sha256": audio["sha256"], "samples": audio["samples"],
                            "max_arrival_gap_ms": None})
            ctc.append({"parent": key, "annotation": reference, "review_stratum": row["split"],
                        "speaker": "baked-three-recording-voice",
                        "playback": {"file": relative, "sha256": audio["sha256"]}})
    if not whisper:
        raise ValueError("no target passed native clock and reference verification")
    write_json(root / "target-whisper-catalog.json", {"cases": whisper})
    write_json(root / "target-ctc-catalog.json", {"review": ctc})


def score(root, manifest, whisper, ctc):
    if (whisper["catalog_sha256"] != digest(root / "target-whisper-catalog.json")
            or ctc["input_sha256"] != digest(root / "target-ctc-catalog.json")):
        raise ValueError("the target recognizers must use the original staged audio")
    old_whisper = read_pinned(root / "whisper.json", manifest["whisper_sha256"])
    old_ctc = read_pinned(root / "ctc/summary.json", manifest["ctc_sha256"])
    baseline_asr = {row["id"]: row for row in old_whisper["rows"]}
    baseline_ctc = {row["parent"]: row for row in old_ctc["rows"]}
    target_asr = {row["id"]: row for row in whisper["rows"]}
    target_ctc = {row["parent"]: row for row in ctc["rows"]}
    counts, results = {}, []
    for row in manifest["rows"]:
        reference = words(row["reference"])
        outcome = {}
        for name, audio in row["arms"].items():
            if name == "stock":
                key = row["breath"]
                asr, ctc_row = baseline_asr[key], baseline_ctc[key]
            else:
                key = f"{row['id']}-{name}"
                asr, ctc_row = target_asr[key], target_ctc[key]
            if (asr["input_sha256"] != audio["sha256"] or ctc_row["hash"] != audio["sha256"]
                    or ctc_row["expected_prefix"] != reference[:2] or words(asr["reference"]) != reference):
                raise ValueError(f"waveform or lexical identity changed for {row['id']}/{name}")
            transcripts = {"whisper": asr["transcript"], "ctc": ctc_row["decoded"]}
            prefixes = [opening(reference, heard) for heard in transcripts.values()]
            outcome[name] = {"both_first": all(item["status"] == "first_word" for item in prefixes),
                             "any_reference_word": any(item["any_reference_word"] for item in prefixes),
                             "edits": {decoder: len(min_edits(reference, words(heard)))
                                       for decoder, heard in transcripts.items()}, "transcripts": transcripts}
        if row["mapped"]:
            base = outcome["stock"]
            for name, metrics in outcome.items():
                better = metrics["both_first"] and not base["both_first"]
                worse = base["both_first"] and not metrics["both_first"]
                for scope in ("all", row["split"]):
                    counts.setdefault(scope, {}).setdefault(name, Counter()).update({
                        "cases": 1, "both_first": int(metrics["both_first"]),
                        "recovered_first": int(better), "lost_first": int(worse),
                        "any_reference_word": int(metrics["any_reference_word"]), **metrics["edits"],
                    })
        results.append({"id": row["id"], "split": row["split"], "mapped": row["mapped"],
                        "plain_prefix_verified": row["plain_prefix_verified"], "arms": outcome})
    write_json(root / "handoff-scores.json", {
        "scope": "Locally edited native frames from known text. Score against pristine matched stock before fitting shared weights.",
        "matched_targets": counts, "cases": results,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("stage", "score"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    for name in ("whisper", "ctc"):
        parser.add_argument(f"--{name}", nargs=2, metavar=("FILE", "SHA256"))
    args = parser.parse_args()
    archive = read_pinned(args.root / "render/manifest.json", args.manifest_sha256)
    if args.phase == "stage":
        stage(args.root, archive)
    else:
        if args.whisper is None or args.ctc is None:
            parser.error("score requires both sealed recognizer receipts")
        left, right = (read_pinned(Path(p), pin) for p, pin in (args.whisper, args.ctc))
        score(args.root, archive, left, right)
