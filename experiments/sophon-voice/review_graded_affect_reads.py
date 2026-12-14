"""Blind and admit graded human takes using two word clocks and listener votes."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from score_native_whisper_transfer import word_scores
from training_suite.training.sophon_voice.data import transcript_digest
from training_suite.training.sophon_voice.graded_readings import PROTOCOL, TAKES
from voice_parity_review import write_preference_packet


ARMS = ("higher", "lower")


def prepare(args):
    manifest = read_pinned(args.manifest, args.manifest_sha256)
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError("Expected the staged graded affect recordings")
    for file, pin in (args.ctc, args.whisper):
        read_pinned(Path(file), pin)
    catalog = args.manifest.with_name("whisper-catalog.json")
    scores = word_scores(args.manifest, Path(args.ctc[0]), catalog, Path(args.whisper[0]))
    audio = {row["parent"]: row for row in manifest["review"]}
    root = args.manifest.parent.resolve()
    reviewed, omitted, items = {}, [], {}
    takes = {arm: {} for arm in ARMS}
    for group in manifest["groups"]:
        ids = group["takes"]
        if (set(ids) != set(TAKES) or len(set(ids.values())) != len(TAKES)
                or any(audio[identity]["speaker"] != group["speaker"]
                       or audio[identity]["requested_grade"] != grade
                       or transcript_digest(audio[identity]["annotation"]) != group["script_sha256"]
                       for grade, identity in ids.items())):
            raise ValueError("The graded comparison must preserve one reader, one script and all four original takes")
        bad = {grade: {"ctc": scores[identity]["ctc_edits"], "whisper": scores[identity]["whisper_edits"]}
               for grade, identity in ids.items() if scores[identity]["ctc_edits"] or scores[identity]["whisper_edits"]}
        if bad:
            omitted.append({"case": group["case"], "speaker": group["speaker"], "word_edits": bad})
            continue
        family = ids["neutral"]
        if family in reviewed:
            raise ValueError("A staged group appears more than once")
        reviewed[family] = group
        for low, high in zip(TAKES, TAKES[1:]):
            identity = f"{family}-{high}"
            items[identity] = {"family": family, "slice": high, "text": audio[ids[low]]["annotation"],
                               "direction": f"Which take conveys stronger {group['style']}?"}
            for arm, grade in zip(ARMS, (high, low), strict=True):
                take = audio[ids[grade]]
                original = take["original_playback"]
                path = (root / original["file"]).resolve(strict=True)
                if not path.is_relative_to(root) or digest(path) != original["sha256"] or original["sha256"] != take["source_sha256"]:
                    raise ValueError("Blind playback must match the original captured WAV")
                takes[arm][identity] = {"path": path, "sha256": original["sha256"]}
    if args.key.resolve().is_relative_to(args.out.resolve()) or args.key.exists():
        raise ValueError("Choose a new organizer key path outside the listening packet")
    review_id, rows = write_preference_packet(
        args.out, items, takes, args.seed, arms=ARMS, title="Graded affect listening review",
        instructions="Play both takes at the same volume. Choose the one that conveys the requested feeling more strongly "
                     "under Instruction adherence. Rate naturalness separately. Leave a choice blank if you cannot judge it.",
    )
    write_json(args.key, {"protocol": PROTOCOL, "review_id": review_id, "cases": rows, "groups": reviewed,
                         "manifest_sha256": args.manifest_sha256, "ctc_sha256": args.ctc[1],
                         "whisper_sha256": args.whisper[1], "word_omissions": omitted,
                         "assets": {str(path.relative_to(args.out)): digest(path)
                                    for path in sorted(args.out.rglob("*")) if path.is_file()}})
    args.key.chmod(0o600)


def score(args):
    key = read_pinned(args.key, args.key_sha256)
    if key.get("protocol") != PROTOCOL:
        raise ValueError("Expected the organizer key for the graded listening review")
    for name, pin in key["assets"].items():
        if digest(args.packet / name) != pin:
            raise ValueError(f"Changed listening worksheet asset: {name}")
    voters = {name for name, _, _ in args.rating}
    if len(voters) != len(args.rating) or len({Path(path).resolve() for _, path, _ in args.rating}) != len(args.rating):
        raise ValueError("Each reviewer and each returned rating file may be used once")
    votes = defaultdict(Counter)
    for _, path, pin in args.rating:
        path = Path(path)
        if digest(path) != pin:
            raise ValueError(f"Changed ratings file: {path}")
        seen = set()
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                case, vote = row["case"], row["instruction_adherence"].strip().upper()
                if case in seen or case not in key["cases"] or row["review_id"] != key["review_id"]:
                    raise ValueError(f"Rating must belong to this review and name a distinct pair: {case}")
                seen.add(case)
                if vote in ("A", "B"):
                    votes[case][key["cases"][case]["audio"][vote]["arm"]] += 1
                elif vote == "TIE":
                    votes[case]["tie"] += 1
                elif vote:
                    raise ValueError(f"Invalid strength vote for {case}")
    results = defaultdict(dict)
    for case, row in key["cases"].items():
        counts = votes[case]
        total = sum(counts.values())
        results[row["family"]][row["slice"]] = {
            "votes": dict(counts), "reviewers": total,
            "ordered": total >= 2 and 2 * counts["higher"] > total,
        }
    groups = []
    for family, group in key["groups"].items():
        steps = results[family]
        if set(steps) != set(TAKES[1:]):
            raise ValueError("The blind worksheet must retain every adjacent step")
        groups.append({**group, "steps": steps, "ordered": all(step["ordered"] for step in steps.values())})
    write_json(args.out, {"protocol": PROTOCOL, "manifest_sha256": key["manifest_sha256"], "key_sha256": args.key_sha256,
                         "rating_sha256": [pin for _, _, pin in args.rating], "groups": groups,
                         "word_omissions": key["word_omissions"],
                         "admitted_by_split": dict(Counter(group["split"] for group in groups if group["ordered"]))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prep = commands.add_parser("prepare")
    for name in ("manifest", "out", "key"):
        prep.add_argument(f"--{name}", type=Path, required=True)
    prep.add_argument("--manifest-sha256", required=True)
    for name in ("ctc", "whisper"):
        prep.add_argument(f"--{name}", nargs=2, required=True, metavar=("PATH", "SHA256"))
    prep.add_argument("--seed", type=int, default=20261213)
    prep.set_defaults(run=prepare)
    assess = commands.add_parser("score")
    for name in ("key", "packet", "out"):
        assess.add_argument(f"--{name}", type=Path, required=True)
    assess.add_argument("--key-sha256", required=True)
    assess.add_argument("--rating", nargs=3, required=True, action="append", metavar=("REVIEWER", "CSV", "SHA256"))
    assess.set_defaults(run=score)
    options = parser.parse_args()
    options.run(options)
