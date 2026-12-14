"""Build a blind strength review from word-verified acted MEAD grades."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from training_suite.training.sophon_voice.data import transcript_digest
from training_suite.training.sophon_voice.graded_readings import PROTOCOL, TAKES
from voice_parity_review import write_preference_packet


def review(args):
    data = read_pinned(args.admission, args.admission_sha256)
    root = args.recordings.resolve(strict=True)
    if args.key.exists() or args.key.resolve().is_relative_to(args.out.resolve()):
        raise ValueError("Choose a new organizer key path outside the listening packet")
    source_slots = ("neutral", "grade_1", "grade_2", "grade_3")
    items, groups, takes = {}, {}, {"higher": {}, "lower": {}}
    for group in data["groups"]:
        family = f"{group['actor']}-{group['affect']}-{group['text_sha256'][:16]}"
        if family in groups or transcript_digest(group["text"]) != group["text_sha256"]:
            raise ValueError("Preserve every same-script graded group once in the review")
        originals = group["recordings"]
        if set(originals) != set(source_slots):
            raise ValueError("The listening group needs the neutral take and all three acted grades")
        verified = {}
        for display, slot in zip(TAKES, source_slots, strict=True):
            original = originals[slot]
            path = (root / original["file"]).resolve(strict=True)
            if not path.is_relative_to(root) or digest(path) != original["sha256"]:
                raise ValueError(f"The listening recording changed for {family}/{slot}")
            verified[display] = {"path": path, "sha256": original["sha256"]}
        groups[family] = {"case": family, "speaker": group["actor"], "style": group["affect"],
                          "text": group["text"], "script_sha256": group["text_sha256"], "split": "candidate-source"}
        for lower, higher in zip(TAKES, TAKES[1:]):
            key = f"{family}-{higher}"
            items[key] = {"family": family, "slice": higher, "text": group["text"],
                          "direction": f"Which take conveys stronger {group['affect']}?"}
            takes["lower"][key] = verified[lower]
            takes["higher"][key] = verified[higher]
    if not items:
        raise ValueError("No complete word-verified groups are available for listening")
    review_id, rows = write_preference_packet(
        args.out, items, takes, args.seed, arms=("higher", "lower"), title="Acted affect listening review",
        instructions="Play both takes at the same system volume. Pick the stronger expression under Instruction adherence. "
                     "Rate naturalness separately and leave a choice blank if you cannot judge it.",
    )
    write_json(args.key, {"protocol": PROTOCOL, "review_id": review_id, "cases": rows, "groups": groups,
                         "manifest_sha256": args.admission_sha256, "ctc_sha256": data["ctc_sha256"],
                         "whisper_sha256": data["whisper_sha256"], "word_omissions": data["incomplete_groups"],
                         "assets": {str(path.relative_to(args.out)): digest(path)
                                    for path in sorted(args.out.rglob("*")) if path.is_file()}})
    args.key.chmod(0o600)



if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("admission", "recordings", "out", "key"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--admission-sha256", required=True)
    parser.add_argument("--seed", type=int, default=20261214)
    review(parser.parse_args())
