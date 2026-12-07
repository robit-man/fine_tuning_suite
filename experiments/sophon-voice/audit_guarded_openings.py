"""Separate leading insertions from missed opening words in the held-out native replay."""

import argparse
from collections import Counter
from pathlib import Path

from audit_opening_breath import read_pinned, words, write_json
from inspect_talker_lexical_edits import min_edits


ARMS = ("stock", "word-anchored", "guarded-word-anchored")
COHORT = "fixed_word_playback_ids"


def opening(reference, transcript):
    heard = words(transcript)
    if heard[:1] == reference[:1]:
        status = "first_word"
    else:
        edits = min_edits(reference, heard)
        leading = [edit for edit in edits if edit["reference_index"] == 0]
        if leading and all(edit["edit"] == "insert" for edit in leading):
            status = "first_word_after_extra_sound"
        else:
            status = "first_word_unrecovered"
    return {"status": status, "transcript": transcript, "any_reference_word": bool(set(reference) & set(heard))}


def compare(archive, changed, composite, archive_ctc, changed_ctc):
    study = composite["cohorts"][COHORT]
    original = {row["id"]: row for row in archive["rows"]}
    revised = {row["id"].removesuffix("-guarded"): row for row in changed["rows"]}
    archived_ctc = {(row["parent"], row["label"]): row for row in archive_ctc["rows"]}
    revised_ctc = {row["parent"].removesuffix("-guarded"): row for row in changed_ctc["rows"] if row["label"] == "guarded"}
    if (archive_ctc["aligner_sha256"] != changed_ctc["aligner_sha256"]
            or study["cases"] != len(study["rows"])
            or len(revised_ctc) != len(revised) or revised_ctc.keys() != revised.keys()):
        raise ValueError("the paired CTC receipts do not cover the changed native waveforms")
    report, counts = [], {arm: Counter() for arm in ARMS}
    for case in study["rows"]:
        identifier = case["id"]
        row = original[identifier]
        reference = words(row["reference"])
        if not reference or reference[0] != case["first_word"]:
            raise ValueError(f"unexpected reference opening for {identifier}")
        record = {"id": identifier, "reference": row["reference"], "arms": {}}
        for arm in ARMS:
            baseline_arm = "word-anchored" if arm == ARMS[-1] else arm
            baseline = row["arms"][baseline_arm]
            ctc = archived_ctc[identifier, baseline_arm]
            whisper_hash, whisper = baseline["waveform_sha256"], baseline["transcript"]
            if arm == ARMS[-1] and identifier in revised:
                update = revised[identifier]
                if words(update["reference"]) != reference:
                    raise ValueError(f"guarded transcript changed the prompt for {identifier}")
                whisper_hash, whisper = update["input_sha256"], update["transcript"]
                ctc = revised_ctc[identifier]
            if not (case["arms"][arm]["waveform_sha256"] == whisper_hash == ctc["hash"]
                    and ctc["expected_prefix"] == reference[:2]):
                raise ValueError(f"recognizers received different inputs for {identifier}/{arm}")
            checks = {"whisper": opening(reference, whisper), "ctc": opening(reference, ctc["decoded"])}
            labels = {name: check["status"] for name, check in checks.items()}
            counts[arm].update(f"{name}_{label}" for name, label in labels.items())
            if len(set(labels.values())) > 1:
                counts[arm]["disagree_on_opening"] += 1
            else:
                counts[arm][f"both_{labels['whisper']}"] += 1
            if not any(check["any_reference_word"] for check in checks.values()):
                counts[arm]["neither_recovers_any_reference_word"] += 1
            record["arms"][arm] = {"waveform_sha256": whisper_hash, **checks}
        report.append(record)
    return {"cases": len(report), "counts": counts, "rows": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "changed", "composite", "archive-ctc", "changed-ctc"):
        parser.add_argument(f"--{name}", nargs=2, metavar=("PATH", "SHA256"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inputs = {name: getattr(args, name) for name in ("archive", "changed", "composite", "archive_ctc", "changed_ctc")}
    loaded = {name: read_pinned(Path(path), pin) for name, (path, pin) in inputs.items()}
    if (loaded["composite"]["baseline_score_sha256"] != args.archive[1]
            or loaded["composite"]["changed_score_sha256"] != args.changed[1]
            or loaded["composite"]["panel_sha256"] != loaded["archive"]["panel_sha256"]):
        raise ValueError("official composite does not describe the pinned recordings")
    write_json(args.out, {
        "scope": "Two automatic recognizers aligned against the complete reference. Agreement on unrecognized words does not identify the acoustic event or substitute for a listener.",
        "input_sha256": {name: pin for name, (_, pin) in inputs.items()},
        **compare(**loaded),
    })
