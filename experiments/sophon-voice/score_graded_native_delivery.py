"""Score freshly generated graded speech on independent lexical and acoustic clocks."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import numpy as np

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_voiced_grain import inventory
from compare_native_expression import read_clocks
from package_expression_returns import word_voice
from training_suite.evals.transcription import word_error_counts


ARMS = ("stock", "zero", "light", "strong")
AXES = ("pitch_st", "harmonicity_db", "ctc_duration_ms", "whisper_duration_ms")


def measures(span, audio):
    if span is None:
        return [None] * len(AXES)
    voice = word_voice(audio, span)
    ctc = span["ctc"]
    whisper = span["whisper"]
    return [12 * np.log2(voice["median_f0_hz"]) if voice else None,
            voice["hnr_median_db"] if voice else None,
            1000 * (ctc["end_s"] - ctc["start_s"]), 1000 * (whisper[1] - whisper[0])]


def provider_targets(case):
    weighted = {}
    for source in case["sources"]:
        for target in source["word_targets"]:
            weighted.setdefault(target["index"], []).append((source["weight"], [
                target["pitch_change_st"][1:],
                target["periodicity_change_db"][1:],
                target["duration_change_ms"]["ctc"][1:],
                target["duration_change_ms"]["whisper"][1:],
            ]))
    return {key: np.average([target for _, target in samples], weights=[weight for weight, _ in samples], axis=0)
            for key, samples in weighted.items()}


def score(args):
    plan = read_pinned(args.registration, args.registration_sha256)
    summary = read_pinned(args.capture / "summary.json", args.capture_sha256)
    identity = read_pinned(args.capture / "zero-identity.json", args.zero_sha256)
    if identity["capture_sha256"] != args.capture_sha256:
        raise ValueError("The zero-strength identities refer to a different capture")
    capture = {row["id"]: row for row in summary["rows"]}
    cases = [row for row in plan["rows"] if row["split"] == args.split]
    if not cases or set(capture) != {f"{row['id']}-{arm}" for row in cases for arm in ARMS}:
        raise ValueError("All registered cases and arms for one split are required")
    if args.split == "train":
        source = read_pinned(args.capture / "source.json", args.source_sha256)
        if (source.get("graded_split") != args.split
                or source.get("script_registration_sha256") != args.registration_sha256):
            raise ValueError("Fitting diagnostics need a capture explicitly bound to the training split")
    ctc, whisper = read_clocks(args.clocks, capture)
    rows = []
    for case in cases:
        text = case["text"]
        scripts, acoustics = {}, {}
        for arm in ARMS:
            identifier = f"{case['id']}-{arm}"
            native = capture[identifier]
            a, b = ctc[identifier], whisper[identifier]
            if native["tagged_text"] != text or not native["waveform_sha256"] == a["hash"] == b["input_sha256"]:
                raise ValueError(f"Different waveform or reference text for {identifier}")
            acoustic = inventory(args.capture / f"{identifier}.wav", native["waveform_sha256"])
            acoustics[arm] = (supported_words(text, a, b), acoustic)
            scripts[arm] = {"id": identifier, "sha256": native["waveform_sha256"],
                            "edit_counts": [word_error_counts(text, t)[0] for t in (a["decoded"], b["transcript"])],
                            "ctc_text": a["decoded"], "whisper_text": b["transcript"],
                            "seconds": acoustic["duration_s"]}
        labels = words(text)
        word_rows = []
        for index, target in provider_targets(case).items():
            base = measures(acoustics["stock"][0].get(index), acoustics["stock"][1])
            comparison = {}
            for grade, arm in enumerate(("light", "strong")):
                sample = measures(acoustics[arm][0].get(index), acoustics[arm][1])
                observed = [float(b - a) if a is not None and b is not None else None
                            for a, b in zip(base, sample, strict=True)]
                comparison[arm] = dict(zip(
                    AXES, ({"target": float(gold), "observed": value}
                           for value, gold in zip(observed, target[:, grade], strict=True)), strict=True
                ))
            word_rows.append({"index": index, "word": labels[index], "comparison": comparison})
        rows.append({"id": case["id"], "style": case["style"], "text": text, "reference_words": len(labels),
                     "arms": scripts, "word_targets": word_rows})
    grades = {}
    registered_words = sum(len(row["word_targets"]) for row in rows)
    for grade in ("light", "strong"):
        axes = {}
        for axis in AXES:
            results = [word["comparison"][grade][axis] for row in rows for word in row["word_targets"]]
            paired = [item for item in results if item["observed"] is not None]
            axes[axis] = {"scored": len(paired), "registered": registered_words,
                          "stock_zero_change_median_abs_error": median(abs(item["target"]) for item in paired)
                          if paired else None,
                          "conditioned_median_abs_error": median(abs(item["target"] - item["observed"])
                                                                  for item in paired) if paired else None}
        edits = [sum(row["arms"][grade]["edit_counts"][index] > row["arms"]["stock"]["edit_counts"][index]
                     for row in rows) for index in range(2)]
        grades[grade] = {"axes": axes, "scripts_with_added_edits": dict(zip(("ctc", "whisper"), edits, strict=True))}
    label = "script-held" if args.split == "dev" else "fitting"
    write_json(args.out, {
        "scope": f"Fresh original Talker on {len(cases)} {label} cases. Independent CPU word clocks and Praat.",
        "split": args.split,
        "registration_sha256": args.registration_sha256, "capture_sha256": args.capture_sha256,
        "clock_evidence_sha256": digest(args.clocks / "clock-evidence.sha256"),
        **({"capture_source_sha256": args.source_sha256} if args.split == "train" else {}),
        "axes": AXES, "grades": grades, "zero_identity": identity["rows"], "rows": rows,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("registration", "capture", "clocks", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("registration-sha256", "capture-sha256", "zero-sha256"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--split", choices=("dev", "train"), default="dev")
    cli.add_argument("--source-sha256")
    args = cli.parse_args()
    if args.split == "train" and not args.source_sha256:
        cli.error("Supply the pinned training capture source with --source-sha256")
    score(args)
