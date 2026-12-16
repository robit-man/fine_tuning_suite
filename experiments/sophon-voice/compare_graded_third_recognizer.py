"""Compare an independent transducer with the registered native grade word checks."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from compare_native_expression import read_clocks, word_catalog
from training_suite.evals.transcription import word_error_counts


CLOCKS = ("ctc", "whisper", "parakeet")
ARMS = ("stock", "zero", "light", "strong")


def summarize(rows):
    primary = [row for row in rows if any(row["edit_delta"][clock] > 0 for clock in CLOCKS[:2])]
    return {
        "takes": len(rows),
        "words": sum(row["reference_words"] for row in rows),
        "edits": {clock: sum(row["edits"][clock] for row in rows) for clock in CLOCKS},
        "checks_with_added_edits": {
            clock: sum(row["edit_delta"][clock] > 0 for row in rows) for clock in CLOCKS
        },
        "takes_with_registered_regressions": len(primary),
        "also_regressed_on_parakeet": sum(row["edit_delta"]["parakeet"] > 0 for row in primary),
        "only_regressed_on_parakeet": sum(
            row["edit_delta"]["parakeet"] > 0 and not any(row["edit_delta"][clock] > 0 for clock in CLOCKS[:2])
            for row in rows
        ),
    }


def compare(plan_path, plan_pin, transcript_path, transcript_pin, output, *, fitting=False):
    plan = read_pinned(plan_path, plan_pin)
    transcripts = read_pinned(transcript_path, transcript_pin)
    if transcripts["plan_sha256"] != plan_pin or transcripts["engine"] != "parakeet":
        raise ValueError("Expected the independent transducer from the pinned plan")
    recognized = {(row["cohort"], row["parent"]): row for row in transcripts["rows"]}
    if len(recognized) != len(transcripts["rows"]):
        raise ValueError("A third-clock take appears more than once")
    if set(plan["sources"]) != {"original", "additional"}:
        raise ValueError("Keep both registered development cohorts")

    rows, inputs = [], {}
    counts = (164, 112) if fitting else (28, 40)
    clock_dir = "fitting-clock" if fitting else "held-clock"
    for cohort, expected_count in zip(("original", "additional"), counts, strict=True):
        source = plan["sources"][cohort]
        manifest = Path(source["path"])
        directory = manifest.parent
        if (manifest.name != "ctc-input.json" or directory.name != clock_dir
                or source["recordings"] != expected_count):
            raise ValueError("Keep all stock, zero and directed takes")
        registered = read_pinned(manifest, source["sha256"])["review"]
        catalog = word_catalog(directory)
        primary = read_clocks(directory, catalog)
        if {row["parent"] for row in registered} != catalog.keys() or len(registered) != expected_count:
            raise ValueError("The original count or clocks changed")
        inputs[cohort] = {"catalog_sha256": source["sha256"],
                          "clocks_sha256": digest(directory / "clock-evidence.sha256")}
        cohort_rows = {}
        for source_row in registered:
            key = source_row["parent"]
            case, arm = key.rsplit("-", 1)
            take = catalog[key]
            ctc, whisper = (clock[key] for clock in primary)
            third = recognized.pop((cohort, key))
            checksum = take["waveform_sha256"]
            waveform = directory / take["file"]
            reference = source_row["annotation"]
            if (arm not in ARMS or reference != take["text"]
                    or not checksum == source_row["playback"]["sha256"] == third["sha256"] == ctc["hash"]
                    == whisper["input_sha256"] == digest(waveform)):
                raise ValueError(f"The generated audio or reference changed for {key}")
            hypotheses = dict(zip(CLOCKS, (ctc["decoded"], whisper["transcript"], third["transcript"]), strict=True))
            per_clock = {clock: word_error_counts(reference, text) for clock, text in hypotheses.items()}
            cohort_rows[case, arm] = {
                "cohort": cohort, "id": case, "arm": arm, "reference": reference, "sha256": checksum,
                "reference_words": per_clock["ctc"][1], "hypotheses": hypotheses,
                "edits": {clock: value[0] for clock, value in per_clock.items()},
            }
        for (case, arm), row in cohort_rows.items():
            stock = cohort_rows[case, "stock"]
            if (any((case, grade) not in cohort_rows for grade in ARMS) or row["reference"] != stock["reference"]
                    or (arm == "zero" and row["sha256"] != stock["sha256"])):
                raise ValueError(f"The registered arms differ in text or zero-strength PCM for {case}")
            row["edit_delta"] = {clock: row["edits"][clock] - stock["edits"][clock] for clock in CLOCKS}
        rows.extend(cohort_rows.values())
    if recognized:
        raise ValueError("The transducer returned unregistered takes")

    cohorts = {
        cohort: {arm: summarize([row for row in rows if row["cohort"] == cohort and row["arm"] == arm])
                 for arm in ARMS}
        for cohort in inputs
    }
    write_json(output, {
        "scope": ("Fitting corpus diagnostic on original generated PCM" if fitting else
                  "Independent diagnostic on original held PCM; primary qualification retains CTC and Whisper"),
        "plan_sha256": plan_pin, "recognition_sha256": transcript_pin, "inputs": inputs,
        "summary": summarize(rows), "cohorts": cohorts, "rows": rows,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("plan", "recognition", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("plan-sha256", "recognition-sha256"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--fitting", action="store_true", help="Audit the 276 preregistered fitting takes")
    args = cli.parse_args()
    compare(args.plan, args.plan_sha256, args.recognition, args.recognition_sha256, args.out, fitting=args.fitting)
