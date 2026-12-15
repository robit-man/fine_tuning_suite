"""Add measured lexical onset labels to synthetic speech without inferring affect."""

from argparse import ArgumentParser
from pathlib import Path
import re

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from confirm_four_affect_strength import clock_transcripts
from training_suite.evals.transcription import word_error_counts


def stage(root, corpus_pin):
    source = read_pinned(root / "corpus.json", corpus_pin)
    clips = []
    for row in source["captures"]:
        path = root / row["file"]
        if not path.resolve().is_relative_to(root.resolve()) or digest(path) != row["sha256"]:
            raise ValueError("Synthetic speech changed before label extraction")
        clips.append({"id": row["id"], "speaker": row["speaker"], "file": row["file"], "text": row["text"],
                      "language": row["language"], "waveform_sha256": row["sha256"], "samples": row["samples"],
                      "max_arrival_gap_ms": None})
    write_json(root / "whisper-input.json", {"corpus_sha256": corpus_pin, "cases": clips})
    write_json(root / "ctc-input.json", {"corpus_sha256": corpus_pin, "review": [
        {"parent": row["id"], "speaker": row["speaker"], "review_stratum": "synthetic-onsets", "annotation": row["text"],
         "playback": {"file": row["file"], "sha256": row["waveform_sha256"]}} for row in clips]})


def label(args):
    root = args.root
    original = read_pinned(root / "corpus.json", args.corpus_sha256)
    clock_a = read_pinned(root / "ctc/summary.json", args.ctc_sha256)
    clock_b = read_pinned(root / "whisper.json", args.whisper_sha256)
    catalog = root / "whisper-input.json"
    if (clock_a["input_sha256"] != digest(root / "ctc-input.json") or clock_b["catalog_sha256"] != digest(catalog)
            or clock_a["aligner_sha256"] != args.aligner_sha256 or clock_b["asr_model_sha256"] != args.asr_sha256
            or clock_a["device"] != "cpu" or clock_b["device"] != "cpu" or clock_b["temperature_fallback"]):
        raise ValueError("Onset labels require exact matched word-clock evidence")
    metadata = read_pinned(catalog, digest(catalog))
    if metadata["corpus_sha256"] != args.corpus_sha256:
        raise ValueError("The frozen recognizers must describe the labeled corpus")
    clips = {row["id"]: row for row in metadata["cases"]}
    clocks = {key: clock_transcripts(value, clips, key) for key, value in (("ctc", clock_a), ("whisper", clock_b))}
    ctc = {row["parent"]: row for row in clock_a["rows"]}
    whisper = {row["id"]: row for row in clock_b["rows"]}
    rows = []
    for row in original["captures"]:
        identifier, text = row["id"], row["text"]
        spans = supported_words(text, ctc[identifier], whisper[identifier])
        onset_labels = []
        for intended in row["target_onsets"]:
            # The authoring prompt stores the character offset of the first letter.
            prefix = text[:intended["character_index"]]
            index = len(words(prefix))
            actual = spans.get(index)
            token = re.match(r"[\w']+", text[intended["character_index"]:])
            if token is None or token.group().casefold() != intended["word"].casefold():
                raise ValueError("The registered onset offset changed")
            onset_labels.append({**intended, "word_index": index,
                                 "aligned_by_both": actual is not None,
                                 "ctc_start_s": actual["ctc"]["start_s"] if actual else None,
                                 "whisper_span_s": actual["whisper"] if actual else None})
        transcripts = {name: clock[identifier] for name, clock in clocks.items()}
        errors = {name: word_error_counts(text, hypothesis)[0] for name, hypothesis in transcripts.items()}
        rows.append({**row, "word_clock_transcripts": transcripts, "word_edits": errors, "onset_labels": onset_labels,
                     "auditor_assigned_affect": None, "lexical_exact_both": all(count == 0 for count in errors.values())})
    onsets = [onset for row in rows for onset in row["onset_labels"]]
    write_json(root / "labeled-corpus.json", {"scope": "Synthetic training audio. Affect and strength are requested directions. Lexical onsets are estimated from two word clocks.",
                                             "corpus_sha256": args.corpus_sha256, "ctc_sha256": args.ctc_sha256,
                                             "whisper_sha256": args.whisper_sha256, "rows": rows,
                                             "summary": {"captures": len(rows), "lexical_exact_both": sum(r["lexical_exact_both"] for r in rows),
                                                         "target_onsets": len(onsets), "aligned_onsets": sum(r["aligned_by_both"] for r in onsets)}})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    prepare, score = actions.add_parser("stage"), actions.add_parser("label")
    for action in (prepare, score):
        action.add_argument("--root", type=Path, required=True)
        action.add_argument("--corpus-sha256", required=True)
    for name in ("ctc", "whisper", "aligner", "asr"):
        score.add_argument(f"--{name}-sha256", required=True)
    args = cli.parse_args()
    if args.action == "stage":
        stage(args.root, args.corpus_sha256)
    else:
        label(args)
