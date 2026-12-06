"""Screen generated tool speech for lexical fidelity with an independent CUDA ASR model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from transcribe_expression_replay import load_decoder, transcribe
from training_suite.evals.transcription import word_error_rate


def score(model, root, rows):
    cases = []
    for identity, filename, digest, expected in rows:
        path = (root / filename).resolve(strict=True)
        if not path.is_relative_to(root.resolve()):
            raise ValueError(f"recording path escapes its manifest folder: {identity}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"generated tool recording does not match its manifest: {identity}")
        result = transcribe(model, data, language="en")
        cases.append({"id": identity, "expected": expected, "audio_sha256": digest, "text": result["text"],
                      "wer": word_error_rate(expected, result["text"]), "words": result["words"]})
    return {"exact": sum(case["wer"] == 0 for case in cases), "cases": len(cases),
            "mean_clip_wer": mean(case["wer"] for case in cases), "outcomes": cases}


def write_training_selection(rows, screen, receipt, output):
    exact = {row["id"]: row["audio_sha256"] for row in screen["outcomes"] if row["wer"] == 0}
    accepted = [row for row in rows if exact.get(row["id"]) == row["media"][0]["sha256"]]
    if len(accepted) != len(exact):
        raise ValueError("the ASR results do not match the planned training recordings")
    evidence = hashlib.sha256(receipt.read_bytes()).hexdigest()
    for row in accepted:
        row["provenance"] = {**row["provenance"], "recording_fidelity": "exact_normalized_words_independent_whisper",
                             "recording_fidelity_receipt_sha256": evidence}
    selection = output / "lexically-screened-trajectories.jsonl"
    with selection.open("x") as stream:
        for row in accepted:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"recordings": len(accepted), "original_recordings": len(rows),
               "assistant_targets": sum(len(row["supervision"]["assistant_message_indices"]) for row in accepted),
               "manifest_sha256": hashlib.sha256(selection.read_bytes()).hexdigest()}
    (output / "lexical-selection.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "train", "holdout", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    model, gpu = load_decoder(args.model)
    args.out.mkdir(mode=0o700)
    (args.out / "resident").touch()
    train = [json.loads(line) for line in (args.train / "trajectories.jsonl").read_text().splitlines()]
    evaluation = json.loads((args.holdout / "manifest.json").read_text())["cases"]
    training_rows = [(row["id"], row["media"][0]["path"], row["media"][0]["sha256"],
                      row["supervision"]["transcript"]) for row in train]
    heldout_rows = [(row["id"], row["wav"], row["wav_sha256"], row["utterance"])
                    for row in evaluation if row.get("utterance")]
    report = {"scope": "independent ASR lexical screen; ambiguous clips retained for review",
              "gpu_uuid": gpu, "asr_snapshot": str(args.model.resolve()),
              "train": score(model, args.train, training_rows),
              "holdout": score(model, args.holdout, heldout_rows)}
    receipt = args.out / "summary.json"
    receipt.write_text(json.dumps(report, indent=2) + "\n")
    write_training_selection(train, report["train"], receipt, args.out)


if __name__ == "__main__":
    main()
