"""Measure lexical retention in matched renders with an independent ASR model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from training_suite.evals.transcription import word_error_rate
from transcribe_expression_replay import load_decoder, transcribe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model, gpu = load_decoder(args.model)
    args.out.mkdir(mode=0o700)
    (args.out / "resident").touch()
    record = json.loads((args.renders / "summary.json").read_text())
    rows = {"plain": [], "expressive": []}
    for pair in record["pairs"]:
        reference = pair["plain"]["text"]
        for branch, results in rows.items():
            sample = pair[branch]
            data = (args.renders / sample["file"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != sample["waveform_sha256"]:
                raise ValueError(f"render digest mismatch: {sample['file']}")
            transcript = transcribe(model, data, language="en")["text"]
            results.append({"case": pair["id"], "text": transcript, "expected": reference,
                            "wer": word_error_rate(reference, transcript)})
    statistics = {
        name: {"exact": sum(row["wer"] == 0 for row in results),
               "cases": len(results), "mean_case_wer": mean(row["wer"] for row in results)}
        for name, results in rows.items()
    }
    result = {"scope": "ASR lexical proxy over frozen generated audio", "model": str(args.model.resolve()),
              "gpu_uuid": gpu, "statistics": statistics, "cases": rows}
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
