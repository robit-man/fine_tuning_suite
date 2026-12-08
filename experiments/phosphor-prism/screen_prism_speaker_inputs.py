"""Independently transcribe the exact input WAVs archived by a live speaker panel."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from training_suite.evals.transcription import word_error_rate
from transcribe_expression_replay import load_decoder, transcribe


def screen(model_path, panel, out):
    manifest = (panel / "summary.json").read_bytes()
    cases = json.loads(manifest)["cases"]
    if not cases or len({row["id"] for row in cases}) != len(cases):
        raise ValueError("the recorded panel needs distinct cases")
    decoder, gpu = load_decoder(model_path)
    out.mkdir(mode=0o700)
    (out / "ready").write_text(gpu + "\n")
    rows = []
    for case in cases:
        name = case["id"]
        if Path(name).name != name or name in {"", ".", ".."}:
            raise ValueError("each panel WAV must be local to its manifest")
        raw = (panel / name / "input.wav").read_bytes()
        digest = sha256(raw).hexdigest()
        if digest != case["input_sha256"]:
            raise ValueError(f"recorded panel input changed: {name}")
        result = transcribe(decoder, raw, language="en")
        rows.append({"id": name, "wav_sha256": digest, "authored": case["prompt"], **result,
                     "wer": word_error_rate(case["prompt"], result["text"])})
    receipt = {"scope": "Whisper lexical proxy on rendered caller WAVs before virtual capture",
               "panel_summary_sha256": sha256(manifest).hexdigest(), "model": str(model_path.resolve()),
               "gpu_uuid": gpu, "cases": len(rows), "exact_transcripts": sum(row["wer"] == 0 for row in rows),
               "rows": rows}
    (out / "summary.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True, help="Directory containing the replay summary and WAVs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    screen(args.model, args.panel, args.out)


if __name__ == "__main__":
    main()
