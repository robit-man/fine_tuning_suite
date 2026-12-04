"""Make matched original Sophon PCM pairs for independent numeral scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import wave
from pathlib import Path
from unittest.mock import patch

from training_suite.sophon_speech import SAMPLE_RATE, SophonSpeech

CASES = {
    "qwen_weather": "The current temperature in Seattle is 17°C with light rain.",
    "inkling_weather": "Seattle is currently 17°C (about 63°F) with light rain.",
    "fraction": "The overnight temperature was −1.5°C.",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extra-text", help="Add the exact finalized text from a captured native turn")
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    worker = SophonSpeech(args.worker_url)
    list(worker.frames("The flashlight is on the table.", "en"))
    rows = []
    cases = CASES if args.extra_text is None else {**CASES, "native_turn": args.extra_text}
    for case, text in cases.items():
        for profile in ("original", "expanded"):
            started = time.monotonic()
            if profile == "original":
                with patch("training_suite.sophon_speech._spell_english_temperatures", side_effect=lambda value: value):
                    pcm = b"".join(worker.frames(text, "en"))
            else:
                pcm = b"".join(worker.frames(text, "en"))
            output_path = args.out / f"{case}-{profile}.wav"
            with wave.open(str(output_path), "wb") as output:
                output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                output.writeframes(pcm)
            rows.append({
                "case": case, "profile": profile, "input_text": text, "file": output_path.name,
                "elapsed_ms": round((time.monotonic() - started) * 1_000, 3),
                "samples": len(pcm) // 2, "wav_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
            })
            (args.out / "pairs.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
