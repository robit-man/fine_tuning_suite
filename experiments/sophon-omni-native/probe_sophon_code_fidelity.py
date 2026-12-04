"""Replay exact identifier wording through the original worker for independent transcription."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import wave
from pathlib import Path
from threading import Event

from training_suite.sophon_speech import SAMPLE_RATE, SophonSpeech

CASES = {
    "museum_site": "The site code for Linden Science Museum is {code}, and it opens at 10:30 AM.",
    "service_reference": "Your service reference code is {code}.",
    "project_identifier": "The project identifier is {code}.",
}
CODES = {"museum_site": "copper-heron", "service_reference": "maple-finch", "project_identifier": "silver-owl"}


def run(worker_url: str, out: Path) -> dict:
    speech = SophonSpeech(worker_url)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = []
    for name, template in CASES.items():
        code = CODES[name]
        for mode, rendering in (
            ("compact", code), ("word_hyphen", code.replace("-", " hyphen ")),
            ("pauses", code.replace("-", ", hyphen, ")),
        ):
            text = template.format(code=rendering)
            start = time.monotonic()
            frames = []
            first = None
            for pcm in speech.frames(text, "en", cancelled=Event()):
                if first is None and any(pcm):
                    first = (time.monotonic() - start) * 1000
                frames.append(pcm)
            if first is None:
                raise RuntimeError("the original speech worker returned no audible PCM")
            path = out / f"{name}-{mode}.wav"
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
                stream.writeframes(b"".join(frames))
            rows.append({"case": name, "mode": mode, "identifier": code, "input_text": text,
                         "wav": path.name, "wave_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "first_pcm_ms": round(first, 3)})
    return {"schema": "robit.sophon-identifier-speech-control.v1", "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.worker_url, args.out)
    with (args.out / "capture.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps({"cases": len(result["rows"])}))


if __name__ == "__main__":
    main()
