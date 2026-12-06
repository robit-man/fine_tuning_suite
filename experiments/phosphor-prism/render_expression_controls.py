"""Render paired speech controls with fixed words and authored expression cues."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import wave
from pathlib import Path

from training_suite.sophon_speech import SAMPLE_RATE, SophonSpeech

FIXTURES = (
    ("laughter", "Well, that's a new one. I didn't see that coming.", "[laughter] ", ""),
    ("laughter", "I was sure the small box would be the easy one.", "[laughter] ", ""),
    ("breath", "Let's open the window and try again.", "[breath] ", ""),
    ("breath", "Take it slow. We've got plenty of time.", "[breath] ", ""),
    ("sigh", "I thought we had one more day to finish.", "[sigh] ", ""),
    ("sigh", "There's still a long way to go from here.", "[sigh] ", ""),
    ("cough", "Please give me a moment and I'll carry on.", "[cough] ", ""),
    ("cough", "The dust will settle if we wait here.", "[cough] ", ""),
    ("emphasis", "We need to leave now.", "<strong>", "</strong>"),
    ("emphasis", "The blue cable goes into this port.", "<strong>", "</strong>"),
)
NARROW_EMPHASIS = (
    ("emphasis", "We need to leave now.", "We need to leave <strong>now</strong>."),
    ("emphasis", "The blue cable goes into this port.", "The <strong>blue cable</strong> goes into this port."),
)


def render(worker, text, path):
    start = time.perf_counter()
    elapsed = None
    pcm = bytearray()
    for frame in worker.frames(text, "en"):
        if elapsed is None and any(frame):
            elapsed = time.perf_counter() - start
        pcm.extend(frame)
    if elapsed is None or len(pcm) % 2:
        raise RuntimeError(f"missing or invalid PCM for {path.name}")
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return {"file": path.name, "text": text, "samples": len(pcm) // 2,
            "first_nonzero_pcm_ms": round(elapsed * 1000, 3),
            "waveform_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--voice-sha256", required=True)
    parser.add_argument("--narrow-emphasis", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(mode=0o700)
    worker = SophonSpeech(args.worker)
    report = {"scope": "single-speaker synthetic controls, renderer component timing",
              "voice_sha256": args.voice_sha256, "sample_rate_hz": SAMPLE_RATE, "pairs": []}
    fixtures = (NARROW_EMPHASIS if args.narrow_emphasis else
                [(label, text, opening + text + closing) for label, text, opening, closing in FIXTURES])
    for index, (label, text, tagged) in enumerate(fixtures):
        key = f"{label}-{index}"
        plain = render(worker, text, args.out / f"{key}-plain.wav")
        expressive = render(worker, tagged, args.out / f"{key}-expressive.wav")
        if plain["waveform_sha256"] == expressive["waveform_sha256"]:
            raise RuntimeError(f"matched controls returned identical waveforms: {key}")
        report["pairs"].append({"id": key, "requested_expression": label,
                                "plain": plain, "expressive": expressive})
        (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
