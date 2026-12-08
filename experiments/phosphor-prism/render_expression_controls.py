"""Render paired speech controls with fixed words and authored expression cues."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import wave
from pathlib import Path

from training_suite.sophon_speech import MARKUP, SAMPLE_RATE, SophonSpeech, validate_speech_text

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
INTENSITY_LEVELS = {
    3: ("plain", "restrained", "strong"),
    5: ("plain", "restrained", "moderate", "strong", "peak"),
}


def render(worker, text, path, *, speaker=None):
    start = time.perf_counter()
    elapsed = None
    pcm = bytearray()
    for frame in worker.frames(text, "en"):
        if elapsed is None and any(frame):
            elapsed = time.perf_counter() - start
        if speaker is not None:
            speaker.write(frame)
            speaker.flush()
        pcm.extend(frame)
    if elapsed is None or len(pcm) % 2:
        raise RuntimeError(f"missing or invalid PCM for {path.name}")
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return {"file": path.name, "text": text, "samples": len(pcm) // 2,
            "first_nonzero_pcm_ms": round(elapsed * 1000, 3),
            "waveform_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def load_intensity_panel(path):
    data = path.read_bytes()
    groups = json.loads(data)
    if not isinstance(groups, list) or not groups:
        raise ValueError("intensity panel must contain a nonempty group list")
    seen = set()
    for group in groups:
        if not isinstance(group, dict) or group.keys() != {"id", "line", "variants"}:
            raise ValueError("intensity groups require id, line, and variants")
        name, line, variants = group["id"], group["line"], group["variants"]
        if not isinstance(name, str) or not name.isascii() or not name.isalpha() or name in seen:
            raise ValueError("intensity group ids must be distinct ASCII words")
        seen.add(name)
        if not isinstance(line, str) or not line.strip() or MARKUP.search(line):
            raise ValueError(f"{name}: line must be plain speech")
        if (not isinstance(variants, list) or len(variants) not in INTENSITY_LEVELS
                or any(not isinstance(text, str) for text in variants)
                or variants[0] != line or len(set(variants)) != len(variants)):
            raise ValueError(f"{name}: expected three or five distinct variants starting with the plain line")
        for text in variants:
            validate_speech_text(text)
            if " ".join(MARKUP.sub("", text).split()) != " ".join(line.split()):
                raise ValueError(f"{name}: variants must preserve the exact words")
    return groups, hashlib.sha256(data).hexdigest()


def run_intensity_panel(args, worker):
    groups, digest = load_intensity_panel(args.intensity_panel)
    report = {"scope": "authored fixed-word Talker controls",
              "manifest_sha256": digest, "voice_sha256": args.voice_sha256,
              "sample_rate_hz": SAMPLE_RATE, "sink": args.sink, "cases": []}
    for group in groups:
        variants = group["variants"]
        for level, text in zip(INTENSITY_LEVELS[len(variants)], variants, strict=True):
            key = f"{group['id']}-{level}"
            print(f"Rendering {key}: {group['line']}", flush=True)
            case = {"id": key, "intended_delivery": group["id"], "level": level,
                    "line": group["line"], "text": text, "played": False}
            destination = args.out / f"{key}.wav"
            try:
                if args.sink:
                    command = ["pacat", "--playback", "--raw", f"--rate={SAMPLE_RATE}",
                               "--format=s16le", "--channels=1", "--latency-msec=100",
                               f"--device={args.sink}"]
                    with subprocess.Popen(command, stdin=subprocess.PIPE) as playback:
                        try:
                            case.update(render(worker, text, destination, speaker=playback.stdin))
                            playback.stdin.close()
                            if playback.wait(timeout=15):
                                raise RuntimeError("speaker playback failed")
                            case["played"] = True
                        finally:
                            if playback.poll() is None:
                                playback.kill()
                else:
                    case.update(render(worker, text, destination))
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                case["error"] = str(error)
            report["cases"].append(case)
            print(json.dumps(case), flush=True)
            (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
            if args.sink:
                time.sleep(.35)
    if any("error" in case for case in report["cases"]):
        raise RuntimeError("intensity panel has incomplete cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--voice-sha256", required=True)
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument("--narrow-emphasis", action="store_true")
    panel.add_argument("--intensity-panel", type=Path)
    parser.add_argument("--sink", help="Stream the intensity panel to this PipeWire sink")
    args = parser.parse_args()
    if args.sink and args.intensity_panel is None:
        parser.error("--sink requires --intensity-panel")
    args.out.mkdir(mode=0o700)
    worker = SophonSpeech(args.worker)
    if args.intensity_panel:
        run_intensity_panel(args, worker)
        return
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
