"""Build a same-waveform upper-bound control for shortening a measured speech lead-in."""

import argparse
from pathlib import Path
import wave

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json


SAMPLE_RATE = 24000
FIRST_WORD_GUARD_S = 0.20
MIN_OPENING_S = 0.24
MAX_REMOVAL_S = 0.48
CROSSFADE_S = 0.02


def cut_with_crossfade(audio, start, removed, overlap):
    if start < 0 or removed <= 0 or overlap < 2 or start + removed + overlap > len(audio):
        raise ValueError("crossfade must lie within the available PCM")
    left = audio[start:start + overlap].astype(np.float64)
    right = audio[start + removed:start + removed + overlap].astype(np.float64)
    mix = .5 - .5 * np.cos(np.linspace(0, np.pi, overlap))
    joined = np.rint(left * (1 - mix) + right * mix).astype("<i2")
    return np.concatenate((audio[:start], joined, audio[start + removed + overlap:]))


def shorten(audio, emission):
    transition = round(FIRST_WORD_GUARD_S * SAMPLE_RATE)
    overlap = round(CROSSFADE_S * SAMPLE_RATE)
    guard = min(len(audio), max(0, round(emission * SAMPLE_RATE) - transition))
    start = round(MIN_OPENING_S * SAMPLE_RATE)
    removed = min(round(MAX_REMOVAL_S * SAMPLE_RATE), guard - start - overlap)
    if removed <= 0:
        return audio, 0, guard
    # Keep the initial inhale and crossfade to the end of the deleted interval.
    adjusted = cut_with_crossfade(audio, start, removed, overlap)
    if len(audio) - len(adjusted) != removed or not np.array_equal(audio[guard:], adjusted[guard - removed:]):
        raise RuntimeError("the held lexical suffix changed")
    return adjusted, removed, guard


def replay(args):
    clock = read_pinned(args.word_clock, args.word_clock_sha256)
    args.out.mkdir(mode=0o700)
    rows = []
    for family, cases in clock["cases"].items():
        for cue in ("plain", "breath"):
            path = args.captures / f"{family}-{cue}-stock.wav"
            source = cases[f"{cue}/stock"]
            if digest(path) != source["waveform_sha256"]:
                raise ValueError(f"archived waveform changed for {path.name}")
            with wave.open(str(path), "rb") as stream:
                params = stream.getparams()
                if (params.nchannels, params.sampwidth, params.framerate) != (1, 2, SAMPLE_RATE):
                    raise ValueError("expected native PCM16 mono at 24 kHz")
                audio = np.frombuffer(stream.readframes(params.nframes), dtype="<i2")
            identifier = f"{family}-{cue}"
            output = args.out / path.name.replace("-stock.wav", "-shortened.wav")
            candidate, removed, guard = audio, 0, None
            timing = source["word_clock"]
            if cue == "breath" and timing:
                candidate, removed, guard = shorten(audio, timing["emission_s"])
            with wave.open(str(output), "wb") as stream:
                stream.setparams(params)
                stream.writeframes(candidate.tobytes())
            rows.append({"id": identifier, "family": family, "cue": cue, "stock": str(path), "candidate": str(output),
                         "stock_sha256": source["waveform_sha256"], "candidate_sha256": digest(output),
                         "intended_first_word": source["first_expected_word"], "samples_removed": removed,
                         "source_samples": len(audio), "candidate_samples": len(candidate),
                         "pre_word_guard_samples": guard, "byte_exact_if_unedited": digest(output) == digest(path)})
    write_json(args.out / "summary.json", {
        "scope": "Offline measured word-boundary control using the archived native waveform, with no learned or live edit",
        "word_clock_sha256": args.word_clock_sha256, "sample_rate_hz": SAMPLE_RATE, "rows": rows,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("captures", "word-clock", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--word-clock-sha256", required=True)
    replay(parser.parse_args())
