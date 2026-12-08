"""Measure acoustic changes across fixed native delivery controls."""

import argparse
import json
import os
from pathlib import Path
import wave

from hift_reference_oracle import sha256, verify
from score_shared_talker import load_runs


SAMPLE_RATE = 24_000
HOP = 240
WINDOW = 1024
ONSET_MINIMUM_DBFS = -35
ONSET_MINIMUM_FRAMES = 4


def describe_audio(path, digest):
    import librosa
    import numpy as np

    verify(path, digest)
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError("native delivery scoring needs 24 kHz PCM16 mono")
        signal = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if signal.size < WINDOW or not signal.any():
        raise ValueError(f"missing audio for delivery measurement: {path.name}")
    pitch, voiced, _ = librosa.pyin(signal, fmin=65, fmax=500, sr=SAMPLE_RATE, frame_length=WINDOW, hop_length=HOP)
    energy = librosa.feature.rms(y=signal, frame_length=WINDOW, hop_length=HOP)[0]
    if pitch.shape != energy.shape:
        raise ValueError("pitch and loudness clocks diverged")
    seen = voiced & np.isfinite(pitch)
    measurements = {"duration_s": signal.size / SAMPLE_RATE, "voiced_frame_fraction": float(seen.mean()),
                    "voiced_f0_hz": None, "voiced_f0_span_semitones": None, "voiced_rms_dbfs": None,
                    "first_sustained_voicing_ms": None}
    if seen.any():
        lower, higher = np.percentile(pitch[seen], [10, 90])
        measurements.update(voiced_f0_hz=float(np.median(pitch[seen])),
                            voiced_f0_span_semitones=float(12 * np.log2(higher / lower)),
                            voiced_rms_dbfs=float(np.median(20 * np.log10(np.maximum(energy[seen], 1e-5)))))
        audible_voice = seen & (energy >= 10 ** (ONSET_MINIMUM_DBFS / 20))
        onset = np.flatnonzero(np.convolve(audible_voice, np.ones(ONSET_MINIMUM_FRAMES, dtype=np.int16),
                                           mode="valid") == ONSET_MINIMUM_FRAMES)
        if onset.size:
            measurements["first_sustained_voicing_ms"] = int(onset[0]) * HOP * 1000 / SAMPLE_RATE
    return measurements


def changes(plain, directed):
    import math

    f0 = plain["voiced_f0_hz"], directed["voiced_f0_hz"]
    rms = plain["voiced_rms_dbfs"], directed["voiced_rms_dbfs"]
    onset = plain["first_sustained_voicing_ms"], directed["first_sustained_voicing_ms"]
    return {"duration_delta_s": directed["duration_s"] - plain["duration_s"],
            "f0_delta_semitones": 12 * math.log2(f0[1] / f0[0]) if None not in f0 else None,
            "voiced_rms_delta_db": rms[1] - rms[0] if None not in rms else None,
            "voicing_onset_delta_ms": onset[1] - onset[0] if None not in onset else None,
            "voiced_frame_fraction_delta": directed["voiced_frame_fraction"] - plain["voiced_frame_fraction"]}


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("delivery measurements require explicit CPU scope")
    cohorts = json.loads(args.cohorts.read_bytes())
    groups = cohorts["delivery_controls"]
    registered = [entry["id"] for entries in groups.values() for entry in entries]
    if len(registered) != len(set(registered)) or set(registered) != set(cohorts["fixed_word_playback_ids"]):
        raise ValueError("delivery groups must cover exactly the fixed-word controls")
    runs = load_runs(args.comparison, args.panel, args.voice_sha256, cohorts["arms"])
    result = {}
    for control, entries in groups.items():
        if [entry["level"] for entry in entries] != ["plain", "marked", "more-marked"]:
            raise ValueError("delivery groups require the ordered registered directions")
        result[control] = {}
        for arm, (_, cases) in runs.items():
            observations = {}
            for entry in entries:
                identifier = entry["id"]
                digest = cases[identifier]["waveform_sha256"]
                path = args.comparison / arm / f"{identifier}.wav"
                observations[entry["level"]] = {"waveform_sha256": digest, **describe_audio(path, digest)}
            result[control][arm] = {"levels": observations,
                                    "changes_from_plain": {level: changes(observations["plain"], observations[level])
                                                           for level in ("marked", "more-marked")}}
        print(control, flush=True)
    report = {"panel_sha256": sha256(args.panel), "cohorts_sha256": sha256(args.cohorts), "voice_sha256": args.voice_sha256,
              "scope": "native waveform measurements, with pYIN pitch and voiced RMS",
              "sample_rate_hz": SAMPLE_RATE, "hop_samples": HOP, "frame_samples": WINDOW,
              "onset_minimum_dbfs": ONSET_MINIMUM_DBFS, "onset_minimum_voiced_frames": ONSET_MINIMUM_FRAMES,
              "delivery_controls": result}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("comparison", "panel", "cohorts", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--voice-sha256", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
