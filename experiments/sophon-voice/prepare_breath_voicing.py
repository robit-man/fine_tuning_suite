"""Build conservative voiced and breath-frame targets from annotated headset recordings."""

import argparse
import json
from pathlib import Path
import wave

import librosa
import numpy as np

from hift_reference_oracle import sha256, verify


SAMPLE_RATE = 16_000
HOP = 320
WINDOW = 1024
CONTEXT_S = .64
BRACKET_MARGIN_S = .06


def periodicity(signal, pitch, voiced):
    """Check each decoded pitch period against normalized waveform correlation."""
    windows = librosa.util.frame(np.pad(signal, WINDOW // 2), frame_length=WINDOW, hop_length=HOP)
    result = np.zeros(len(pitch), dtype=np.float32)
    for index in np.flatnonzero(voiced & np.isfinite(pitch)):
        period = int(round(SAMPLE_RATE / pitch[index]))
        before, after = windows[:-period, index], windows[period:, index]
        before, after = before - before.mean(), after - after.mean()
        denominator = np.linalg.norm(before) * np.linalg.norm(after)
        if denominator > 0:
            result[index] = np.dot(before, after) / denominator
    return result


def targets(audio, start_s, end_s):
    """Return a 50 Hz reference mask with unknowns outside conservative acoustics."""
    # CosyVoice's mel centers are half a hop after each frame start.
    shifted = audio[HOP // 2:]
    pitch, voiced, probability = librosa.pyin(shifted, sr=SAMPLE_RATE, fmin=65, fmax=460,
                                            frame_length=WINDOW, hop_length=HOP)
    energy = librosa.feature.rms(y=shifted, frame_length=WINDOW, hop_length=HOP)[0]
    clock = (np.arange(len(energy)) + .5) * HOP / SAMPLE_RATE
    inside = (clock >= start_s + BRACKET_MARGIN_S) & (clock <= end_s - BRACKET_MARGIN_S)
    context = (clock >= end_s + BRACKET_MARGIN_S) | (clock <= start_s - BRACKET_MARGIN_S)
    voiced_context = context & voiced & (periodicity(shifted, pitch, voiced) >= .72)
    labels = np.full(len(clock), -1, dtype=np.int8)
    if voiced_context.sum() < 5:
        return labels

    typical = float(np.median(energy[voiced_context]))
    if typical < 10 ** (-40 / 20):
        return labels
    # Exclude silence, overlap with a confident pitch, and the word-boundary margins.
    audible = energy >= max(10 ** (-55 / 20), typical * .045)
    breath = inside & audible & (energy <= typical * .8) & ~voiced & (probability <= .15)
    labels[voiced_context & (energy >= typical * .4)] = 1
    labels[breath] = 0
    return labels


def prepare(args):
    verify(args.inventory, args.inventory_sha256)
    verify(args.recordings / "manifest.json", args.recordings_sha256)
    verify(args.reserve, args.reserve_sha256)
    groups = json.loads(args.splits.read_text())
    if ({"train", "calibration", "test"} != groups.keys() or any(not speakers for speakers in groups.values())
            or sum(map(len, groups.values())) != len({speaker for speakers in groups.values() for speaker in speakers})):
        raise ValueError("split the intake by whole, disjoint speakers")
    assignments = {speaker: group for group, speakers in groups.items() for speaker in speakers}
    inventory = json.loads(args.inventory.read_text())
    audio_manifest = json.loads((args.recordings / "manifest.json").read_text())
    reserve = json.loads(args.reserve.read_text())["rows"]
    if set(assignments) != {track["speaker"] for track in audio_manifest["tracks"]}:
        raise ValueError("every frozen headset track must have a split")
    args.out.mkdir(mode=0o700)
    arrays = {}
    rows = []
    rejected = []
    for track in audio_manifest["tracks"]:
        speaker = track["speaker"]
        meeting = track["meeting"]
        path = args.recordings / track["audio_path"]
        verify(path, track["audio_sha256"])
        reserved = [row["source_excerpt_s"] for row in reserve if row["meeting"] == meeting]
        eligible = []
        for row in inventory["cases"]:
            if (row["meeting"], row["speaker"], row["channel"]) != (meeting, speaker, track["channel"]):
                continue
            left, right = row["clock_between_words_s"]
            if .20 <= right - left <= 1.2 and all(right + CONTEXT_S < a or left - CONTEXT_S > b for a, b in reserved):
                eligible.append(row)
        eligible.sort(key=lambda row: row["clock_between_words_s"])
        sample_count = min(args.per_track, len(eligible))
        selection = np.linspace(0, len(eligible) - 1, num=sample_count, dtype=int)
        with wave.open(str(path), "rb") as source:
            if (source.getnchannels(), source.getsampwidth(), source.getframerate(), source.getnframes()) != (
                1, 2, SAMPLE_RATE, track["frames"],
            ):
                raise ValueError(f"unexpected headset audio layout: {path}")
            for position in selection:
                row = eligible[position]
                left, right = row["clock_between_words_s"]
                first = max(0, round((left - CONTEXT_S) * SAMPLE_RATE))
                last = min(source.getnframes(), round((right + CONTEXT_S) * SAMPLE_RATE))
                source.setpos(first)
                pcm = np.frombuffer(source.readframes(last - first), dtype="<i2").copy()
                label = targets(pcm.astype(np.float32) / 32768, left - first / SAMPLE_RATE, right - first / SAMPLE_RATE)
                if (label == 0).sum() < 3:
                    rejected.append(row["marker"])
                    continue
                key = f"example-{len(rows):04d}"
                arrays[f"{key}-pcm"] = pcm
                arrays[f"{key}-labels"] = label
                rows.append({"key": key, "speaker": speaker, "meeting": meeting, "split": assignments[speaker],
                             "marker": row["marker"], "bracket_s": [left, right], "source_samples": [first, last],
                             "source_sha256": track["audio_sha256"], "breath_frames": int((label == 0).sum()),
                             "voiced_frames": int((label == 1).sum())})
        print(f"{meeting} {speaker} {sample_count} screened", flush=True)
    if any(not any(row["split"] == group for row in rows) for group in groups):
        raise ValueError("insufficient audible, low-periodicity frames for a split")
    cache = args.out / "frames.npz"
    np.savez_compressed(cache, **arrays)
    result = {"scope": "Acoustically screened proxy labels inside human-marked breath brackets and adjacent voiced speech",
              "inventory_sha256": args.inventory_sha256, "recordings_sha256": args.recordings_sha256,
              "reserve_sha256": args.reserve_sha256, "split_sha256": sha256(args.splits), "frames_sha256": sha256(cache),
              "sample_rate_hz": SAMPLE_RATE, "label_hop_samples": HOP, "speaker_splits": groups,
              "rejected_markers": rejected, "rows": rows}
    (args.out / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory", "recordings", "reserve", "splits", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("inventory-sha256", "recordings-sha256", "reserve-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--per-track", type=int, default=24)
    args = parser.parse_args()
    if args.per_track < 1:
        parser.error("per-track limit must be positive")
    prepare(args)


if __name__ == "__main__":
    main()
