"""Fit a bounded, offline native PCM breath-level correction and protect the speech suffix."""

import argparse
from pathlib import Path
import re
import shutil

import numpy as np
import soundfile

from audit_opening_breath import digest, GUARD_S, MIN_WINDOW_S, prefix_windows, read_pinned, write_json


GAINS_DB = (0, -4, -8, -12)
RAMP_S = .06


def human_profiles(directory, expected):
    manifest = read_pinned(directory / "manifest.json", expected)
    path = directory / "frames.npz"
    if digest(path) != manifest["frames_sha256"]:
        raise ValueError("ICSI proxy frame archive changed")
    groups = {name: [] for name in ("train", "calibration", "test")}
    samples = round(.02 * manifest["sample_rate_hz"])
    with np.load(path, allow_pickle=False) as arrays:
        for row in manifest["rows"]:
            key, split = row["key"], row["split"]
            if row["speaker"] not in manifest["speaker_splits"][split]:
                raise ValueError("ICSI frames changed speaker split")
            audio = arrays[f"{key}-pcm"].astype(np.float64) / 32768
            tags = arrays[f"{key}-labels"]
            windows = np.lib.stride_tricks.sliding_window_view(np.pad(audio, (0, samples)), samples)[::samples]
            if len(tags) > len(windows) or not np.any(tags == 0) or not np.any(tags == 1):
                raise ValueError(f"missing acoustic evidence for {key}")
            rms = np.sqrt(np.mean(windows[:len(tags)] ** 2, axis=-1))
            groups[split].append(float(20 * np.log10(np.quantile(rms[tags == 0], .9)
                                                    / np.quantile(rms[tags == 1], .75))))
    return groups


def apply_level(samples, rate, onset_s, gain_db):
    if onset_s is None or onset_s - GUARD_S < MIN_WINDOW_S or not gain_db:
        return samples
    end = int(rate * (onset_s - GUARD_S))
    ramp = min(end, round(RAMP_S * rate))
    profile = np.full(end, gain_db, dtype=np.float64)
    profile[-ramp:] *= .5 + .5 * np.cos(np.linspace(0, np.pi, ramp))
    output = samples.copy()
    output[:end] = np.rint(samples[:end] * 10 ** (profile / 20)).astype(np.int16)
    if not np.array_equal(output[end:], samples[end:]):
        raise ValueError("attenuation changed protected speech")
    return output


def measure(signal, rate, onset_s):
    if onset_s is None:
        return None
    stats = prefix_windows(signal.astype(np.float32) / 32768, rate, onset_s, onset_s + .32)
    return stats["relative_db"] if stats else None


def load_audio(directory, identifier, expected):
    path = directory / f"{identifier}-stock.wav"
    if digest(path) != expected or soundfile.info(path).subtype != "PCM_16":
        raise ValueError(f"wrong native waveform: {path}")
    signal, rate = soundfile.read(path, dtype="int16")
    if signal.ndim != 1 or rate != 24000:
        raise ValueError(f"expected native 24 kHz mono audio: {path}")
    return path, signal, rate


def main(args):
    human = human_profiles(args.human, args.human_sha256)
    record = read_pinned(args.rehearsal, args.rehearsal_sha256)
    rehearsal = {gain: [] for gain in GAINS_DB}
    for row in record["rehearsal"]:
        onset = row["first_lexical_s"]
        if onset is None:
            continue
        _, audio, rate = load_audio(args.rehearsal_audio, row["id"], row["waveform_sha256"])
        for gain, ratios in rehearsal.items():
            measured = measure(apply_level(audio, rate, onset, gain), rate, onset)
            if measured is not None:
                ratios.append(measured)
    if not rehearsal[0] or len({len(results) for results in rehearsal.values()}) != 1:
        raise ValueError("gain variants require paired rehearsal windows")
    median_train = float(np.median(human["train"]))
    scores = {gain: float(np.mean(np.abs(np.asarray(ratios) - median_train)))
              for gain, ratios in rehearsal.items()}
    gain = min(scores, key=scores.get)
    # The selected correction must improve a separate human speaker's proxy match.
    median_calibration = float(np.median(human["calibration"]))
    calibration = {amount: float(np.mean(np.abs(np.asarray(ratios) - median_calibration)))
                   for amount, ratios in rehearsal.items()}
    if calibration[gain] >= calibration[0]:
        gain = 0
    capture = read_pinned(args.capture, args.capture_sha256)
    panel = read_pinned(args.panel, capture["panel_sha256"])
    reference = {row["id"]: row for row in panel}
    if set(reference) != {row["id"] for row in capture["rows"]}:
        raise ValueError("native panel differs from its capture")
    args.out.mkdir(mode=0o700)
    results = []
    for row in capture["rows"]:
        identifier = row["id"]
        if not re.fullmatch(r"[a-z0-9-]+", identifier):
            raise ValueError("expected a native panel identifier")
        onset = reference[identifier]["first_lexical_s"]
        path, audio, rate = load_audio(args.capture.parent, identifier, row["arms"]["stock"]["wav_sha256"])
        arms = {}
        for arm, amount in (("stock", 0), ("level-control", -4), ("fitted-level", gain)):
            output = args.out / f"{identifier}-{arm}.wav"
            signal = apply_level(audio, rate, onset, amount)
            if signal is audio:
                shutil.copyfile(path, output)
            else:
                soundfile.write(output, signal, rate, subtype="PCM_16")
                reloaded, reloaded_rate = soundfile.read(output, dtype="int16")
                if reloaded_rate != rate or not np.array_equal(signal, reloaded):
                    raise ValueError("candidate changed in the native WAV round trip")
            arms[arm] = {"file": output.name, "wav_sha256": digest(output), "samples": len(signal),
                         "relative_db": measure(signal, rate, onset)}
        if onset is None and len({arm["wav_sha256"] for arm in arms.values()}) != 1:
            raise ValueError("an unedited control changed bytes")
        results.append({"id": identifier, "first_lexical_s": onset, "arms": arms})
    write_json(args.out / "summary.json", {
        "scope": "Offline PCM diagnostic with archived first-word timing and fixed native HiFT waveforms",
        "panel_sha256": capture["panel_sha256"], "capture_sha256": args.capture_sha256,
        "rehearsal_sha256": args.rehearsal_sha256, "human_sha256": args.human_sha256,
        "human_train_median_db": median_train, "human_calibration_median_db": median_calibration,
        "human_test_median_db": float(np.median(human["test"])), "rehearsal_windows": len(rehearsal[0]),
        "training_profile_mae_db": scores, "calibration_profile_mae_db": calibration,
        "selected_gain_db": gain, "guard_s": GUARD_S, "ramp_s": RAMP_S, "rows": results,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("human", "rehearsal", "rehearsal-audio", "capture", "panel", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("human-sha256", "rehearsal-sha256", "capture-sha256"):
        parser.add_argument(f"--{name}", required=True)
    main(parser.parse_args())
