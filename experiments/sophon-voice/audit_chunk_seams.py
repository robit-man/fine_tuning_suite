"""Measure low-frequency transients against the native acoustic chunk clock."""

import argparse
import json
import os
from pathlib import Path
import wave

import numpy as np
from scipy import ndimage, signal

from hift_reference_oracle import SAMPLE_RATE, sha256, verify


BANDS = ((22, 85), (85, 210), (210, 430))
STEP_RADIUS = round(.027 * SAMPLE_RATE)
PCM_STEP_FLOOR = 1 / 32768


def pcm16(path, checksum):
    verify(path, checksum)
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getsampwidth(), stream.getnchannels()) != (SAMPLE_RATE, 2, 1):
            raise ValueError("chunk evidence must be original mono 24 kHz PCM16")
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float64) / 32768


def envelope(pcm, band):
    filt = signal.butter(3, band, btype="bandpass", fs=SAMPLE_RATE, output="sos")
    wave_band = signal.sosfiltfilt(filt, pcm)
    power = ndimage.uniform_filter1d(wave_band**2, size=round(.018 * SAMPLE_RATE))
    return 10 * np.log10(np.maximum(power, 1e-10))


def local_prominence(level, indices):
    """Use symmetric near and far neighborhoods for both native and shifted phases."""
    close = round(.022 * SAMPLE_RATE)
    inner = round(.050 * SAMPLE_RATE)
    outer = round(.110 * SAMPLE_RATE)
    selected = [index for index in indices if outer <= index < len(level) - outer]
    contrast = [float(level[index - close:index + close + 1].max() - np.median(np.r_[
        level[index - outer:index - inner], level[index + inner:index + outer],
    ])) for index in selected]
    return selected, contrast


def phase_scan(level, cadence, lower):
    # Compare a fixed set of cycles so every shift sees the same speech excerpt.
    margin = round(.110 * SAMPLE_RATE)
    native = np.arange(cadence, len(level) - cadence - margin, cadence)
    native = native[native - cadence // 2 >= max(lower, margin)]
    if not len(native):
        return None
    shifts = np.arange(-cadence // 2, cadence // 2, round(.005 * SAMPLE_RATE))
    if 0 not in shifts:
        shifts = np.sort(np.append(shifts, 0))
    trend = [float(np.median(local_prominence(level, native + shift)[1])) for shift in shifts]
    zero = int(np.flatnonzero(shifts == 0)[0])
    peak = int(np.argmax(trend))
    return {"cycles": len(native), "on_clock_prominence_db": trend[zero],
            "top_phase_ms": float(shifts[peak] * 1000 / SAMPLE_RATE), "top_prominence_db": trend[peak],
            "on_clock_percentile": float(np.mean(np.asarray(trend) <= trend[zero]) * 100),
            "phase_ms": (shifts * 1000 / SAMPLE_RATE).tolist(), "median_prominence_db": trend}


def step_reference(pcm, boundaries):
    """Measure each boundary step and its fixed nearby 99th percentile."""
    jumps = np.abs(np.diff(pcm))
    for boundary in boundaries:
        if STEP_RADIUS <= boundary < len(jumps) - STEP_RADIUS:
            flank = np.r_[jumps[boundary - STEP_RADIUS:boundary - 3], jumps[boundary + 2:boundary + STEP_RADIUS]]
            yield boundary, float(jumps[boundary - 1]), float(max(np.quantile(flank, .99), PCM_STEP_FLOOR))


def step_check(pcm, boundaries):
    return [{"sample": sample, "pcm_step": step, "ratio_to_local_p99": step / reference}
            for sample, step, reference in step_reference(pcm, boundaries)]


def plot(audios, report, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(audios), 2, figsize=(14, 2.35 * len(audios)), squeeze=False, layout="constrained")
    for (row, pcm), detail, (full, curve) in zip(audios, report, axes, strict=True):
        frequencies, clock, z = signal.stft(pcm, fs=SAMPLE_RATE, nperseg=1920, noverlap=1824, nfft=4096,
                                           boundary=None, padded=False)
        mask = frequencies <= 430
        db = 20 * np.log10(np.maximum(np.abs(z[mask]), 1e-6))
        mesh = full.pcolormesh(clock, frequencies[mask], db, shading="auto", cmap="magma", vmin=-80, vmax=-26)
        for index in row["boundary_samples"]:
            full.axvline(index / SAMPLE_RATE, lw=.6, alpha=.55, color="#82faff")
        full.set(title=f'{row["id"]} · {row["clock_label"]}', xlim=(0, len(pcm) / SAMPLE_RATE), ylabel="Frequency (Hz)")
        periodic_clock = row.get("nominal_period_samples") is not None
        for label, band in detail["bands"].items():
            scan = band["after_opening_phase_scan"]
            if scan is not None:
                curve.plot(scan["phase_ms"], scan["median_prominence_db"], label=f"{label} Hz")
            elif not periodic_clock:
                curve.plot(np.asarray(band["boundary_samples"]) / SAMPLE_RATE, band["local_peak_db"],
                           marker=".", label=f"{label} Hz")
        if periodic_clock:
            curve.axvline(0, color="#333333", lw=.9, ls="--")
            curve.set(title="Shifted chunk-clock controls", ylabel="Median local peak (dB)",
                      xlabel="Offset from expected chunk boundary (ms)")
        else:
            curve.set(title="Local peaks at packet joins", ylabel="Local prominence (dB)",
                      xlabel="Packet position in saved audio (s)", xlim=(0, len(pcm) / SAMPLE_RATE))
        if curve.get_legend_handles_labels()[0]:
            curve.legend(loc="best", fontsize=8)
        full.set_xlabel("Time in saved audio (s)")
    fig.colorbar(mesh, ax=axes[:, 0], shrink=.8, label="Magnitude (dBFS)")
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def audit(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("waveform analysis requires explicit CPU scope")
    panel = json.loads(args.panel.read_bytes())
    rows, audios = [], []
    args.out.mkdir(mode=0o700)
    for take in panel:
        pcm = pcm16(Path(take["wav"]), take["sha256"])
        cuts = take["boundary_samples"]
        if sorted(set(cuts)) != cuts or any(not 0 < cut < len(pcm) for cut in cuts):
            raise ValueError("chunk offsets must be unique, sorted and inside the verified waveform")
        cadence = take.get("nominal_period_samples")
        if cadence is not None and cadence < round(.25 * SAMPLE_RATE):
            raise ValueError("nominal cadence is too short for the neighborhood comparison")
        bands = {}
        for lo, hi in BANDS:
            level = envelope(pcm, (lo, hi))
            boundaries, contrasts = local_prominence(level, cuts)
            bands[f"{lo}–{hi}"] = {"boundary_samples": boundaries, "local_peak_db": contrasts,
                                    "after_opening_phase_scan": phase_scan(level, cadence, SAMPLE_RATE) if cadence else None}
        rows.append({"id": take["id"], "clock_label": take["clock_label"], "samples": len(pcm),
                     "wav_sha256": take["sha256"], "steps": step_check(pcm, cuts), "bands": bands})
        audios.append((take, pcm))
    (args.out / "summary.json").write_text(json.dumps({"panel_sha256": sha256(args.panel),
        "scope": "Low-frequency evidence and sample continuity at registered chunk clocks", "rows": rows},
        indent=2, allow_nan=False) + "\n")
    plot(audios, rows, args.out / "chunk-waterfall.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    audit(parser.parse_args())
