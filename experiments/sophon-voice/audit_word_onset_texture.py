"""Find brief waveform and spectral events around independently timed word starts."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy import signal

from admit_whisper_word_pairs import supported_words
from audit_chunk_seams import SAMPLE_RATE, pcm16, step_check
from audit_opening_breath import digest, read_pinned, words, write_json


def local_band_power(pcm):
    frequency, times, values = signal.stft(pcm, fs=SAMPLE_RATE, nperseg=192, noverlap=144, nfft=256,
                                           boundary=None, padded=False)
    power = abs(values)**2
    high = power[(frequency >= 4000.) & (frequency <= 10000.)].sum(axis=0)
    low = power[(frequency >= 250.) & (frequency < 4000.)].sum(axis=0)
    return times, 10 * np.log10(np.maximum(high, 1e-12)), 10 * np.log10(np.maximum(low, 1e-12))


def measure(pcm, onset, end, clock, high, low):
    # Look on both sides of the aligned start to allow for the CTC frame resolution.
    lo = max(round((onset - .030) * SAMPLE_RATE), 2)
    hi = min(round(min(onset + .075, end) * SAMPLE_RATE), len(pcm) - 2)
    if hi <= lo:
        return None
    difference = np.abs(pcm[lo:hi] - pcm[lo - 1:hi - 1])
    pick = lo + int(difference.argmax())
    sharp = step_check(pcm, [pick])
    near = (clock >= onset - .030) & (clock < min(onset + .075, end))
    if not near.any():
        return None
    peak = np.flatnonzero(near)[high[near].argmax()]
    local = (abs(clock - clock[peak]) > .012) & (abs(clock - clock[peak]) < .045)
    if not local.any():
        return None
    floor = high[peak] - 6.
    left = right = peak
    while left > 0 and high[left - 1] >= floor:
        left -= 1
    while right + 1 < len(high) and high[right + 1] >= floor:
        right += 1
    return {"onset_s": onset, "peak_step_s": pick / SAMPLE_RATE,
            "pcm_step": float(difference.max()), "step_to_local_p99": sharp[0]["ratio_to_local_p99"] if sharp else None,
            "high_band_peak_s": float(clock[peak]), "high_band_peak_db": float(high[peak]),
            "high_band_delta_db": float(high[peak] - np.median(high[local])),
            "high_to_low_at_peak_db": float(high[peak] - low[peak]),
            "high_band_burst_ms": round(2. * (right - left + 1), 3)}


def plot(rows, clips, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, sides = plt.subplots(len(rows), 2, figsize=(12, 2.0 * len(rows)), squeeze=False, layout="constrained")
    for row, pcm, (waveform, spectrum) in zip(rows, clips, sides, strict=True):
        dem = row["example"]
        if dem is None:
            continue
        center = dem["onset_s"]
        left = max(0, round((center - .09) * SAMPLE_RATE))
        right = min(len(pcm), round((center + .17) * SAMPLE_RATE))
        time = np.arange(left, right) / SAMPLE_RATE - center
        window = pcm[left:right]
        waveform.plot(time * 1000, window, linewidth=.7, color="#2a4775")
        waveform.axvline((dem["peak_step_s"] - center) * 1000, color="#a34928", linewidth=.8)
        waveform.set_title(f"{row['style']} · {dem['word']!r}", loc="left", fontsize=10)
        waveform.set_ylabel("PCM amplitude")
        f, t, s = signal.stft(window, fs=SAMPLE_RATE, nperseg=192, noverlap=144, nfft=256,
                               boundary=None, padded=False)
        peak = dem["high_band_peak_s"]
        spectrum.pcolormesh((t + left / SAMPLE_RATE - center) * 1000, f / 1000.,
                            20 * np.log10(np.maximum(abs(s), 1e-7)), shading="auto", cmap="magma", vmin=-85, vmax=-25)
        spectrum.axvline((peak - center) * 1000, color="#52c8ea", linewidth=.8)
        spectrum.set_ylim(0, 10)
        spectrum.set_ylabel("Frequency (kHz)")
        for axis in (waveform, spectrum):
            axis.axvline(0, color="#888888", linewidth=.8, linestyle="--")
            axis.set_xlim(time[0] * 1000, time[-1] * 1000)
    for axis in sides[-1]:
        axis.set_xlabel("Time relative to aligned word onset (ms)")
    fig.suptitle("Phosphor word starts · exact audition PCM", fontweight="bold")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(args):
    playlist = read_pinned(args.playlist, args.playlist_sha256)["tracks"]
    plan = read_pinned(args.root / "whisper-input.json", args.catalog_sha256)["cases"]
    ctc = read_pinned(args.root / "ctc/summary.json", args.ctc_sha256)
    whisper = read_pinned(args.root / "whisper.json", args.whisper_sha256)
    if (ctc["input_sha256"] != digest(args.root / "ctc-input.json")
            or whisper["catalog_sha256"] != args.catalog_sha256 or ctc["device"] != "cpu" or whisper["device"] != "cpu"):
        raise ValueError("Use both independent CPU clocks on the exact audition")
    results, clips = [], []
    a, b = {row["parent"]: row for row in ctc["rows"]}, {row["id"]: row for row in whisper["rows"]}
    for selection, clip in zip(playlist, plan, strict=True):
        if selection["sha256"] != clip["waveform_sha256"] or selection["sha256"] != b[clip["id"]]["input_sha256"]:
            raise ValueError("Audition and aligned waveforms differ")
        pcm = pcm16(args.root / clip["file"], clip["waveform_sha256"])
        clock, high, low = local_band_power(pcm)
        reference = words(clip["text"])
        anchors = supported_words(clip["text"], a[clip["id"]], b[clip["id"]])
        rows = []
        for index, item in anchors.items():
            word = reference[index]
            start = item["ctc"]["start_s"]
            metrics = measure(pcm, start, item["ctc"]["end_s"], clock, high, low)
            if metrics is not None:
                rows.append({"word": word, "index": index, **metrics})
        sample = max(rows, key=lambda row: (row["step_to_local_p99"] or 0.) * row["pcm_step"], default=None)
        results.append({"id": clip["id"], "style": selection["style"], "words": len(reference), "windows": rows,
                        "example": sample, "source_sha256": clip["waveform_sha256"]})
        clips.append(pcm)
    write_json(args.root / "onset-analysis.json", {"scope": "Native PCM before the speaker. Aligned windows mark word starts approximately. Sharp or bright acoustic events require interpretation.",
                                                  "playlist_sha256": args.playlist_sha256, "ctc_sha256": args.ctc_sha256,
                                                  "whisper_sha256": args.whisper_sha256, "rows": results})
    plot(results, clips, args.root / "onset-waveforms-and-spectra.png")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("root", "playlist"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("playlist", "catalog", "ctc", "whisper"):
        cli.add_argument(f"--{name}-sha256", required=True)
    run(cli.parse_args())
