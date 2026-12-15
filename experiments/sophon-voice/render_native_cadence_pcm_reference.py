"""Compare native mel retiming with time scaling of the same original PCM."""

from argparse import ArgumentParser
from pathlib import Path
import os

import numpy as np
from scipy.signal import correlate

from audit_opening_breath import digest, read_pinned, write_json
from fit_emitted_pause_boundary import read_pcm
from fit_native_cadence_mask import classify
from training_suite.training.sophon_voice.latent_targets import _wav


HOP = 480
WINDOW = 2 * HOP
SEARCH = HOP // 2
ARMS = ("50", "100", "150", "matched-uniform")


def retime_pcm(pcm, source_edges, output_edges, samples):
    """Use aligned overlap-add to preserve acoustic phase under a nonuniform time map."""
    if (pcm.ndim != 1 or pcm.dtype != np.int16 or not len(pcm) or samples < 1
            or len(source_edges) != len(output_edges) or source_edges[0] != 0 or output_edges[0] != 0
            or source_edges[-1] != len(pcm) or not np.all(np.diff(source_edges) > 0.)
            or not np.all(np.diff(output_edges) > 0.) or abs(output_edges[-1] - samples) > HOP / 2):
        raise ValueError("Cadence reference needs native mono PCM and a positive matching sample clock")
    if samples == len(pcm) and np.array_equal(source_edges, output_edges):
        return pcm
    source = np.pad(pcm.astype(np.float64), (0, WINDOW))
    result = np.zeros(samples + WINDOW)
    phase = (np.arange(HOP) + .5) / HOP
    fade = (1. - np.cos(np.pi * phase)) * .5
    result[:WINDOW] = source[:WINDOW]
    previous = 0
    output_starts = np.arange(HOP, samples, HOP)
    expected_starts = np.interp(output_starts, output_edges, source_edges).round().astype(int)
    for target, expected in zip(output_starts, expected_starts, strict=True):
        low = min(len(pcm) - 1, max(previous + 1, expected - SEARCH))
        high = min(len(pcm) - 1, max(low, expected + SEARCH))
        region = source[low:high + HOP]
        previous_samples = result[target:target + HOP]
        correlations = correlate(region, previous_samples, mode="valid", method="direct")
        powers = np.r_[0., np.cumsum(region ** 2)]
        norm = np.sqrt((powers[HOP:] - powers[:-HOP]) * (previous_samples @ previous_samples))
        similarity = np.divide(correlations, norm, out=np.zeros_like(correlations), where=norm > 0.)
        offsets = np.arange(low, high + 1)
        # A small displacement cost favors the prescribed source location when periodic matches tie.
        previous = int(offsets[np.argmax(similarity - .01 * abs(offsets - expected) / SEARCH)])
        next_samples = source[previous:previous + WINDOW]
        result[target:target + HOP] = (1. - fade) * previous_samples + fade * next_samples[:HOP]
        result[target + HOP:target + WINDOW] = next_samples[HOP:]
    return np.rint(result[:samples]).clip(-32768, 32767).astype("<i2")


def render(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("The PCM reference uses an explicit CPU scope")
    source = read_pinned(args.render, args.render_sha256)
    mask = read_pinned(args.mask, source["mask_fit_sha256"])
    timing = read_pinned(args.timing, source["timing_fit_sha256"])
    captures = read_pinned(args.anchors / "mels/summary.json", mask["mel_sha256"])
    anchors = {row["id"]: row for row in captures["rows"]}
    if not mask["passed"] or len(source["rows"]) != source["cases"] or len(mask["cases"]) != source["cases"]:
        raise ValueError("Use the complete native timing fitting replay")
    args.out.mkdir(mode=0o700)
    rows = []
    for case in source["rows"]:
        known = anchors[case["anchor"]]
        mel_path = args.anchors / "mels" / known["mel"]
        stock = case["arms"]["stock"]
        path = args.render.parent / stock["file"]
        if stock["sha256"] != known["waveform_sha256"] or digest(path) != stock["sha256"] or digest(mel_path) != known["mel_sha256"]:
            raise ValueError("The PCM reference must use the same original stock waveform and mels")
        pcm = read_pcm(path)
        weights = classify(np.load(mel_path, allow_pickle=False).astype(np.float64), mask["profile"])
        if len(weights) * HOP != len(pcm) or stock["samples"] != len(pcm):
            raise ValueError("Original PCM length differs from the Talker mel clock")
        edges = np.arange(len(weights) + 1) * HOP
        sets = {}
        for arm in ("stock", "zero", *ARMS):
            take = case["arms"][arm]
            destination = args.out / take["file"]
            if arm in ("stock", "zero"):
                if take["sha256"] != stock["sha256"] or take["samples"] != len(pcm):
                    raise ValueError("The native zero setting must be exact")
                os.link(path, destination)
            else:
                if arm == "matched-uniform":
                    output_edges = edges * (take["samples"] / len(pcm))
                else:
                    ratio = timing["styles"][case["style"]]["graded_duration_ratios"][arm]
                    output_edges = np.r_[0., np.cumsum(1. + (ratio - 1.) * weights)] * HOP
                result = retime_pcm(pcm, edges, output_edges, take["samples"])
                _wav(destination, result.tobytes())
            sets[arm] = {**take, "sha256": digest(destination)}
        rows.append({**case, "arms": sets})
        print(f"Cadence PCM reference {len(rows)}/{source['cases']} {case['id']}", flush=True)
    write_json(args.out / "summary.json", {**source, "scope": "Original native Talker PCM retimed with waveform overlap-add for diagnosis",
                                          "reference_render_sha256": args.render_sha256, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("render", "mask", "anchors", "timing", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--render-sha256", required=True)
    render(parser.parse_args())
