"""Fit and score a causal echo filter from synchronized microphone and playback-reference PCM."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import lfilter, resample_poly

from audit_opening_breath import digest, read_pinned, write_json
from score_acoustic_playback_timing import best_match

MINIMUM_REFERENCE_CORRELATION = 0.9
RIDGE_FRACTION = 0.001


def verified_pcm(root, receipt):
    path = root / receipt["file"]
    if digest(path) != receipt["sha256"]:
        raise ValueError(f"PCM changed since registration for {path}")
    return np.fromfile(path, dtype="<i2").astype(np.float64) / 32768


def load_capture(root, take, settings, taps):
    samples = verified_pcm(root, take["capture"]).reshape(-1, settings["channels"])
    digital = samples[:, settings["reference_channel"]]
    microphone = samples[:, settings["microphone_channel"]]
    source = verified_pcm(root, take["playback"])
    source = resample_poly(source, settings["sample_rate_hz"], settings["playback_rate_hz"])
    start, correlation = best_match(digital, source, 0, len(digital) - len(source), True)
    stop = start + len(source) + taps
    if correlation < MINIMUM_REFERENCE_CORRELATION or stop > len(samples):
        raise ValueError(f"Missing verified playback reference or echo tail in {take['capture']['file']}")
    return digital, microphone, slice(start, stop), {
        "capture_sha256": take["capture"]["sha256"],
        "playback_sha256": take["playback"]["sha256"],
        "playback_start_sample": start,
        "peak_digital_correlation": correlation,
    }


def fit_filter(captures, taps):
    gram = np.zeros((taps, taps))
    target = np.zeros(taps)
    for reference, microphone, selection, _ in captures:
        context = sliding_window_view(np.pad(reference, (taps - 1, 0)), taps)
        observed = np.ascontiguousarray(context[selection, ::-1])
        gram += observed.T @ observed
        target += observed.T @ microphone[selection]
    regularization = RIDGE_FRACTION * np.trace(gram) / taps
    return np.linalg.solve(gram + np.eye(taps) * regularization, target)


def adapt_echo_gain(microphone, estimate, frame_samples=512, rate=0.2):
    """Correct gain drift using the previous coherent playback blocks only."""
    if microphone.shape != estimate.shape or microphone.ndim != 1 or frame_samples <= 0 or not 0 < rate < 1:
        raise ValueError("Expected matched mono audio and a bounded, positive adaptation rate")
    corrected = np.empty_like(estimate)
    gain = 1.0
    for start in range(0, len(estimate), frame_samples):
        frame = slice(start, start + frame_samples)
        predicted = estimate[frame]
        observed = microphone[frame]
        corrected[frame] = predicted * gain
        energy = float(np.dot(predicted, predicted))
        if energy <= len(predicted) * 1e-6:
            continue
        projected_gain = float(np.dot(observed, predicted)) / energy
        mismatch = observed - predicted * projected_gain
        if 0.5 <= projected_gain <= 1.5 and np.dot(mismatch, mismatch) < 0.35 * energy:
            gain += rate * (projected_gain - gain)
    return corrected


def run(args):
    plan = read_pinned(args.registration, args.registration_sha256)
    takes = [*plan["fit"], *plan["held"]]
    if not plan["fit"] or not plan["held"] or any(
        len({take[asset]["sha256"] for take in takes}) != len(takes) for asset in ("capture", "playback")
    ):
        raise ValueError("Register distinct fitting and held audio and playback sources")
    channels = {plan[key] for key in ("reference_channel", "microphone_channel")}
    if len(channels) != 2 or any(type(channel) is not int or not 0 <= channel < plan["channels"] for channel in channels):
        raise ValueError("Register two distinct channels in the interleaved capture")
    rate = plan["sample_rate_hz"]
    taps = round(rate * plan["filter_ms"] / 1000)
    if not 1 <= taps <= round(rate * 0.064):
        raise ValueError("Register a causal filter between one sample and 64 ms")

    root = args.registration.parent
    fitted = [load_capture(root, row, plan, taps) for row in plan["fit"]]
    coefficients = fit_filter(fitted, taps)
    held = []
    for row in plan["held"]:
        reference, microphone, selection, evidence = load_capture(root, row, plan, taps)
        estimated = lfilter(coefficients, [1.0], reference)[selection]
        observed = microphone[selection]
        residual = observed - estimated
        input_energy = float(np.dot(observed, observed))
        residual_energy = float(np.dot(residual, residual))
        evidence.update(input_energy=input_energy, residual_energy=residual_energy, echo_reduction_db=None)
        if input_energy > 0 and residual_energy > 0:
            evidence["echo_reduction_db"] = float(10 * np.log10(input_energy / residual_energy))
        held.append(evidence)

    args.out.mkdir(mode=0o700)
    weights = args.out / "echo-filter.npy"
    np.save(weights, coefficients, allow_pickle=False)
    write_json(args.out / "summary.json", {
        "scope": "Playback-only hardware calibration with the registered reference on the acquisition clock",
        "registration_sha256": args.registration_sha256,
        "weights_sha256": digest(weights),
        "sample_rate_hz": rate,
        "causal_taps": taps,
        "fit": [row[-1] for row in fitted],
        "held": held,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
