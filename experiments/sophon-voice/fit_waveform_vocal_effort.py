"""Calibrate a differentiable waveform loss for gain-independent vocal effort."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from io import BytesIO
import math
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.signal import resample_poly
import soundfile
import torch
from torch.nn.functional import pad

from audit_opening_breath import digest, read_pinned, write_json
from fit_calibrated_vocal_effort import fit, matrices, metrics


RATE = 24_000
HOP = 240
WINDOW = 960
BAND_EDGES = (0, 200, 400, 800, 1600, 3200, 6400, 9000)
FEATURES = ("active_seconds", "periodicity", "pitch_mean", "pitch_spread",
            "spectral_centroid", "spectral_spread", "relative_level_spread",
            *(f"relative_power_{left}_{right}" for left, right in zip(BAND_EDGES, BAND_EDGES[1:])))
MIN_HELD_ORDER = .85
MAX_HELD_MAE_DB = 4.8


def features(wave):
    """Use relative spectral and temporal measurements on mono 24 kHz PCM."""
    if wave.ndim != 1 or wave.numel() < WINDOW:
        raise ValueError("Vocal effort requires at least one window of mono speech")
    frames = pad(wave, (WINDOW // 2, WINDOW // 2)).unfold(0, WINDOW, HOP)
    power = frames.square().mean(-1)
    relative_db = 10 * (power / power.mean().clamp_min(1e-16)).clamp_min(1e-10).log10()
    activity = ((relative_db + 17) / 2).sigmoid()
    weights = activity / activity.sum().clamp_min(1e-12)
    tapered = (frames - frames.mean(-1, keepdim=True)) * torch.hann_window(
        WINDOW, dtype=wave.dtype, device=wave.device
    )
    spectrum = torch.fft.rfft(tapered, n=2048).abs().square()
    relative = spectrum / spectrum.sum(-1, keepdim=True).clamp_min(1e-16)
    hz = torch.arange(relative.shape[-1], dtype=wave.dtype, device=wave.device) * (RATE / 2048)
    center = relative @ hz
    spread = (relative * (hz - center[:, None]).square()).sum(-1).clamp_min(1e-12).sqrt()
    bands = [relative[:, (hz >= left) & (hz < right)].sum(-1) for left, right in zip(BAND_EDGES, BAND_EDGES[1:])]

    # Average local correlation peaks. A smooth peak weight supports gradients
    # on either side of a pitch change, while inverse-lag weighting favors the fundamental over its multiples.
    autocorrelation = torch.fft.irfft(relative, n=2048)[:, :371]
    corr = autocorrelation[:, 49:370]
    local_peak = corr - torch.maximum(autocorrelation[:, 48:369], autocorrelation[:, 50:371])
    lags = torch.arange(49, 370, dtype=wave.dtype, device=wave.device)
    pitch_log2 = (RATE / lags).log2()
    candidates = (corr * 20 + local_peak * 180 - lags.log() * 2).softmax(-1)
    periodicity = (candidates * corr).sum(-1)
    voiced = activity * ((periodicity - .35) * 16).sigmoid()
    voiced_weights = voiced / voiced.sum().clamp_min(1e-12)
    pitch_mean = voiced_weights @ (candidates @ pitch_log2)
    pitch_spread = (voiced_weights @ (candidates @ pitch_log2.square()) - pitch_mean.square()).clamp_min(1e-9).sqrt()
    level_mean = weights @ relative_db
    level_spread = (weights @ (relative_db - level_mean).square()).clamp_min(1e-12).sqrt()
    return torch.stack((activity.sum() * (HOP / RATE), weights @ periodicity, pitch_mean, pitch_spread,
                        weights @ center, weights @ spread, level_spread, *(weights @ band for band in bands)))


def decode(raw):
    pcm, rate = soundfile.read(BytesIO(raw), dtype="float64")
    if pcm.ndim != 1 or not np.isfinite(pcm).all() or np.max(np.abs(pcm)) <= 1e-6:
        raise ValueError("Vocal effort requires finite mono speech")
    ratio = Fraction(RATE, rate)
    return torch.from_numpy(resample_poly(pcm, ratio.numerator, ratio.denominator))


def measure(item):
    key, raw = item
    wave = decode(raw)
    with torch.no_grad():
        value = features(wave).numpy()
    if not np.isfinite(value).all():
        raise ValueError(f"Nonfinite waveform effort features for {key}")
    return key, (value, 0.)


def gradient_checks(archive, held, slopes):
    coefficients = torch.tensor(slopes)
    result = []
    for _, takes in held[:12]:
        member = takes["normal"]["member"]
        wave = decode(archive.read(member)).requires_grad_()
        score = features(wave) @ coefficients
        gradient, = torch.autograd.grad(score, wave)
        norm = gradient.norm()
        if not torch.isfinite(norm) or norm <= 0:
            raise ValueError(f"No finite vocal-effort gradient for {member}")
        direction = gradient / norm
        with torch.no_grad():
            epsilon = float(wave.norm()) * 1e-5
            estimate = ((features(wave + epsilon * direction) - features(wave - epsilon * direction))
                        @ coefficients) / (2 * epsilon)
            shifts = [float(((features(wave * (10 ** (db / 20))) @ coefficients) - score).abs())
                      for db in (-6., 6.)]
        result.append({"member": member, "gradient_norm": float(norm), "finite_difference_db": float(estimate),
                       "relative_gradient_error": abs(float(estimate / norm) - 1), "max_gain_shift_db": max(shifts)})
    return result


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run waveform calibration with explicit CPU scope")
    torch.set_num_threads(1)
    cohort = read_pinned(args.cohorts, args.cohorts_sha256)
    if digest(args.archive) != cohort["archive_sha256"]:
        raise ValueError("Pinned calibrated archive changed")
    fitting, held = cohort["fitting"], cohort["held"]
    for axis in range(3):
        if {key[axis] for key, _ in fitting} & {key[axis] for key, _ in held}:
            raise ValueError("Fit and held speakers, scripts and sessions must be disjoint")
    members = sorted({take["member"] for _, takes in fitting + held for take in takes.values()})
    with ZipFile(args.archive) as archive, ProcessPoolExecutor(max_workers=args.workers) as executor:
        tasks = ((name, archive.read(name)) for name in members)
        profiles = {}
        for count, (name, profile) in enumerate(executor.map(measure, tasks, chunksize=8), 1):
            profiles[name] = profile
            if count % 20 == 0 or count == len(members):
                print(f"Measured waveform gradients source audio {count}/{len(members)}", flush=True)
        train_values, _, train_spl = matrices(fitting, profiles)
        held_values, _, held_spl = matrices(held, profiles)
        slopes = fit(train_values, train_spl)
        observed = metrics(held_values @ slopes, held_spl)
        checks = gradient_checks(archive, held, slopes)
    accepted = (
        observed["ranked_adjacent"] >= math.ceil(MIN_HELD_ORDER * observed["measured_adjacent"])
        and observed["mae_db"] <= MAX_HELD_MAE_DB
        and all(row["max_gain_shift_db"] <= 1e-5 and row["relative_gradient_error"] <= .05 for row in checks)
    )
    write_json(args.report, {
        "scope": "Waveshape objective calibrated against measured source SPL on the pinned original AVID split",
        "archive_sha256": cohort["archive_sha256"], "cohorts_sha256": args.cohorts_sha256,
        "fitting_groups": len(fitting), "held_groups": len(held), "features": FEATURES,
        "coefficients": slopes.tolist(), "held_results": observed, "gradient_checks": checks,
        "selection_rule": {"held_min_adjacent_order": MIN_HELD_ORDER, "held_max_mae_db": MAX_HELD_MAE_DB,
                           "max_gain_shift_db": 1e-5, "max_relative_gradient_error": .05},
        "accepted_for_native_gradient_preflight": accepted,
    })
    print(observed, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("archive", "cohorts", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cohorts-sha256", required=True)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())
