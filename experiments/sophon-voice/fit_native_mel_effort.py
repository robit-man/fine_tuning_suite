"""Calibrate an effort readout in the original native Talker mel coordinates."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import math
import os
from pathlib import Path
from zipfile import ZipFile

import librosa
import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_calibrated_vocal_effort import fit, matrices, metrics
from fit_waveform_vocal_effort import decode, RATE


WINDOW = 1920
HOP = 480
BANDS = 80
EDGES_HZ = (0, 200, 400, 800, 1600, 3200, 6400, 9000, RATE // 2)
FEATURES = ("spectral_centroid_hz", "spectral_spread_hz",
            *(f"relative_power_{left}_{right}" for left, right in zip(EDGES_HZ, EDGES_HZ[1:])))
MIN_HELD_ORDER = .80
MAX_HELD_MAE_DB = 6.
MAX_GAIN_SHIFT_DB = .02
MAX_GRADIENT_ERROR = .05


@lru_cache(maxsize=1)
def centers_and_bands():
    centers = torch.from_numpy(librosa.mel_frequencies(n_mels=BANDS + 2, fmin=0., fmax=RATE / 2)[1:-1])
    groups = torch.stack([(centers >= left) & (centers < right)
                          for left, right in zip(EDGES_HZ, EDGES_HZ[1:])], dim=1)
    return centers, groups


def spectral_profile(mel):
    """Measure spectral shape after removing overall gain from the native log mel."""
    if mel.ndim != 2 or mel.shape[0] != BANDS or not mel.shape[-1]:
        raise ValueError("Use a nonempty original 80-band log mel")
    centers, groups = (value.to(mel) for value in centers_and_bands())
    power = 2 * mel
    frame_energy = power.logsumexp(0)
    energy_mean = frame_energy.logsumexp(0) - math.log(mel.shape[-1])
    relative_db = (frame_energy - energy_mean) * (10 / math.log(10))
    activity = ((relative_db + 17) / 2).sigmoid()
    weights = activity / activity.sum().clamp_min(1e-12)
    distribution = power.softmax(0).T
    centroid = distribution @ centers
    spread = (distribution * (centers - centroid[:, None]).square()).sum(-1).clamp_min(1e-12).sqrt()
    return torch.cat(((weights @ centroid).reshape(1), (weights @ spread).reshape(1),
                      weights @ (distribution @ groups)))


def native_mel(wave):
    from vllm_omni.model_executor.models.cosyvoice3.utils import mel_spectrogram

    return mel_spectrogram(wave.float()[None], n_fft=WINDOW, num_mels=BANDS, sampling_rate=RATE,
                           hop_size=HOP, win_size=WINDOW, fmin=0, fmax=None, center=False)[0]


@torch.no_grad()
def extract(item):
    key, raw = item
    profile = spectral_profile(native_mel(decode(raw)).double())
    if not torch.isfinite(profile).all():
        raise ValueError(f"The native spectral profile is nonfinite: {key}")
    return key, (profile.numpy(), 0.)


def gradient_check(archive, held, slopes):
    result = []
    for _, takes in held[:12]:
        member = takes["normal"]["member"]
        wave = decode(archive.read(member))
        with torch.no_grad():
            mel = native_mel(wave).double()
            reference = spectral_profile(mel) @ slopes
            gain_error = max(float(((spectral_profile(native_mel(wave * 10 ** (db / 20)).double())
                                     @ slopes) - reference).abs()) for db in (-6., 6.))
        mel.requires_grad_()
        measurement = spectral_profile(mel) @ slopes
        gradient, = torch.autograd.grad(measurement, mel)
        norm = gradient.norm()
        if not torch.isfinite(norm) or norm <= 0:
            raise ValueError(f"No finite effort gradient for {member}")
        direction = gradient / norm
        with torch.no_grad():
            step = 1e-4
            numerical = ((spectral_profile(mel + step * direction) - spectral_profile(mel - step * direction))
                         @ slopes) / (2 * step)
        result.append({"member": member, "max_gain_shift_db": gain_error, "mel_gradient_norm": float(norm),
                       "relative_gradient_error": abs(float(numerical / norm) - 1.)})
    return result


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Calibrate source speech with explicit CPU scope")
    torch.set_num_threads(1)
    from vllm_omni.model_executor.models.cosyvoice3 import utils as frontend
    import vllm_omni.utils.audio as audio_utils

    mel_sha = digest(Path(frontend.__file__))
    filter_sha = digest(Path(audio_utils.__file__))
    if (mel_sha, filter_sha) != (args.frontend_sha256, args.filter_sha256):
        raise ValueError("The native mel frontend or filter bank changed")
    cohort = read_pinned(args.cohorts, args.cohorts_sha256)
    if digest(args.archive) != cohort["archive_sha256"]:
        raise ValueError("The calibrated full-band source archive changed")
    fitting, held = cohort["fitting"], cohort["held"]
    for axis in range(3):
        if {key[axis] for key, _ in fitting} & {key[axis] for key, _ in held}:
            raise ValueError("The calibration and held cohorts must use disjoint actors, scripts and sessions")
    names = sorted({take["member"] for _, takes in fitting + held for take in takes.values()})
    with ZipFile(args.archive) as archive, ProcessPoolExecutor(max_workers=args.workers) as executor:
        profiles = {}
        items = ((name, archive.read(name)) for name in names)
        for index, (name, profile) in enumerate(executor.map(extract, items, chunksize=8), 1):
            profiles[name] = profile
            if index % 20 == 0 or index == len(names):
                print(f"Native spectral source recordings {index}/{len(names)}", flush=True)
        train_values, _, train_spl = matrices(fitting, profiles)
        held_values, _, held_spl = matrices(held, profiles)
        slopes = fit(train_values, train_spl)
        observed = metrics(held_values @ slopes, held_spl)
        checks = gradient_check(archive, held, torch.from_numpy(slopes))
    accepted = (
        observed["ranked_adjacent"] >= math.ceil(MIN_HELD_ORDER * observed["measured_adjacent"])
        and observed["mae_db"] <= MAX_HELD_MAE_DB
        and all(row["max_gain_shift_db"] <= MAX_GAIN_SHIFT_DB
                and row["relative_gradient_error"] <= MAX_GRADIENT_ERROR for row in checks)
    )
    write_json(args.out, {
        "scope": "Auxiliary spectral-effort calibration in the original native log mel coordinates",
        "features": FEATURES, "coefficients": slopes.tolist(), "cohorts_sha256": args.cohorts_sha256,
        "archive_sha256": cohort["archive_sha256"], "frontend_sha256": mel_sha, "filter_sha256": filter_sha,
        "fitting_groups": len(fitting), "held_groups": len(held), "held_results": observed, "checks": checks,
        "selection_rule": {"min_ordered_fraction": MIN_HELD_ORDER, "max_mae_db": MAX_HELD_MAE_DB,
                           "max_gain_shift_db": MAX_GAIN_SHIFT_DB, "max_relative_gradient_error": MAX_GRADIENT_ERROR},
        "accepted_for_native_spectral_gradient_preflight": accepted,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("archive", "cohorts", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("cohorts", "frontend", "filter"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())
