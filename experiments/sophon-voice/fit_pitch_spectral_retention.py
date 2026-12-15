"""Fit a bounded spectral correction for pitch replay with an independent speaker teacher."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import os
import wave

import numpy as np
from scipy.signal import firwin
from speechbrain.inference.classifiers import EncoderClassifier
import torch
from torch.nn import functional as F
from torchaudio.functional import resample

from audit_opening_breath import digest, read_pinned, write_json


RATE = 24000
FREQUENCIES = (250, 500, 1000, 2000, 4000, 8000)
FILTER_SIZE = 129
FADE = RATE // 100
MAX_CORRECTION_DB = 1.2
EPOCHS = 2


def read(path):
    with wave.open(str(path), "rb") as reader:
        if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Spectral retention uses original mono PCM16")
        return np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2").copy()


def write(path, pcm):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        stream.writeframes(pcm.tobytes())


def filters():
    middles = list(zip(FREQUENCIES, FREQUENCIES[1:]))
    low = firwin(FILTER_SIZE, FREQUENCIES[0], fs=RATE)
    bands = [firwin(FILTER_SIZE, pair, pass_zero=False, fs=RATE) for pair in middles]
    high = firwin(FILTER_SIZE, FREQUENCIES[-1], pass_zero=False, fs=RATE)
    return torch.tensor(np.stack([low, *bands, high]), dtype=torch.float32).unsqueeze(1)


def mask(samples, intervals):
    window = torch.zeros(samples)
    for lo, hi in intervals:
        if not 0 <= lo < hi <= samples or window[lo:hi].any():
            raise ValueError("Use the registered disjoint edited sample ranges")
        positions = torch.arange(hi - lo)
        distance = torch.minimum(positions, hi - lo - 1 - positions).clamp(max=FADE)
        window[lo:hi] = .5 - .5 * torch.cos(torch.pi * distance / FADE)
    return window


def bands(pcm, kernels):
    return F.conv1d(pcm[None, None], kernels, padding=FILTER_SIZE // 2)[0]


def log_band_power(features, window):
    return torch.log((features.square() * window).sum(-1) / window.sum() + 1e-7)


def corrected(pcm, features, weights, strength):
    level_db = torch.tanh(weights) * MAX_CORRECTION_DB * (strength / 1.5)
    gain = torch.expm1(level_db * (np.log(10.) / 20.))
    return pcm + gain @ features


def similarity(teacher, source, anchor):
    encoded = teacher.encode_batch(resample(source[None], RATE, 16000)).flatten(1)[0]
    return F.cosine_similarity(encoded, anchor, dim=0)


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("The paired speaker-supervised fit requires explicit CPU scope")
    torch.set_num_threads(2)
    torch.manual_seed(20261215)
    registered = read_pinned(args.root / "search.json", args.search_sha256)
    rendered = read_pinned(args.root / "render.json", registered["waveform_replay_sha256"])
    summaries = read_pinned(args.root / "render/summary.json", args.render_sha256)
    catalog = {row["id"]: row for row in summaries["rows"]}
    replays = {row["id"]: row for row in rendered["rows"]}
    assets = read_pinned(args.teacher_manifest, args.teacher_manifest_sha256)
    if any(digest(args.teacher / file) != checksum for file, checksum in assets["files"].items()):
        raise ValueError("The independent training teacher differs from the registered files")
    args.out.mkdir(mode=0o700)
    (args.out / "audio").mkdir(mode=0o700)
    teacher = EncoderClassifier.from_hparams(source=str(args.teacher), savedir=str(args.out / "teacher"),
                                            overrides={"pretrained_path": str(args.teacher)}, run_opts={"device": "cpu"})
    teacher.eval().requires_grad_(False)
    kernels = filters()
    cases = registered["cases"]
    prepared = {}

    def pair(case, grade):
        guard = case["arms"]["guarded"][grade]
        candidate = case["arms"]["fixed-frame"][grade]
        edited = replays[candidate]
        anchor_wave, candidate_wave = (args.root / "render" / f"{item}.wav" for item in (guard, candidate))
        if (edited["source"] != guard or edited["grade"] != int(grade) or edited["sha256"] != digest(candidate_wave)
                or edited["sha256"] != catalog[candidate]["waveform_sha256"]
                or digest(anchor_wave) != catalog[guard]["waveform_sha256"] or not catalog[candidate]["pcm_repeat_exact"]):
            raise ValueError("The guarded pitch source changed after evaluation")
        original, change = map(read, (anchor_wave, candidate_wave))
        if len(original) != len(change) or len(change) != edited["samples"]:
            raise ValueError("Paired waveforms must share the same sample clock")
        window = mask(len(change), edited["edit_intervals"])
        baseline = torch.from_numpy(original).float() / 32768.
        control = torch.from_numpy(change).float() / 32768.
        features = bands(control, kernels) * window[None]
        with torch.no_grad():
            anchor = teacher.encode_batch(resample(baseline[None], RATE, 16000)).flatten(1)[0]
            measured = float(similarity(teacher, control, anchor))
        return candidate, change, control, window, features, anchor, measured, baseline

    for case in cases:
        prepared[case["id"]] = pair(case, "100")
    folds = {}
    for actor in sorted({case["actor"] for case in cases}):
        held = [case for case in cases if case["actor"] == actor]
        scripts = {case["script_sha256"] for case in held}
        training = [case for case in cases if case["actor"] != actor and case["script_sha256"] not in scripts]
        weights = torch.zeros(kernels.shape[0], requires_grad=True)
        optimizer = torch.optim.Adam([weights], lr=.035)
        steps = 0
        for _ in range(EPOCHS):
            for case in training:
                _, _, control, window, features, anchor, _, baseline = prepared[case["id"]]
                if not window.any():
                    continue
                candidate = corrected(control, features, weights, 1.)
                identity = similarity(teacher, candidate, anchor)
                spectral = F.smooth_l1_loss(log_band_power(bands(candidate, kernels), window),
                                            log_band_power(bands(baseline, kernels), window))
                loss = 1. - identity + .25 * spectral
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite speaker or spectral loss")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                steps += 1
        if not steps:
            raise ValueError("A fold has no eligible recording outside the held readers and scripts")
        rows = []
        with torch.no_grad():
            for case in held:
                for strength in registered["strengths"]:
                    grade = str(strength)
                    parts = prepared[case["id"]] if grade == "100" else pair(case, grade)
                    ident, original, control, window, features, anchor, measured, _ = parts
                    result = corrected(control, features, weights, strength / 100.)
                    samples = (result * 32768.).round()
                    pcm = samples.clamp(-32768, 32767).numpy().astype("<i2")
                    if not np.array_equal(pcm[window.numpy() == 0], original[window.numpy() == 0]):
                        raise RuntimeError("The correction touched protected sample positions")
                    filename = args.out / "audio" / f"{ident}.wav"
                    write(filename, pcm)
                    identity = float(similarity(teacher, torch.from_numpy(pcm).float() / 32768., anchor))
                    rows.append({"case": case["id"], "id": ident, "grade": strength, "file": str(filename.relative_to(args.out)),
                                 "sha256": digest(filename), "samples": len(pcm), "source_identity": measured,
                                 "corrected_identity": identity, "clipped": int(((samples < -32768) | (samples > 32767)).sum())})
        improvement = median(row["corrected_identity"] - row["source_identity"] for row in rows)
        folds[actor] = {"training_cases": len(training), "held_cases": len(held), "updates": steps,
                        "coefficients": weights.detach().tolist(), "median_teacher_identity_delta": improvement, "rows": rows}
        print(f"Speaker retention {len(folds)}/{len({case['actor'] for case in cases})} reader {actor}: {improvement:+.5f}", flush=True)
    write_json(args.out / "fit.json", {"scope": "Spectral correction of original Talker pitch replays",
                                      "search_sha256": args.search_sha256, "render_sha256": args.render_sha256,
                                      "teacher_manifest_sha256": args.teacher_manifest_sha256, "folds": folds})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "out", "teacher", "teacher-manifest"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("search", "render", "teacher-manifest"):
        parser.add_argument(f"--{name}-sha256", required=True)
    run(parser.parse_args())
