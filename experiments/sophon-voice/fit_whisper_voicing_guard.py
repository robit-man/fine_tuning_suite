"""Calibrate a causal mel-only voicing guard on native stock training audio."""

from argparse import ArgumentParser
from pathlib import Path

import librosa
import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from fit_native_whisper_spectrum import frame_context
from probe_native_whisper_excitation import RATE, read_audio
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from whisper_guard_features import BAND_TEXTURE, MEL_SHAPE, band_texture

from training_suite.training.sophon_voice.data import transcript_digest

MEL_HOP = 480
ANALYSIS_WINDOW = 1536
MIN_VOICED_RECALL = 0.95


def stock_labels(signal, mel_frames):
    hop = MEL_HOP // 2
    pitch, voiced, _ = librosa.pyin(
        signal, sr=RATE, fmin=65, fmax=475, frame_length=ANALYSIS_WINDOW, hop_length=hop
    )
    rms = librosa.feature.rms(y=signal, frame_length=ANALYSIS_WINDOW, hop_length=hop)[0]
    active = rms > max(float(np.quantile(rms, 0.9)) * 0.1, 1e-5)
    # A 20 ms native frame is labeled by the center of its original PCM interval.
    eligible = active[1::2]
    labels = (voiced & np.isfinite(pitch))[1::2]
    if len(labels) != mel_frames or not eligible.any():
        raise ValueError("Stock PCM and its native mel do not share a measurable frame clock")
    return labels, eligible


def voicing_counts(labels, retained):
    return {
        "voiced_frames": int(np.count_nonzero(labels)),
        "voiced_retained": int(np.count_nonzero(labels & retained)),
        "unvoiced_frames": int(np.count_nonzero(~labels)),
        "unvoiced_protected": int(np.count_nonzero(~labels & ~retained)),
    }


def fit_voicing_logits(features, labels, groups, voices=None):
    script_weight = 1 / np.bincount(groups)[groups]
    if voices is not None:
        cells = np.unique(np.column_stack((groups, voices)), axis=0, return_inverse=True)[1]
        script_weight = 1 / np.bincount(cells)[cells]

    def train(rows):
        weights = script_weight[rows]
        scaler = StandardScaler().fit(features[rows], sample_weight=weights)
        model = LogisticRegression(C=0.5, max_iter=300)
        model.fit(scaler.transform(features[rows]), labels[rows], sample_weight=weights / weights.mean())
        coefficients = model.coef_[0] / scaler.scale_
        intercept = model.intercept_[0] - scaler.mean_ @ coefficients
        return coefficients, float(intercept)

    scores = np.empty(len(labels), dtype=np.float64)
    for learn, test in GroupKFold(n_splits=4).split(features, labels, groups=groups):
        weights, bias = train(learn)
        scores[test] = np.einsum("fi,i->f", features[test], weights, dtype=np.float64) + bias
    weights, bias = train(np.arange(len(labels)))
    return scores, weights, bias


def fit_view(features, labels, groups, voices=None):
    scores, weights, bias = fit_voicing_logits(features, labels, groups, voices)
    masks = [np.ones(len(labels), dtype=bool)] if voices is None else [voices == voice for voice in np.unique(voices)]
    thresholds = []
    for mask in masks:
        positive = np.sort(scores[mask & labels])
        if not len(positive):
            raise ValueError("Each conditioning voice needs voiced calibration frames")
        required = int(np.ceil(MIN_VOICED_RECALL * len(positive)))
        thresholds.append(float(positive[-required]))
    threshold = min(thresholds)
    retained = scores >= threshold

    report = voicing_counts(labels, retained)
    if voices is not None:
        report["conditioning_voices"] = {
            str(voice): voicing_counts(labels[mask], retained[mask]) for voice, mask in zip(np.unique(voices), masks, strict=True)
        }
    return report, {"coef": weights.tolist(), "intercept": bias, "threshold": threshold}


def conditioning_voice_audit(features, labels, groups, voices):
    """Measure transfer to each omitted conditioning voice on the matched fitting scripts."""
    result = {}
    for name in np.unique(voices):
        test = voices == name
        _, gate = fit_view(features[~test], labels[~test], groups[~test], voices[~test])
        score = np.einsum("fi,i->f", features[test], gate["coef"], dtype=np.float64) + gate["intercept"]
        result[str(name)] = voicing_counts(labels[test], score >= gate["threshold"])
    return result


def native_inputs(stock_file, stock_pin, mel_file, mel_pin):
    mels = read_pinned(mel_file, mel_pin)
    stock = read_pinned(stock_file, stock_pin)
    if (
        mels["stock_sha256"] != stock_pin
        or mels["sample_rate_hz"] != RATE
        or mels["mel_hop_samples"] != MEL_HOP
        or stock["completed"] != stock["replay_exact"]
    ):
        raise ValueError("Voicing calibration requires the exact native training replay and sample clock")
    spectral, energy, labels, groups = [], [], [], []
    for group, (take, mel) in enumerate(zip(stock["rows"], mels["rows"], strict=True)):
        path = mel_file.parent / mel["file"]
        if (
            mel["id"] != take["id"]
            or mel["waveform_sha256"] != take["waveform_sha256"]
            or digest(path) != mel["sha256"]
        ):
            raise ValueError(f"Stock audio and its mel diverged for {take['id']}")
        matrix = np.load(path, allow_pickle=False).T
        signal = read_audio(stock_file.parent / f"{take['id']}.wav", take["waveform_sha256"])
        if matrix.shape != (len(signal) // MEL_HOP, 80) or len(signal) % MEL_HOP:
            raise ValueError(f"Stock audio and mel lengths disagree for {take['id']}")
        marked, active = stock_labels(signal, len(matrix))
        spectral.append(frame_context(matrix)[active])
        energy.append(matrix.mean(axis=1, keepdims=True)[active])
        labels.append(marked[active])
        groups.append(np.full(int(active.sum()), group))
        print(f"{group + 1}/{len(mels['rows'])} native stock labels", flush=True)
    return tuple(np.concatenate(values) for values in (spectral, energy, labels, groups))


def fit(args):
    banks = [(args.base_voice, args.stock, args.stock_sha256, args.mels, args.mels_sha256)]
    banks.extend((voice, Path(stock), stock_pin, Path(mels), mel_pin)
                 for voice, stock, stock_pin, mels, mel_pin in args.voice_bank)
    names = [bank[0] for bank in banks]
    if len(set(names)) != len(names):
        raise ValueError("Use a distinct conditioning voice for each calibration bank")
    if args.audit_voice_transfer and len(names) < 3:
        raise ValueError("The held-conditioning audit requires at least two training voices per omission")
    inputs, sequences, voice_pins = [], [], []
    for name, stock_file, stock_pin, mel_file, mel_pin in banks:
        stock = read_pinned(stock_file, stock_pin)
        if len(banks) > 1:
            sequence = [(take["id"], take["language"], take["tagged_text"]) for take in stock["rows"]]
            if len({(language, transcript_digest(text)) for _, language, text in sequence}) != len(sequence):
                raise ValueError("The voice-balanced calibration requires unique fitting transcripts")
            sequences.append(sequence)
            source_file = stock_file.with_name("source.json")
            voice_pins.append(read_pinned(source_file, digest(source_file))["voice_sha256"])
            if sequence != sequences[0] or len(set(voice_pins)) != len(voice_pins):
                raise ValueError("Match transcripts across distinct native conditioning voices")
            print(f"Calibrating on {name}", flush=True)
        inputs.append(native_inputs(stock_file, stock_pin, mel_file, mel_pin))
    spectral, energy, truth, split = (np.concatenate(values) for values in zip(*inputs, strict=True))
    if args.feature == BAND_TEXTURE:
        spectral = band_texture(spectral)
    voices = np.repeat(names, [len(data[2]) for data in inputs]) if args.voice_bank else None
    energy_counts, _ = fit_view(energy, truth, split, voices)
    spectral_counts, gate = fit_view(spectral, truth, split, voices)
    coverage = {}
    if voices is not None:
        coverage["conditioning_voices"] = {
            voice: {"voice_sha256": pin, "stock_sha256": stock_pin, "mels_sha256": mel_pin}
            for (voice, _, stock_pin, _, mel_pin), pin in zip(banks, voice_pins, strict=True)
        }
    if args.audit_voice_transfer:
        coverage["held_conditioning_audit"] = {
            "scope": "One conditioning voice omitted from fitting and threshold calibration. Matched training scripts.",
            "score": conditioning_voice_audit(spectral, truth, split, voices),
        }
    write_json(
        args.out,
        {
            "feature": args.feature,
            "scope": ("Out-of-fold pYIN calibration on matched training scripts" if voices is not None
                      else "Out-of-fold pYIN diagnostics on training scripts; not a rendered audio measurement"),
            "stock_sha256": args.stock_sha256,
            "mels_sha256": args.mels_sha256,
            "scripts": int(np.unique(split).size),
            "minimum_voiced_recall": MIN_VOICED_RECALL,
            "energy": energy_counts,
            "spectral": spectral_counts,
            "gate": gate,
            **coverage,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("stock", "mels", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("stock", "mels"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--base-voice", default="default")
    cli.add_argument("--feature", choices=(MEL_SHAPE, BAND_TEXTURE), default=MEL_SHAPE)
    cli.add_argument("--voice-bank", nargs=5, action="append", default=[],
                     metavar=("VOICE", "STOCK", "STOCK_SHA256", "MELS", "MELS_SHA256"))
    cli.add_argument("--audit-voice-transfer", action="store_true")
    fit(cli.parse_args())
