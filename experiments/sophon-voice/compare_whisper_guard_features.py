"""Measure speaker transfer of causal voicing features using fitting recordings only."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from audit_opening_breath import digest, read_pinned, write_json
from fit_whisper_voicing_guard import conditioning_voice_audit, fit_view, native_inputs
from whisper_guard_features import BAND_TEXTURE, band_texture
from training_suite.training.sophon_voice.data import transcript_digest


def local_mel_contrast(context):
    pair = context.reshape(len(context), 2, 80)
    residual = pair - gaussian_filter1d(pair, sigma=3, axis=-1, mode="nearest")
    return residual.reshape(len(context), 160)


def profile(counts):
    return {
        "voiced_recall": counts["voiced_retained"] / counts["voiced_frames"],
        "unvoiced_protection": counts["unvoiced_protected"] / counts["unvoiced_frames"],
    }


def measure(name, features, labels, groups, voices):
    print(f"Start fitting-script and held-voice measurements for {name}", flush=True)
    within, _ = fit_view(features, labels, groups, voices)
    omitted = conditioning_voice_audit(features, labels, groups, voices)
    rates = {voice: profile(counts) for voice, counts in omitted.items()}
    print(f"Completed {name}", flush=True)
    return {
        "fitting_voice_script_folds": within,
        "omitted_voices": omitted,
        "omitted_voice_rates": rates,
        "worst_voice_recall": min(item["voiced_recall"] for item in rates.values()),
        "worst_voice_protection": min(item["unvoiced_protection"] for item in rates.values()),
    }


def compare(args):
    registry = read_pinned(args.registration, args.registration_sha256)
    banks = registry["conditioning_banks"]
    names = [bank["name"] for bank in banks]
    if len(names) < 3 or len(names) != len(set(names)):
        raise ValueError("Use at least three distinct fitting conditioning banks")

    data, transcripts, observed_voices = [], None, set()
    for bank in banks:
        stock, mels = (Path(bank[key]["path"]) for key in ("stock", "mels"))
        stock_pin, mel_pin = (bank[key]["sha256"] for key in ("stock", "mels"))
        source = read_pinned(stock.with_name("source.json"), bank["stock_source_sha256"])
        voice = source["voice_sha256"]
        if voice != bank["voice_sha256"] or voice in observed_voices or voice in registry["reserved_voices"]:
            raise ValueError("Only distinct registered fitting voices may enter this comparison")
        observed_voices.add(voice)
        takes = read_pinned(stock, stock_pin)["rows"]
        sequence = [(row["id"], row["language"], transcript_digest(row["tagged_text"])) for row in takes]
        if (len(sequence) != registry["scripts"] or len({row[2] for row in sequence}) != len(sequence)
                or any(row[2] in registry["excluded_script_sha256"] for row in sequence)):
            raise ValueError("Fitting transcripts must be unique and disjoint from the opened controls")
        if transcripts is not None and transcripts != sequence:
            raise ValueError("All fitting voices must use the same ordered transcript inventory")
        transcripts = sequence
        print(f"Load native PCM and mels for {bank['name']}", flush=True)
        data.append(native_inputs(stock, stock_pin, mels, mel_pin))
    features, _, labels, groups = (np.concatenate(items) for items in zip(*data, strict=True))
    voices = np.repeat(names, [len(bank[2]) for bank in data])
    methods = {"original-mel-shape": features, "local-mel-contrast": local_mel_contrast(features),
               BAND_TEXTURE: band_texture(features)}
    results = {name: measure(name, values, labels, groups, voices) for name, values in methods.items()}
    write_json(args.out, {
        "scope": "Training-record experiments. Each omitted voice is absent from both fitting and threshold calibration.",
        "registration_sha256": args.registration_sha256, "script_count": registry["scripts"],
        "fitting_voice_count": len(names), "analysis_frames": len(labels),
        "training_implementation_sha256": digest(Path(__file__)), "results": results,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--registration", type=Path, required=True)
    cli.add_argument("--registration-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    compare(cli.parse_args())
