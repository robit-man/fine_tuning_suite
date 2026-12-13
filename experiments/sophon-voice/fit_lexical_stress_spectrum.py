"""Fit and validate an acoustic lexical-stress readout on frozen human recordings."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import wave

import numpy as np
from safetensors.numpy import load_file
from scipy.signal import correlate
from sklearn.linear_model import LogisticRegression

from audit_opening_breath import digest, read_pinned, write_json
from audit_pronunciation_phones import score_sequence


CLOCKS = ("ctc", "whisper")
VOWELS = ("AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW")
ACOUSTICS = ("relative_level_db", "relative_aligned_duration", "relative_spectral_balance_db", "relative_periodicity")
MODELS = {"level_duration": slice(0, 2), "acoustic": slice(0, 4), "vowel_only": slice(4, None),
          "vowel_adjusted": slice(None)}


def local_spectrum(pcm, rate, interval):
    start, stop = (round(t * rate) for t in interval)
    signal = pcm[start:stop]
    if len(signal) < .025 * rate:
        return None
    signal = signal - signal.mean()
    if np.max(np.abs(signal)) < 1.:
        return None
    frame = signal * np.hanning(len(signal))
    frequencies = np.fft.rfftfreq(len(frame), 1 / rate)
    spectrum = np.abs(np.fft.rfft(frame)) ** 2
    low = spectrum[(frequencies >= 300) & (frequencies < 1500)].sum()
    high = spectrum[(frequencies >= 1500) & (frequencies < 5000)].sum()
    balance = float(10 * np.log10((high + 1.) / (low + 1.)))
    lag_low, lag_high = rate // 450, min(rate // 75, len(frame) // 3)
    autocorrelation = correlate(frame, frame, method="fft")[len(frame) - 1:]
    periodicity = float(autocorrelation[lag_low:lag_high + 1].max() / autocorrelation[0])
    return np.array([balance, periodicity])


def collect_source(fold, source):
    plate, observations, metadata = (read_pinned(Path(source[key]["path"]), source[key]["sha256"])
                                     for key in ("registration", "observations", "lattices"))
    if metadata["registration_sha256"] != source["registration"]["sha256"]:
        raise ValueError("Phone lattices must belong to the registered human collection")
    audio = {row["case"]: row for row in plate["cases"]}
    phone = {row["case"]: row for row in metadata["rows"]}
    if not audio.keys() == phone.keys() == {row["case"] for row in observations["rows"]}:
        raise ValueError("Both word clocks and the phone model must cover every registered case")
    features = []
    for row in observations["rows"]:
        key = row["case"]
        expected = audio[key]
        if any(row[field] != expected[field] for field in ("speaker", "focus", "text", "primary", "split", "sha256", "vowels", "phones")):
            raise ValueError(f"Observation changed the registered stress input: {key}")
        if row["split"] != fold:
            continue
        path = Path(expected["file"])
        lattice_path = Path(source["lattices"]["path"]).parent / f"{key}.safetensors"
        if not digest(path) == expected["sha256"] == phone[key]["waveform_sha256"]:
            raise ValueError(f"Original human audio changed: {key}")
        if digest(lattice_path) != phone[key]["posterior_sha256"]:
            raise ValueError(f"Phone probabilities changed: {key}")
        with wave.open(str(path), "rb") as wav:
            rate = wav.getframerate()
            if (rate, wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) != (24000, 1, 2, expected["samples"]):
                raise ValueError(f"Expected original 24 kHz mono PCM16: {key}")
            pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float64)
        features.append((row, measure(row, pcm, rate, load_file(lattice_path)["posterior"], metadata)))
    return features


def measure(row, pcm, sample_rate, posterior, meta):
    clocks = [row["clocks"][key] for key in CLOCKS]
    if any(clock.get("centers_s") is None or clock.get("level_db") is None for clock in clocks):
        return None
    if np.max(np.abs(np.subtract(*(clock["centers_s"] for clock in clocks)))) > .12:
        return None
    phonemes = row["phones"]
    vowels = [phonemes[i] for i in row["vowels"]]
    contrast = np.eye(len(VOWELS))[list(map(VOWELS.index, vowels))]
    vocabulary = {int(index): value for index, value in meta["vocabulary"].items()}
    time = (np.arange(len(posterior)) * meta["stride"] + (meta["field"] - 1) / 2) / meta["rate"]
    measured = []
    for clock in clocks:
        start, stop = clock["word_s"]
        sequence = score_sequence(posterior[(time >= start) & (time < stop)], vocabulary, meta["blank"], phonemes)
        if sequence is None or sequence["median_phone_peak"] < .25:
            return None
        spans = np.array([sequence["phone_frames"][index] for index in row["vowels"]])
        duration = spans[:, 1] - spans[:, 0] + 1
        spectra = [local_spectrum(pcm, sample_rate, interval) for interval in clock["windows_s"]]
        if any(value is None for value in spectra):
            return None
        measured.append(np.r_[clock["level_db"], np.log(duration[0] / duration[1]),
                              spectra[0] - spectra[1], contrast[0] - contrast[1]])
    return np.stack(measured)


def vote(scores):
    if None in scores or not np.all(np.isfinite(scores)):
        return None
    if all(score > 1e-7 for score in scores):
        return 0
    if all(score < -1e-7 for score in scores):
        return 1
    return None


def fit_models(training):
    design = np.stack([features.mean(axis=0) for row, features in training if features is not None])
    labels = np.array([int(row["primary"] == 0) for row, features in training if features is not None])
    if len(labels) < 20 or len(set(labels)) != 2:
        raise ValueError("Insufficient disjoint calibration evidence")
    # Use symmetric training pairs so swapping vowel order reverses the decision.
    designs = np.concatenate([design, -design])
    paired_labels = np.r_[labels, 1 - labels]
    scales = np.r_[np.maximum(np.median(np.abs(design[:, :4]), axis=0), .1), np.full(len(VOWELS), 2.)]
    models = {}
    for name, columns in MODELS.items():
        estimator = LogisticRegression(C=.25, fit_intercept=False)
        estimator.fit(designs[:, columns] / scales[columns], paired_labels)
        coefficient = np.zeros(design.shape[1])
        coefficient[columns] = estimator.coef_[0] / scales[columns]
        models[name] = coefficient
    return models, len(labels)


def decisions(held, models):
    for row, features in held:
        predictions = {"level": vote([row["clocks"][name].get("level_db") for name in CLOCKS])}
        predictions.update({name: vote(features @ coefficient) if features is not None else None
                            for name, coefficient in models.items()})
        yield {"case": row["case"], "speaker": row["speaker"], "target": row["focus"],
               "same_vowel_identity": row["phones"][row["vowels"][0]] == row["phones"][row["vowels"][1]],
               "expected": row["primary"], "predictions": predictions, "features": features.tolist()
               if features is not None else None}


def compare(rows):
    methods = ("level", *MODELS)
    summary = {name: dict(Counter("unavailable" if (prediction := row["predictions"][name]) is None
                                  else "correct" if prediction == row["expected"] else "incorrect"
                                  for row in rows)) for name in methods}
    speakers = sorted({row["speaker"] for row in rows})
    visits = np.random.default_rng(20261213).integers(0, len(speakers), size=(10000, len(speakers)))
    partitions = [[row for row in rows if row["speaker"] == speaker] for speaker in speakers]
    sizes = np.asarray(list(map(len, partitions)))
    differences = {}
    for name in MODELS:
        deltas = np.array([sum(int(row["predictions"][name] == row["expected"])
                               - int(row["predictions"]["level"] == row["expected"]) for row in group)
                           for group in partitions])
        draws = deltas[visits].sum(axis=1) / sizes[visits].sum(axis=1)
        differences[name] = {"accuracy_delta": float(deltas.sum() / len(rows)),
                             "one_sided_95_lower_bound": float(np.quantile(draws, .05))}
    return summary, differences


def run(args):
    spec = read_pinned(args.registration, args.registration_sha256)
    train = [item for source in spec["sources"] for item in collect_source("fit", source)]
    models, fitted = fit_models(train)
    args.out.mkdir(mode=0o700)
    checkpoint = args.out / "coefficients.npz"
    np.savez(checkpoint, **models)
    print("1/3 Fit and seal physical and vowel-adjusted readouts", flush=True)
    held = [item for source in spec["sources"] for item in collect_source("held", source)]
    for key in ("case", "speaker", "focus", "text"):
        if {row[key] for row, _ in train} & {row[key] for row, _ in held}:
            raise ValueError(f"Calibration and held-out {key} overlap")
    print("2/3 Verify original waveforms and score the held folds with sealed weights", flush=True)
    rows = list(decisions(held, models))
    summary, differences = compare(rows)
    primary = differences["vowel_adjusted"]
    admitted = (primary["one_sided_95_lower_bound"] > 0
                and summary["vowel_adjusted"].get("unavailable", 0) <= summary["level"].get("unavailable", 0))
    write_json(args.out / "summary.json", {"scope": spec["scope"], "registration_sha256": args.registration_sha256,
                                          "checkpoint_sha256": digest(checkpoint), "features": list(ACOUSTICS + VOWELS),
                                          "calibration": len(train), "fitted": fitted, "heldout": len(rows),
                                          "heldout_speakers": len({row["speaker"] for row in rows}),
                                          "advance_to_fresh_validation": admitted, "summary": summary,
                                          "differences_from_level": differences, "rows": rows})
    print("3/3 Seal the full held denominator and speaker-clustered comparisons", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
