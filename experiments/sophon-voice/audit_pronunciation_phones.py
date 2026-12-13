"""Compare intended phones on archived original Talker pronunciation pairs."""

import argparse
import json
import os
import re
from math import gcd
from pathlib import Path

import numpy as np
import soundfile
from safetensors.numpy import load_file, save_file
from scipy.signal import resample_poly

from align_native_pause_phones import ALIASES, best_phone_path
from audit_opening_breath import digest, read_pinned, words, write_json


def phone_log_marginal(blank_signal, signals, phones):
    """Sum the CTC paths for the declared phone sequence."""
    states = 2 * len(phones) + 1
    emission = np.repeat(blank_signal[:, None], states, axis=1)
    emission[:, 1::2] = signals
    allowed = np.zeros(states, dtype=bool)
    allowed[3::2] = np.asarray(phones[1:]) != np.asarray(phones[:-1])
    previous = np.full(states, -np.inf, dtype=np.float64)
    previous[0] = 0.
    for row in np.log(np.clip(emission, 1e-12, 1)):
        step = np.r_[-np.inf, previous[:-1]]
        skip = np.where(allowed, np.r_[-np.inf, -np.inf, previous[:-2]], -np.inf)
        previous = row + np.logaddexp(np.logaddexp(previous, step), skip)
    return float(np.logaddexp(previous[-2], previous[-1]))


def score_sequence(posterior, vocabulary, blank, phones):
    indices = {key: [index for index, symbol in vocabulary.items() if symbol in ALIASES[key].split()]
               for key in set(phones)}
    if any(not group for group in indices.values()) or not phones:
        raise ValueError("Pronunciation sequence requires a supported, nonempty phone inventory")
    signals = np.column_stack([posterior[:, indices[key]].sum(axis=1) for key in phones])
    blank_signal = posterior[:, blank]
    marginal = phone_log_marginal(blank_signal, signals, phones)
    if not np.isfinite(marginal):
        return None
    path = best_phone_path(blank_signal, signals, phones)
    spans = [np.flatnonzero(path == index * 2 + 1) for index in range(len(phones))]
    if any(not len(span) for span in spans):
        return None
    peaks = [float(signals[span, index].max()) for index, span in enumerate(spans)]
    return {
        "log_likelihood": marginal, "min_phone_peak": min(peaks), "median_phone_peak": float(np.median(peaks)),
        "phone_frames": [[int(span[0]), int(span[-1])] for span in spans],
    }


def anchors(clocks, lead, trail):
    tokens = []
    for item in clocks:
        tokens.extend((word, item) for word in words(item["word"]))
    observed = [word for word, _ in tokens]
    for limit in (2, 1):
        previous, following = lead[-limit:], trail[:limit]
        left = [i + len(previous) - 1 for i in range(len(tokens)) if observed[i:i + len(previous)] == previous]
        right = [i for i in range(len(tokens)) if observed[i:i + len(following)] == following]
        pairs = [(tokens[a][1], tokens[b][1]) for a in left for b in right if 0 < b - a <= 12]
        if len(pairs) == 1:
            low, high = pairs[0]
            if low.get("posterior_mean", 1.) >= .70 and high.get("posterior_mean", 1.) >= .70:
                start, stop = low["end_s"], high["start_s"]
                if .060 <= stop - start <= 3.:
                    return start, stop, limit
    return None


def read_inputs(registration):
    files = {name: (Path(entry["path"]), entry["sha256"]) for name, entry in registration["inputs"].items()}
    receipt = {name: read_pinned(*item) for name, item in files.items() if name != "attempts"}
    attempts_path, expected = files["attempts"]
    if digest(attempts_path) != expected or receipt["capture"]["plan_sha256"] != files["plan"][1]:
        raise ValueError("Capture provenance must match the original pronunciation plan")
    attempts = [json.loads(line) for line in attempts_path.read_text().splitlines()]
    arms = registration.get("arms", ("stock", "directed"))
    if (not isinstance(arms, (list, tuple)) or len(arms) < 2
            or any(not isinstance(arm, str) or not re.fullmatch(r"[a-z0-9-]{1,80}", arm) for arm in arms)
            or len(set(arms)) != len(arms)):
        raise ValueError("Pronunciation comparison requires distinct arm identifiers")
    expected_pairs = {(case, arm) for case in receipt["plan"]["cases"] for arm in arms}
    if len(attempts) != len(expected_pairs) or {(row["case"], row["arm"]) for row in attempts} != expected_pairs:
        raise ValueError("Required exact pronunciation pairs are missing")
    return files, receipt, attempts


def capture(registration, out):
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    from capture_native_pause_phones import convolution_clock

    if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "":
        raise ValueError("Run the offline pronunciation phone capture on CPU")
    torch.set_num_threads(3)
    files, inputs, attempts = read_inputs(registration)
    model_dir = files["teacher"][0].parent / "phone-model"
    for entry in inputs["teacher"]["files"]:
        file = model_dir / entry["name"]
        if file.stat().st_size != entry["size"] or digest(file) != entry["sha256"]:
            raise ValueError(f"Pinned phone model asset changed: {entry['name']}")
    model = Wav2Vec2ForCTC.from_pretrained(model_dir, local_files_only=True, use_safetensors=True).eval()
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_dir, local_files_only=True)
    stride, field = convolution_clock(model.config.conv_kernel, model.config.conv_stride)
    rate = extractor.sampling_rate
    blank = model.config.pad_token_id
    vocab = {index: phone for phone, index in json.loads((model_dir / "vocab.json").read_text()).items()}
    if set(vocab) != set(range(model.config.vocab_size)) or vocab.get(blank) != "<pad>":
        raise ValueError("Unexpected phone teacher inventory")

    out.mkdir()
    recorded = []
    with torch.inference_mode():
        for index, row in enumerate(attempts, 1):
            filename = f'{row["case"]}-{row["arm"]}'
            wav = files["attempts"][0].parent / row["file"]
            if digest(wav) != row["sha256"]:
                raise ValueError(f"Stock pronunciation waveform changed: {filename}")
            pcm, sample_rate = soundfile.read(wav, dtype="float32")
            if sample_rate != 24_000 or pcm.shape != (row["samples"],):
                raise ValueError(f"Invalid stock pronunciation audio geometry: {filename}")
            factor = gcd(sample_rate, rate)
            audio = resample_poly(pcm, rate//factor, sample_rate//factor)
            tensor = extractor(audio, sampling_rate=rate, return_tensors="pt").input_values
            posterior = model(tensor).logits[0].float().softmax(-1).numpy()
            if posterior.shape != ((len(audio) - field)//stride+1, len(vocab)) or not np.isfinite(posterior).all():
                raise ValueError(f"Unexpected phone lattice: {filename}")
            saved = out / f"{filename}.safetensors"
            save_file({"posterior": posterior}, str(saved))
            recorded.append({"parent": filename, "audio_sha256": row["sha256"], "posterior_sha256": digest(saved)})
            print(f"{index}/{len(attempts)} {filename}", flush=True)
    write_json(out/"lattices.json", {
        "scope": "Phone posterior estimates from unchanged archived native Talker PCM",
        "teacher_sha256": files["teacher"][1], "attempts_sha256": files["attempts"][1],
        "vocabulary": vocab, "blank": blank, "rate": rate, "stride": stride, "field": field,
        "precision": "CPU float32", "rows": recorded,
    })


def decode_window(posterior, vocabulary, blank):
    path = posterior.argmax(axis=1)
    return [vocabulary[int(phone)] for index, phone in enumerate(path)
            if phone != blank and (index == 0 or phone != path[index - 1])]


def compare_window(lattice, frames, metadata, options):
    vocabulary = {int(index): label for index, label in metadata["vocabulary"].items()}
    posterior = lattice[frames]
    variants = {}
    for group in ("target", "equivalent", "other"):
        scored = []
        for phones in options[group]:
            result = score_sequence(posterior, vocabulary, metadata["blank"], phones)
            if result is not None:
                scored.append({"phones": phones, **result})
        if scored:
            variants[group] = max(scored, key=lambda item: item["log_likelihood"])
    if "target" not in variants or len(variants) < 2:
        return None
    ranked = sorted(variants, key=lambda key: variants[key]["log_likelihood"], reverse=True)
    top, runner_up = (variants[key]["log_likelihood"] for key in ranked[:2])
    return {
        "winner": ranked[0] if top - runner_up > 1e-7 else "tie",
        "target_margin_per_frame": (variants["target"]["log_likelihood"] -
                                    max(variant["log_likelihood"] for group, variant in variants.items()
                                        if group != "target")) / len(frames),
        "greedy_phones": decode_window(posterior, vocabulary, metadata["blank"]),
        "hypotheses": variants,
    }


def vowel_neighborhoods(centers, start, stop):
    half_width = min(.040, abs(centers[0] - centers[1]) * .40)
    return [(max(start, center - half_width), min(stop, center + half_width)) for center in centers]


def stress_measurement(attempt, audio, alignment, vowel_indices, times, frames, word_window):
    from prepare_word_prominence import measure_audio, summarize

    if alignment["winner"] != "target":
        return None
    candidate = alignment["hypotheses"]["target"]
    centers = []
    emission_frames = []
    for key in ("expected", "other"):
        first, last = candidate["phone_frames"][vowel_indices[key]]
        centers.append(float((times[frames[first]] + times[frames[last]]) / 2))
        emission_frames.append(last - first + 1)
    windows = vowel_neighborhoods(centers, word_window[0], min(word_window[1], attempt["samples"] / 24_000))
    if any(stop <= start for start, stop in windows):
        return None
    _, acoustics = measure_audio((attempt["case"], audio, attempt["sha256"], attempt["samples"], windows))
    expected, other = (summarize([acoustics[window]]) for window in windows)
    left, right = expected["median_pitch_hz"], other["median_pitch_hz"]
    return {
        "vowel_neighborhoods_s": windows, "phone_emission_frames": emission_frames,
        "expected_minus_other_db": expected["power_dbfs"] - other["power_dbfs"],
        "expected_minus_other_semitones": float(12 * np.log2(left / right)) if left and right else None,
    }


def evaluate(registration, lattice_dir, out):
    files, inputs, attempts = read_inputs(registration)
    if registration["scorer_sha256"] != digest(Path(__file__)):
        raise ValueError("Pronunciation scoring requires the registered implementation")
    metadata = read_pinned(lattice_dir / "lattices.json", registration["lattices_sha256"])
    if metadata["teacher_sha256"] != files["teacher"][1] or metadata["attempts_sha256"] != files["attempts"][1]:
        raise ValueError("Phone lattice provenance differs from the pronunciation capture")
    if set(registration["expected_cases"]) != set(inputs["plan"]["cases"]):
        raise ValueError("Phone rubric must cover the whole registered pronunciation panel")
    index = {row["parent"]: row for row in metadata["rows"]}
    ctc = {row["parent"]: row for row in inputs["ctc"]["rows"]}
    whisper = {row["parent"]: row for row in inputs["whisper"]["rows"]}
    cases = inputs["plan"]["cases"]
    measured = []
    for attempt in attempts:
        case, arm = attempt["case"], attempt["arm"]
        name = f"{case}-{arm}"
        source = index[name]
        waveform_sha = attempt["sha256"]
        whispered = whisper[name]
        if any(checksum != waveform_sha for checksum in
               (source["audio_sha256"], ctc[name]["hash"], whispered["waveform_sha256"])):
            raise ValueError(f"Phone and word clocks require the same waveform for {name}")
        file = lattice_dir / f"{name}.safetensors"
        if digest(file) != source["posterior_sha256"]:
            raise ValueError(f"Phone lattice changed for {name}")
        posterior = load_file(file)["posterior"]
        rate, stride, field = (metadata[key] for key in ("rate", "stride", "field"))
        times = (np.arange(len(posterior)) * stride + (field - 1) / 2) / rate
        before, after = cases[case]["text"].split(cases[case]["focus"])
        clocks = {"ctc": ctc[name]["word_spans"], "whisper": whispered["words"]}
        options = registration["expected_cases"][case]
        audio = files["attempts"][0].parent / attempt["file"]
        observations = {}
        for engine, spans in clocks.items():
            boundaries = anchors(spans, words(before), words(after))
            if boundaries is None:
                observations[engine] = {"status": "no_independent_word_anchors"}
                continue
            start, stop, depth = boundaries
            frames = np.flatnonzero((times >= start) & (times < stop))
            response = compare_window(posterior, frames, metadata, options)
            if response is None:
                observations[engine] = {"status": "incomplete_phone_comparison"}
                continue
            stress = options["stress_vowels"]
            observations[engine] = {
                **response, "status": "scored", "interval_s": [start, stop], "anchor_depth": depth,
                "stress": stress_measurement(attempt, audio, response, stress, times, frames, (start, stop))
                if stress else None,
            }
        winner_ctc, winner_whisper = (observations[key].get("winner") for key in ("ctc", "whisper"))
        agreement = ("unavailable" if winner_ctc is None or winner_whisper is None else
                     winner_ctc if winner_ctc == winner_whisper else "clock_disagreement")
        measured.append({"case": case, "arm": arm, "family": cases[case]["family"],
                         "agreement": agreement, "audio_sha256": attempt["sha256"], "clocks": observations})
    totals = {}
    for arm in registration.get("arms", ("stock", "directed")):
        rows = [row for row in measured if row["arm"] == arm]
        totals[arm] = {key: sum(row["agreement"] == key for row in rows)
                       for key in ("target", "equivalent", "other", "tie", "clock_disagreement", "unavailable")}
    write_json(out, {"scope": registration["scope"], "lattices_sha256": registration["lattices_sha256"],
                     "registered_per_arm": len(cases), "totals": totals, "rows": measured})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lattices", type=Path, help="Score previously captured phone lattices")
    args = parser.parse_args()
    registration = read_pinned(args.registration, args.registration_sha256)
    if args.lattices:
        evaluate(registration, args.lattices, args.out)
    else:
        capture(registration, args.out)


if __name__ == "__main__":
    main()
