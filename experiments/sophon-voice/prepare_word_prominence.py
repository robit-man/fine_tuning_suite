"""Measure recorded emphasis on aligned target words and their matched neighbors."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import soundfile

from audit_opening_breath import digest, read_pinned, write_json
from training_suite.training.sophon_voice.data import transcript_digest


ROLES = ("neutral", "directed")
RATE = 24000
HOP = 240


def locate_words(row, context, focus_count, expected):
    words = row["word_spans"]
    matches = [words[i:i + len(context)] for i in range(len(words) - len(context) + 1)
               if [item["word"] for item in words[i:i + len(context)]] == context]
    if len(matches) != 1:
        raise ValueError(f"expected one recognized word neighborhood in {row['parent']}")
    spans = matches[0]
    starts = [i for i in range(len(spans) - focus_count + 1)
              if spans[i]["start_s"] == expected["start_s"] and spans[i + focus_count - 1]["end_s"] == expected["end_s"]]
    if len(starts) != 1 or any(span["posterior_mean"] < .70 for span in spans):
        raise ValueError(f"the registered word clock changed in {row['parent']}")
    return spans, tuple(range(starts[0], starts[0] + focus_count))


def measure_audio(task, *, max_pitch_hz=475):
    sample_id, path, waveform_sha, sample_count, spans = task
    if digest(path) != waveform_sha:
        raise ValueError(f"recorded source changed in {sample_id}")
    audio, rate = soundfile.read(path, dtype="float32")
    if rate != RATE or audio.shape != (sample_count,) or not np.isfinite(audio).all():
        raise ValueError(f"unexpected recorded waveform geometry in {sample_id}")
    pitch, voiced, _ = librosa.pyin(audio, sr=RATE, fmin=65, fmax=max_pitch_hz, frame_length=1536, hop_length=HOP)
    centers = np.arange(len(pitch)) * HOP
    values = {}
    for lo, hi in spans:
        start, end = round(lo * RATE), round(hi * RATE)
        if not 0 <= start < end <= len(audio):
            raise ValueError(f"word clock lies outside the recording in {sample_id}")
        valid = (start <= centers) & (centers < end) & voiced & np.isfinite(pitch)
        values[lo, hi] = {"samples": end - start, "sum_square": float(np.sum(audio[start:end] ** 2)),
                          "pitch_hz": pitch[valid].tolist()}
    return sample_id, values


def summarize(words):
    samples = sum(word["samples"] for word in words)
    power = sum(word["sum_square"] for word in words) / samples
    pitch = [frequency for word in words for frequency in word["pitch_hz"]]
    return {"mean_word_seconds": samples / (RATE * len(words)), "power_dbfs": float(10 * np.log10(max(power, 1e-12))),
            "median_pitch_hz": float(np.median(pitch)) if len(pitch) >= 3 else None, "voiced_frames": len(pitch)}


def compare(left, right):
    pitch_a, pitch_b = left["median_pitch_hz"], right["median_pitch_hz"]
    return {"duration_ratio": left["mean_word_seconds"] / right["mean_word_seconds"],
            "relative_power_db": left["power_dbfs"] - right["power_dbfs"],
            "relative_pitch_semitones": float(12 * np.log2(pitch_a / pitch_b)) if pitch_a and pitch_b else None}


def measure_pair(pair, observed):
    measurements = {}
    focus = pair["target_indices"]
    for role in ROLES:
        words = [observed[pair[role]][span] for span in pair["word_clocks"][role]]
        target = summarize([words[i] for i in focus])
        neighbors = summarize([item for i, item in enumerate(words) if i not in focus])
        measurements[role] = {"target": target, "neighbors": neighbors, "contrast": compare(target, neighbors)}
    neutral, directed = (measurements[key]["contrast"] for key in ROLES)
    delta = {key: directed[key] - neutral[key] if directed[key] is not None and neutral[key] is not None else None
             for key in neutral}
    return measurements, delta


def pairs(args):
    training = read_pinned(args.pairs, args.pairs_sha256)
    corpus = read_pinned(args.corpus, args.corpus_sha256)
    recognition = read_pinned(args.clock, training["recognition_sha256"])
    samples = {sample["id"]: sample for sample in corpus["samples"]}
    clocks = {row["parent"]: row for row in recognition["rows"]}
    spans, labels, output = {}, {}, []
    for pair in training["pairs"]:
        context = pair["matched_context"]
        focus_count = len(pair["word_indices"])
        if not 0 < focus_count < len(context):
            raise ValueError(f"the emphasized span needs at least one surrounding word in {pair['directed']}")
        pair_spans, target_indices = {}, None
        for role in ROLES:
            sample_id = pair[role]
            sample, clock = samples[sample_id], clocks[sample_id]
            label = (sample["speaker_id"], sample["split"], transcript_digest(sample["text_verbatim"]))
            if label != (pair["speaker_id"], pair["split"], pair["text_sha256"]) or sample["audio"]["sha256"] != clock["hash"]:
                raise ValueError(f"unaligned word and recording provenance in {sample_id}")
            words, focus = locate_words(clock, context, focus_count, pair["intervals_seconds"][role])
            if target_indices is not None and focus != target_indices:
                raise ValueError(f"the matched recordings disagree on target word positions in {sample_id}")
            target_indices = focus
            pair_spans[role] = [(item["start_s"], item["end_s"]) for item in words]
            spans.setdefault(sample_id, set()).update(pair_spans[role])
            labels[sample_id] = sample["audio"]
        output.append({**pair, "target_indices": target_indices, "word_clocks": pair_spans})
    folds = {"train"} if getattr(args, "training_only", False) else {"train", "dev"}
    actors = {fold: {row["speaker_id"] for row in output if row["split"] == fold} for fold in folds}
    scripts = {fold: {row["text_sha256"] for row in output if row["split"] == fold} for fold in actors}
    if ({row["split"] for row in output} != folds
            or actors["train"] & actors.get("dev", set()) or scripts["train"] & scripts.get("dev", set())
            or sum(training["qualified"].values()) != len(output)):
        raise ValueError("local emphasis requires complete actor- and script-disjoint registered folds")
    return output, spans, labels


def run(args):
    rows, spans, samples = pairs(args)
    tasks = [(key, args.corpus.parent / meta["path"], meta["sha256"], meta["frames"], spans[key])
             for key, meta in samples.items()]
    observed = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for index, (sample, values) in enumerate(pool.map(measure_audio, tasks), 1):
            observed[sample] = values
            print(f"{index}/{len(tasks)} recording {sample}", flush=True)
    for pair in rows:
        pair["recorded_acoustics"], pair["control_target"] = measure_pair(pair, observed)
    write_json(args.out, {"scope": "Paired human word prominence, with local timing from frozen recognition",
                          "pairs_sha256": args.pairs_sha256, "corpus_sha256": args.corpus_sha256,
                          "clock_sha256": digest(args.clock), "recordings": len(samples), "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("pairs", "corpus", "clock", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("pairs-sha256", "corpus-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--training-only", action="store_true", help="Measure a registered training-only expansion")
    run(parser.parse_args())
