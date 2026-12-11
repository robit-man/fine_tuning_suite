"""Measure word-level pitch in registered human delivery pairs and native stock."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import median

import numpy as np

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_word_prominence import measure_audio
from training_suite.training.sophon_voice.data import transcript_digest


ROLES = ("human_neutral", "human_directed", "native")
MIN_POSTERIOR = .80
MIN_VOICED_FRAMES = 5
MATERIAL_SEMITONES = 1.


def index(rows, key):
    indexed = {row[key]: row for row in rows}
    if len(rows) != len(indexed):
        raise ValueError(f"repeated {key} in recording receipt")
    return indexed


def register(args, inputs):
    manifest = inputs["corpus"]
    human = index(manifest["samples"], "id")
    stock = index(inputs["stock"]["rows"], "id")
    if inputs["stock"]["replay_exact"] != len(stock):
        raise ValueError("all registered native stock takes must replay exactly")
    excluded = {row["text_sha256"] for row in inputs["independent"]["pairs"]}
    excluded.update(inputs["optimizer_split"]["optimizer_check_scripts"])
    excluded.update(transcript_digest(row["text_verbatim"]) for row in human.values() if row["split"] != "train")
    reserved_actors = {row["speaker_id"] for row in human.values() if row["split"] != "train"}
    reserved_actors.update(row["speaker_id"] for row in inputs["independent"]["pairs"])
    recordings, spans, contexts, omissions = {}, defaultdict(set), [], Counter()
    for pair in inputs["anchors"]["qualified"]:
        neutral_id, directed_id = pair["neutral"], pair["directed"]
        native_id = pair["native_reference"]
        if pair["split"] != "train" or pair["speaker_id"] in reserved_actors:
            raise ValueError("registered word anchors include a reserved actor or split")
        if pair["text_sha256"] in excluded:
            omissions["reserved_script_pairs"] += 1
            continue
        expected = (pair["speaker_id"], pair["text_sha256"])
        for name in (neutral_id, directed_id):
            sample = human[name]
            if (sample["speaker_id"], transcript_digest(sample["text_verbatim"])) != expected or sample["split"] != "train":
                raise ValueError(f"human training anchor does not match its recording: {name}")
            meta = sample["audio"]
            recordings[name] = (args.corpus.parent / meta["path"], meta["sha256"], meta["frames"])
        native = stock[native_id]
        reference = human[neutral_id]["text_verbatim"]
        if transcript_digest(native["tagged_text"]) != expected[1]:
            raise ValueError(f"native replay does not match the human words: {native_id}")
        recordings[native_id] = (args.stock.parent / f"{native_id}.wav", native["waveform_sha256"], native["replay_samples"])
        lexical = words(reference)
        anchors = index(pair["anchors"], "word_index")
        aligned = {
            pos: row for pos, row in anchors.items()
            if 0 <= pos < len(lexical) and lexical[pos] == row["word"]
            and all(row[role]["posterior_mean"] >= MIN_POSTERIOR for role in ROLES)
        }
        names = dict(zip(ROLES, (neutral_id, directed_id, native_id), strict=True))
        for pos in range(1, len(lexical) - 1):
            neighborhood = (pos - 1, pos, pos + 1)
            if not all(i in aligned for i in neighborhood):
                omissions["unaligned_contexts"] += 1
                continue
            clocks = {}
            for role, sample_id in names.items():
                clocks[role] = [
                    (aligned[i][role]["start_s"], aligned[i][role]["end_s"]) for i in neighborhood
                ]
                spans[sample_id].update(clocks[role])
            contexts.append({
                "script_sha256": expected[1], "actor": expected[0], "style": pair["style"], "word_index": pos,
                "words": [lexical[i] for i in neighborhood], "recordings": names, "clocks": clocks,
            })
    task_inputs = [(key, *recordings[key], sorted(window)) for key, window in spans.items()]
    return contexts, task_inputs, omissions


def word_pitch(word_windows):
    previous, target, following = (window["pitch_hz"] for window in word_windows)
    if min(len(previous), len(target), len(following)) < MIN_VOICED_FRAMES:
        return None
    adjacent_pitch = median(previous + following)
    third = len(target) // 3
    return {
        "voiced_frames": [len(previous), len(target), len(following)],
        "relative_semitones": float(12 * np.log2(median(target) / adjacent_pitch)),
        "within_word_semitones": float(12 * np.log2(median(target[-third:]) / median(target[:third]))),
    }


def summarize(rows):
    signed = Counter()
    by_style = defaultdict(Counter)
    actors = defaultdict(set)
    for row in rows:
        difference = row["human_relative_change_st"]
        sign = "rise" if difference >= MATERIAL_SEMITONES else "fall" if difference <= -MATERIAL_SEMITONES else "flat"
        signed[sign] += 1
        by_style[row["style"]][sign] += 1
        actors[row["script_sha256"], row["style"], row["word_index"]].add(row["actor"])
    return {"signs": signed, "by_style": dict(by_style), "actors": sorted({row["actor"] for row in rows}),
            "scripts": len({row["script_sha256"] for row in rows}),
            "same_style_contexts_across_actors": sum(len(members) > 1 for members in actors.values())}


def run(args):
    pins = {name: getattr(args, f"{name}_sha256") for name in
            ("corpus", "anchors", "stock", "optimizer_split", "independent")}
    inputs = {name: read_pinned(getattr(args, name), pin) for name, pin in pins.items()}
    contexts, tasks, omissions = register(args, inputs)
    if not tasks:
        raise ValueError("no eligible train-only word contexts")
    print(f"registered {len(contexts)} contexts from {len(tasks)} original waveforms", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as pool:
        audio = {}
        for index, (key, measurement) in enumerate(pool.map(measure_audio, tasks, chunksize=2), 1):
            audio[key] = measurement
            print(f"progress {index}/{len(tasks)} measured {key}", flush=True)
    rows = []
    for context in contexts:
        pitch = {role: word_pitch([audio[recording][window] for window in context["clocks"][role]])
                 for role, recording in context["recordings"].items()}
        if any(value is None for value in pitch.values()):
            omissions["insufficient_voicing_contexts"] += 1
            continue
        neutral, directed, native = (pitch[role]["relative_semitones"] for role in ROLES)
        rows.append({**context, "pitch": pitch, "human_relative_change_st": directed - neutral,
                     "native_correction_st": directed - native})
    write_json(args.out, {
        "scope": "Training-only relative and within-word pitch from matched whole-delivery recordings and exact native stock",
        "source_sha256": digest(Path(__file__)), "input_sha256": pins,
        "minimum_voiced_frames_per_word": MIN_VOICED_FRAMES, "minimum_word_posterior": MIN_POSTERIOR,
        "material_semitones": MATERIAL_SEMITONES, "contexts_registered": len(contexts),
        "waveforms_measured": len(tasks), "exclusions": omissions, "summary": summarize(rows), "rows": rows,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for source in ("corpus", "anchors", "stock", "optimizer-split", "independent"):
        cli.add_argument(f"--{source}", type=Path, required=True)
        cli.add_argument(f"--{source}-sha256", required=True)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
