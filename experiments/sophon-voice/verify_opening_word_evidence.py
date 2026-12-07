"""Calibrate an offline first-word verifier on timed human words and wrong-word controls."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import math
import os
from statistics import median

import numpy as np
import soundfile
import torch
from torch.nn import functional as F
from torchaudio.functional import resample
from transformers import AutoModelForCTC, AutoProcessor

from audit_opening_breath import digest, read_pinned, words, write_json


RATE = 16000
SOURCE_RATE = 24000
HOP_MS = 80
WINDOWS_MS = (160, 320, 480, 720)
SAFE_MARGIN_MS = 80
WORD_DEADLINE_MS = 80
MAX_CLOCK_MS = 2400
MAX_DEV_FALSE = .05
BATCH = 32
RIVAL_MARGINS = (-1., -.5, -.25, -.1, 0.)


def word(text):
    pieces = words(text)
    return pieces[0].upper() if pieces else None


def read_wav(path, sha256):
    if digest(path) != sha256:
        raise ValueError(f"registered waveform changed for {path.name}")
    audio, rate = soundfile.read(path, dtype="float32")
    if rate != SOURCE_RATE or audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError(f"expected finite mono audio on the native 24 kHz clock for {path.name}")
    return resample(torch.from_numpy(audio), rate, RATE).numpy()


def negative_word(reference, train_vocab):
    same_length = train_vocab[len(reference)] - {reference}
    if not same_length:
        return None
    return min(same_length, key=lambda other: (sum(left != right for left, right in zip(reference, other, strict=True)), other))


def human_cases(corpus, manifest, timing):
    if (timing["source_rate_hz"] != RATE or timing["output_rate_hz"] != SOURCE_RATE
            or len({item["id"] for item in manifest["samples"]}) != len(timing["rows"])):
        raise ValueError("the original human annotations and source waveform clocks must agree")
    samples = {row["id"]: row for row in manifest["samples"]}
    lexicon = defaultdict(set)
    for item in timing["rows"]:
        if item["split"] == "train" and (term := word(item["words"][0]["text"])):
            lexicon[len(term)].add(term)
    owner_by_speaker, owner_by_meeting = {}, {}
    for item in timing["rows"]:
        sample = samples[item["id"]]
        split = item["split"]
        first = item["words"][0]
        source_start = item["source_samples"][0] / RATE
        begin, end = (round((clock - source_start) * 1000) for clock in first["clock"])
        annotated_begin = round(item["first_word_onset_sample_24k"] * 1000 / SOURCE_RATE)
        if (owner_by_speaker.setdefault(item["speaker"], split) != split
                or owner_by_meeting.setdefault(item["meeting"], split) != split
                or (sample["split"], sample["speaker_id"], sample["session_id"]) != (split, item["speaker"], item["meeting"])
                or begin != annotated_begin or not 0 <= begin < end):
            raise ValueError(f"invalid first-word timing or split for {item['id']}")
        expected = word(first["text"])
        if not expected or word(sample["text_verbatim"]) != expected:
            continue
        yield {"id":item["id"], "role":item["role"], "split":split, "speaker":item["speaker"],
               "meeting":item["meeting"], "expected":expected, "decoy":negative_word(expected, lexicon),
               "begin_ms":begin, "end_ms":end, "deadline_ms":min(end + WORD_DEADLINE_MS, MAX_CLOCK_MS),
               "sha256":sample["audio"]["sha256"], "path":corpus / sample["audio"]["path"]}


def generated_cases(root, evidence):
    for item in evidence["rows"]:
        stock = item["arms"]["stock"]
        expected = word(item["reference"])
        if not expected:
            raise ValueError(f"missing a reference word for {item['id']}")
        if stock["both_first"]:
            label = "joint_exact_first"
        elif stock["both_unrecoverable_first"]:
            label = "joint_first_unrecovered"
        else:
            label = "disputed"
        yield {"id":item["id"], "role":item["role"], "split":"generated", "label":label, "expected":expected,
               "begin_ms":None, "end_ms":None, "decoy":None, "deadline_ms":MAX_CLOCK_MS,
               "sha256":stock["sha256"], "path":root / stock["file"]}


def window_ends(deadline, size):
    # Every score is a separate crop. Bidirectional encoder context stays
    # within each already-observed crop, including the pre-word negatives.
    return range(size, deadline + 1, HOP_MS)


def open_path_scores(posterior, blank, device):
    paths = posterior.argmax(dim=-1).T.tolist()
    alternatives = []
    for path in paths:
        previous = blank
        transcript = []
        for token in path:
            if token != blank and token != previous:
                transcript.append(token)
            previous = token
        alternatives.append(transcript)
    targets = torch.full((len(alternatives), max(1, max(map(len, alternatives)))), blank, device=device)
    for index, transcript in enumerate(alternatives):
        if transcript:
            targets[index, :len(transcript)] = torch.tensor(transcript, device=device)
    return -F.ctc_loss(posterior, targets, torch.full((len(alternatives),), posterior.shape[0], dtype=torch.long),
                       torch.tensor(list(map(len, alternatives))), blank=blank, reduction="none")


def score_crops(model, processor, audio, size, edges, expected, decoy, device, compete):
    step = RATE // 1000
    values = []
    for offset in range(0, len(edges), BATCH):
        ends = edges[offset:offset + BATCH]
        samples = [audio[(end - size) * step:end * step] for end in ends]
        inputs = processor.feature_extractor(samples, sampling_rate=RATE, return_tensors="pt").input_values.to(device)
        posterior = model(inputs).logits.float().log_softmax(dim=-1).transpose(0, 1)
        blank = processor.tokenizer.pad_token_id
        rival = open_path_scores(posterior, blank, device) if compete else None
        scores = {}
        for tag, ids in (("expected", expected), ("decoy", decoy)):
            if ids:
                match = -F.ctc_loss(posterior, torch.tensor(ids, device=device).expand(len(ends), -1),
                                    torch.full((len(ends),), posterior.shape[0], dtype=torch.long),
                                    torch.full((len(ends),), len(ids), dtype=torch.long), blank=blank, reduction="none")
                scores[tag] = (match / len(ids)).tolist()
                if rival is not None:
                    scores[tag + "_margin"] = ((match - rival) / len(ids)).tolist()
        for idx, end in enumerate(ends):
            values.append({"start_ms":end-size,"end_ms":end,
                           **{tag: score[idx] if math.isfinite(score[idx]) else None for tag, score in scores.items()}})
    return values


def strongest(windows, tag, margin):
    return max((item for item in windows if item.get(tag) is not None
                and (margin is None or item.get(tag + "_margin") is not None and item[tag + "_margin"] >= margin)),
               key=lambda item: item[tag], default=None)


def encode(cases, model, processor, device, compete):
    vocab = processor.tokenizer.get_vocab()
    rows = []
    for case in cases:
        audio = read_wav(case["path"], case["sha256"])
        limit = min(case["deadline_ms"], len(audio) // (RATE // 1000))
        ids = [vocab[symbol] for symbol in case["expected"]]
        decoy_ids = [vocab[symbol] for symbol in case["decoy"]] if case["decoy"] else None
        windows = [window for size in WINDOWS_MS
                   for window in score_crops(model, processor, audio, size, list(window_ends(limit, size)),
                                             ids, decoy_ids, device, compete)]
        before = [item for item in windows if case["begin_ms"] is not None
                  and item["end_ms"] <= case["begin_ms"] - SAFE_MARGIN_MS]
        after = [item for item in windows if case["begin_ms"] is None
                 or item["start_ms"] < case["end_ms"] and item["end_ms"] >= case["end_ms"]]
        views = {str(margin):{"best":strongest(windows, "expected", margin),
                              "after_true_word":strongest(after, "expected", margin),
                              "early":strongest(before, "expected", margin),
                              "wrong_word":strongest(windows, "decoy", margin)}
                 for margin in (None, *RIVAL_MARGINS) if compete or margin is None}
        rows.append({**{key:value for key,value in case.items() if key != "path"},
                     "windows":len(windows), "views":views})
    return rows


def above(record, field, score, threshold, margin):
    case = record["views"][str(margin)][field]
    return case is not None and case[score] >= threshold


def summarize(rows, threshold, margin):
    groups = defaultdict(Counter)
    for row in rows:
        for key in ("all", row["role"], "one_or_two_letters" if len(row["expected"]) <= 2 else "three_or_more_letters"):
            count = groups[key]
            count["cases"] += 1
            if row["split"] == "generated":
                count[row["label"]] += 1
                count[row["label"] + "_verified"] += int(above(row, "best", "expected", threshold, margin))
                continue
            # Keep the eligible denominator fixed when the competing path
            # rejects a candidate. Only unusable crops lack a baseline view.
            count["timed_word_eligible"] += int(row["views"]["None"]["after_true_word"] is not None)
            count["timed_word_verified"] += int(above(row, "after_true_word", "expected", threshold, margin))
            count["pre_word_eligible"] += int(row["views"]["None"]["early"] is not None)
            count["pre_word_false"] += int(above(row, "early", "expected", threshold, margin))
            count["wrong_word_eligible"] += int(row["views"]["None"]["wrong_word"] is not None)
            count["wrong_word_false"] += int(above(row, "wrong_word", "decoy", threshold, margin))
    return groups


def calibrate(development, compete):
    fields = (("after_true_word", "expected"), ("early", "expected"), ("wrong_word", "decoy"))
    policies = []
    for margin in RIVAL_MARGINS if compete else (None,):
        choices = sorted({entry[score] for row in development for field, score in fields
                          if (entry := row["views"][str(margin)][field]) is not None})
        if not choices:
            continue
        for bar in [*choices, math.nextafter(choices[-1], math.inf)]:
            totals = summarize(development, bar, margin)["all"]
            if all(totals[f"{key}_eligible"] and totals[f"{key}_false"] <= MAX_DEV_FALSE * totals[f"{key}_eligible"]
                   for key in ("pre_word", "wrong_word")):
                policies.append((bar, margin, totals))
                break
    if not policies:
        raise ValueError("development controls require observed early and competing-word hypotheses")
    return max(policies, key=lambda choice: (choice[2]["timed_word_verified"],
                                             -choice[2]["pre_word_false"] - choice[2]["wrong_word_false"],
                                             choice[1] or 0))


@torch.inference_mode()
def run(args):
    if torch.cuda.device_count() != 1 or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise RuntimeError("word evidence requires the single broker-scoped CUDA device")
    fraction = args.memory_mib * 1024 ** 2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("the verifier allocator must fit the negotiated device")
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.set_num_threads(2)
    inventory = read_pinned(args.aligner, args.aligner_sha256)
    for item in inventory["files"]:
        path = args.model / item["path"]
        if path.stat().st_size != item["size"] or digest(path) != item["sha256"]:
            raise ValueError(f"the pinned recognizer changed at {path.name}")
    timing = read_pinned(args.corpus / "timing.json", args.timing_sha256)
    manifest = read_pinned(args.corpus / "manifest.json", timing["manifest_sha256"])
    generated = read_pinned(args.generated / "codec-results.json", args.generated_sha256)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCTC.from_pretrained(args.model, local_files_only=True, use_safetensors=True,
                                          trust_remote_code=False).eval().cuda()
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    rows = encode(human_cases(args.corpus, manifest, timing), model, processor, "cuda", args.open_competition)
    groups = {name:[row for row in rows if row["split"] == name] for name in ("train", "dev", "test")}
    threshold, margin, development = calibrate(groups["dev"], args.open_competition)
    write_json(args.out / "human.json", {"sources":len(timing["rows"]), "threshold":threshold,
                                         "minimum_rival_margin":margin, "dev":development,
                                         "test":summarize(groups["test"], threshold, margin), "rows":rows})
    generated_rows = encode(generated_cases(args.generated, generated), model, processor, "cuda", args.open_competition)
    passing_times = [row["views"][str(margin)]["best"]["end_ms"] for row in generated_rows
                     if row["label"] == "joint_exact_first" and above(row, "best", "expected", threshold, margin)]
    write_json(args.out / "transfer.json", {
        "scope":"Frozen CTC lexical verification with independent cropped windows. No causal Talker control or physical timing.",
        "threshold":threshold, "minimum_rival_margin":margin,
        "median_best_window_end_on_generated_joint_matches_ms":median(passing_times) if passing_times else None,
        "test":summarize(generated_rows, threshold, margin), "rows":generated_rows,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "generated", "aligner", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("timing-sha256", "generated-sha256", "aligner-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--open-competition", action="store_true")
    run(parser.parse_args())
