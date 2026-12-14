"""Stage independent breath anchors and measure conservative pre-word waveform windows."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
import os
from pathlib import Path
from random import Random
import re

import numpy as np
import soundfile


GUARD_S = .12
FRAME_S = .02
STRIDE_S = .01
MIN_WINDOW_S = .12
ENGLISH_WORD = re.compile(r"[a-z]+(?:'[a-z]+)*")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_pinned(path, expected):
    if digest(path) != expected:
        raise ValueError(f"digest mismatch: {path}")
    return json.loads(path.read_text())


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def words(text):
    return ENGLISH_WORD.findall(text.lower().replace("’", "'"))


def stage(args):
    from prepare_nonverbal_breath_review import REPOSITORY, inventory, verify_snapshot, write_session

    snapshot = read_pinned(args.snapshot, args.snapshot_sha256)["nonverbaltts"]
    if snapshot["repository"] != REPOSITORY:
        raise ValueError("unexpected source repository")
    reserve = read_pinned(args.reserve, args.reserve_sha256)
    reserved = {row["parent"] for row in reserve["review"]}
    if snapshot["revision"] != reserve["source_revision"]:
        raise ValueError("reserved parents must use the same source revision")
    verify_snapshot(args.dataset, snapshot)
    rows = inventory(args.dataset, snapshot["files"])[0]
    eligible = [row for row in rows if row["source"] == "Expresso"
                and 1 <= row["metadata_duration_s"] <= 10
                and row["parent"] not in reserved and len(words(row["annotation"])) >= 2]
    rng = Random(args.seed)
    rng.shuffle(eligible)
    selected, taken = [], set(reserved)
    speaker_quota = Counter()
    for row in eligible:
        if row["parent"] not in taken and any(anchor["position"] == "opening" for anchor in row["anchors"]):
            selected.append(row | {"review_stratum": "opening"})
            taken.add(row["parent"])
            speaker_quota[row["speaker"]] += 1
    opening = speaker_quota.copy()
    for row in eligible:
        speaker = row["speaker"]
        if row["parent"] not in taken and speaker_quota[speaker] and not row["anchors"]:
            selected.append(row | {"review_stratum": "unmarked"})
            taken.add(row["parent"])
            speaker_quota[speaker] -= 1
    rng.shuffle(selected)
    args.out.mkdir(mode=0o700)
    (args.out / "audio").mkdir()
    write_session(args.dataset, args.out, selected)
    write_json(args.out / "manifest.json", {
        "scope": "External Expresso cohort against an ICSI-only fit. Unmarked controls may contain breaths.",
        "source_revision": snapshot["revision"], "snapshot_sha256": args.snapshot_sha256,
        "reserve_sha256": args.reserve_sha256, "reserved_parent_count": len(reserved), "seed": args.seed,
        "opening_by_speaker": opening, "unmatched_control_quota_by_speaker": speaker_quota,
        "review": selected,
    })


def prefix_windows(audio, rate, start_s, first_end_s):
    """Compare upper pre-word RMS with a local speech level on the same recording."""
    if start_s - GUARD_S < MIN_WINDOW_S:
        return None
    width = round(FRAME_S * rate)
    step = round(STRIDE_S * rate)
    windows = np.lib.stride_tricks.sliding_window_view(audio, width)[::step]
    rms = np.sqrt(np.mean(windows ** 2, axis=-1))
    starts = np.arange(len(rms)) * step / rate
    prefix = rms[starts + FRAME_S <= start_s - GUARD_S]
    local = rms[(starts >= start_s) & (starts + FRAME_S <= max(first_end_s, start_s + .32))]
    if len(prefix) < 6 or len(local) < 6:
        return None
    peak, speech = float(np.quantile(prefix, .9)), float(np.quantile(local, .75))
    if min(peak, speech) < 1e-5:
        return None
    return {"prefix_rms_p90": peak, "speech_rms_p75": speech,
            "relative_db": float(20 * np.log10(peak / speech)), "editable_until_s": start_s - GUARD_S}


def align(args):
    import torch
    from torchaudio.functional import resample
    from transformers import AutoModelForCTC, AutoProcessor

    if args.device == "cuda":
        if (not args.gpu or not args.memory_mib or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu
                or torch.cuda.device_count() != 1):
            raise RuntimeError("CUDA alignment requires exactly the broker-scoped device and memory budget")
        cap = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(cap)
    elif args.gpu or args.memory_mib is not None:
        raise ValueError("a GPU scope and memory budget only apply to CUDA alignment")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    inventory = read_pinned(args.aligner, args.aligner_sha256)
    for item in inventory["files"]:
        path = args.model / item["path"]
        if path.stat().st_size != item["size"] or digest(path) != item["sha256"]:
            raise ValueError(f"wrong aligner asset: {path}")
    source = read_pinned(args.inputs, args.inputs_sha256)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCTC.from_pretrained(args.model, use_safetensors=True, local_files_only=True,
                                          trust_remote_code=False).eval().to(device)
    clock = model.config.inputs_to_logits_ratio / processor.feature_extractor.sampling_rate
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    results = []
    characters_requested = getattr(args, "include_character_offsets", False)
    with torch.inference_mode():
        for row in source["review"]:
            audio_path = args.inputs.parent / row["playback"]["file"]
            if digest(audio_path) != row["playback"]["sha256"]:
                raise ValueError(f"source audio changed: {audio_path}")
            audio, rate = soundfile.read(audio_path, dtype="float32", always_2d=True)
            audio = audio.mean(axis=-1)
            wav = resample(torch.from_numpy(audio), rate, processor.feature_extractor.sampling_rate).numpy()
            inputs = processor(wav, sampling_rate=processor.feature_extractor.sampling_rate, return_tensors="pt")
            logits = model(**inputs.to(device)).logits[0]
            confidence, labels = logits.softmax(-1).max(-1)
            hypothesis = processor.tokenizer.decode(labels.tolist(), output_word_offsets=True,
                                                    output_char_offsets=characters_requested)
            expected = words(row["annotation"])
            prefix_n = min(len(expected), 2)
            matching = prefix_n > 0 and words(hypothesis.text)[:prefix_n] == expected[:prefix_n]
            details = None
            if matching and hypothesis.word_offsets:
                first = hypothesis.word_offsets[0]
                begin, end = (first[key] for key in ("start_offset", "end_offset"))
                if end > begin:
                    details = {"first_word_emission_s": begin * clock, "first_word_end_emission_s": end * clock,
                               "emission_posterior_mean": confidence[begin:end].mean().item()}
                    if details["emission_posterior_mean"] >= .70:
                        details["acoustics"] = prefix_windows(audio, rate, begin * clock, end * clock)
            result = {"file": row["playback"]["file"], "hash": row["playback"]["sha256"],
                      "label": row["review_stratum"], "speaker": row["speaker"], "parent": row["parent"],
                      "expected_prefix": expected[:prefix_n], "decoded": hypothesis.text,
                      "prefix_matches": matching, "timing": details}
            if args.include_word_offsets:
                spans = []
                for word in hypothesis.word_offsets:
                    begin, end = (word[key] for key in ("start_offset", "end_offset"))
                    terms = words(word["word"])
                    if len(terms) == 1 and end > begin:
                        spans.append({"word": terms[0], "start_s": begin * clock, "end_s": end * clock,
                                      "posterior_mean": confidence[begin:end].mean().item()})
                result.update(seconds=len(audio) / rate, word_spans=spans)
            if characters_requested:
                characters = []
                for item in hypothesis.char_offsets:
                    symbol = item["char"]
                    begin, end = (item[key] for key in ("start_offset", "end_offset"))
                    if symbol.strip() and end > begin:
                        characters.append({"character": symbol, "start_s": begin * clock, "end_s": end * clock,
                                           "posterior_peak": confidence[begin:end].max().item()})
                result["character_spans"] = characters
            results.append(result)
            if args.progress:
                print(f"{len(results)}/{len(source['review'])} {row['parent']}", flush=True)
    write_json(args.out / "summary.json", {
        "scope": "Greedy CTC emission timing with a protected pre-word margin. No human acoustic endpoints.",
        "input_sha256": args.inputs_sha256, "aligner_sha256": args.aligner_sha256,
        "device": args.gpu if args.device == "cuda" else "cpu", "compute_dtype": str(next(model.parameters()).dtype),
        "guard_s": GUARD_S, "frame_s": FRAME_S, "rows": results,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    intake = sub.add_parser("stage")
    for name in ("dataset", "snapshot", "reserve", "out"):
        intake.add_argument(f"--{name}", required=True, type=Path)
    for name in ("snapshot-sha256", "reserve-sha256"):
        intake.add_argument(f"--{name}", required=True)
    intake.add_argument("--seed", default=20261207, type=int)
    intake.set_defaults(run=stage)
    ctc = sub.add_parser("align")
    for name in ("model", "aligner", "inputs", "out"):
        ctc.add_argument(f"--{name}", required=True, type=Path)
    for name in ("aligner-sha256", "inputs-sha256"):
        ctc.add_argument(f"--{name}", required=True)
    ctc.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ctc.add_argument("--gpu")
    ctc.add_argument("--memory-mib", type=int)
    ctc.add_argument("--include-word-offsets", action="store_true")
    ctc.add_argument("--include-character-offsets", action="store_true")
    ctc.add_argument("--progress", action="store_true")
    ctc.set_defaults(run=align)
    args = parser.parse_args()
    args.run(args)
