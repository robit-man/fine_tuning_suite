"""Compare the training pitch predictor with measured pitch on the same generated words."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import numpy as np
import torch

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from capture_strength_mels import replay_observed_mel
from compare_native_expression import read_clocks
from fit_laugh_text_trajectory import log_pitch
from fit_word_laugh_spectrum import interior
from score_native_grade_response import blocks


def capture(args):
    rows = read_pinned(args.capture / "summary.json", args.capture_sha256)["rows"]
    source = read_pinned(args.capture / "source.json", args.source_sha256)
    if source["response_split"] != "dev" or not all(row["native_replay_exact"] for row in rows):
        raise ValueError("Pitch attribution requires the exact held native replay")
    engine, core = load_audited_engine(args, source)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "planned_wavs": len(rows)})
    mels = []
    predictions = []
    for idx, row in enumerate(rows, 1):
        torch.manual_seed(source["seed"] + idx)
        pcm = args.capture / f"{row['id']}.wav"
        mel = replay_observed_mel(engine, core, row, pcm)
        mels.append(mel)
        print(f"replay {idx}/{len(rows)} {row['id']} byte-exact", flush=True)
    core.hift.f0_predictor.to(torch.float64)
    with torch.inference_mode():
        for row, mel in zip(rows, mels, strict=True):
            pitch, _ = log_pitch(core.hift, torch.from_numpy(mel).cuda()[None])
            predictions.append({"id": row["id"], "waveform_sha256": row["waveform_sha256"],
                                "f0_hz": pitch.cpu().tolist()})
    write_json(args.out / "predictor.json", {"capture_sha256": args.capture_sha256,
                                            "capture_source_sha256": args.source_sha256,
                                            "frames_per_second": 50, "rows": predictions})


def projected_word(f0, span):
    if span is None:
        return None
    usable = interior(span, len(f0)) & (f0 >= 55.)
    return float(12. * np.log2(f0[usable]).mean()) if usable.sum() >= 2 else None


def compare(args):
    trial = read_pinned(args.verdict, args.verdict_sha256)
    observed = read_pinned(args.pitch, args.pitch_sha256)
    if observed["capture_sha256"] != trial["capture_sha256"] or observed["frames_per_second"] != 50:
        raise ValueError("Pitch readout and word scores use different native recordings")
    native = {row["id"]: row for row in observed["rows"]}
    names = ("stock", "prior-light", "prior-strong", "low", "medium", "high")
    if set(native) != {f"{row['id']}-{arm}" for row in trial["rows"] for arm in names}:
        raise ValueError("The measured predictor rows do not cover all held waveforms")
    clocks = ({}, {})
    for index, cases in enumerate(blocks(trial["rows"])):
        expected = {f"{case['id']}-{arm}": native[f"{case['id']}-{arm}"] for case in cases for arm in names}
        for collection, shard in zip(clocks, read_clocks(args.clocks / f"block-{index:02d}", expected), strict=True):
            collection.update(shard)
    rows = []
    for case in trial["rows"]:
        values = {}
        for arm in names:
            key = f"{case['id']}-{arm}"
            a, b = (collection[key] for collection in clocks)
            row = native[key]
            if not case["arms"][arm]["sha256"] == row["waveform_sha256"] == a["hash"] == b["input_sha256"]:
                raise ValueError(f"Different predictor and lexical waveforms for {key}")
            timed = supported_words(case["text"], a, b)
            pitches = np.asarray(row["f0_hz"])
            values[arm] = {word: projected_word(pitches, timed.get(int(word))) for word in case["targets"]}
        matched = []
        per_grade = ("low", "medium", "high")
        for word in case["targets"]:
            stock = values["stock"][word]
            measured_stock = case["arms"]["stock"]["word_axes"][word][0]
            if stock is None or measured_stock is None:
                continue
            for arm in per_grade:
                predicted = values[arm][word]
                measured = case["arms"][arm]["word_axes"][word][0]
                if predicted is None or measured is None:
                    continue
                matched.append({"word_index": int(word), "grade": arm, "predicted_change_st": predicted - stock,
                                "measured_change_st": measured - measured_stock})
        rows.append({"script": case["id"], "style": case["style"], "matched": matched})
    grouped = {}
    for arm in ("low", "medium", "high"):
        paired = [word for row in rows for word in row["matched"] if word["grade"] == arm]
        predicted = np.asarray([word["predicted_change_st"] for word in paired])
        measured = np.asarray([word["measured_change_st"] for word in paired])
        active = (np.abs(predicted) >= .05) & (np.abs(measured) >= .05)
        grouped[arm] = {
            "matched_words": len(paired),
            "measurable_change_both_methods": int(active.sum()),
            "same_sign": int((np.sign(predicted[active]) == np.sign(measured[active])).sum()),
            "median_abs_error_st": median(abs(predicted - measured)) if paired else None,
            "median_abs_predicted_change_st": median(abs(predicted)) if paired else None,
            "median_abs_measured_change_st": median(abs(measured)) if paired else None,
        }
    write_json(args.out, {"scope": "Final native mel F0 predictor versus independent Praat median pitch on held PCM",
                          "verdict_sha256": args.verdict_sha256, "predictor_sha256": args.pitch_sha256,
                          "registered_words": sum(len(row["targets"]) for row in trial["rows"]),
                          "grades": grouped, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    extract = modes.add_parser("capture")
    for name in ("capture", "audit", "model", "upstream", "out"):
        extract.add_argument(f"--{name}", type=Path, required=True)
    for name in ("capture-sha256", "source-sha256", "gpu"):
        extract.add_argument(f"--{name}", required=True)
    extract.add_argument("--memory-mib", type=int, required=True)
    analyze = modes.add_parser("compare")
    for name in ("verdict", "pitch", "clocks", "out"):
        analyze.add_argument(f"--{name}", type=Path, required=True)
    for name in ("verdict-sha256", "pitch-sha256"):
        analyze.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    (capture if args.mode == "capture" else compare)(args)
