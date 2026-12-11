"""Check the frozen Whisper clock and native decoder readiness on independent stock."""

from argparse import ArgumentParser
import importlib.util
import math
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from tokenizers import Tokenizer

from audit_opening_breath import digest, read_pinned, write_json
from fit_whisper_native_word_clock import metrics, native_seconds, timing_features
from register_native_word_control import spans
from replay_native_decoder_control import read_replay_panel


def schedule_word_window(row, text, span, tick, features, frames, weights, *, marked, prefix_enabled):
    cursors = row["text_alignment"]["pre_step_cursors"]
    numeric, acoustic = timing_features(text, features, span, tick, cursors, frames)
    normalized = (numeric - weights["center"]) / weights["scale"] / np.sqrt(len(numeric))
    design = np.concatenate(([1., float(marked)], normalized, acoustic if prefix_enabled else []))
    estimate = native_seconds(tick) + design @ weights["prefix_weights" if prefix_enabled else "text_weights"]
    if not all(map(math.isfinite, estimate)) or estimate[0] >= estimate[1]:
        raise ValueError(f"Invalid boundary prediction for {row['id']}")
    ready_tick = max((covered for _, ready_at, _, covered in row["native_adapter_plans"] if ready_at <= tick), default=0)
    earliest = .32 * (round(native_seconds(ready_tick) / .02) // 16)
    start, end = max(0., earliest, float(estimate[0])), min(row["replay_samples"] / 24000, float(estimate[1]))
    return estimate.tolist(), earliest, [start, end] if start < end else None


def predict_word_window(row, marked, frames, weights, prefix_enabled):
    """Use the compiled cursor and ready decoder samples to schedule a marked word."""
    before, rest = row["tagged_text"].split("<strong>", 1)
    phrase, after = rest.split("</strong>", 1)
    cursors = row["text_alignment"]["pre_step_cursors"]
    tick = next(pos for pos, cursor in enumerate(cursors) if cursor in marked)
    recent = cursors[max(0, tick - 10):tick]
    features = [len(marked), len(phrase), len(recent) / max(1, len(set(recent))), np.log1p(tick), int(tick == 0)]
    return schedule_word_window(row, before + phrase + after, (len(before), len(before) + len(phrase)), tick, features,
                                frames, weights, marked=True, prefix_enabled=prefix_enabled)


def predict(args, panel, cases, fit, clocks):
    weights_path = args.fit.with_name("parameters.npz")
    if (digest(weights_path) != fit["weights_sha256"]
            or digest(Path(__file__).with_name("fit_whisper_native_word_clock.py")) != fit["fit_source_sha256"]
            or digest(args.tag_parser) != clocks["tag_parser_sha256"] or digest(args.tokenizer) != clocks["tokenizer_sha256"]
            or fit["selected"] not in ("whisper_text", "whisper_text_and_prefix")):
        raise ValueError("Timing inference requires the frozen model, tokenizer, and causal features")
    tag_module = importlib.util.spec_from_file_location("native_whisper_clock_tags", args.tag_parser)
    tags = importlib.util.module_from_spec(tag_module)
    tag_module.loader.exec_module(tags)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    prefix_enabled = fit["selected"] == "whisper_text_and_prefix"
    predicted = []
    with np.load(weights_path, allow_pickle=False) as weights:
        for index, row in enumerate((row for row in panel if row["id"] in cases), 1):
            name, tagged = row["id"], row["tagged_text"]
            ids, marked = spans(tags, tokenizer, tagged)
            clock = row["text_alignment"]
            if ids != clock["token_ids"] or not marked or clock["text_context_length"]:
                raise ValueError(f"Native word compilation differs for {name}")
            frames = load_file(args.stock / f"{name}.safetensors")["frames"].float().numpy()
            estimate, earliest, available = predict_word_window(row, marked, frames, weights, prefix_enabled)
            predicted.append({"id": name, "waveform_sha256": row["waveform_sha256"], "old_window": cases[name]["estimated_s"],
                              "inferred_window": estimate, "earliest_ready_chunk_s": earliest, "available_window": available})
            print(f"progress {index}/{len(cases)} predict native boundary {name}", flush=True)
    return predicted


def audit(args):
    registration, evaluation, _, _, panel, cases = read_replay_panel(args)
    fit = read_pinned(args.fit, args.fit_sha256)
    training = read_pinned(args.training_recognition, fit["recognition_sha256"])
    clocks = read_pinned(args.training_clocks, training["marked_clock_sha256"])
    if (training["independent_exclusion_sha256"] != registration["evaluation_sha256"]
            or training["marked_clock_sha256"] != evaluation["training_clock_sha256"]):
        raise ValueError("The timing fit and independent exclusion are from different panels")
    rows = predict(args, panel, cases, fit, clocks)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "predictions.json", {"fit_sha256": args.fit_sha256, "registration_sha256": args.registration_sha256, "rows": rows})

    recognition = read_pinned(args.recognition, args.recognition_sha256)
    if (recognition["evaluation_sha256"] != registration["evaluation_sha256"]
            or recognition["asr_sha256"] != training["asr_sha256"]
            or recognition["asr_compute_type"] != training["compute_type"]):
        raise ValueError("Use the same independently registered Whisper timing reference as the replay")
    known = {f"{pair['case']}-marked": pair["target_indices"] for pair in evaluation["pairs"]}
    scored = {row["id"]: row for row in recognition["rows"] if row["arm"] == 0}
    for row in rows:
        score = scored[row["id"]]
        if score["waveform_sha256"] != row["waveform_sha256"]:
            raise ValueError(f"Word timestamps differ from the untouched waveform for {row['id']}")
        span = score["context_spans"]
        indices = known[row["id"]]
        row["recognized"] = [span[indices[0]][0], span[indices[-1]][1]] if span is not None else None

    result = {}
    for key in ("old_window", "inferred_window", "available_window"):
        comparable = [row for row in rows if row["recognized"] is not None and row[key] is not None]
        result[key] = metrics(np.asarray([row[key] for row in comparable]), np.asarray([row["recognized"] for row in comparable]))
    write_json(args.out / "summary.json", {"scope": "Independent archived-schedule timing check on unchanged original Talker waveforms",
                                           "prediction_sha256": digest(args.out / "predictions.json"),
                                           "recognition_sha256": args.recognition_sha256,
                                           "registered": len(rows), "metrics": result,
                                           "early_onsets": sum(row["inferred_window"][0] < row["earliest_ready_chunk_s"] for row in rows),
                                           "unavailable_windows": sum(row["available_window"] is None for row in rows), "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("registration", "stock", "evaluation", "audit", "training-recognition", "training-clocks",
                 "tag-parser", "tokenizer", "fit", "recognition", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration", "stock-source", "fit", "recognition"):
        cli.add_argument(f"--{name}-sha256", required=True)
    audit(cli.parse_args())
