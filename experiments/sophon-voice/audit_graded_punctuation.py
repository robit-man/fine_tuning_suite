"""Screen a learned punctuation exit model on archived generated fitting speech."""

from argparse import ArgumentParser
from collections import Counter
from math import log
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch

from admit_whisper_word_pairs import supported_words
from audit_chunk_seams import pcm16
from audit_final_activity import activity
from audit_opening_breath import digest, read_pinned, words, write_json
from compare_native_expression import read_clocks, word_catalog
from fit_whisper_native_word_clock import matched_words, native_seconds
from training_suite.training.sophon_voice.pause_advance import previous_frame_projection
from training_suite.training.sophon_voice.punctuation_advance import punctuation_suffix
from training_suite.training.sophon_voice.terminal_readiness import DURATION_FEATURES, FEATURES, features


def archived_punctuation_scores(frames, cursors, suffix, weights, dwell_weight, bias):
    positions = np.arange(len(cursors))
    entered = np.maximum.accumulate(np.where(np.r_[True, cursors[1:] != cursors[:-1]], positions, 0))
    selected = positions[(positions > 0) & np.isin(cursors, suffix)]
    dwell = (selected - entered[selected]).astype(np.float32)
    scores = frames[selected - 1] @ weights + np.log1p(dwell) * dwell_weight + bias
    return selected, scores


def archived_readiness(frames, cursors, suffix, token_count, models):
    if not models or not suffix:
        return {name: [] for name in models}
    start = suffix[0] - 1
    active = (cursors >= start) & (cursors < token_count - 1)
    positions = np.arange(len(cursors))
    selected = positions[active & (positions > 0)]
    entered = np.maximum.accumulate(np.where(np.r_[True, cursors[1:] != cursors[:-1]], positions, 0))
    previous = torch.from_numpy(frames[selected - 1])
    earlier = torch.from_numpy(frames[np.maximum(selected - 2, 0)]).clone()
    earlier[selected < 2] = 0
    age, dwell = np.cumsum(active)[selected] - 1, selected - entered[selected]
    result = {}
    for name, model in models.items():
        values = features(torch.from_numpy(age), torch.from_numpy(dwell), torch.from_numpy(cursors[selected] > start),
                          previous, earlier, linear_time=model["objective"] == "remaining_time").numpy()
        scores = values @ np.asarray(model["weights"], dtype=np.float32) + model["bias"]
        result[name] = selected[scores >= model["cutoff"]].tolist()
    return result


def final_activity(pcm, text, ctc, whisper, third):
    primary = supported_words(text, ctc, whisper)
    event = activity(pcm, text, primary)
    if event is not None:
        return {**event, "word_clocks": ["ctc", "whisper"]}
    seconds = len(pcm) / 24000
    reference, first = matched_words(text, {"words": whisper["words"], "audio_seconds": seconds})
    _, second = matched_words(text, {"words": third["spans"], "audio_seconds": seconds})
    last = len(reference) - 1
    if last not in first or last not in second:
        return None
    a, b = first[last], second[last]
    if min(a[1], b[1]) - max(a[0], b[0]) < .04:
        return None
    intervals = {**primary, last: {"ctc": {"end_s": a[1]}, "whisper": b}}
    return {**activity(pcm, text, intervals), "word_clocks": ["whisper", "parakeet"]}


def audit(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    parakeet = read_pinned(args.recognition, args.recognition_sha256)
    fit = read_pinned(args.punctuation, args.punctuation_sha256)
    if parakeet["plan_sha256"] != args.plan_sha256 or parakeet["engine"] != "parakeet":
        raise ValueError("Use the independent recognizer from the fitting plan")
    if digest(args.tokenizer) != fit["tokenizer_sha256"]:
        raise ValueError("Use the tokenizer packaged with the punctuation component")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    model = fit["model"]
    weights = previous_frame_projection(model["projection"]["width"]) @ np.asarray(model["weights"][1:], dtype=np.float32)
    threshold = log(model["threshold"] / (1. - model["threshold"]))
    readiness, readiness_pins = {}, {}
    for path, pin in args.readiness:
        path = Path(path)
        receipt = read_pinned(path, pin)
        variant = receipt["model"]
        objective = variant.get("objective", "binary")
        expected = DURATION_FEATURES if objective == "remaining_time" else FEATURES
        if (receipt["kind"] != "terminal_readiness_v1" or not receipt["qualifies_for_native_replay"]
                or any(receipt[key] != fit[key] for key in ("voice_sha256", "tokenizer_sha256", "cue_token"))
                or objective not in ("binary", "remaining_time") or variant["width"] != len(weights)
                or variant["features"] != list(expected)
                or objective in readiness):
            raise ValueError("Readiness candidates must share the original voice and native geometry")
        readiness[objective], readiness_pins[objective] = {**variant, "objective": objective}, pin
    third = {(row["cohort"], row["parent"]): row for row in parakeet["rows"]}
    if len(third) != len(parakeet["rows"]) or set(plan["sources"]) != {"original", "additional"}:
        raise ValueError("Use all unique fitting waveforms in both cohorts")

    rows, inputs = [], {}
    for cohort, expected in (("original", 164), ("additional", 112)):
        clock_source = plan["sources"][cohort]
        manifest = Path(clock_source["path"])
        clock = manifest.parent
        capture = clock.parent / "fitting"
        score_path = clock.parent / "fitting-verdict.json"
        score = read_pinned(score_path, digest(score_path))
        identity = read_pinned(capture / "source.json", score["capture_source_sha256"])
        recorded = read_pinned(capture / "summary.json", score["capture_sha256"])
        review = read_pinned(manifest, clock_source["sha256"])["review"]
        takes = {row["id"]: row for row in recorded["rows"]}
        catalog = word_catalog(clock)
        ctc, whisper = read_clocks(clock, catalog)
        styles = {row["id"]: row["style"] for row in score["rows"]}
        if (identity["graded_split"] != "train" or score["split"] != "train" or len(review) != expected
                or len(takes) != expected or {row["parent"] for row in review} != takes.keys()
                or identity["voice_sha256"] != fit["voice_sha256"]
                or identity["upstream_commit"] != fit["native_source_revision"]):
            raise ValueError("The fitting capture and published component have different identities")
        inputs[cohort] = {"capture_sha256": score["capture_sha256"], "score_sha256": digest(score_path)}

        for key, row in takes.items():
            case, grade = key.rsplit("-", 1)
            entry, other = catalog[key], third.pop((cohort, key))
            checksum = row["waveform_sha256"]
            if (not row["native_replay_exact"] or entry["text"] != row["tagged_text"]
                    or not checksum == entry["waveform_sha256"] == ctc[key]["hash"] == whisper[key]["input_sha256"]
                    == other["sha256"]):
                raise ValueError(f"The archive or word clocks changed for {key}")
            pcm = pcm16(clock / entry["file"], checksum)
            tail = final_activity(pcm, entry["text"], ctc[key], whisper[key], other)
            alignment = row["text_alignment"]
            suffix = punctuation_suffix(alignment["token_ids"], tokenizer, fit["cue_token"])
            cursor = np.asarray(alignment["pre_step_cursors"])
            path = capture / f"{key}.safetensors"
            if digest(path) != row["latent_sha256"]:
                raise ValueError(f"Original latent changed for {key}")
            frames = load_file(path)["frames"].float().numpy()
            if frames.shape != (len(cursor), len(weights)) or not np.isfinite(frames).all():
                raise ValueError(f"Invalid native previous-frame history for {key}")
            positions, scores = archived_punctuation_scores(frames, cursor, suffix, weights,
                                                           model["weights"][0], model["bias"])
            triggered = positions[scores >= threshold]
            rows.append({
                "cohort": cohort, "id": key, "style": styles[case], "grade": grade,
                "duration_s": len(pcm) / 24000, "tail": tail, "punctuation_frames": len(positions),
                "frames_on_last_spoken_token": int(np.count_nonzero(cursor == suffix[0] - 1)) if suffix else 0,
                "first_punctuation_s": native_seconds(int(positions[0])) if len(positions) else None,
                "first_trigger_s": native_seconds(int(triggered[0])) if len(triggered) else None,
                "triggered_frames": triggered.tolist(),
                "peak_punctuation_score": float(scores.max()) if len(scores) else None,
                "waveform_sha256": checksum,
                **({"readiness_frames": archived_readiness(frames, cursor, suffix, len(alignment["token_ids"]), readiness)}
                   if readiness else {}),
            })
            if len(rows) % 12 == 0 or len(rows) == 276:
                print(f"audited {len(rows)}/276", flush=True)
    if third:
        raise ValueError("Unregistered fitting transcripts")

    groups = {}
    for arm in ("stock", "zero", "light", "strong"):
        selected = [row for row in rows if row["grade"] == arm]
        long = [row for row in selected if row["tail"] and row["tail"]["active_s"] >= .2]
        groups[arm] = {
            "takes": len(selected), "word_timed_ends": sum(row["tail"] is not None for row in selected),
            "long_active_tail": len(long), "long_tail_styles": dict(Counter(row["style"] for row in long)),
            "model_triggers": sum(row["first_trigger_s"] is not None for row in selected),
            "long_tails_with_trigger": sum(row["first_trigger_s"] is not None for row in long),
        }
        if readiness:
            groups[arm]["readiness"] = {
                objective: {
                    "triggers": sum(bool(row["readiness_frames"][objective]) for row in selected),
                    "long_tails_with_trigger": sum(bool(row["readiness_frames"][objective]) for row in long),
                    "before_supported_last_word_end": sum(
                        bool(row["readiness_frames"][objective]) and row["tail"] is not None
                        and native_seconds(row["readiness_frames"][objective][0]) < row["tail"]["last_end_s"]
                        for row in selected
                    ),
                }
                for objective in readiness
            }
    write_json(args.out, {
        "scope": "Fitting-only archived classifier scores and waveform activity. Native generation is separate.",
        "plan_sha256": args.plan_sha256, "recognition_sha256": args.recognition_sha256,
        "published_punctuation_sha256": args.punctuation_sha256, "inputs": inputs, "arms": groups, "rows": rows,
        **({"readiness_sha256": readiness_pins} if readiness else {}),
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("plan", "recognition", "tokenizer", "punctuation", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("plan-sha256", "recognition-sha256", "punctuation-sha256"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--readiness", nargs=2, metavar=("FIT", "SHA256"), action="append", default=[])
    audit(cli.parse_args())
