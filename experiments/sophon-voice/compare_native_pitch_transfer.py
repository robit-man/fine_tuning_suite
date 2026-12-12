"""Compare teacher-forced and emitted word pitch on the same registered prompts."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_delivery_word_pitch import MATERIAL_SEMITONES, word_pitch
from prepare_talker_word_alignment import anchors_on_reference
from score_delivery_word_pitch import measure, spans_for
from score_native_delivery import capture_rows


ARMS = ("stock", "0", "50", "100", "150")
LEVELS = ("0", "50", "100", "150")
MIN_MOVEMENT_ST = .1


def capture_observations(args, plan):
    recordings, observed, arms = {}, {}, defaultdict(list)
    scores = {
        "stock": read_pinned(args.stock_score, args.stock_score_sha256),
        "candidate": read_pinned(args.candidate_score, args.candidate_score_sha256),
    }
    for setting in ("native_settings", "asr_sha256", "speaker_model_sha256", "asr_device", "asr_compute_type"):
        if scores["stock"][setting] != scores["candidate"][setting]:
            raise ValueError(f"stock and controlled speech differ on {setting}")
    for phase, score in scores.items():
        renders, settings, pins = capture_rows(args.registration.parent, plan, phase, args.voice_sha256,
                                               score["fit_sha256"], score["condition_sha256"])
        if (score["phase"] != phase or score["registration_sha256"] != args.registration_sha256
                or score["captures"] != pins or score["native_settings"] != settings or len(score["rows"]) != len(renders)):
            raise ValueError(f"{phase} recognition does not bind the registered waveform")
        for row in score["rows"]:
            key = row["style"], row["case"], row["arm"]
            signal = renders[key]
            if key in observed or signal["waveform_sha256"] != row["waveform_sha256"]:
                raise ValueError("ambiguous or mismatched waveform score")
            lexical = words(row["reference"])
            spans = [dict(span, word=term, posterior_mean=1.) for span in row["words"] for term in words(span["word"])]
            observed[key] = lexical, anchors_on_reference(lexical, {"word_spans": spans})
            arm, identifier = row["arm"], row["case"]
            arms[arm].append(row)
            recordings[key] = signal["path"], signal["waveform_sha256"], signal["replay_samples"]
            if arm == "0" and identifier not in plan["cases"]:
                raise ValueError("zero-strength confirmation lies outside the registered training prompts")
    baseline = {(row["style"], row["case"]): row for row in arms["stock"]}
    quality = {}
    for arm, rows in arms.items():
        pairs = [(baseline[row["style"], row["case"]], row) for row in rows]
        quality[arm] = {
            "cases": len(rows), "word_edits": sum(row["word_edits"] for row in rows),
            "reference_words": sum(row["reference_words"] for row in rows),
            "median_clone_cosine": median(row["baked_voice_cosine"] for row in rows),
            "median_clone_cosine_delta": median(row["baked_voice_cosine"] - stock["baked_voice_cosine"]
                                                for stock, row in pairs),
            "word_edits_increased": sum(row["word_edits"] > stock["word_edits"] for stock, row in pairs),
            "word_edits_decreased": sum(row["word_edits"] < stock["word_edits"] for stock, row in pairs),
        }
    quality["zero_pcm_matches"] = sum(recordings[(style, case, "stock")][1] == item[1]
                                      for (style, case, arm), item in recordings.items() if arm == "0")
    return recordings, observed, quality, scores["candidate"]["fit_sha256"]


def read_emitted(panel, recordings, observed):
    contexts, windows, missing = [], defaultdict(set), []
    for context in panel["rows"]:
        style, case, index = context["style"], context["case"], context["word_index"]
        measured = {}
        for arm in ARMS:
            key = style, case, arm
            lexical, aligned = observed[key]
            if lexical[index-1:index+2] != context["words"]:
                raise ValueError("registered pitch context has a different spoken-word neighborhood")
            span = spans_for(aligned, index, recordings[key][2] / 24000)
            if span is None:
                missing.append({"case": case, "word_index": index, "arm": arm, "reason": "alignment"})
            else:
                windows[key].update(span)
                measured[key] = span
        contexts.append((context, measured))
    audio = measure(recordings, windows)
    rows = []
    for context, measured in contexts:
        levels, aligned_windows = {}, {}
        for key, spans in measured.items():
            result = word_pitch([audio[key][span] for span in spans])
            if result is None:
                missing.append({"case": context["case"], "word_index": context["word_index"], "arm": key[2],
                                "reason": "voicing"})
            else:
                levels[key[2]] = result["relative_semitones"]
                aligned_windows[key[2]] = spans
        rows.append({"case": context["case"], "style": context["style"], "script_sha256": context["script_sha256"],
                     "word_index": context["word_index"], "target_st": context["pitch"]["directed"]["relative_semitones"],
                     "emitted_st": levels, "emitted_word_windows_s": aligned_windows})
    return rows, missing


def summarize(paired, key):
    deltas = []
    direction, meaningful, ordered, comparable_steps = 0, 0, 0, 0
    for item in paired:
        result = item[key]
        initial, unit, target = result["0"], result["100"], item["target_st"]
        change, movement = target - initial, unit - initial
        deltas.append(abs(unit - target) - abs(initial - target))
        if abs(change) >= MATERIAL_SEMITONES:
            meaningful += 1
            direction += int(change * movement > 0 and abs(movement) >= MIN_MOVEMENT_ST)
            for left, right in zip(LEVELS, LEVELS[1:]):
                if left in result and right in result:
                    delta = result[right] - result[left]
                    ordered += int(change * delta > 0 and abs(delta) >= MIN_MOVEMENT_ST)
                    comparable_steps += 1
    return {"contexts": len(deltas), "closer": sum(delta < -1e-8 for delta in deltas),
            "median_error_change_st": median(deltas) if deltas else None, "correct_direction": direction,
            "direction_contexts": meaningful, "ordered_levels": ordered, "comparable_level_steps": comparable_steps}


def run(args):
    plan = read_pinned(args.registration, args.registration_sha256)
    panel = read_pinned(args.pitch_panel, args.pitch_panel_sha256)
    teacher = read_pinned(args.teacher, args.teacher_sha256)
    if (panel["registration_sha256"] != args.registration_sha256
            or teacher["registration_sha256"] != args.registration_sha256
            or teacher["pitch_panel_sha256"] != args.pitch_panel_sha256
            or teacher["stock_score_sha256"] != args.stock_score_sha256
            or teacher["candidate_score_sha256"] != args.candidate_score_sha256):
        raise ValueError("require matching human and teacher-forced pitch registrations")
    recordings, observed, quality, capture_fit = capture_observations(args, plan)
    if teacher["fit_sha256"] != capture_fit:
        raise ValueError("the teacher-forced and emitted speech used different conditions")
    rows, omitted = read_emitted(panel, recordings, observed)
    teacher_rows = {(row["case"], row["word_index"]): row for row in teacher["rows"]}
    estimates = {(row["case"], row["word_index"]): row for row in teacher["emitted_estimator"]}
    paired, estimator_pairs = [], []
    for row in rows:
        key = row["case"], row["word_index"]
        reference = teacher_rows.get(key)
        if reference is not None:
            if abs(reference["target_st"] - row["target_st"]) > 1e-4:
                raise ValueError("the two pitch paths disagree on the human target")
            row["teacher_st"] = {"0": reference["stock_st"], **reference["strengths_st"]}
            if all(arm in row["emitted_st"] for arm in LEVELS):
                paired.append(row)
            stock_pcm = recordings[row["style"], row["case"], "stock"][1]
            zero_pcm = recordings[row["style"], row["case"], "0"][1]
            if key in estimates and stock_pcm == zero_pcm and {"0", "100"} <= row["emitted_st"].keys():
                estimate = estimates[key]
                row["emitted_estimator_st"] = {"0": estimate["stock_st"], "100": estimate["unit_st"]}
                estimator_pairs.append(row)
    write_json(args.out, {
        "scope": "Training-prompt diagnostic. Teacher F0 estimator on recovery frames and pYIN on native emitted speech.",
        "registration_sha256": args.registration_sha256, "pitch_panel_sha256": args.pitch_panel_sha256,
        "source_sha256": digest(Path(__file__)),
        "teacher_sha256": args.teacher_sha256, "stock_score_sha256": args.stock_score_sha256,
        "candidate_score_sha256": args.candidate_score_sha256, "registered_contexts": len(rows),
        "quality": quality, "shared_contexts": len(paired),
        "teacher": summarize(paired, "teacher_st"), "emitted": summarize(paired, "emitted_st"),
        "same_estimator_comparison": {
            "teacher": summarize(estimator_pairs, "teacher_st"),
            "emitted_estimator": summarize(estimator_pairs, "emitted_estimator_st"),
            "emitted_pcm": summarize(estimator_pairs, "emitted_st"),
        },
        "native_replay_misses": teacher["native_replay_misses"],
        "teacher_unvoiced_reference": teacher["unvoiced_reference"], "emitted_exclusions": omitted, "rows": rows,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for source in ("registration", "pitch-panel", "teacher", "stock-score", "candidate-score"):
        cli.add_argument(f"--{source}", type=Path, required=True)
        cli.add_argument(f"--{source}-sha256", required=True)
    cli.add_argument("--voice-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
