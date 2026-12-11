"""Score original native word-control waveforms on frozen timings, words, and voice."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re
from statistics import median

import numpy as np

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_word_prominence import measure_audio, measure_pair
from score_shared_talker import WaveformScorer


ARMS = (0, 50, 100, 150)
ISOLATION = {"energy": {"relative_energy": 1., "pitch": 0.},
             "pitch": {"relative_energy": 0., "pitch": 1.}}


def context_spans(timed, context, seconds):
    transcript = [(token, span["start_s"], span["end_s"]) for span in timed for token in words(span["word"])]
    starts = [i for i in range(len(transcript) - len(context) + 1)
              if [item[0] for item in transcript[i:i + len(context)]] == context]
    if len(starts) != 1:
        return None
    spans = [(start, end) for _, start, end in transcript[starts[0]:starts[0] + len(context)]]
    return spans if all(0 <= start < end <= seconds for start, end in spans) else None


def captures(args, plan, text):
    rows, source, pins = {}, [], {}
    for arm in (*ARMS, *ISOLATION) if args.check_axes else ARMS:
        folder = args.evaluation.parent / "audio" / str(arm)
        summary, metadata = folder / "summary.json", folder / "source.json"
        proof = json.loads(summary.read_bytes())
        contract = json.loads(metadata.read_bytes())
        emitted = {row["id"]: row for row in proof["rows"]}
        strength = 1. if arm in ISOLATION else arm / 100
        if (proof["completed"] != len(text) or proof["replay_exact"] != len(text)
                or len(emitted) != len(proof["rows"]) or set(emitted) != set(text)
                or contract["word_control_strength"] != strength or contract["panel_sha256"] != plan["panel_sha256"]
                or contract["voice_sha256"] != args.voice_sha256 or contract["word_control_fit_sha256"] != args.fit_sha256
                or contract.get("word_control_explicit_strengths") != ISOLATION.get(arm)
                or any(row["tagged_text"] != text[key] or row["language"] != "en" for key, row in emitted.items())):
            raise ValueError(f"word-control strength {arm} differs from the frozen evaluation")
        source.append({key: value for key, value in contract.items()
                       if key not in ("word_control_strength", "word_control_explicit_strengths")})
        pins[arm] = {"source": digest(metadata), "summary": digest(summary)}
        waveform_mode = contract.get("waveform_mode", "native_capture")
        rows.update({(arm, key): {**row, "path": folder / f"{key}.wav", "waveform_mode": waveform_mode}
                     for key, row in emitted.items()})
    if any(settings != source[0] for settings in source[1:]):
        raise ValueError("native word-control arms changed render settings")
    return rows, pins


def compare_pair(pair, scores, acoustic, arms=ARMS):
    key = pair["case"]
    plain = scores[0, f"{key}-plain"]
    plain_arms = [scores[arm, f"{key}-plain"] for arm in arms]
    signal = {arm: scores[arm, f"{key}-marked"] for arm in arms}
    output = {"case": key, "target": pair["control_target"],
              "plain_exact": all(row["waveform_sha256"] == plain["waveform_sha256"] for row in plain_arms),
              "plain_native_latent_exact": all(row["latent_sha256"] == plain["latent_sha256"] for row in plain_arms),
              "plain_decoder_batches_exact": all(row["decoder_batches"] == plain["decoder_batches"] for row in plain_arms),
        "lexical": signal, "target_words": len(re.findall(r"\w+", signal[0]["reference"].casefold())), "locally_timed": {}}
    spans = {"neutral": plain["context_spans"]}
    for arm, take in signal.items():
        if spans["neutral"] is None or take["context_spans"] is None:
            continue
        layout = {"neutral": plain["waveform_sha256"], "directed": take["waveform_sha256"],
                  "target_indices": pair["target_indices"],
                  "word_clocks": {"neutral": list(map(tuple, spans["neutral"])),
                                  "directed": list(map(tuple, take["context_spans"]))}}
        details, delta = measure_pair(layout, acoustic)
        output["locally_timed"][arm] = {"contrast": delta, "measures": details}
    timed = output["locally_timed"]
    if all(arm in timed for arm in ARMS):
        names = [name for name in ("relative_power_db", "relative_pitch_semitones")
                 if pair["control_target"][name] is not None
                 and all(timed[arm]["contrast"][name] is not None for arm in ARMS)]
        origin = np.asarray([timed[0]["contrast"][name] for name in names])
        desired = np.asarray([pair["control_target"][name] for name in names]) - origin
        norm = float(desired @ desired)
        if norm > 1e-8:
            order = [float((np.asarray([timed[arm]["contrast"][name] for name in names]) - origin) @ desired / norm)
                     for arm in ARMS]
            output["graded_projection"] = order
            output["ordered_steps"] = sum(right > left for left, right in zip(order, order[1:]))
    return output


def axis_response(rows, arm, on_axis, off_axis):
    changes, neighboring_changes, directions = [], [], []
    for row in rows:
        timed = row["locally_timed"]
        if 0 not in timed or arm not in timed:
            continue
        base, tuned = timed[0]["contrast"], timed[arm]["contrast"]
        desired = row["target"][on_axis]
        if all(value is not None for value in (base[on_axis], tuned[on_axis], desired)):
            change = tuned[on_axis] - base[on_axis]
            changes.append(change)
            directions.append(change * (desired - base[on_axis]) > 0)
        if base[off_axis] is not None and tuned[off_axis] is not None:
            neighboring_changes.append(abs(tuned[off_axis] - base[off_axis]))
    return {"on_axis_metric": on_axis, "on_axis_pairs": len(changes), "direction_matches": sum(directions),
            "on_axis_median_change": median(changes) if changes else None,
            "off_axis_metric": off_axis, "off_axis_pairs": len(neighboring_changes),
            "off_axis_median_absolute_change": median(neighboring_changes) if neighboring_changes else None}


def applied_timing(pairs, scores, proof):
    errors = []
    registered = 0
    for pair in pairs:
        key = (100, f"{pair['case']}-marked")
        window = proof[key].get("controlled_span_s")
        if window is None:
            continue
        registered += 1
        spans = scores[key]["context_spans"]
        if spans is not None:
            first, last = pair["target_indices"][0], pair["target_indices"][-1]
            expected = spans[first][0], spans[last][1]
            errors.append([1000 * abs(applied - recognized) for applied, recognized in zip(window, expected, strict=True)])
    if not registered:
        return None
    return {"scope": "Unit-strength applied window against independently recognized target words",
            "registered": registered, "comparable": len(errors),
            "median_onset_error_ms": median(error[0] for error in errors) if errors else None,
            "median_offset_error_ms": median(error[1] for error in errors) if errors else None,
            "within_120_ms_both_boundaries": sum(max(error) <= 120 for error in errors)}


def recognize(args, plan, text, proof, pins):
    args.out.mkdir(mode=0o700, exist_ok=True)
    scorer = WaveformScorer(args)
    (args.out / "ready").touch()
    known = {pair["case"]: pair for pair in plan["pairs"]}
    cache, scores = {}, []
    for index, ((arm, case), row) in enumerate(proof.items(), 1):
        path = row["path"]
        reference = re.sub(r"</?strong>", "", text[case])
        waveform_sha = row["waveform_sha256"]
        key = (waveform_sha, reference)
        if key not in cache:
            count = len(re.findall(r"\w+", reference.casefold()))
            cache[key] = scorer.score(path, waveform_sha, reference, count, "en", row["audio_seconds"], timestamps=True)
        elif digest(path) != waveform_sha:
            raise ValueError("an alias of an already scored native waveform changed")
        observation = cache[key]
        context = known[case.rsplit("-", 1)[0]]["matched_context"]
        aligned = context_spans(observation["words"], context, row["replay_samples"] / 24000)
        scores.append({**observation, "arm": arm, "id": case, "reference": reference, "context_spans": aligned,
                       "latent_sha256": row["latent_sha256"], "decoder_batches": row["native_decoder_batches"]})
        print(f"progress {index}/{len(proof)} recognition {arm}/{case}", flush=True)
    write_json(args.out / "recognition.json", {"evaluation_sha256": args.evaluation_sha256, "fit_sha256": args.fit_sha256,
                                               "arm_receipts": {str(key): value for key, value in pins.items()},
                                               "voice_sha256": args.voice_sha256, "asr_sha256": args.asr_sha256,
                                               "speaker_model_sha256": args.speaker_model_sha256,
                                               "asr_compute_type": scorer.compute_type, "rows": scores})


def acoustics(args, plan, proof, pins):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("independent acoustic review requires explicit CPU scope")
    recognized = read_pinned(args.out / "recognition.json", args.recognition_sha256)
    if (recognized["evaluation_sha256"] != args.evaluation_sha256 or recognized["fit_sha256"] != args.fit_sha256
            or recognized["arm_receipts"] != {str(key): value for key, value in pins.items()}
            or recognized["voice_sha256"] != args.voice_sha256):
        raise ValueError("acoustic review requires recognition of these exact native waveforms")
    scores = {(row["arm"], row["id"]): row for row in recognized["rows"]}
    if len(scores) != len(recognized["rows"]) or set(scores) != set(proof):
        raise ValueError("recognition omitted a registered arm")
    tasks = {}
    for key, row in scores.items():
        source = proof[key]
        waveform_sha, aligned = row["waveform_sha256"], row["context_spans"]
        if waveform_sha != source["waveform_sha256"] or row["latent_sha256"] != source["latent_sha256"]:
            raise ValueError("recognized waveform or latent did not match its native receipt")
        if aligned:
            task = tasks.setdefault(waveform_sha, (waveform_sha, source["path"], waveform_sha,
                                                   source["replay_samples"], set()))
            task[-1].update(map(tuple, aligned))
    acoustic = {}
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        for index, (name, result) in enumerate(pool.map(measure_audio, tasks.values()), 1):
            acoustic[name] = result
            print(f"progress {index}/{len(tasks)} acoustics {name}", flush=True)
    arms = (*ARMS, *ISOLATION) if args.check_axes else ARMS
    rows = [compare_pair(pair, scores, acoustic, arms) for pair in plan["pairs"]]
    summaries = {}
    for arm in arms:
        errors = {}
        for key in plan["pairs"][0]["control_target"]:
            values = [(row["locally_timed"][arm]["contrast"][key], row["target"][key]) for row in rows
                      if arm in row["locally_timed"] and 0 in row["locally_timed"]]
            matched = [abs(actual - desired) for actual, desired in values if actual is not None and desired is not None]
            errors[key] = {"comparable": len(matched), "median_absolute": median(matched) if matched else None}
        summaries[arm] = {"reference_words": sum(row["target_words"] for row in rows),
                          "word_edits": sum(row["lexical"][arm]["word_edits"] for row in rows),
                          "median_clone_cosine_delta": median(row["lexical"][arm]["baked_voice_cosine"] -
                                                              row["lexical"][0]["baked_voice_cosine"] for row in rows),
                          "timed_pairs": sum(arm in row["locally_timed"] for row in rows), "acoustic_error": errors}
    axis_summary = {}
    if args.check_axes:
        energy, pitch = "relative_power_db", "relative_pitch_semitones"
        axis_summary = {"energy": axis_response(rows, "energy", energy, pitch),
                        "pitch": axis_response(rows, "pitch", pitch, energy)}
    write_json(args.out / "summary.json", {"scope": "Actor- and script-disjoint emitted original Talker word-control development",
                                           "waveform_mode": next(iter(proof.values()))["waveform_mode"],
                                           "word_clock": recognized.get("word_clock", "whisper_word_timestamps"),
                                           "evaluation_sha256": args.evaluation_sha256, "fit_sha256": args.fit_sha256,
                                           "recognition_sha256": args.recognition_sha256,
                                           "arm_receipts": pins, "arms": summaries, "pairs": len(rows),
                                           "plain_exact_pairs": sum(row["plain_exact"] for row in rows),
                                           "plain_native_latent_exact_pairs": sum(row["plain_native_latent_exact"] for row in rows),
                                           "plain_decoder_batches_exact_pairs": sum(row["plain_decoder_batches_exact"] for row in rows),
                                           "ordered_steps": sum(row.get("ordered_steps", 0) for row in rows),
                                           "steps_with_timing": sum("graded_projection" in row for row in rows) * 3,
                                           "registered_steps": len(rows) * 3, "isolated_axis_response": axis_summary,
                                           "applied_timing": applied_timing(plan["pairs"], scores, proof), "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    phase = cli.add_subparsers(dest="phase", required=True)
    recognition_cli = phase.add_parser("recognize")
    acoustic_cli = phase.add_parser("acoustics")
    for command in (recognition_cli, acoustic_cli):
        command.add_argument("--check-axes", action="store_true")
        for name in ("evaluation", "fit", "out"):
            command.add_argument(f"--{name}", required=True, type=Path)
        for name in ("evaluation", "fit", "voice"):
            command.add_argument(f"--{name}-sha256", required=True)
    for name in ("asr", "voice", "speaker-model"):
        recognition_cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("asr", "speaker-model"):
        recognition_cli.add_argument(f"--{name}-sha256", required=True)
    recognition_cli.add_argument("--asr-device", choices=("cpu", "cuda"), required=True)
    acoustic_cli.add_argument("--recognition-sha256", required=True)
    args = cli.parse_args()
    checkpoint = read_pinned(args.fit, args.fit_sha256)
    if args.check_axes and checkpoint.get("control_axes") != ["relative_energy", "pitch"]:
        raise ValueError("isolated-axis review requires the factored fit")
    plan = read_pinned(args.evaluation, args.evaluation_sha256)
    text = {key: source for key, _, source in read_pinned(args.evaluation.parent / "panel.json", plan["panel_sha256"])}
    proof, pins = captures(args, plan, text)
    if args.phase == "recognize":
        recognize(args, plan, text, proof, pins)
    else:
        acoustics(args, plan, proof, pins)
