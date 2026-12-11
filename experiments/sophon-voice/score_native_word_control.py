"""Score original native word-control waveforms on frozen timings, words, and voice."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import re
from statistics import median

import numpy as np

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_word_prominence import measure_audio, measure_pair
from score_shared_talker import WaveformScorer


ARMS = (0, 50, 100, 150)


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
    for arm in ARMS:
        folder = args.evaluation.parent / "audio" / str(arm)
        summary, metadata = folder / "summary.json", folder / "source.json"
        proof = json.loads(summary.read_bytes())
        contract = json.loads(metadata.read_bytes())
        emitted = {row["id"]: row for row in proof["rows"]}
        if (proof["completed"] != len(text) or proof["replay_exact"] != len(text)
                or len(emitted) != len(proof["rows"]) or set(emitted) != set(text)
                or contract["word_control_strength"] != arm / 100 or contract["panel_sha256"] != plan["panel_sha256"]
                or contract["voice_sha256"] != args.voice_sha256 or contract["word_control_fit_sha256"] != args.fit_sha256
                or any(row["tagged_text"] != text[key] or row["language"] != "en" for key, row in emitted.items())):
            raise ValueError(f"word-control strength {arm} differs from the frozen evaluation")
        source.append({key: value for key, value in contract.items() if key != "word_control_strength"})
        pins[arm] = {"source": digest(metadata), "summary": digest(summary)}
        rows.update({(arm, key): {**row, "path": folder / f"{key}.wav"} for key, row in emitted.items()})
    if any(settings != source[0] for settings in source[1:]):
        raise ValueError("native word-control arms changed render settings")
    return rows, pins


def compare_pair(pair, scores, acoustic):
    key = pair["case"]
    plain = scores[0, f"{key}-plain"]
    signal = {arm: scores[arm, f"{key}-marked"] for arm in ARMS}
    output = {"case": key, "target": pair["control_target"], "plain_exact": all(
        scores[arm, f"{key}-plain"]["waveform_sha256"] == plain["waveform_sha256"] for arm in ARMS),
        "lexical": signal, "target_words": len(re.findall(r"\w+", signal[0]["reference"].casefold())), "locally_timed": {}}
    spans = {"neutral": plain["context_spans"]}
    for arm, take in signal.items():
        if spans["neutral"] is None or take["context_spans"] is None:
            continue
        layout = {"neutral": plain["waveform_sha256"], "directed": take["waveform_sha256"],
                  "target_indices": pair["target_indices"],
                  "word_clocks": {**spans, "directed": take["context_spans"]}}
        details, delta = measure_pair(layout, acoustic)
        output["locally_timed"][arm] = {"contrast": delta, "measures": details}
    timed = output["locally_timed"]
    if set(timed) == set(ARMS):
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


def score(args):
    plan = read_pinned(args.evaluation, args.evaluation_sha256)
    text = {key: source for key, _, source in read_pinned(args.evaluation.parent / "panel.json", plan["panel_sha256"])}
    proof, pins = captures(args, plan, text)
    args.out.mkdir(mode=0o700)
    scorer = WaveformScorer(args)
    (args.out / "ready").touch()
    known = {pair["case"]: pair for pair in plan["pairs"]}
    cache, scores, tasks = {}, {}, {}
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
        scores[arm, case] = {**observation, "reference": reference, "context_spans": aligned}
        if aligned:
            task = tasks.setdefault(waveform_sha, (waveform_sha, path, waveform_sha, row["replay_samples"], set()))
            task[-1].update(aligned)
        print(f"progress {index}/{2 * len(proof)} recognition {arm}/{case}", flush=True)
    acoustic = {}
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        for index, (name, result) in enumerate(pool.map(measure_audio, tasks.values()), 1):
            acoustic[name] = result
            print(f"progress {len(proof) + index}/{len(proof) + len(tasks)} acoustics {name}", flush=True)
    rows = [compare_pair(pair, scores, acoustic) for pair in plan["pairs"]]
    summaries = {}
    for arm in ARMS:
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
    write_json(args.out / "summary.json", {"scope": "Actor- and script-disjoint emitted original Talker word-control development",
                                           "evaluation_sha256": args.evaluation_sha256, "fit_sha256": args.fit_sha256,
                                           "arm_receipts": pins, "arms": summaries, "pairs": len(rows),
                                           "plain_exact_pairs": sum(row["plain_exact"] for row in rows),
                                           "ordered_steps": sum(row.get("ordered_steps", 0) for row in rows),
                                           "steps_with_timing": sum("graded_projection" in row for row in rows) * 3,
                                           "registered_steps": len(rows) * 3, "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("evaluation", "fit", "asr", "voice", "speaker-model", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("evaluation", "fit", "asr", "voice", "speaker-model"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--asr-device", choices=("cpu", "cuda"), required=True)
    args = cli.parse_args()
    read_pinned(args.fit, args.fit_sha256)
    score(args)
