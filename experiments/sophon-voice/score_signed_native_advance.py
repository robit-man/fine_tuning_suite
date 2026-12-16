"""Bind both word clocks and score signed native cadence on reserved prompts."""

from argparse import ArgumentParser
from collections import Counter
from math import log
from pathlib import Path
from statistics import median

import numpy as np
import soundfile

from admit_whisper_word_pairs import MIN_COVERAGE, MIN_WORDS, supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from compare_native_expression import read_clocks, word_catalog
from training_suite.evals.transcription import word_error_counts


PACE = ("fast", "slow")
CLOCKS = ("ctc", "whisper")
LEVELS = (50, 100, 150)
ARMS = ("stock", "zero", *(f"{pace}-{level}" for pace in PACE for level in LEVELS))
STRENGTH_GATE = .75
TAIL_GATE_S = 1.


def load_captures(root, cases, panel_sha):
    expected = {f"{row['id']}-{arm}": row["text"] for row in cases for arm in ARMS}
    captures = {}
    for arm in ("stock", "controlled"):
        scope = root / arm
        summary = read_pinned(scope / "summary.json", digest(scope / "summary.json"))
        source = read_pinned(scope / "source.json", digest(scope / "source.json"))
        if summary["replay_exact"] != summary["completed"] or source["panel_sha256"] != panel_sha:
            raise ValueError("The frozen evaluation requires exact native replay and the registered scripts")
        for take in summary["rows"]:
            key = take["id"]
            natural = arm == "stock"
            if (key in captures or key not in expected or natural != key.endswith("-stock")
                    or take["tagged_text"] != expected[key] or not take["native_replay_exact"]
                    or take["replay_sha256"] != take["waveform_sha256"]):
                raise ValueError(f"Unexpected native PCM or text for {key}")
            relative = f"{arm}/{key}.wav"
            if digest(root / relative) != take["waveform_sha256"]:
                raise ValueError(f"Changed original waveform for {key}")
            captures[key] = {"id": key, "text": expected[key], "file": relative,
                             "samples": take["replay_samples"], "sample_rate_hz": 24000,
                             "waveform_sha256": take["waveform_sha256"], "language": "en",
                             "max_arrival_gap_ms": None}
    if set(expected) != set(captures):
        raise ValueError("A registered pace condition is missing")
    return captures


def clock_inputs(root, captures):
    write_json(root / "whisper-input.json", {"cases": list(captures.values())})
    write_json(root / "ctc-input.json", {"review": [
        {"parent": take["id"], "speaker": "default", "annotation": take["text"],
         "review_stratum": "signed-cadence", "playback": {"file": take["file"], "sha256": take["waveform_sha256"]}}
        for take in captures.values()]})


def waveform_measurements(path, ctc, whisper, reference, spans):
    audio, rate = soundfile.read(path)
    if rate != 24000 or audio.ndim != 1 or soundfile.info(path).subtype != "PCM_16":
        raise ValueError("Expected original mono 24 kHz PCM16")
    tail = None
    a, b = ctc["word_spans"], whisper["words"]
    if a and b and a[-1]["word"] == reference[-1] and words(b[-1]["word"]) == reference[-1:]:
        last = max(a[-1]["end_s"], b[-1]["end_s"])
        extent = audio[round((last + .25) * rate):]
        width = rate // 50
        blocks = extent[:len(extent) // width * width].reshape(-1, width)
        tail = float((np.mean(blocks**2, axis=1) >= 1e-5).sum() * .020)
    steps = []
    for span in spans.values():
        location = round(span["start_s"] * rate)
        region = audio[max(0, location - 192):location + 192]
        if len(region) > 1:
            steps.append(float(np.max(abs(np.diff(region)))))
    return {"tail_active_s": tail, "onset_step_p95": float(np.percentile(steps, 95)) if steps else None}


def bounds(span, clock):
    if clock == "ctc":
        return span[clock]["start_s"], span[clock]["end_s"]
    return span[clock]


def ratios(original, candidate, indices, clock):
    word, gaps = [], []
    for index in indices:
        a, b = bounds(original[index], clock), bounds(candidate[index], clock)
        word.append(log((b[1] - b[0]) / (a[1] - a[0])))
        if index - 1 in indices:
            gap_a = .020 + max(0., a[0] - bounds(original[index - 1], clock)[1])
            gap_b = .020 + max(0., b[0] - bounds(candidate[index - 1], clock)[1])
            gaps.append(log(gap_b / gap_a))
    return median(word), median(gaps) if gaps else None


def ordered_response(spans, pace, denominator):
    names = [f"{pace}-{level}" for level in LEVELS]
    common = set.intersection(set(spans["stock"]), *(set(spans[name]) for name in names))
    output = {"supported_words": len(common), "registered_words": denominator, "paths": {}, "ordered_steps": 0}
    if len(common) < max(MIN_WORDS, denominator * MIN_COVERAGE):
        return output
    for clock in CLOCKS:
        observations = [ratios(spans["stock"], spans[name], sorted(common), clock) for name in names]
        response = [word for word, _ in observations]
        sign = -1 if pace == "fast" else 1
        output["paths"][clock] = {"word_log_ratios": response, "gap_log_ratios": [gap for _, gap in observations]}
        # A sub-millisecond arithmetic difference between identical clock counts is a tie.
        output["ordered_steps"] += sum((b - a) * sign > 1e-6 for a, b in zip([0., *response], response))
    return output


def score(root, cases, capture):
    catalog = word_catalog(root)
    if catalog != capture:
        raise ValueError("The CPU clocks must use the exact registered audio catalog")
    ctc, whisper = read_clocks(root, catalog)
    totals = Counter()
    result = []
    for row in cases:
        text = row["text"]
        reference = words(text)
        arms, spans = {}, {}
        for arm in ARMS:
            key = f"{row['id']}-{arm}"
            take = catalog[key]
            a, b = ctc[key], whisper[key]
            if a["hash"] != b["input_sha256"] or a["hash"] != take["waveform_sha256"]:
                raise ValueError("A word clock changed its source audio")
            spans[arm] = supported_words(text, a, b)
            arms[arm] = {**take, "word_edits": {"ctc": word_error_counts(text, a["decoded"])[0],
                                               "whisper": word_error_counts(text, b["transcript"])[0]},
                         **waveform_measurements(root / take["file"], a, b, reference, spans[arm])}
        original = arms["stock"]
        totals["exact_zero"] += arms["zero"]["waveform_sha256"] == original["waveform_sha256"]
        for arm in ARMS[2:]:
            candidate = arms[arm]
            for clock in CLOCKS:
                totals[f"additional_{clock}_checks"] += candidate["word_edits"][clock] > original["word_edits"][clock]
            old, new = (item["tail_active_s"] for item in (original, candidate))
            if old is not None and new is not None:
                totals["tail_supported"] += 1
                totals["added_excessive_tails"] += new - old > TAIL_GATE_S
        order = {pace: ordered_response(spans, pace, len(reference)) for pace in PACE}
        totals["ordered_steps"] += sum(response["ordered_steps"] for response in order.values())
        result.append({**row, "arms": arms, "order": order})
    pairs = len(cases) * (len(ARMS) - 2)
    steps = pairs * len(CLOCKS)
    totals.update({"registered_cases": len(cases), "registered_word_checks_per_clock": pairs,
                   "registered_steps": steps, "registered_tail_checks": pairs})
    gates = {"zero_pcm_identity": totals["exact_zero"] == len(cases),
             "ctc_word_retention": totals["additional_ctc_checks"] == 0,
             "whisper_word_retention": totals["additional_whisper_checks"] == 0,
             "ordered_timing_strength": totals["ordered_steps"] >= STRENGTH_GATE * steps,
             "no_added_excessive_tail": totals["added_excessive_tails"] == 0,
             "tail_alignment_coverage": totals["tail_supported"] >= MIN_COVERAGE * pairs}
    return {"scope": "Original native pre-speaker PCM, independent CTC and Whisper, and frozen source-disjoint prompts.",
            "eligible": all(gates.values()), "gates": gates, "totals": {key: totals[key] for key in (
                "exact_zero", "registered_cases", "additional_ctc_checks", "additional_whisper_checks",
                "registered_word_checks_per_clock", "ordered_steps", "registered_steps", "tail_supported",
                "added_excessive_tails", "registered_tail_checks")}, "rows": result}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--panel-sha256", required=True)
    args = parser.parse_args()
    panel = read_pinned(args.root / "panel.json", args.panel_sha256)
    sources = load_captures(args.root, panel, args.panel_sha256)
    if args.action == "prepare":
        clock_inputs(args.root, sources)
    else:
        write_json(args.root / "cadence-score.json", score(args.root, panel, sources))
