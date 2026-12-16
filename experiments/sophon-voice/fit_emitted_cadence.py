"""Select signed decoder strengths using fitting-only original-level PCM and both word clocks."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations
from math import log
from pathlib import Path
from statistics import mean, median

from admit_whisper_word_pairs import MIN_COVERAGE, MIN_WORDS, supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from compare_native_expression import read_clocks, word_catalog
from score_signed_native_advance import ARMS, CLOCKS, LEVELS, PACE, STRENGTH_GATE, TAIL_GATE_S, bounds, waveform_measurements
from score_signed_native_advance import clock_inputs as stage_protected
from score_signed_native_advance import score as score_protected
from training_suite.evals.transcription import word_error_counts


def catalog(root, replay, *, include_controls=False):
    records = {}
    for row in replay["rows"]:
        if row["arms"]["zero"]["sha256"] != row["arms"]["stock"]["sha256"]:
            raise ValueError("Emitted-fit zero controls must preserve original PCM")
        for arm, take in row["arms"].items():
            file = f"render/{take['file']}"
            if digest(root / file) != take["sha256"]:
                raise ValueError(f"Rendered fitting audio changed: {file}")
            if include_controls or arm not in ("stock", "zero"):
                key = f"{row['id']}-{arm}"
                records[key] = {"id": key, "text": row["text"], "file": file, "samples": take["samples"],
                                "waveform_sha256": take["sha256"], "sample_rate_hz": 24000,
                                "language": "en", "max_arrival_gap_ms": None}
    return records


def protected_panel(args, replay, records):
    panel = read_pinned(args.panel, args.panel_sha256)
    registered = {row["id"]: row["text"] for row in panel}
    if (replay["purpose"] != "protected" or len(registered) != len(panel)
            or registered != {row["id"]: row["text"] for row in replay["rows"]}
            or set(records) != {f"{key}-{arm}" for key in registered for arm in ARMS}):
        raise ValueError("Use the complete reserved and protected cadence panel")
    return panel


def stage(root, records):
    write_json(root / "whisper-input.json", {"cases": list(records.values())})
    write_json(root / "ctc-input.json", {"review": [
        {"parent": row["id"], "speaker": "default", "annotation": row["text"], "review_stratum": "fitting",
         "playback": {"file": row["file"], "sha256": row["waveform_sha256"]}} for row in records.values()]})


def duration_change(stock, candidate, clock, index):
    start, end = bounds(stock[index], clock)
    left, right = bounds(candidate[index], clock)
    return log((right - left) / (end - start))


def measure(path, wave_hash, text, a, b):
    if not wave_hash == a["hash"] == b["input_sha256"]:
        raise ValueError("Rendered PCM and both independent word clocks must match")
    edits = [word_error_counts(text, hypothesis)[0] for hypothesis in (a["decoded"], b["transcript"])]
    spans = supported_words(text, a, b)
    acoustic = waveform_measurements(path, a, b, words(text), spans)
    return edits, spans, acoustic


def measurements(args, replay, records, targets):
    if word_catalog(args.root) != records:
        raise ValueError("Both clocks must use the exact rendered calibration catalog")
    fit_ctc, fit_whisper = read_clocks(args.root, records)
    stock_catalog = word_catalog(args.native / "clock")
    stock_ctc, stock_whisper = read_clocks(args.native / "clock", stock_catalog)
    labels = defaultdict(lambda: defaultdict(dict))
    for item in targets["rows"]:
        labels[item["native"]["id"]][item["pace"]][item["word_index"]] = item
    if {row["id"] for row in replay["rows"]} != set(labels) or set(stock_catalog) != set(labels):
        raise ValueError("The calibration cohort must equal the original signed native fitting cohort")
    result = []
    for reading in replay["rows"]:
        key, text = reading["id"], reading["text"]
        stock = reading["arms"]["stock"]
        stock_audio = args.root / "render" / stock["file"]
        baseline, stock_spans, stock_audio_measures = measure(stock_audio, stock["sha256"], text,
                                                             stock_ctc[key], stock_whisper[key])
        joined = {}
        for pace in PACE:
            native_targets = labels[key][pace]
            if any(item["native"]["waveform_sha256"] != stock["sha256"] for item in native_targets.values()):
                raise ValueError("Emitted curve must use the original sound that timed the fitting words")
            arms = {}
            for arm, take in reading["arms"].items():
                if not arm.startswith(pace + "-"):
                    continue
                name = f"{key}-{arm}"
                recognized = measure(args.root / "render" / take["file"], take["sha256"], text,
                                     fit_ctc[name], fit_whisper[name])
                arms[arm] = recognized
            # Freeze support across every candidate in this direction before ranking a schedule.
            common = sorted(set.intersection(set(native_targets), set(stock_spans),
                                             *(set(spans) for _, spans, _ in arms.values())))
            quality = len(common) >= max(MIN_WORDS, len(native_targets) * MIN_COVERAGE)
            events = {}
            for arm, (edits, spans, acoustics) in arms.items():
                deltas = {clock: [duration_change(stock_spans, spans, clock, index) for index in common]
                          for clock in CLOCKS}
                tail_a, tail_b = stock_audio_measures["tail_active_s"], acoustics["tail_active_s"]
                events[arm] = {"word_edits": edits, "new_word_checks": sum(a > b for a, b in zip(edits, baseline, strict=True)),
                               "tail_supported": tail_a is not None and tail_b is not None,
                               "added_excessive_tail": tail_a is not None and tail_b is not None and tail_b - tail_a > TAIL_GATE_S,
                               "tail_active_s": tail_b, "changes": deltas}
            joined[pace] = {"supported": quality, "indices": common, "possible_words": len(native_targets),
                            "encoded_targets": {clock: [native_targets[index]["signed_target_log_ratio"][clock]
                                                         for index in common] for clock in CLOCKS},
                            "stock_tail_active_s": stock_audio_measures["tail_active_s"], "arms": events}
        result.append({"id": key, "text": text, "text_sha256": reading["text_sha256"], "pace": joined})
    return result


def rank(rows, pace, options):
    ranked = []
    sign = -1 if pace == "fast" else 1
    for arms in combinations(options, len(LEVELS)):
        totals = Counter()
        errors = []
        for row in rows:
            group = row["pace"][pace]
            takes = [group["arms"][arm] for arm in arms]
            totals["additional_word_checks"] += sum(take["new_word_checks"] for take in takes)
            totals["tail_supported"] += sum(take["tail_supported"] for take in takes)
            totals["added_excessive_tails"] += sum(take["added_excessive_tail"] for take in takes)
            if not group["supported"]:
                continue
            totals["supported_scripts"] += 1
            errors_by_script = []
            for clock in CLOCKS:
                changes = [take["changes"][clock] for take in takes]
                response = [median(values) for values in changes]
                totals["ordered_steps"] += sum(sign * (b - a) > 1e-6 for a, b in zip([0., *response], response))
                target = group["encoded_targets"][clock]
                errors_by_script.extend(mean(abs(a - (percent / 100.) * b) for a, b in zip(level, target, strict=True))
                                        for percent, level in zip(LEVELS, changes, strict=True))
            errors.append(mean(errors_by_script))
        steps = len(rows) * len(CLOCKS) * len(LEVELS)
        tails = len(rows) * len(LEVELS)
        eligible = (totals["ordered_steps"] >= STRENGTH_GATE * steps and not totals["additional_word_checks"]
                    and not totals["added_excessive_tails"] and totals["tail_supported"] >= MIN_COVERAGE * tails)
        ranked.append({"arms": arms, "script_mean_error": mean(errors) if errors else None,
                       "registered_steps": steps, "registered_tails": tails, "eligible": eligible,
                       **{key: totals[key] for key in ("additional_word_checks", "tail_supported", "added_excessive_tails",
                                                      "supported_scripts", "ordered_steps")}})
    return sorted(ranked, key=lambda row: (not row["eligible"], row["additional_word_checks"], row["added_excessive_tails"],
                                           -row["ordered_steps"], row["script_mean_error"] if row["script_mean_error"] is not None else float("inf")))


def fit(args, replay, records):
    targets = read_pinned(args.targets, args.targets_sha256)
    if (replay["purpose"] != "fitting" or replay["targets_sha256"] != args.targets_sha256
            or replay["capture_sha256"] != targets["native_capture_sha256"]):
        raise ValueError("Fit the schedule using only the frozen native timing anchors")
    rows = measurements(args, replay, records, targets)
    rankings = {pace: rank(rows, pace, [arm for arm in replay["ratios"] if arm.startswith(pace + "-")]) for pace in PACE}
    eligible = all(ranking[0]["eligible"] for ranking in rankings.values())
    selected = ({f"{pace}-{percent}": replay["ratios"][arm]
                 for pace, ranking in rankings.items() for percent, arm in zip(LEVELS, ranking[0]["arms"], strict=True)}
                if eligible else {})
    write_json(args.out or args.root / "calibration.json", {"scope": "Fitting-only original PCM with frozen common word support.",
               "eligible": eligible, "selected_ratios": selected, "targets_sha256": args.targets_sha256,
               "render_sha256": args.render_sha256, "clock_evidence_sha256": digest(args.root / "clock-evidence.sha256"),
               "voice_sha256": replay["voice_sha256"], "mask_sha256": replay["mask_sha256"],
               "transition_sha256": replay.get("transition_sha256"),
               **({"recovery_frames": replay["recovery_frames"]} if replay.get("recovery_frames") else {}),
               "strength_gate": STRENGTH_GATE, "rankings": rankings, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "fit", "prepare-protected", "score-protected"))
    for key in ("root", "native", "targets"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    for key in ("render", "targets"):
        parser.add_argument(f"--{key}-sha256", required=True)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--panel-sha256")
    parser.add_argument("--out", type=Path, help="Write a reproduced fitting decision beside the original receipt")
    args = parser.parse_args()
    replay = read_pinned(args.root / "render/summary.json", args.render_sha256)
    protected = args.action.endswith("-protected")
    records = catalog(args.root, replay, include_controls=protected)
    if protected:
        if args.panel is None or args.panel_sha256 is None:
            parser.error("Protected qualification requires a pinned reserved panel")
        panel = protected_panel(args, replay, records)
        if args.action == "prepare-protected":
            stage_protected(args.root, records)
        else:
            write_json(args.root / "cadence-score.json", score_protected(args.root, panel, records))
    elif args.action == "prepare":
        stage(args.root, records)
    else:
        fit(args, replay, records)
