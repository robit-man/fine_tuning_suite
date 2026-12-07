"""Measure lexical retention and pre-word levels in paired native Talker streams."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

import soundfile

from audit_guarded_openings import opening
from audit_opening_breath import prefix_windows, read_pinned, words, write_json
from score_talker_endpoint_factorial import compare, lexical_metrics, read_lines, stage


ARMS = ("stock", "breath-strength-50")
SIZES = {"one_word": 32, "conversation": 48, "plain": 16, "internal_breath": 8,
         "opening_other_cue": 8, "terminal_cue": 8, "known_regression": 2}
TIMING_TOLERANCE_S = .20


def verify_panel(panel):
    cases = panel["cases"]
    if (panel["candidate"]["leading_breath_percent"] != 50
            or Counter(case["cohort"] for case in cases) != SIZES
            or len({tuple(words(case["reference"])) for case in cases}) != len(cases)
            or len({case["id"] for case in cases}) != len(cases)):
        raise ValueError("the registered fixed-strength panel is incomplete or duplicated")
    for case in cases:
        opening_cohort = case["cohort"] in {"one_word", "conversation", "known_regression"}
        terms = words(case["reference"])
        if (not terms or case["role"] != ("opening" if opening_cohort else "control")
                or case["text"].startswith("[breath] ") != opening_cohort
                or (opening_cohort and case["text"].removeprefix("[breath] ") != case["reference"])
                or (case["cohort"] in {"one_word", "known_regression"} and len(terms) != 1)):
            raise ValueError(f"incorrect registration for {case['id']}")


def verify_applications(root, panel):
    applications = {}
    for arm in ARMS:
        folder = root / arm
        traces = [json.loads(line.removeprefix("LEADING_BREATH "))
                  for line in (folder / "worker.log").read_text().splitlines() if line.startswith("LEADING_BREATH ")]
        if any(event["percent"] != 50 for event in traces):
            raise ValueError("unexpected opening-breath strength in native capture")
        requests = {row["case"]: row for row in read_lines(folder / f"{arm}.jsonl")}
        counts = {}
        for case in panel["cases"]:
            request = requests[case["id"]]
            start = request["started_at"]
            end = start + request["end_seconds"]
            counts[case["id"]] = sum(start <= event["monotonic"] <= end for event in traces)
        applications[arm] = counts
    write_json(root / "compiled-cues.json", applications)
    if any(bool(applications["stock"][case["id"]])
           or bool(applications[ARMS[1]][case["id"]]) != (case["role"] == "opening") for case in panel["cases"]):
        raise ValueError("the native worker changed cues outside the registered openings or failed to compile them")


def opening_clock(root, arm, reference, whisper, ctc):
    first = []
    for spans in (whisper["words"], ctc["word_spans"]):
        if not spans or words(spans[0]["word"]) != reference[:1]:
            return None
        first.append((spans[0]["start_s"], spans[0]["end_s"]))
    if any(abs(a - b) > TIMING_TOLERANCE_S for a, b in zip(*first, strict=True)):
        return None
    start = min(span[0] for span in first)
    end = min(span[1] for span in first)
    audio, rate = soundfile.read(root / arm["file"], dtype="float32")
    if not 0 <= start < end <= len(audio) / rate or len(audio) < .02 * rate:
        return None
    levels = prefix_windows(audio, rate, start, end)
    return {"first_word_onset_s": start, "relative_prefix_rms_db": levels["relative_db"] if levels else None}


def score(root, catalog, whisper, ctc):
    if (catalog["whisper_sha256"] != whisper["catalog_sha256"]
            or catalog["ctc_sha256"] != ctc["input_sha256"]):
        raise ValueError("recognizers scored different waveform catalogs")
    w = {row["id"]: row for row in whisper["rows"]}
    c = {row["parent"]: row for row in ctc["rows"]}
    expected = {arm["score_id"] for case in catalog["cases"] for arm in case["arms"].values()}
    if len(w) != len(whisper["rows"]) or len(c) != len(ctc["rows"]) or w.keys() != c.keys() or w.keys() != expected:
        raise ValueError("both recognizers must cover every registered waveform")

    groups = defaultdict(list)
    for case in catalog["cases"]:
        reference = words(case["reference"])
        if case["arms"].keys() != set(ARMS):
            raise ValueError("a registered case is missing a strength arm")
        for arm in case["arms"].values():
            key = arm["score_id"]
            arm.update(lexical_metrics(root, arm, reference, w[key], c[key]))
            arm["both_full"] = not any(arm["edits"].values())
            arm["either_first_unrecovered"] = any(
                opening(reference, transcript)["status"] == "first_word_unrecovered"
                for transcript in arm["transcripts"].values()
            )
            arm["opening_clock"] = opening_clock(root, arm, reference, w[key], c[key]) if case["role"] == "opening" else None
        groups[case["cohort"]].append(case)
        if case["cohort"] != "known_regression":
            groups["unseen_" + case["role"]].append(case)
    if {group: len(groups[group]) for group in SIZES} != SIZES:
        raise ValueError("incomplete registered cohort totals")
    write_json(root / "breath-strength-results.json", {
        "scope": "Original native Talker and Suite speech client. Digital PCM and independent ASR timing estimates.",
        "panel_sha256": catalog["panel_sha256"],
        "totals": {group: summarize(cases) for group, cases in groups.items()},
        "cases": catalog["cases"],
    })


def summarize(cases):
    counts = {arm: Counter() for arm in ARMS}
    pairs = Counter()
    times = defaultdict(list)
    for case in cases:
        for label, arm in case["arms"].items():
            counts[label].update({key: int(arm[key]) for key in ("both_first", "both_full", "either_first_unrecovered")})
            counts[label].update({decoder + "_edits": edits for decoder, edits in arm["edits"].items()})
        stock, candidate = (case["arms"][name] for name in ARMS)
        paired = compare(stock, candidate)
        pairs.update({key: int(paired[key]) for key in ("frames_exact", "schedule_exact", "pcm_exact",
                                                        "both_first_lost", "both_first_gained")})
        times["duration_ms_delta"].append(paired["duration_ms_delta"])
        times["first_pcm_ms_delta"].append(paired["first_pcm_ms_delta"])
        left, right = stock["opening_clock"], candidate["opening_clock"]
        if left and right:
            times["first_word_onset_s_delta"].append(right["first_word_onset_s"] - left["first_word_onset_s"])
            if left["relative_prefix_rms_db"] is not None and right["relative_prefix_rms_db"] is not None:
                times["relative_prefix_rms_db_delta"].append(right["relative_prefix_rms_db"] - left["relative_prefix_rms_db"])
    return {"cases": len(cases), "arms": counts, "matched": pairs,
            "timing_and_acoustic_proxies": {key: {"pairs": len(values), "median": median(values)}
                                            for key, values in times.items()}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("stage", "score"))
    cli.add_argument("--root", type=Path, required=True)
    for name in ("panel", "catalog", "whisper", "ctc"):
        cli.add_argument(f"--{name}", nargs=2, metavar=("FILE", "SHA256"))
    args = cli.parse_args()

    def read(name):
        pair = getattr(args, name)
        if pair is None:
            cli.error(f"--{name} is required for {args.phase}")
        return read_pinned(Path(pair[0]), pair[1])

    if args.phase == "stage":
        panel = read("panel")
        verify_panel(panel)
        verify_applications(args.root, panel)
        stage(args.root, panel, args.panel[1], arms=ARMS)
    else:
        score(args.root, read("catalog"), read("whisper"), read("ctc"))
