"""Compare the native opening cue cursor with independent first-word timing."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from audit_opening_breath import read_pinned, words, write_json


LABELS = ("plain/stock", "breath/stock", "plain/stop-consensus", "breath/stop-consensus")
MEL_FRAME_S = 0.02
MIN_POSTERIOR = 0.70
WORD_GUARD_S = 0.12
NATIVE_BREATH_TOKEN = "<|quad_start|>"


def confirmed_prefix(reference, independent, timed_words):
    """Find an unambiguous lexical prefix, allowing one recorded leading insertion."""
    target = reference[:2]
    observed = words(independent)
    if not target or not any(observed[i:i + len(target)] == target for i in range(2)):
        return None
    tokens = [span["word"] for span in timed_words]
    positions = [i for i in range(len(tokens)) if tokens[i:i + len(target)] == target]
    if len(positions) != 1 or positions[0] > 1:
        return None
    index = positions[0]
    start = timed_words[index]
    if any(span["posterior_mean"] < MIN_POSTERIOR for span in timed_words[index:index + len(target)]):
        return None
    return {"emission_s": start["start_s"], "end_emission_s": start["end_s"], "preceding_ctc_words": tokens[:index]}


def compare(source, panel, ctc):
    registered = {row["playback"]["file"]: row for row in panel["review"]}
    if len(registered) != len(panel["review"]) or len(ctc["rows"]) != len(registered):
        raise ValueError("expected a complete digest-bound timing panel")
    timed_files = {entry["file"]: entry for entry in ctc["rows"]}
    if timed_files.keys() != registered.keys():
        raise ValueError("CTC file set differs from the frozen panel")
    captured = {row["case"]: row["arms"] for row in source["cases"]}
    matched = defaultdict(dict)
    for filename, item in registered.items():
        timed = timed_files[filename]
        family, label = item["parent"], item["review_stratum"]
        variant, arm = label.split("/", 1)
        native = captured[f"{family}-{variant}"][arm]
        if (label not in LABELS or label in matched[family] or timed["label"] != label
                or timed["parent"] != family or timed["hash"] != item["playback"]["sha256"]
                or timed["hash"] != native["sha256"] or words(native["expected"]) != words(item["annotation"])):
            raise ValueError(f"capture and timing receipts disagree for {filename}")
        reference = words(native["expected"])
        clock = confirmed_prefix(reference, native["text"], timed["word_spans"])
        breath = native["segments"][0]
        is_breath = variant == "breath"
        if (breath["token"] == NATIVE_BREATH_TOKEN) != is_breath or breath["cursor"] != 0:
            raise ValueError(f"opening cursor does not match the registered cue: {filename}")
        cue_end = breath["stop_mel_frame"] * MEL_FRAME_S if is_breath else None
        before_cue_end = clock["emission_s"] - cue_end if clock and cue_end is not None else None
        matched[family][label] = {
            "first_expected_word": reference[0], "reference_words": len(reference),
            "whisper_transcript": native["text"], "ctc_transcript": timed["decoded"],
            "native_cue_end_on_mel_grid_s": cue_end,
            "first_lexical_cursor_visited": any(segment["cursor"] == int(is_breath) for segment in native["segments"]),
            "word_clock": clock, "emission_minus_cue_end_s": before_cue_end,
            "cue_end_in_first_word_guard": before_cue_end is not None and before_cue_end < WORD_GUARD_S,
            "waveform_sha256": timed["hash"],
        }
    if not matched or any(set(row) != set(LABELS) for row in matched.values()):
        raise ValueError("every line requires all four matched native captures")

    arms = {}
    deltas = {}
    for arm in ("stock", "stop-consensus"):
        plain, breath = f"plain/{arm}", f"breath/{arm}"
        deltas[arm] = {name: pair[breath]["word_clock"]["emission_s"] - pair[plain]["word_clock"]["emission_s"]
                       for name, pair in matched.items() if pair[plain]["word_clock"] and pair[breath]["word_clock"]}
        for label in (plain, breath):
            rows = [pair[label] for pair in matched.values()]
            clocks = [row["word_clock"]["emission_s"] for row in rows if row["word_clock"]]
            positions = [row["emission_minus_cue_end_s"] for row in rows if row["emission_minus_cue_end_s"] is not None]
            arms[label] = {"cases": len(rows), "first_word_emissions_confirmed": len(clocks),
                           "median_first_word_emission_s": median(clocks) if clocks else None,
                           "first_lexical_cursor_skips": sum(not row["first_lexical_cursor_visited"] for row in rows),
                           "emissions_before_native_cue_end": sum(pos < 0 for pos in positions),
                           "cue_end_in_first_word_guard": sum(row["cue_end_in_first_word_guard"] for row in rows)}
    return {"matched_pairs": len(matched), "arms": arms, "paired_emission_delay_s": deltas,
            "median_paired_emission_delay_s": {arm: median(values.values()) if values else None
                                                for arm, values in deltas.items()},
            "cases": matched}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "panel", "ctc"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    panel = read_pinned(args.panel, args.panel_sha256)
    source = read_pinned(args.capture, args.capture_sha256)
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    if panel["receipt_sha256"] != args.capture_sha256 or ctc["input_sha256"] != args.panel_sha256:
        raise ValueError("timing, panel and native capture provenance do not match")
    write_json(args.out, {
        "scope": "Conservative word emissions from two recognizers versus the native mel cursor grid. A CTC emission is not a human-verified phonetic onset.",
        "panel_sha256": args.panel_sha256, "ctc_sha256": args.ctc_sha256, "capture_sha256": args.capture_sha256,
        **compare(source, panel, ctc),
    })
