"""Compare native local pitch outcomes at three word clocks on the same audio."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_delivery_word_pitch import word_pitch
from prepare_talker_word_alignment import anchors_on_reference
from probe_native_pitch_trajectory import summarize
from score_delivery_word_pitch import measure, spans_for


CLOCKS = ("registered", "stock_recognition", "per_waveform_recognition")


def registered_windows(renders_path, renders, scores, arms):
    recordings, intervals, contexts = {}, defaultdict(set), []
    for case, entry in renders["cases"].items():
        if any(arm not in entry["arms"] for arm in arms):
            continue
        lexical = words(entry["text"])
        timed, duration = {}, {}
        for arm in arms:
            clip = entry["arms"][arm]
            speech = scores["speech"][case][arm]
            if speech["waveform_sha256"] != clip["waveform_sha256"]:
                raise ValueError(f"recognized times describe a different waveform: {case}/{arm}")
            key = case, arm
            recordings[key] = renders_path.parent / clip["file"], clip["waveform_sha256"], clip["samples"]
            duration[arm] = clip["samples"] / 24_000
            spans = [dict(span, word=term, posterior_mean=1.) for span in speech["words"] for term in words(span["word"])]
            timed[arm] = anchors_on_reference(lexical, {"word_spans": spans})
        if len(set(duration.values())) != 1:
            raise ValueError(f"fixed trajectory changed duration across updates: {case}")
        for position, registered in entry["contexts"].items():
            focus = int(position)
            if lexical[focus - 1:focus + 2] != registered["words"]:
                raise ValueError(f"registered word context changed: {case}/{position}")
            fixed = tuple(map(tuple, registered["windows_s"]))
            observed = {arm: spans_for(timed[arm], focus, duration[arm]) for arm in arms}
            timings = {}
            for arm in arms:
                windows = {"registered": fixed, "stock_recognition": observed["stock"],
                           "per_waveform_recognition": observed[arm]}
                timings[arm] = {kind: window for kind, window in windows.items() if window is not None}
                for window in timings[arm].values():
                    intervals[case, arm].update(window)
            contexts.append({"case": case, "word_index": focus, "target_st": registered["target_st"],
                             "support": entry["local_support"]["contexts"][position], "windows_s": timings})
    return recordings, intervals, contexts


def paired_clock_delta(rows, arm):
    starts, ends = [], []
    for row in rows:
        window = row["windows_s"][arm]
        own, base = (window[kind][1] for kind in ("per_waveform_recognition", "stock_recognition"))
        starts.append(abs(own[0] - base[0]) * 1_000)
        ends.append(abs(own[1] - base[1]) * 1_000)
    return {"count": len(rows), "median_abs_onset_change_ms": median(starts) if starts else None,
            "median_abs_offset_change_ms": median(ends) if ends else None}


def run(args):
    renders = read_pinned(args.renders, args.renders_sha256)
    scores = read_pinned(args.score, args.score_sha256)
    if scores["renders_sha256"] != args.renders_sha256 or not renders["localization"]:
        raise ValueError("require scored waveforms from the same registered native local replay")
    localization = renders["localization"]
    arms = ("stock", localization["reference_arm"], localization["localized_arm"])
    recordings, intervals, contexts = registered_windows(args.renders, renders, scores, arms)
    audio = measure(recordings, intervals)
    for row in contexts:
        row.update({clock: {} for clock in CLOCKS})
        for arm, windows in row["windows_s"].items():
            heard = audio[row["case"], arm]
            for clock, spans in windows.items():
                pitch = word_pitch([heard[span] for span in spans])
                if pitch is not None:
                    row[clock][arm] = pitch["relative_semitones"]
    matched = [row for row in contexts if all(set(arms) <= row[clock].keys() for clock in CLOCKS)]
    groups = {kind: [row for row in matched if row["support"] == kind]
              for kind in ("available", "protected_overlap", "partial_overlap", "near_target")}
    summaries = {kind: {clock: {arm: summarize(rows, clock, arm) for arm in arms[1:]} for clock in CLOCKS}
                 for kind, rows in groups.items()}
    timings = {kind: {arm: paired_clock_delta(rows, arm) for arm in arms[1:]} for kind, rows in groups.items()}
    write_json(args.out, {"scope": "Word-clock sensitivity on the same emitted native PCM, training prompts only.",
                          "source_sha256": digest(Path(__file__)), "renders_sha256": args.renders_sha256,
                          "score_sha256": args.score_sha256, "registered_contexts": scores["registered_contexts"],
                          "contexts_with_all_waveforms": len(contexts), "matched_contexts": len(matched),
                          "matched_by_support": summaries, "recognition_clock_changes": timings, "rows": contexts})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("renders", "score", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("renders", "score"):
        cli.add_argument(f"--{name}-sha256", required=True)
    run(cli.parse_args())
