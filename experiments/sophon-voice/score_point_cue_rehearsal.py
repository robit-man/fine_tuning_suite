"""Score word retention and local timing in matched native cue rehearsals."""

from argparse import ArgumentParser
from pathlib import Path
import re
from statistics import median

import soundfile

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_talker_word_alignment import anchors_on_reference
from propose_contextual_cue_boundaries import acoustic_window, protected_gap
from training_suite.evals.transcription import word_error_rate
from training_suite.sophon_speech import SAMPLE_RATE


def boundary_interval(reference, anchor, index, seconds):
    neighborhoods = (reference[max(0, index - 2):index], reference[index:index + 2])
    for adjacent in neighborhoods:
        if adjacent and sum(reference[i:i + len(adjacent)] == adjacent for i in range(len(reference))) != 1:
            return None
    if any(position not in anchor for position in range(max(0, index - 2), min(len(reference), index + 2))):
        return None
    left = anchor[index - 1]["end_s"] if index else 0.
    right = anchor[index]["start_s"] if index < len(reference) else seconds
    if min(left, right) < 0 or max(left, right) > seconds + .02:
        return None
    return round(1000 * max(0., right - left), 2)


def load_capture(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    index = read_pinned(args.audio_index, args.audio_index_sha256)
    if index["plan_sha256"] != args.plan_sha256:
        raise ValueError("The captured audio does not belong to this cue rehearsal")
    takes = {row["id"]: row for row in index["rows"]}
    if len(takes) != len(index["rows"]) or set(takes) != {item["id"] for item in plan["requests"]}:
        raise ValueError("The capture must report every registered attempt once")
    for item in plan["requests"]:
        if any(takes[item["id"]][field] != item[field] for field in item):
            raise ValueError(f"The synthesis request changed for {item['id']}")
    return plan, takes


def energy_support(directory, take, window):
    audio = directory / take["path"]
    if digest(audio) != take["sha256"]:
        raise ValueError(f"The captured waveform changed for {take['id']}")
    signal, rate = soundfile.read(audio, dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE or signal.shape != (take["samples"], 1):
        raise ValueError(f"Unexpected native PCM shape for {take['id']}")
    return acoustic_window(signal, rate, window)


def clock_panel(args):
    if args.out.parent.resolve() != args.audio_index.parent.resolve():
        raise ValueError("Write the clock panel beside the capture index so WAV paths remain relative")
    _, takes = load_capture(args)
    write_json(args.out, {
        "audio_index_sha256": args.audio_index_sha256,
        "review": [
            {"parent": row["id"], "review_stratum": row["arm"], "speaker": "stock-original-talker",
             "annotation": row["reference"], "playback": {
                 "file": row["path"], "sha256": row["sha256"], "seconds": row["samples"] / SAMPLE_RATE,
             }}
            for row in takes.values() if row["status"] == "captured"
        ],
    })


def run(args):
    plan, takes = load_capture(args)

    captured_ids = {key for key, take in takes.items() if take["status"] == "captured"}
    clocks = {}
    for name in ("whisper", "ctc"):
        receipt = read_pinned(getattr(args, name), getattr(args, f"{name}_sha256"))
        if receipt["input_sha256"] != args.clock_input_sha256:
            raise ValueError(f"{name} clock does not match the captured cue rehearsal")
        clocks[name] = {row["parent"]: row for row in receipt["rows"]}
        if len(clocks[name]) != len(receipt["rows"]) or set(clocks[name]) != captured_ids:
            raise ValueError(f"{name} must report each captured rehearsal exactly once")

    scored = {}
    for item in plan["requests"]:
        key = item["id"]
        take = takes[key]
        measured = {"id": key, "arm": item["arm"], "case": item["case"], "status": take["status"]}
        if take["status"] == "captured":
            reference = item["reference"]
            clock = {name: clock[key] for name, clock in clocks.items()}
            if any(row["hash"] != take["sha256"] for row in clock.values()):
                raise ValueError(f"A word clock points to different PCM for {key}")
            transcript = {"whisper": clock["whisper"]["transcript"], "ctc": clock["ctc"]["decoded"]}
            reference_size = len(re.findall(r"\w+", reference.casefold()))
            edits = {name: round(word_error_rate(reference, text) * reference_size)
                     for name, text in transcript.items()}
            measured.update(wav_sha256=take["sha256"], seconds=take["samples"] / SAMPLE_RATE, transcript=transcript,
                            word_edits=edits, exact_both=not any(edits.values()))
        else:
            measured["error"] = take.get("error")
        scored[key] = measured

    pairs = []
    for item in plan["requests"]:
        if item["arm"] != "cue":
            continue
        key, baseline = item["id"], f"{item['case']}-plain"
        marked, plain = scored[key], scored[baseline]
        reference = words(item["reference"])
        index = item["word_index"]
        position = "opening" if index == 0 else "ending" if index == len(reference) else "internal"
        pair = {"id": key, "cue": item["cue"], "word_index": item["word_index"], "reference": item["reference"],
                "position": position, "plain": plain, "marked": marked}
        if "seconds" in marked and "seconds" in plain:
            pair["seconds_delta"] = marked["seconds"] - plain["seconds"]
            cue_anchors = {name: anchors_on_reference(reference, clock[key]) for name, clock in clocks.items()}
            plain_anchors = {name: anchors_on_reference(reference, clock[baseline]) for name, clock in clocks.items()}
            delta = {}
            for name in clocks:
                first = boundary_interval(reference, plain_anchors[name], index, plain["seconds"])
                second = boundary_interval(reference, cue_anchors[name], index, marked["seconds"])
                delta[name] = round(second - first, 2) if first is not None and second is not None else None
            window, reason = protected_gap(reference, tuple(cue_anchors.values()), index, marked["seconds"])
            support = energy_support(args.audio_index.parent, takes[key], window) if window is not None else None
            pair.update(local_interval_delta_ms=delta, protected_cue_window_s=window, energy_support=support,
                        unavailable_reason=reason)
        pairs.append(pair)

    metrics = {}
    for cue in sorted({row["cue"] for row in pairs}):
        group = [row for row in pairs if row["cue"] == cue]
        captured = [row for row in group if "local_interval_delta_ms" in row]
        comparable = [row for row in captured if all(value is not None for value in row["local_interval_delta_ms"].values())]
        metrics[cue] = {
            "registered": len(group), "matched_pcm": len(captured),
            "both_clocks_locate_neighbors": len(comparable),
            "protected_windows": sum(row.get("protected_cue_window_s") is not None for row in group),
            "protected_energy_windows": sum(row.get("energy_support") is not None for row in group),
            "marked_exact_both": sum(row["marked"].get("exact_both", False) for row in group),
            "plain_exact_both": sum(row["plain"].get("exact_both", False) for row in group),
            "median_interval_delta_ms": {
                name: median(row["local_interval_delta_ms"][name] for row in comparable) if comparable else None
                for name in clocks
            },
        }
    write_json(args.out, {
        "scope": "Original Talker synthesis on development texts. Word clocks estimate gaps without identifying cue boundaries.",
        "plan_sha256": args.plan_sha256, "audio_index_sha256": args.audio_index_sha256,
        "clock_input_sha256": args.clock_input_sha256, "ctc_sha256": args.ctc_sha256, "whisper_sha256": args.whisper_sha256,
        "metrics": metrics, "rows": list(scored.values()), "pairs": pairs,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--clock-panel", action="store_true", help="prepare the paired PCM input for both word clocks")
    for name in ("plan", "audio-index", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("plan", "audio-index"):
        parser.add_argument(f"--{name}-sha256", required=True)
    for name in ("ctc", "whisper"):
        parser.add_argument(f"--{name}", type=Path)
    for name in ("clock-input", "ctc", "whisper"):
        parser.add_argument(f"--{name}-sha256")
    args = parser.parse_args()
    if args.clock_panel:
        clock_panel(args)
    else:
        if not all((args.ctc, args.whisper, args.clock_input_sha256, args.ctc_sha256, args.whisper_sha256)):
            parser.error("scoring requires both clock receipts and their pinned SHA-256 digests")
        run(args)
