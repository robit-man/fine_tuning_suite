"""Measure word retention and the emitted boundary of a streamed laugh request."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median

from audit_opening_breath import digest, read_pinned, words, write_json
from compare_native_expression import read_clocks
from label_transition_context import index_by
from training_suite.evals.transcription import word_error_counts


def score(take, ctc, whisper):
    reference = take["reference"]
    prefix = words(reference)[: take["word_index"]]
    conversations = {"ctc": ctc["decoded"], "whisper": whisper["transcript"]}
    if not ctc["hash"] == whisper["input_sha256"] == take["sha256"]:
        raise ValueError("Changed capture identity")
    clock = take["trace"]
    return dict(
        id=take["id"],
        case=take["case"],
        arm=take["arm"],
        words=len(words(reference)),
        prefix_words=len(prefix),
        prefix_exact={
            name: words(text)[: len(prefix)] == prefix
            for name, text in conversations.items()
        },
        edits={
            name: word_error_counts(reference, text)[0]
            for name, text in conversations.items()
        },
        transcripts=conversations,
        first_pcm_ms=round(clock["first_pcm"] * 1000, 2),
        audio_s=take["samples"] / 24000,
        samples_before_suffix=take["samples_before_later_text"],
    )


def compare(args):
    takes = read_pinned(args.audio_index, args.audio_index_sha256)
    original = read_pinned(args.whole_reference, args.whole_reference_sha256)
    before = index_by(original["rows"], "id")
    recording = index_by(takes["rows"], "id")
    ctc, whisper = read_clocks(args.audio_index.parent, recording)
    outputs = {arm: [] for arm in ("whole", "prefix-first")}
    exact = Counter()
    for take in takes["rows"]:
        arm, case = take["arm"], take["case"]
        prior = before[f"{case}-span-tail"]
        if (
            take["reference"] != prior["reference"]
            or take["text"] != prior["text"]
            or take["status"] != "captured"
        ):
            raise ValueError("Changed intended textual cue")
        exact[arm] += prior["sha256"] == take["sha256"]
        outputs[arm].append(score(take, ctc[take["id"]], whisper[take["id"]]))
    if [x["case"] for x in outputs["whole"]] != [
        x["case"] for x in outputs["prefix-first"]
    ]:
        raise ValueError("Missing matched stream")
    if not all(outputs.values()):
        raise ValueError("No paired results")
    summaries = {}
    for arm, group in outputs.items():
        summaries[arm] = dict(
            captures=len(group),
            older_whole_hash_matches=exact[arm],
            words=sum(x["words"] for x in group),
            prefix_words=sum(x["prefix_words"] for x in group),
            prefix_exact_both=sum(all(x["prefix_exact"].values()) for x in group),
            word_edits={
                clock: sum(x["edits"][clock] for x in group)
                for clock in ("ctc", "whisper")
            },
            prefix_exact_arms={
                clock: sum(x["prefix_exact"][clock] for x in group)
                for clock in ("ctc", "whisper")
            },
            no_edits_both=sum(not any(x["edits"].values()) for x in group),
            pcm_before_suffix=sum(x["samples_before_suffix"] > 0 for x in group),
            median_request_to_pcm_ms=median(x["first_pcm_ms"] for x in group),
            median_pcm_duration_s=median(x["audio_s"] for x in group),
        )
    write_json(
        args.out,
        dict(
            scope="Loopback Talker PCM clock. Direct original waveforms, no speaker or microphone timing.",
            audio_index_sha256=args.audio_index_sha256,
            whole_reference_sha256=args.whole_reference_sha256,
            word_clock_receipt=digest(
                args.audio_index.parent / "clock-evidence.sha256"
            ),
            summary=summaries,
            rows=outputs,
        ),
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("audio-index", "whole-reference", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("audio-index", "whole-reference"):
        cli.add_argument(f"--{name}-sha256", required=True)
    compare(cli.parse_args())
