"""Compare native word retention and cue timing with matched training references."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
import tarfile

from admit_whisper_word_pairs import local_words, supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_chunk_seams import pcm16
from label_transition_context import index_by
from package_expression_returns import bracket
from score_point_cue_rehearsal import load_capture
from training_suite.evals.transcription import word_error_counts


def read_clocks(directory, capture, *, evidence_name="clock-evidence.sha256"):
    for line in (directory / evidence_name).read_text().splitlines():
        checksum, name = line.split("  ", 1)
        path = Path(name)
        if (
            not path.resolve().is_relative_to(directory.resolve())
            or digest(path) != checksum
        ):
            raise ValueError("Changed word clock input")
    ctc = json.loads((directory / "ctc/summary.json").read_bytes())
    whisper = json.loads((directory / "whisper.json").read_bytes())
    if (
        ctc["input_sha256"] != digest(directory / "ctc-input.json")
        or whisper["catalog_sha256"] != digest(directory / "whisper-input.json")
        or ctc["device"] != "cpu"
        or whisper["device"] != "cpu"
        or whisper["temperature_fallback"]
    ):
        raise ValueError("Unexpected word clock or route")
    a, b = index_by(ctc["rows"], "parent"), index_by(whisper["rows"], "id")
    if not a.keys() == b.keys() == capture.keys():
        raise ValueError("Word clocks must account for all original takes")
    return a, b


def verified_word_clocks(root, catalog, *, evidence_name="clock-evidence.sha256"):
    ctc, whisper = read_clocks(root, catalog, evidence_name=evidence_name)
    output = {}
    for name, take in catalog.items():
        a, b = ctc[name], whisper[name]
        text = take["text"]
        if not take["waveform_sha256"] == a["hash"] == b["input_sha256"] == digest(root / take["file"]):
            raise ValueError(f"Both independent clocks must use the original waveform for {name}")
        transcripts = a["decoded"], b["transcript"]
        edits = tuple(word_error_counts(text, transcript)[0] for transcript in transcripts)
        spans = supported_words(text, a, b)
        timed_ctc = [span["word"] for span in a["word_spans"]]
        timed_whisper = [token for span in b["words"] for token in words(span["word"])]
        hypotheses = [words(transcript) for transcript in transcripts] + [timed_ctc, timed_whisper]
        output[name] = edits, spans, local_words(words(text), hypotheses, spans)
    return output


def word_catalog(root):
    path = root / "whisper-input.json"
    rows = read_pinned(path, digest(path))["cases"]
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("A word clock catalog contains duplicate take IDs")
    return result


def measured(take, directory, ctc, whisper, cue):
    if not ctc["hash"] == whisper["input_sha256"] == take["sha256"]:
        raise ValueError("Word clocks point to different audio")
    reference = take["reference"]
    if len(pcm16(directory / take["path"], take["sha256"])) != take["samples"]:
        raise ValueError("Original PCM sample count changed")
    spans = supported_words(reference, ctc, whisper)
    segments = {
        "words": [dict(alignment=spans.get(i)) for i in range(len(words(reference)))],
        "samples": take["samples"],
    }
    alignment = bracket(segments, cue)
    edits = {
        name: word_error_counts(reference, transcript)[0]
        for name, transcript in (
            ("ctc", ctc["decoded"]),
            ("whisper", whisper["transcript"]),
        )
    }
    return dict(
        id=take["id"],
        sha256=take["sha256"],
        timing_samples=alignment,
        duration_s=take["samples"] / 24000,
        word_edits=edits,
        exact=not any(edits.values()),
        supported_words=len(spans),
    )


def compare(args):
    plan, capture = load_capture(args)
    if digest(args.reference_archive) != plan["source_sha256"]:
        raise ValueError("Different training reference archive")
    with tarfile.open(args.reference_archive) as archive:
        takes = index_by(
            [json.loads(line) for line in archive.extractfile("takes.jsonl")], "id"
        )
        references = index_by(
            [json.loads(line) for line in archive.extractfile("pairs.jsonl")], "id"
        )
    directory = args.audio_index.parent
    ctc, whisper = read_clocks(directory, capture)
    evidence = []
    for case in plan["cases"]:
        family, index = case["id"], case["word_index"]
        arms = {}
        for arm in ("plain", "cue"):
            key = f"{family}-{arm}"
            arms[arm] = measured(capture[key], directory, ctc[key], whisper[key], index)
        source = []
        for key in case["reference_ids"]:
            match = references[key]
            take = takes[key]
            if take["text"] != case["text"] or match["following"] != index:
                raise ValueError("Reference cue position or text changed")
            source.append(
                dict(
                    id=key,
                    speaker=take["speaker"],
                    intervals=match["brackets"],
                    listening=take["listening"],
                    pair_exclusions=match["excluded"],
                )
            )
        evidence.append(
            dict(
                id=family,
                word_index=index,
                words=len(words(case["text"])),
                native=arms,
                reference=source,
            )
        )
    exact = {
        arm: sum(row["native"][arm]["exact"] for row in evidence)
        for arm in ("plain", "cue")
    }
    timed = [
        row
        for row in evidence
        if all(
            arm["exact"] and arm["timing_samples"] is not None
            for arm in row["native"].values()
        )
    ]

    def seconds_delta(row):
        intervals = [row["native"][arm]["timing_samples"] for arm in ("plain", "cue")]
        return (
            (intervals[1][1] - intervals[1][0]) - (intervals[0][1] - intervals[0][0])
        ) / 24000

    word_edits = {
        arm: {
            clock: sum(row["native"][arm]["word_edits"][clock] for row in evidence)
            for clock in ("ctc", "whisper")
        }
        for arm in ("plain", "cue")
    }
    write_json(
        args.out,
        dict(
            scope="Original Talker on matched training texts. Timing brackets contain audio events, speech, or silence.",
            plan_sha256=args.plan_sha256,
            audio_index_sha256=args.audio_index_sha256,
            archive_sha256=plan["source_sha256"],
            families=len(evidence),
            words=sum(r["words"] for r in evidence),
            exact=exact,
            word_edits=word_edits,
            timed=len(timed),
            median_delta_s=median(map(seconds_delta, timed)) if timed else None,
            rows=evidence,
        ),
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("plan", "audio-index", "reference-archive", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("plan", "audio-index"):
        cli.add_argument(f"--{name}-sha256", required=True)
    compare(cli.parse_args())
