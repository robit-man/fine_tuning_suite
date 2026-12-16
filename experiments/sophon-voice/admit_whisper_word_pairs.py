"""Admit same-script human whisper frames with independent word timings."""

from argparse import ArgumentParser
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_whisper_native_word_clock import matched_words
from prepare_talker_word_alignment import anchors_on_reference
from training_suite.training.sophon_voice.data import transcript_digest


MIN_COVERAGE = .65
MIN_WORDS = 3
MIN_SUPPORT_S = .04
MIN_CTC_POSTERIOR = .70
NANOSECONDS_PER_SECOND = 1_000_000_000


def local_words(reference, hypotheses, spans):
    """Keep only an unambiguous, uninterrupted three-word match on both clocks."""
    triples = list(zip(reference, reference[1:], reference[2:]))
    candidates = {
        index for index in range(1, len(reference) - 1)
        if {index - 1, index, index + 1} <= spans.keys()
        and triples.count(triples[index - 1]) == 1
    }
    for tokens in hypotheses:
        observed = list(zip(tokens, tokens[1:], tokens[2:]))
        blocks = SequenceMatcher(None, reference, tokens, autojunk=False).get_matching_blocks()
        candidates &= {index for block in blocks for index in range(block.a + 1, block.a + block.size - 1)
                       if observed.count(triples[index - 1]) == 1}
    return candidates


def supported_words(text, ctc, whisper):
    reference = words(text)
    expected, whisper_spans = matched_words(text, {**whisper, "audio_seconds": whisper["duration_s"]})
    if [token.group().casefold().replace("’", "'") for token in expected] != reference:
        raise ValueError("Independent word clocks used different reference tokenization")
    ctc_spans = anchors_on_reference(reference, ctc)
    intervals = {}
    for index in sorted(ctc_spans.keys() & whisper_spans.keys()):
        ctc_word = ctc_spans[index]
        left, right = whisper_spans[index]
        start = max(ctc_word["start_s"], left)
        stop = min(ctc_word["end_s"], right)
        # Use integer timestamps for inclusive duration and overlap thresholds.
        support = round(stop * NANOSECONDS_PER_SECOND) - round(start * NANOSECONDS_PER_SECOND)
        ctc_duration = (round(ctc_word["end_s"] * NANOSECONDS_PER_SECOND)
                        - round(ctc_word["start_s"] * NANOSECONDS_PER_SECOND))
        if (ctc_word["posterior_mean"] >= MIN_CTC_POSTERIOR
                and support >= round(MIN_SUPPORT_S * NANOSECONDS_PER_SECOND)
                and 5 * support >= 2 * ctc_duration):
            intervals[index] = {"start_s": start, "end_s": stop, "ctc": ctc_word, "whisper": [left, right]}
    return intervals


def paired_sample(root, sample):
    audio = sample["audio"]
    path = (root / audio["path"]).resolve(strict=True)
    if not path.is_relative_to(root) or digest(path) != audio["sha256"]:
        raise ValueError(f"The registered source recording changed for {sample['id']}")
    return {"file": str(path), "sha256": audio["sha256"], "source_take": sample["id"]}


def admit(args):
    manifest = read_pinned(args.manifest, args.manifest_sha256)
    pairs = read_pinned(args.pairs, args.pairs_sha256)
    root = args.manifest.resolve().parent
    chosen = [pair for pair in pairs if pair["split"] == args.split]
    samples = {sample["id"]: sample for sample in manifest["samples"] if sample["split"] == args.split}
    ctc = {row["parent"]: row for row in read_pinned(args.ctc, args.ctc_sha256)["rows"]}
    whisper = {row["id"]: row for row in read_pinned(args.whisper, args.whisper_sha256)["rows"]}
    paired_ids = [pair[role] for pair in chosen for role in ("neutral", "directed")]
    if len(set(paired_ids)) != len(paired_ids) or not set(paired_ids) == samples.keys() == ctc.keys() == whisper.keys():
        raise ValueError("Account for every distinct source recording on both clocks")
    accepted, rejected = [], []
    for pair in chosen:
        neutral, directed = (samples[pair[role]] for role in ("neutral", "directed"))
        text = neutral["text_verbatim"]
        actor = neutral["speaker_id"]
        reference = words(text)
        if (neutral["style"] != "default" or directed["style"] != "whisper" or directed["speaker_id"] != actor
                or transcript_digest(text) != pair["text_sha256"]
                or transcript_digest(directed["text_verbatim"]) != pair["text_sha256"]):
            raise ValueError(f"The paired voice, text or direction changed for {neutral['id']}")
        takes, anchors = {}, {}
        for role, item in (("neutral", neutral), ("directed", directed)):
            key = item["id"]
            takes[role] = paired_sample(root, item)
            if not takes[role]["sha256"] == ctc[key]["hash"] == whisper[key]["input_sha256"]:
                raise ValueError(f"Clocks measured different source audio for {key}")
            anchors[role] = supported_words(text, ctc[key], whisper[key])
        shared = sorted(anchors["neutral"].keys() & anchors["directed"].keys())
        coverage = len(shared) / max(1, len(reference))
        row = {"id": directed["id"], "actor": actor, "split": args.split, "style": "whisper",
               "text": text, "text_sha256": pair["text_sha256"], "reference_words": len(reference),
               "matched_words": len(shared), "coverage": coverage, **takes}
        if coverage >= MIN_COVERAGE and len(shared) >= MIN_WORDS:
            row["word_anchors"] = [{"word": reference[index], "word_index": index,
                                    **{role: clock[index] for role, clock in anchors.items()}} for index in shared]
            accepted.append(row)
        else:
            rejected.append({**row, "reason": "insufficient common lexical timing from both word clocks"})
    write_json(args.out, {"split": args.split, "manifest_sha256": args.manifest_sha256,
                          "pairs_sha256": args.pairs_sha256, "ctc_sha256": args.ctc_sha256,
                          "whisper_sha256": args.whisper_sha256, "candidates": len(chosen),
                          "admitted_speakers": Counter(row["actor"] for row in accepted),
                          "excluded_speakers": Counter(row["actor"] for row in rejected),
                          "rows": accepted, "excluded": rejected})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    for name in ("manifest", "pairs", "ctc", "whisper"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    admit(parser.parse_args())
