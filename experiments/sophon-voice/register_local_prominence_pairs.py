"""Join publisher emphasis spans to independently recognized word neighborhoods."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re

from audit_opening_breath import ENGLISH_WORD, read_pinned, write_json
from training_suite.training.sophon_voice.data import transcript_digest


def word_clock(row, context, focus_start, focus_count):
    words = row["word_spans"]
    matches = [words[i:i + len(context)] for i in range(len(words) - len(context) + 1)
               if [word["word"] for word in words[i:i + len(context)]] == context]
    if len(matches) != 1:
        return None, "word neighborhood absent or ambiguous"
    spans = matches[0]
    if (any(word["posterior_mean"] < .70 or not 0 <= word["start_s"] < word["end_s"] <= row["seconds"] for word in spans)
            or any(right["start_s"] < left["end_s"] for left, right in zip(spans, spans[1:]))):
        return None, "word confidence or interval"
    target = spans[focus_start:focus_start + focus_count]
    return {"start_s": target[0]["start_s"], "end_s": target[-1]["end_s"],
            "posterior_mean": min(item["posterior_mean"] for item in target)}, None


def register(args):
    corpus = read_pinned(args.corpus, args.corpus_sha256)
    pairs = read_pinned(args.pairs, args.pairs_sha256)
    clock = read_pinned(args.recognition, args.recognition_sha256)
    inputs = read_pinned(args.inputs, clock["input_sha256"])
    samples = {row["id"]: row for row in corpus["samples"]}
    expected_inputs = {row["parent"]: row["playback"]["sha256"] for row in inputs["review"]}
    recognized = {row["parent"]: row for row in clock["rows"]}
    if not (len(samples) == len(recognized) == len(clock["rows"]) == len(inputs["review"])
            and {name: sample["audio"]["sha256"] for name, sample in samples.items()} == expected_inputs
            and expected_inputs == {name: item["hash"] for name, item in recognized.items()}):
        raise ValueError("Word clock inputs must match every original recording in the registered corpus")
    qualified, excluded = [], []
    for pair in pairs:
        directed = samples[pair["directed"]]
        text = directed["text_verbatim"]
        for role in ("directed", "neutral"):
            sample = samples[pair[role]]
            if (sample["speaker_id"], sample["split"], transcript_digest(sample["text_verbatim"])) != (
                    pair["speaker_id"], pair["split"], pair["text_sha256"]):
                raise ValueError(f"Original recording pairing changed for {sample['id']}")
        start, end = pair["emphasis_span"]
        words = list(re.finditer(ENGLISH_WORD, text.lower().replace("’", "'")))
        focus = [i for i, word in enumerate(words) if word.end() > start and word.start() < end]
        if not focus or len(focus) >= len(words):
            excluded.append({**pair, "reason": "requires an emphasized word and a neighboring word"})
            continue
        first, last = max(0, focus[0] - 1), min(len(words), focus[-1] + 2)
        context = [word.group() for word in words[first:last]]
        intervals = {}
        for role in ("neutral", "directed"):
            interval, reason = word_clock(recognized[pair[role]], context, focus[0] - first, len(focus))
            if interval is None:
                excluded.append({**pair, "reason": f"{role}: {reason}"})
                break
            intervals[role] = interval
        else:
            qualified.append({**pair, "word_indices": focus, "matched_context": context, "intervals_seconds": intervals})
    write_json(args.out, {"scope": "Unique recognized target-and-neighbor spans in original paired human speech",
                          "pairs_sha256": args.pairs_sha256, "corpus_sha256": args.corpus_sha256,
                          "recognition_sha256": args.recognition_sha256, "qualified": Counter(row["split"] for row in qualified),
                          "excluded": len(excluded), "pairs": qualified, "excluded_pairs": excluded})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("corpus", "pairs", "recognition", "inputs", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("corpus", "pairs", "recognition"):
        cli.add_argument(f"--{name}-sha256", required=True)
    register(cli.parse_args())
