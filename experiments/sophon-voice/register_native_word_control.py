"""Join marked native words, recorded prominence targets, and the causal emission clock."""

from argparse import ArgumentParser
from collections import Counter
import importlib.util
from pathlib import Path
import re
from statistics import median

from tokenizers import Tokenizer

from audit_opening_breath import digest, read_pinned, write_json
from prepare_talker_codec_alignment import emitted_codes


JUNK = re.compile(r"[*#`>_~{}|\\/]|[\U0001F000-\U0001FFFF☀-➿]")
SAMPLE_RATE = 24000
MEL_SAMPLES = 480


def spans(tags, tokenizer, text):
    chars, lead = tags.walk(text)
    chars = [char for char in chars if not JUNK.fullmatch(char["c"])]
    if lead or any(char["a"] for char in chars):
        raise ValueError("word-control registration uses emphasis without other sound events")
    raw = "".join(char["c"] for char in chars)
    at = len(raw) - len(raw.lstrip())
    encoded = tokenizer.encode(raw.strip(), add_special_tokens=False)
    marked = [i for i, (begin, end) in enumerate(encoded.offsets)
              if any(char["sp"][tags.SP["strong"]] for char in chars[at + begin:at + end])]
    return [*encoded.ids, tokenizer.token_to_id("<|im_end|>")], marked


def ranges(clock, marked):
    marked = set(marked)
    active = [i for i, cursor in enumerate(clock["pre_step_cursors"]) if cursor in marked]
    return [2 * emitted_codes(active[0]), 2 * emitted_codes(active[-1] + 1)] if active else None


def errors(predicted, observed):
    result = {}
    for name, offset in (("onset_ms", 0), ("offset_ms", 1)):
        values = [1000 * (left[offset] - right[offset]) for left, right in zip(predicted, observed, strict=True)]
        result[name] = {"median_signed": median(values), "median_absolute": median(abs(value) for value in values)}
    return result


def register(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    contrast = read_pinned(args.contrast, args.contrast_sha256)
    digest_table = plan["sources"]
    captured = {}
    for folder, pins in digest_table.items():
        index = read_pinned(args.receipt / folder / "summary.json", pins["summary_sha256"])
        if index["completed"] != index["replay_exact"]:
            raise ValueError(f"reference replay had misses: {folder}")
        captured.update({f"{folder}/{row['id']}": row for row in index["rows"]})
    if digest(args.tag_parser) != args.tag_parser_sha256 or digest(args.tokenizer) != args.tokenizer_sha256:
        raise ValueError("native text compiler inputs changed")
    spec = importlib.util.spec_from_file_location("native_ev_tags", args.tag_parser)
    tags = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tags)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    train = {(pair["directed"], *("{capture}/{id}".format(**pair["native"][role])
                                 for role in ("directed", "neutral"))): pair for pair in plan["by_fold"]["train"]}
    rows = []
    for index, pair in enumerate(contrast["rows"], 1):
        source = captured[pair["directed"]]
        match = train.get((pair["human_pair"], pair["directed"], pair["neutral"]))
        if match is None:
            raise ValueError("stock contrast escaped the registered training fold")
        clock = source["text_alignment"]
        ids, marked = spans(tags, tokenizer, source["tagged_text"])
        if ids != clock["token_ids"] or not marked or clock["text_context_length"]:
            raise ValueError(f"compiled local controls did not reproduce the pinned native clock: {source['id']}")
        focus = pair["target_indices"]
        words = pair["word_clocks"]["directed"]
        observed = (words[focus[0]][0], words[focus[-1]][1])
        emitted = ranges(clock, marked)
        rows.append({**pair, "actor": match["speaker_id"], "script_sha256": match["text_sha256"],
                     "tagged_text": source["tagged_text"], "marked_tokens": marked, "word_seconds": observed,
                     "mel_range": emitted, "latent_sha256": source["latent_sha256"],
                     "text_alignment": clock, "adapter_plans": source["native_adapter_plans"],
                     "decoder_batches": source["native_decoder_batches"], "pcm_samples": source["replay_samples"],
                     "waveform_sha256": source["waveform_sha256"]})
        print(f"{index}/{len(contrast['rows'])} {pair['directed']}", flush=True)
    aligned = [row for row in rows if row["mel_range"] is not None]
    predictions = [[offset * MEL_SAMPLES / SAMPLE_RATE for offset in row["mel_range"]] for row in aligned]
    observed = [row["word_seconds"] for row in aligned]
    return {"scope": "Registered training-fold clocks for localized native speech control",
            "plan_sha256": args.plan_sha256, "contrast_sha256": args.contrast_sha256,
            "tag_parser_sha256": args.tag_parser_sha256, "tokenizer_sha256": args.tokenizer_sha256,
            "speakers": dict(Counter(row["actor"] for row in rows)), "predicted_clocks": len(aligned),
            "clock_error": errors(predictions, observed), "rows": rows}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("plan", "receipt", "contrast", "tag-parser", "tokenizer", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("plan", "contrast", "tag-parser", "tokenizer"):
        cli.add_argument(f"--{name}-sha256", required=True)
    args = cli.parse_args()
    write_json(args.out, register(args))
