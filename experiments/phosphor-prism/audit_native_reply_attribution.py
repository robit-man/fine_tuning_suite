"""Attribute exact spans of registered native replies to their available text sources."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

from audit_native_instruction_copy import ARMS, MIN_COPIED_WORDS, WORDS, audit
from training_suite.sophon_harness_session import phosphor_live_prompt
from training_suite.sophon_native_server import _speech_prompt, read_profile


MIN_SPAN_WORDS = 8


def words(text):
    return WORDS.findall((text or "").casefold())


def windows(tokens):
    return (tuple(tokens[start:start + MIN_SPAN_WORDS]) for start in range(len(tokens) - MIN_SPAN_WORDS + 1))


def attributable_runs(answer, source, other_sources):
    """Keep exact runs with no matching window in the other available texts."""
    excluded = {window for tokens in other_sources for window in windows(tokens)}
    offsets = defaultdict(list)
    for index, window in enumerate(windows(source)):
        if window not in excluded:
            offsets[window].append(index)

    by_offset = defaultdict(list)
    for at, window in enumerate(windows(answer)):
        for start in offsets.get(window, ()):
            by_offset[start - at].append(at)

    spans = []
    for offset, positions in by_offset.items():
        for _, adjacent in groupby(enumerate(positions), key=lambda item: item[1] - item[0]):
            run = [at for _, at in adjacent]
            begin = run[0]
            end = run[-1] + MIN_SPAN_WORDS
            spans.append((begin, end, begin + offset))

    selected = []
    claimed = set()
    for begin, end, source_begin in sorted(spans, key=lambda span: (span[0] - span[1], span[0], span[2])):
        interval = range(begin, end)
        if claimed.isdisjoint(interval):
            claimed.update(interval)
            selected.append({"answer_word_offset": begin, "source_word_offset": source_begin, "words": end - begin})
    return sorted(selected, key=lambda span: span["answer_word_offset"])


def checked_bytes(path, checksum):
    data = path.read_bytes()
    if sha256(data).hexdigest() != checksum:
        raise ValueError(f"The registered audit input changed: {path.name}")
    return data


def run(args):
    old_audit = json.loads(checked_bytes(args.instruction_audit, args.instruction_audit_sha256))
    pinned = {name: checked_bytes(getattr(args, name), old_audit["sha256"][name])
              for name in ("registration", "profile", "journal", "report")}
    registered = json.loads(pinned["registration"])
    if "holdout_audio" not in registered:
        raise ValueError("Attribution requires the registered caller transcripts and sealed paired quotation evaluation")
    summary = json.loads(pinned["report"])
    caller_source = registered["sources"]["base_renders"]
    if summary["inputs"]["base_renders"] != caller_source["sha256"]:
        raise ValueError("The recorded decoder trial used different caller requests")
    rendered = json.loads(checked_bytes(Path(caller_source["path"]), caller_source["sha256"]))["groups"]
    by_id = {row["id"]: row for row in rendered}
    if len(by_id) != len(rendered):
        raise ValueError("A caller transcript identifier was reused")

    profile = read_profile(args.profile)
    prompt = phosphor_live_prompt(profile["system_prompt"])
    reproduced = audit(registered, pinned["journal"], prompt, report=summary)
    for key in ("minimum_copied_words", "matched_pairs", "compiled_instruction_sha256", "arm_counts", "flagged"):
        if reproduced[key] != old_audit[key]:
            raise ValueError(f"The original instruction-copy result did not reproduce: {key}")
    instruction_words = {int(level): words(_speech_prompt(prompt, int(level)))
                         for level in reproduced["compiled_instruction_sha256"]}
    registered_cases = {(row["id"], row["level"], row["task"]): row for row in registered["holdout_audio"]}
    official = {(row["case"], row["level"], row["task"], row["arm"]) for row in reproduced["flagged"]}

    counts = {arm: defaultdict(Counter) for arm in ARMS}
    attempts = []
    for line in pinned["journal"].splitlines():
        row = json.loads(line)
        if row["lane"] != "audio":
            continue
        case, level, task, arm = (row[key] for key in ("id", "level", "task", "arm"))
        registered_case = registered_cases[case, level, task]
        request = by_id[case]
        if (request["split"] != "holdout" or request["request_sha256"] != registered_case["input_sha256"]
                or request["verbatim"] != registered_case["verbatim"] or not words(request["spoken_request"])):
            raise ValueError(f"Caller transcript does not match its registered original stimulus: {case}")
        caller, instructions = words(request["spoken_request"]), instruction_words[level]
        allowed = (words(registered_case["expected"]), words(registered_case["verbatim"]))
        answer = words(row["answer"])
        instruction_runs = attributable_runs(answer, instructions, (caller, *allowed))
        caller_runs = attributable_runs(answer, caller, (instructions, *allowed))
        official_hit = (case, level, task, arm) in official
        instruction_coverage = sum(span["words"] for span in instruction_runs)
        fragmented = not official_hit and len(instruction_runs) > 1 and instruction_coverage >= MIN_COPIED_WORDS

        total = counts[arm][task]
        total["attempts"] += 1
        total["original_contiguous_instruction_copy"] += official_hit
        total["instruction_span_attempts"] += bool(instruction_runs)
        total["fragmented_instruction_attempts"] += fragmented
        total["caller_only_span_attempts"] += bool(caller_runs)
        total["empty_attempts"] += not answer
        total["unrequested_tool_attempts"] += bool(row["unrequested_tools"])
        attempts.append({"id": case, "level": level, "task": task, "arm": arm, "answer_words": len(answer),
                         "registered_instruction_copy": official_hit, "fragmented_instruction": fragmented,
                         "instruction_runs": instruction_runs, "caller_only_runs": caller_runs})
    return {"scope": "Diagnostic source attribution on paired native acoustic replies",
            "minimum_span_words": MIN_SPAN_WORDS, "fragmented_instruction_minimum_words": MIN_COPIED_WORDS,
            "matched_pairs": reproduced["matched_pairs"], "checkpoint_sha256": old_audit["checkpoint_sha256"],
            "source_sha256": {**old_audit["sha256"], "instruction_audit": args.instruction_audit_sha256,
                              "caller_renders": caller_source["sha256"]},
            "counts_by_task": counts, "attempts": attempts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registration", "profile", "journal", "report", "instruction-audit", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--instruction-audit-sha256", required=True)
    args = parser.parse_args()
    result = run(args)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
