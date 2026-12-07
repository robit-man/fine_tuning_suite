"""Package naturalness caller clips flagged by two recognizers, with ordered context."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from prepare_argument_listening import caller_clip
from score_naturalness_qualification import panel_inputs
from screen_extended_spoken_intent import read_lines, screen_units
from tool_horizon_recording import file_sha, write_json


def indexed(rows, expected):
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows) or result.keys() != expected:
        raise ValueError("caller review requires exactly one observation per registered turn")
    return result


def verify_screens(scans, joined, cases, inputs, expected):
    summary = json.loads(joined.read_text())
    if summary["cases_sha256"] != file_sha(cases):
        raise ValueError("recognition summary differs from the registered naturalness panel")
    rows = indexed(summary["rows"], expected)
    panel_digest, manifest_digest = file_sha(cases), file_sha(inputs)
    observations, models = [], []
    sources = {str(joined.resolve()): file_sha(joined)}
    for scan in scans:
        receipt = scan / "sealed.json"
        observed = scan / "observations.jsonl"
        sealed = json.loads(receipt.read_text())
        if (sealed["cases_sha256"] != panel_digest or sealed["audio_manifest_sha256"] != manifest_digest
                or sealed["observations_sha256"] != file_sha(observed) or not sealed["lexical_only"]
                or sealed["attempted"] != len(expected)):
            raise ValueError(f"recognizer receipt differs from the sealed inputs: {receipt}")
        observations.append(indexed(read_lines(observed), expected))
        models.append(sealed["model_sha256"])
        sources.update({str(path.resolve()): file_sha(path) for path in (receipt, observed)})
    if len(set(models)) != 2 or models != summary["model_sha256"]:
        raise ValueError("use the two distinct recognizers from the sealed summary in the published order")
    return rows, observations, sources


def prepare(cases, registration, inputs, gates, joined, scans, output):
    panel, _, inventory = panel_inputs(cases, registration, inputs, gates)
    units = screen_units(panel, lexical_only=True)
    screen, observations, source_hashes = verify_screens(scans, joined, cases, inputs, {unit["id"] for unit in units})
    turn_ids = iter(unit["id"] for unit in units)
    listening = output / "listening"
    for subdirectory in ("audio", "context"):
        (listening / subdirectory).mkdir(parents=True, mode=0o700)
    counts = Counter(registered_conversations=len(panel), registered_turns=len(units))
    by_slice, private, ratings = {}, {}, []
    for episode, case in enumerate(panel, 1):
        audio = inventory[case["id"]]["utterances"]
        name = f"caller-{episode:03d}"
        flags, context = [], []
        slice_counts = by_slice.setdefault(case["slice"], Counter())
        for index, (entry, clip) in enumerate(zip(case["turns"], audio, strict=True), 1):
            identity = next(turn_ids)
            arms = [arm[identity] for arm in observations]
            if any((row["prompt_sha256"], row["pcm_sha256"]) != (clip["prompt_sha256"], clip["pcm_sha256"])
                   for row in arms):
                raise ValueError(f"recognizers used different caller audio on {identity}")
            exact = [row["strict_tokens_match"] for row in arms]
            if screen[identity] != {"id": identity, "paired": True, "exact_both": all(exact), "exact_either": any(exact)}:
                raise ValueError(f"recognizer summary disagrees with its observations: {identity}")
            flagged = not any(exact)
            if flagged:
                flags.append(index)
            path = f"audio/{name}-{index:02d}.wav"
            context.append({"turn": index, "caller_wav": path})
            continuity = bool(entry.get("continuity_check"))
            outcome = {"exact_both": int(all(exact)), "exact_either": int(any(exact)), "flagged_turns": int(flagged),
                       "continuity_checks": int(continuity), "flagged_continuity_turns": int(continuity and flagged),
                       "continuity_checks_with_flagged_input_prefix": int(continuity and bool(flags))}
            for counter in (counts, slice_counts):
                counter.update(outcome)
            if not flagged:
                continue
            item = f"{name}-{index:02d}"
            ratings.append([item, f"context/{item}.json", path, "", "", ""])
            private[item] = {"case": case["id"], "turn": index, "authored_prompt": entry["prompt"],
                             "continuity_check": entry.get("continuity_check"), "recognition": arms}
            write_json(listening / "context" / f"{item}.json", context)
        if flags:
            counts["flagged_conversations"] += 1
            for row, clip in zip(context[:flags[-1]], audio[:flags[-1]], strict=True):
                caller_clip(inputs.parent / f"{clip['prompt_sha256']}.pcm", listening / row["caller_wav"])

    with (listening / "notes.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["item", "caller_context", "target_caller_wav", "reviewer", "words_heard", "notes"])
        writer.writerows(ratings)
    (listening / "instructions.txt").write_text(
        "Make your own copy of notes.csv. For each item, listen to the target clip and record the words you hear. "
        "Use the ordered caller clips linked in the context file when you need earlier conversation. "
        "Preserve literal names, numbers, negation, and requested corrections. Mark uncertain words as unclear. "
        "Record only caller wording in this worksheet.\n", encoding="utf-8",
    )
    source_hashes.update({str(path.resolve()): file_sha(path) for path in (cases, inputs, registration, gates)})
    artifacts = {str(path.relative_to(listening)): file_sha(path) for path in sorted(listening.rglob("*")) if path.is_file()}
    write_json(output / "private-key.json", {"sources": source_hashes, "items": private, "listening_files": artifacts})
    return {"scope": "Caller fixture screening and listening queue for the full registered naturalness panel",
            **counts, "by_slice": by_slice, "blank_listening_items": len(ratings)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "registration", "inputs", "gates", "joined", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--scan", type=Path, action="append", required=True)
    args = parser.parse_args()
    result = prepare(args.cases, args.registration, args.inputs, args.gates, args.joined, args.scan, args.out)
    write_json(args.out / "screen-audit.json", result)


if __name__ == "__main__":
    main()
