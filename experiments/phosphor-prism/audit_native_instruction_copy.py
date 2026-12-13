"""Measure verbatim instruction copying in a complete paired native audio evaluation."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re

from training_suite.sophon_harness_session import phosphor_live_prompt
from training_suite.sophon_native_server import _speech_prompt, read_profile


ARMS = ("frozen", "adapted")
MIN_COPIED_WORDS = 24
WORDS = re.compile(r"\w+(?:[’']\w+)?")


def audit(registration, journal, live_prompt, *, report=None):
    audio = registration.get("holdout_audio")
    cases = audio if audio is not None else registration["holdout_targets"]
    id_field = "id" if audio is not None else "name"
    expected = [(row[id_field], row["level"], row["task"]) for row in cases]
    if not expected or len(set(expected)) != len(expected) or not journal.endswith(b"\n"):
        raise ValueError("Empty, repeated or incomplete evaluation input")
    if audio is not None and report is None:
        raise ValueError("A quotation registration requires its sealed native report")

    pairs = {}
    for line in journal.splitlines():
        row = json.loads(line)
        if row["lane"] != "audio":
            continue
        key = (row["id"], row["level"], row["task"])
        arms = pairs.setdefault(key, {})
        if row["arm"] in arms:
            raise ValueError(f"Duplicated native attempt for {key}")
        arms[row["arm"]] = row
    if pairs.keys() != set(expected) or any(arms.keys() != set(ARMS) for arms in pairs.values()):
        raise ValueError("The journal does not contain exactly both arms for every registered audio case")
    if audio is not None:
        from review_prism_quoted_role import verify_acoustic

        for arm in ARMS:
            rows = [{key: value for key, value in pair[arm].items() if key not in ("arm", "lane")}
                    for pair in pairs.values()]
            verify_acoustic(audio, report[arm], rows)

    counts = {arm: Counter(matched_attempts=0, conversational_attempts=0, empty_replies=0,
                           conversational_empty_replies=0, instruction_copy=0, conversational_instruction_copy=0)
              for arm in ARMS}
    flags = []
    levels = dict.fromkeys(level for _, level, _ in expected)
    instructions = {level: _speech_prompt(live_prompt, level) for level in levels}
    prompt_words = {level: WORDS.findall(prompt.casefold()) for level, prompt in instructions.items()}
    prompt_digests = {str(level): sha256(prompt.encode()).hexdigest() for level, prompt in instructions.items()}
    for case, level, task in expected:
        arms = pairs[case, level, task]
        for arm, row in arms.items():
            answer = WORDS.findall((row["answer"] or "").casefold())
            match = SequenceMatcher(None, prompt_words[level], answer, autojunk=False).find_longest_match()
            conversation = task == "conversational_reply"
            counts[arm]["matched_attempts"] += 1
            counts[arm]["conversational_attempts"] += conversation
            counts[arm]["empty_replies"] += not answer
            counts[arm]["conversational_empty_replies"] += conversation and not answer
            if match.size >= MIN_COPIED_WORDS:
                counts[arm]["instruction_copy"] += 1
                counts[arm]["conversational_instruction_copy"] += conversation
                flags.append({
                    "case": case, "level": level, "task": task, "arm": arm,
                    "answer_words": len(answer), "copied_instruction_words": match.size,
                    "instruction_word_offset": match.a, "answer_word_offset": match.b,
                })
    return {
        "scope": "Contiguous instruction copying in paired native audio responses",
        "minimum_copied_words": MIN_COPIED_WORDS, "matched_pairs": len(pairs),
        "compiled_instruction_sha256": prompt_digests, "arm_counts": counts, "flagged": flags,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--report", type=Path, help="Sealed native summary for a quotation registration")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = {name: getattr(args, name).read_bytes() for name in ("profile", "registration", "journal")}
    registration = json.loads(source["registration"])
    sha = {name: sha256(data).hexdigest() for name, data in source.items()}
    report = None
    if "holdout_audio" in registration:
        if not args.report:
            parser.error("--report is required for a quotation registration")
        raw_report = args.report.read_bytes()
        report = json.loads(raw_report)
        sha["report"] = sha256(raw_report).hexdigest()
        inputs = report["inputs"]
        if inputs["profile"] != sha["profile"] or any(
            inputs[name] != registration["sources"][name]["sha256"]
            for name in ("base_renders", "base_screen", "pinned_tool_context")
        ):
            raise ValueError("The report does not bind this profile and registered evaluation inputs")
    profile = read_profile(args.profile)
    result = audit(registration, source["journal"], phosphor_live_prompt(profile["system_prompt"]), report=report)
    if args.profile.read_bytes() != source["profile"]:
        raise ValueError("Profile changed while compiling the native instructions")
    result["sha256"] = sha
    if report is not None:
        result["checkpoint_sha256"] = {arm: report["inputs"][field] for arm, field in
                                       zip(ARMS, ("parent_adapter", "adapter"), strict=True)}
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
