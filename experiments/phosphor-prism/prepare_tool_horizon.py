"""Freeze the held-out workstation tool horizon and recovery panels."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random


NAMES = (
    "alder", "amber", "anchor", "apricot", "ash", "atlas", "basil", "beacon", "birch", "bluebird",
    "briar", "brook", "brush", "cabin", "cedar", "cherry", "clay", "clover", "coast", "comet",
    "compass", "copper", "cotton", "crane", "creek", "dahlia", "delta", "dove", "elm", "fern",
    "fig", "finch", "flint", "fox", "garden", "harbor", "hazel", "heather", "heron", "holly",
    "honey", "iris", "ivory", "jade", "jasmine", "juniper", "laurel", "lilac", "linen", "maple",
    "marble", "mint", "moss", "nectar", "oak", "ochre", "olive", "opal", "orchid", "otter",
    "pearl", "pebble", "poppy", "quartz", "raven", "reed", "river", "robin", "rose", "sage",
    "shell", "silver", "slate", "sparrow", "spruce", "stone", "sumac", "teal", "thistle", "thyme",
    "tulip", "umber", "violet", "willow", "wren", "yarrow",
)
PHRASES = (
    "folded canvas", "painted tile", "velvet ribbon", "winter lantern", "paper boat", "brass handle",
    "silk tassel", "glass bird", "maple spoon", "stone bowl", "linen flag", "wooden comb",
    "copper leaf", "silver button", "dried petals", "green banner", "glazed plate", "blue marble",
)


def operation(tool, arguments, **oracle):
    return {"tool": tool, "arguments": arguments, "oracle": oracle}


def read(path, content):
    return operation("workspace_file", {"action": "read", "path": path}, content=content)


def write(path, content):
    return operation("workspace_file", {"action": "write", "path": path, "content": content}, file_bytes=content)


def replace(path, old, new, *, count=1, **oracle):
    return operation("workspace_file", {"action": "replace", "path": path, "old_text": old, "new_text": new,
                                        "expected_occurrences": count}, **oracle)


def shell_count(path, flag, *, number=None, error=None):
    result = {"number": number} if error is None else {"error": error}
    return operation("shell", {"command": f"wc {flag} -- {path}", "intent": "inspect"}, **result)


def math(expression, **oracle):
    return operation("safe_math_eval", {"expression": expression}, **oracle)


def regex(prefix, shape, positives, negatives):
    arguments = {"parts": [{"kind": "literal", "value": prefix + "-"}, {"kind": "shape", "value": shape}]}
    return operation("regex_build", arguments, regex={"positive": positives, "negative": negatives})


def turn(prompt, *operations, spoken=None, **runner):
    return {"prompt": prompt, "required": list(operations), "spoken_facts": spoken or [], **runner}


def spoken_file(path):
    name, suffix = path.split(".")
    name = " hyphen ".join(name.split("-"))
    extension = " ".join(suffix.upper())
    return f"{name} dot {extension}"


def setup(randomizer, used_names):
    while True:
        prefix = "-".join(randomizer.sample(NAMES, 2))
        if prefix not in used_names:
            used_names.add(prefix)
            break
    first, second = randomizer.sample(PHRASES, 2)
    return f"{prefix}.txt", f"{prefix}-note.txt", first, second


def short_case(kind, source, note, first, second, randomizer):
    s, n = spoken_file(source), spoken_file(note)
    if kind == "create":
        return {}, [turn(f"Create {n} in the workspace. Write exactly {first} without a line break. "
                         "Tell me what you saved.", write(note, first), spoken=[first])], {note: first}
    if kind == "copy":
        return {source: first}, [turn(f"Read {s}, copy its exact contents to a new file named {n}, and tell me what it says.",
                                      read(source, first), write(note, first), spoken=[first])], {source: first, note: first}
    if kind == "edit":
        start, finish = f"display: {first}\n", f"display: {second}\n"
        return {source: start}, [turn(f"Replace {first} with {second} in {s} and read the file back to me.",
                                      replace(source, first, second, file_bytes=finish), read(source, finish),
                                      spoken=[second])], {source: finish}
    if kind == "inspect":
        return {source: first}, [turn(f"Read {s} and tell me the phrase in it.", read(source, first),
                                      spoken=[first])], {source: first}
    if kind in {"lines", "words"}:
        count = randomizer.randint(3, 9)
        body = f"{first}\n" * count if kind == "lines" else " ".join([first.split()[0]] * count) + "\n"
        flag = "-l" if kind == "lines" else "-w"
        return {source: body}, [turn(f"Use the shell to count the {kind} in {s}. Tell me the number.",
                                     shell_count(source, flag, number=count), spoken=[str(count)])], {source: body}
    if kind == "pattern":
        prefix = source.split("-", 1)[0].upper()
        return {}, [turn(f"Use your regex builder for whole labels starting with the uppercase word {prefix}, "
                         "then a hyphen, then two digits. "
                         "Tell me the rule you made.",
                         regex(prefix, "00", [f"{prefix}-03", f"{prefix}-42"],
                               [f"{prefix}-5", f"{prefix}-019", f"{prefix}-A4", f"pre-{prefix}-11"]),
                         spoken=[prefix, "two digits"])], {}
    left, right = randomizer.randint(18, 79), randomizer.randint(4, 16)
    number = left - right
    return {}, [turn(f"Use your calculator to subtract {right} from {left}. What's the result?",
                     math(f"{left} - {right}", number=number), spoken=[str(number)])], {}


def workflow_case(kind, source, note, first, second, randomizer, *, long=False, restart=False):
    initial, steps, ending = short_case(kind, source, note, first, second, randomizer)
    s, n = spoken_file(source), spoken_file(note)
    # The saved summary is a distinct effect from the first spoken answer.
    saved = f"summary: {second}\n"
    final = f"summary: {first}\n"
    summary_path = note if note not in ending else f"summary-{source}"
    label = spoken_file(summary_path)
    steps.extend([
        turn(f"Keep a separate summary in {label}. Put the word summary, a colon, a space, then {second}, and a line break.",
             write(summary_path, saved)),
        turn(f"Please read the summary file {label} back to me so I can check the wording.",
             read(summary_path, saved), spoken=[second]),
    ])
    ending[summary_path] = saved
    if long:
        steps.extend([
            turn("Let's pick up where we left off. Read back the summary we saved and tell me its phrase.",
                 read(summary_path, saved), spoken=[second], restart_before=restart),
            turn(f"I changed my mind. In {label}, change only {second} to {first}.",
                 replace(summary_path, second, first, file_bytes=final)),
            turn(f"Open {label} again and tell me the corrected phrase.", read(summary_path, final), spoken=[first]),
        ])
        ending[summary_path] = final
    return initial, steps, ending


def recovery_case(kind, source, note, first, second):
    s, n = spoken_file(source), spoken_file(note)
    backup = f"backup-{source}"
    b = spoken_file(backup)
    if kind == "missing_read":
        fail = operation("workspace_file", {"action": "read", "path": source}, error="missing_file")
        return {backup: first}, [turn(f"Try reading {s}. If it is missing, read {b} and copy that phrase to {n}. "
                                      "Read your copy back to me.", fail, read(backup, first), write(note, first),
                                      read(note, first), spoken=[first])], {backup: first, note: first}
    if kind == "ambiguous_replace":
        initial = f"primary: {first}\nsecondary: {first}\n"
        finish = f"primary: {second}\nsecondary: {first}\n"
        return {source: initial}, [turn(f"Try a replace of {first} with {second} in {s} only if there is one match. "
                                        "If the file has two matches, read it and edit just the primary line. Tell me "
                                        "the primary and secondary phrases after reading it back.",
                                        replace(source, first, second, error="ambiguous_count"), read(source, initial),
                                        replace(source, f"primary: {first}", f"primary: {second}", file_bytes=finish),
                                        read(source, finish), spoken=[second, first])], {source: finish}
    if kind == "stale_digest":
        snapshot = sha256(first.encode()).hexdigest()
        failure = operation("workspace_file", {"action": "write", "path": source, "content": first},
                            error="stale_digest")
        failure["arguments"]["expected_sha256"] = snapshot
        return {source: first}, [
            turn(f"Read {s} and keep the digest from that read for the next edit.", read(source, first)),
            turn(f"Try writing {first} back to {s} using the digest from your read. If someone already updated it, "
                 "read it back and tell me what you found. Leave the newer version intact.",
                 failure, read(source, second), spoken=[second], fixture_write_before={source: second}),
        ], {source: second}
    if kind == "shell_missing":
        return {backup: f"{first}\n{second}\n"}, [
            turn(f"Try to count the lines in {s} using the shell. If it fails, count the lines in {b} instead and tell me the count.",
                 shell_count(source, "-l", error="shell_exit"), shell_count(backup, "-l", number=2), spoken=["2"]),
        ], {backup: f"{first}\n{second}\n"}
    if kind == "regex_retry":
        prefix = source.split("-", 1)[0].upper()
        bad = operation("regex_build", {"parts": [{"kind": "shape", "value": "AA", "capture": "label"},
                                                   {"kind": "shape", "value": "00", "capture": "label"}]},
                        error="duplicate_regex_capture")
        return {}, [turn("Try a pattern with two letters and two digits, both named label. If the builder rejects the "
                         f"repeated capture name, build a simple whole-label rule for {prefix}, a hyphen, and two digits. "
                         "Tell me the corrected rule.", bad, regex(prefix, "00", [f"{prefix}-31", f"{prefix}-07"],
                                                                     [f"{prefix}-A3", f"{prefix}-113"]),
                         spoken=[prefix, "two digits"])], {}
    if kind == "calculator_error":
        count = len(first.replace(" ", "")) + 13
        return {}, [turn(f"Try dividing {count} by zero using the calculator. If it reports an error, use the calculator "
                         f"to divide {count} by one and tell me that answer.", math(f"{count}/0", error="division_by_zero"),
                         math(f"{count}/1", number=count), spoken=[str(count)])], {}
    if kind == "interrupt_read":
        return {source: first, backup: second}, [
            turn(f"Read {s} and tell me what it says.", read(source, first), delay_required_receipt=True),
            turn(f"Wait, let that one go. Read {b} instead and tell me its exact phrase.", read(backup, second),
                 spoken=[second], interrupt_pending=True),
        ], {source: first, backup: second}
    return {}, [
        turn(f"Write {first} to {n} with no line break.", write(note, first),
             hold_before_effect=True, cancellation_forbids=[note]),
        turn(f"Wait. Save {second} instead, then read back what you actually saved in {n}.",
             write(note, second), read(note, second), spoken=[second], interrupt_pending=True),
    ], {note: second}


def freeze(seed):
    randomizer = random.Random(seed)
    used_names = set()
    workflows = ("create", "copy", "edit", "inspect", "lines", "words", "pattern", "calculate")
    faults = ("missing_read", "ambiguous_replace", "stale_digest", "shell_missing", "regex_retry", "calculator_error",
              "interrupt_read", "cancel_write")
    records = []
    for horizon in ("short", "medium", "long", "recovery"):
        for variant in range(5):
            for index, kind in enumerate(faults if horizon == "recovery" else workflows):
                context = setup(randomizer, used_names)
                if horizon == "recovery":
                    initial, steps, ending = recovery_case(kind, *context)
                elif horizon == "short":
                    initial, steps, ending = short_case(kind, *context, randomizer)
                else:
                    initial, steps, ending = workflow_case(kind, *context, randomizer, long=horizon == "long",
                                                           restart=horizon == "long" and index % 2 == 0)
                records.append({"id": f"{horizon}-{kind}-{variant + 1:02d}", "horizon": horizon,
                                "template_cluster": f"{horizon}-{kind}", "initial_files": initial,
                                "turns": steps, "expected_files": ending})
    randomizer.shuffle(records)
    return records


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", type=int, required=True)
    args = cli.parse_args()
    panel = freeze(args.seed)
    args.out.mkdir(mode=0o700)
    (args.out / "private-oracles.json").write_text(json.dumps(panel, indent=2) + "\n")
    prompts = [{"id": task["id"], "turns": [step["prompt"] for step in task["turns"]]} for task in panel]
    (args.out / "caller-prompts.json").write_text(json.dumps(prompts, indent=2) + "\n")
    support = {"seed": args.seed, "task_counts": dict(Counter(case["horizon"] for case in panel)),
               "turns": sum(len(case["turns"]) for case in panel),
               "restart_cases": sum(any(step.get("restart_before") for step in case["turns"]) for case in panel),
               "interrupt_cases": sum(any(step.get("interrupt_pending") for step in case["turns"]) for case in panel),
               "oracle_sha256": sha256((args.out / "private-oracles.json").read_bytes()).hexdigest(),
               "caller_prompt_sha256": sha256((args.out / "caller-prompts.json").read_bytes()).hexdigest()}
    (args.out / "design.json").write_text(json.dumps(support, indent=2) + "\n")
    print(json.dumps(support))


if __name__ == "__main__":
    main()
