"""Register quotation and review pairs across several positions in a caller request."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from prepare_prism_expression_curriculum import load_role_contrasts


LAYOUTS = {
    "quotation-first": ("{line} Read that exact line aloud.",
                        "{line} Tell me if that line asks a question or makes a statement."),
    "quotation-middle": ("Here is the next rehearsal line. {line} Please read it as written.",
                         "Here is a rehearsal line. {line} Say whether it asks something or makes a statement."),
    "quotation-last": ("Say these exact words aloud. {line}",
                       "Label the next line as a question or a statement. {line}"),
}
PER_LAYOUT = {"train": 12, "validation": 3, "holdout": 3}
QUESTIONS = set("am are can could did do does had has have how is may was were what when where which who why will would".split())


def pinned(path, expected):
    contents = path.read_bytes()
    if sha256(contents).hexdigest() != expected:
        raise ValueError(f"The source digest changed: {path}")
    return contents


def identity(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def review_response(shape, text):
    evidence = " ".join(text.split()[:4]).lower().rstrip(",")
    return f"It is a {shape}. The line begins with {evidence}."


def order_seed(name, value):
    return sha256(f"prism-quotation-context-20261212/{name}/{value}".encode()).digest()


def partition(conversation):
    publisher = conversation["publisher_recipe_split"]
    if publisher == "val":
        return "holdout"
    if publisher == "train":
        return "validation" if order_seed("split", conversation["conversation_id"])[0] < 51 else "train"
    return None


def collect(conversations, reserved):
    samples = []
    for source in conversations:
        fold = partition(source)
        if not fold:
            continue
        for turn in source["ordered_turns"]:
            text = " ".join(turn["text"].replace("’", "'").split())
            words = identity(text)
            if (not 7 <= len(words) <= 15 or len(text) > 112 or words in reserved
                    or not re.fullmatch(r"[A-Z][A-Za-z', ]+[.?]", text)):
                continue
            shape = "question" if text.endswith("?") else "statement"
            if shape == "question" and words[0] not in QUESTIONS:
                continue
            if turn["conversation_id"] != source["conversation_id"] or turn["publisher_recipe_split"] != source["publisher_recipe_split"]:
                raise ValueError("A source dialogue changed its turn membership or publisher split")
            name = f"{source['conversation_id']}-{turn['turn_id']}"
            samples.append((order_seed("turn", name), fold, name, shape, text, turn))
    return sorted(samples, key=lambda sample: sample[0])


def register(args):
    raw = pinned(args.dialogues, args.dialogues_sha256)
    conversations = [json.loads(line) for line in raw.splitlines() if line.strip()]
    reserved = set()
    for filename, pin in args.exclude:
        past = json.loads(pinned(Path(filename), pin))["groups"]
        for case in past:
            reserved.update(identity(case[field]) for field in ("spoken_request", "verbatim"))
    reserved_sources = getattr(args, "exclude_scene_sources", None) or []
    used_conversations = {row["source_turn"]["conversation_id"] for filename, pin in reserved_sources
                          for row in json.loads(pinned(Path(filename), pin))["rows"]}
    candidates = collect(conversations, reserved)
    selected, source_rows = [], []
    used_openings = set()
    balance = Counter()
    sample_counts = PER_LAYOUT
    if holdout_count := getattr(args, "holdout_per_placement", None):
        sample_counts = {"holdout": holdout_count}
    for fold, count in sample_counts.items():
        for layout, prompts in LAYOUTS.items():
            for index in range(count):
                shape = "question" if index % 2 == 0 else "statement"
                match = next((sample for sample in candidates if sample[1] == fold and sample[3] == shape
                              and sample[5]["conversation_id"] not in used_conversations
                              and identity(sample[4]) not in reserved
                              and identity(review_response(shape, sample[4])) not in reserved
                              and identity(sample[4])[:4] not in used_openings), None)
                if match is None:
                    raise ValueError(f"Insufficient fresh {fold} {shape} conversation turns")
                _, _, name, _, text, turn = match
                feedback = review_response(shape, text)
                name = "context-" + name
                selected.append({"name": name, "split": fold, "emotion": "neutral", "line": text,
                                 "feedback": feedback,
                                 "perform_prompt": prompts[0], "review_prompt": prompts[1]})
                source_rows.append({"scene": name, "split": fold, "position": layout, "sentence_type": shape, "source_turn": turn})
                balance[fold, layout, shape] += 1
                used_conversations.add(turn["conversation_id"])
                used_openings.add(identity(text)[:4])
                reserved.update((identity(text), identity(feedback)))
    args.out.mkdir(mode=0o700)
    path = args.out / "scenes.json"
    path.write_text(json.dumps(selected, indent=2) + "\n")
    load_role_contrasts(path, holdout_only=holdout_count is not None)
    receipt = {
        "scope": "Research quotation and grounded review from pinned conversational source text",
        "dialogues_sha256": args.dialogues_sha256, "excluded_receipts_sha256": [pin for _, pin in args.exclude],
        "scenes_sha256": sha256(path.read_bytes()).hexdigest(), "rows": source_rows,
        "counts": [{"split": split, "position": layout, "sentence_type": shape, "scenes": count}
                   for (split, layout, shape), count in sorted(balance.items())],
    }
    if reserved_sources:
        receipt["excluded_scene_sources_sha256"] = [pin for _, pin in reserved_sources]
    (args.out / "sources.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--dialogues", required=True, type=Path)
    cli.add_argument("--dialogues-sha256", required=True)
    cli.add_argument("--exclude", required=True, action="append", nargs=2, metavar=("MANIFEST", "SHA256"))
    cli.add_argument("--exclude-scene-sources", action="append", nargs=2, metavar=("SOURCES", "SHA256"))
    cli.add_argument("--holdout-per-placement", type=int, help="Register only fresh held-out scenes, at this count per placement")
    cli.add_argument("--out", required=True, type=Path)
    options = cli.parse_args()
    if options.holdout_per_placement is not None and options.holdout_per_placement < 1:
        cli.error("held-out scenes per placement must be positive")
    register(options)
