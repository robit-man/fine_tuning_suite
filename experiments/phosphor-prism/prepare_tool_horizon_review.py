"""Prepare blind spoken-fact listening and export judgments to the horizon scorer."""

import argparse
import csv
import json
from pathlib import Path
from random import Random
from shutil import copyfile

from prepare_argument_listening import caller_clip
from score_tool_horizon import load_audio_inventory, verify_artifacts
from tool_horizon_recording import file_sha, write_json


FIELDS = ("review_id", "context", "turn", "speaker_clip", "words_heard",
          "fact_numbers_heard", "no_conflicting_facts", "notes")


def read_capture(root, task, runtime, panel_sha):
    receipt_path = root / task["id"] / "receipt.json"
    if not receipt_path.is_file():
        return None
    receipt = json.loads(receipt_path.read_text())
    if (receipt["runtime_id"] != runtime or receipt["panel_sha256"] != panel_sha
            or len(receipt["turns"]) != len(task["turns"])
            or not verify_artifacts(receipt_path.parent, receipt)):
        raise ValueError(f"the sealed horizon capture changed: {receipt_path}")
    return receipt


def prepare(cases, inputs, captures, output, seed):
    panel = json.loads(cases.read_text())
    panel_sha = file_sha(cases)
    inventory = load_audio_inventory(panel, inputs)
    input_sha = file_sha(inputs)
    sources = {}
    for root in captures:
        identity = json.loads((root / "capture-identity.json").read_text())
        runtime = identity["runtime_id"]
        if (identity["panel_sha256"], identity["inputs_sha256"]) != (panel_sha, input_sha) or runtime in sources:
            raise ValueError(f"capture identity does not match the review inputs: {root}")
        sources[runtime] = root

    listening = output / "listening"
    output.mkdir(mode=0o700)
    for name in ("caller", "speaker", "context"):
        (listening / name).mkdir(parents=True, mode=0o700)
    rows, key, contexts = [], {}, {}
    published = dict.fromkeys(sources, 0)
    assignments = [(task, runtime) for task in panel for runtime in sorted(sources)]
    Random(seed).shuffle(assignments)
    for assignment, (task, runtime) in enumerate(assignments, 1):
        case = task["id"]
        root = sources[runtime]
        receipt = read_capture(root, task, runtime, panel_sha)
        if receipt is None:
            continue
        published[runtime] += 1
        label = f"episode-{assignment:03d}"
        context = f"context/{label}.json"
        public = []
        for index, (step, caller, observed) in enumerate(zip(
                task["turns"], inventory[case]["utterances"], receipt["turns"], strict=True), 1):
            if observed.get("pcm_sha256") not in (None, caller["pcm_sha256"]):
                raise ValueError(f"mismatched caller waveform in {case}, turn {index}")
            caller_path = f"caller/{caller['prompt_sha256']}.wav"
            if not caller["pcm_sha256"]:
                raise ValueError(f"missing frozen caller audio in {case}, turn {index}")
            if not (listening / caller_path).is_file():
                caller_clip(inputs.parent / f"{caller['prompt_sha256']}.pcm", listening / caller_path)
            speaker = None
            if observed.get("completed_playback"):
                if not (observed.get("speaker_sha256") and observed.get("speaker_artifact")):
                    raise ValueError(f"missing speaker audio evidence in {case}, turn {index}")
                speaker = f"speaker/{label}-{index:02d}.wav"
                copyfile(root / case / observed["speaker_artifact"], listening / speaker)
            facts = step["spoken_facts"]
            public.append({"turn": index, "caller_clip": caller_path, "caller_request": step["prompt"],
                           "speaker_clip": speaker, "facts": dict(enumerate(facts, 1))})
            if facts and speaker:
                review_id = f"{label}-{index:02d}"
                rows.append((review_id, context, index, speaker, "", "", "", ""))
                key[review_id] = {"runtime_id": runtime, "case": case, "turn": index, "facts": facts,
                                  "context": context, "speaker_clip": speaker, "speaker_sha256": observed["speaker_sha256"]}
        write_json(listening / context, public)
        contexts[context] = file_sha(listening / context)

    with (listening / "ratings.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    (listening / "instructions.txt").write_text(
        "Copy ratings.csv and open the context file for each episode. Play prior turns in order when the reply depends on them.\n"
        "Play the current caller and speaker clips and record the words you heard. Write 'unintelligible' if needed.\n"
        "Use the numbered facts in the context file. Enter the numbers the reply actually conveys as a JSON list such as [1, 3].\n"
        "Enter [] when you hear none of the facts. Mark no_conflicting_facts as yes or no. Use no if you cannot judge the reply.\n"
        "Leave all judgment fields blank for rows you have not reviewed. Submit only your copy of the ratings file.\n"
    )
    write_json(output / "private-key.json", {"panel_sha256": panel_sha, "inputs_sha256": input_sha, "seed": seed,
                                          "capture_roots": {runtime: str(root) for runtime, root in sources.items()},
                                          "episodes_captured": published, "contexts": contexts, "reviews": key})
    return {"episodes_captured": published, "audible_facts_review_rows": len(key)}


def export(packet, ratings, reviewer, output):
    if not reviewer.strip():
        raise ValueError("provide the independent reviewer's ID")
    packet_key = json.loads((packet / "private-key.json").read_text())
    key = packet_key["reviews"]
    seen, checked_contexts = set(), set()
    reviews = {runtime: [] for runtime in packet_key["episodes_captured"]}
    with ratings.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("the ratings columns do not match the listening packet")
        for row in reader:
            name = row["review_id"]
            item = key.get(name)
            if (name in seen or item is None or None in row or None in row.values()
                    or (row["context"], row["turn"], row["speaker_clip"])
                    != (item["context"], str(item["turn"]), item["speaker_clip"])):
                raise ValueError(f"ratings row does not match the sealed listening item: {name}")
            seen.add(name)
            words, marks, conflicts = (row[field].strip() for field in FIELDS[4:7])
            if not (words or marks or conflicts):
                continue
            if not words or conflicts not in {"yes", "no"}:
                raise ValueError(f"incomplete listening judgment: {name}")
            numbers = json.loads(marks)
            facts = item["facts"]
            if (not isinstance(numbers, list) or any(type(number) is not int or not 1 <= number <= len(facts)
                                                   for number in numbers) or len(set(numbers)) != len(numbers)):
                raise ValueError(f"invalid fact numbers: {name}")
            context = item["context"]
            if context not in checked_contexts:
                if file_sha(packet / "listening" / context) != packet_key["contexts"][context]:
                    raise ValueError(f"episode context does not match the listening packet: {context}")
                checked_contexts.add(context)
            if file_sha(packet / "listening" / item["speaker_clip"]) != item["speaker_sha256"]:
                raise ValueError(f"speaker audio does not match the sealed capture: {name}")
            reviews[item["runtime_id"]].append({"case": item["case"], "turn": item["turn"], "reviewer": reviewer,
                "speaker_sha256": item["speaker_sha256"], "words_heard": words, "facts_verified": [facts[n - 1] for n in numbers],
                "no_conflicting_facts": conflicts == "yes", "notes": row["notes"]})
    output.mkdir(mode=0o700)
    for index, runtime in enumerate(sorted(reviews), 1):
        rows = reviews[runtime]
        path = output / f"arm-{index}.jsonl"
        with path.open("x") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
    write_json(output / "evidence.json", {"private_key_sha256": file_sha(packet / "private-key.json"),
               "ratings_sha256": file_sha(ratings), "arms": {
                   f"arm-{index}.jsonl": {"runtime_id": runtime, "reviewed_turns": len(reviews[runtime]),
                                         "sha256": file_sha(output / f"arm-{index}.jsonl")}
                   for index, runtime in enumerate(sorted(reviews), 1)}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    packet_parser = commands.add_parser("prepare")
    for option in ("cases", "inputs", "out"):
        packet_parser.add_argument(f"--{option}", type=Path, required=True)
    packet_parser.add_argument("--capture", action="append", type=Path, required=True)
    packet_parser.add_argument("--seed", type=int, required=True)
    export_parser = commands.add_parser("export")
    for option in ("packet", "ratings", "out"):
        export_parser.add_argument(f"--{option}", type=Path, required=True)
    export_parser.add_argument("--reviewer", required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        print(json.dumps(prepare(args.cases, args.inputs, args.capture, args.out, args.seed)))
    else:
        export(args.packet, args.ratings, args.reviewer, args.out)
