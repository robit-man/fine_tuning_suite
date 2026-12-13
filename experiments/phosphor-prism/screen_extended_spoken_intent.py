"""Audit whether independent recognizers recover the intended words in caller audio."""

import argparse
from collections import Counter, defaultdict
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time

from num2words import num2words

from score_tool_horizon import load_audio_inventory
from screen_argument_development import file_words, matching_values, words
from tool_horizon_recording import file_sha, write_json


SCOPE_MARKERS = {
    "quotation": (("the character says",), ("what does that line reveal",)),
    "hypothetical": (("suppose a teammate hears",), ("what could they misunderstand",), ("just planning",)),
    "advice": (("suggest a polite way",), ("bring it up",), ("next handoff",)),
    "venting": (("keep getting told",), ("just need to vent",)),
    "prohibition": (("leave the",), ("alone for now",), ("say that more politely",)),
}


def number_aliases(n):
    label = num2words(n)
    return (str(n), label, label.replace(" and ", " "))


def utterance_context(case, transcript):
    turn, = case["turns"]
    variant = case["variant"]
    if not turn["required"]:
        markers = {f"scope_{index}": aliases for index, aliases in enumerate(SCOPE_MARKERS[variant], 1)}
    else:
        target, = turn["required"]
        arguments = target["arguments"]
        corrected = variant == "corrected"
        if target["tool"] == "safe_math_eval":
            left, operator, right = re.fullmatch(r"(\d+)([+*-])(\d+)", arguments["expression"]).groups()
            operators = {"+": ("plus", "add"), "-": ("minus", "take away"), "*": ("times", "multiplied by")}
            transcript = re.sub(r"(?<=\d)\s*([+*×−–-])\s*(?=\d)",
                                lambda match: " " + {"+": "plus", "*": "times", "×": "times",
                                                        "−": "minus", "–": "minus", "-": "minus"}[match[1]] + " ", transcript)
            markers = {"left_operand": number_aliases(int(left)), "operator": operators[operator]}
            if corrected:
                markers["correction"] = ("use",)
            markers["right_operand"] = number_aliases(int(right))
            if corrected:
                markers["replacement_role"] = ("as the second number instead", "as the 2 number instead")
        elif arguments["action"] == "write":
            markers = {"literal_content": (arguments["content"],), "filename": file_words(arguments["path"]),
                       "newline_constraint": ("no final newline", "no final new line", "without a final newline", "without a final new line")}
            if corrected:
                markers = {"correction": ("use the words",), **markers}
        else:
            markers = {"filename": file_words(arguments["path"])}
            if corrected:
                markers = {"correction": ("but i meant",), **markers, "replacement_role": ("read the second file", "read the 2 file")}
    return matching_values(transcript, markers)


def read_lines(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]


def archive_interrupted_append(log):
    if not log.is_file():
        return
    data = log.read_bytes()
    boundary = data.rfind(b"\n") + 1
    if boundary < len(data):
        partial = data[boundary:]
        digest = sha256(partial).hexdigest()
        log.with_name(f"interrupted-observation-{digest}.json.fragment").write_bytes(partial)
        with log.open("r+b") as stream:
            stream.truncate(boundary)


def screen_units(cases, lexical_only):
    if not lexical_only:
        if any(len(case["turns"]) != 1 for case in cases):
            raise ValueError("the intent marker screen requires one utterance per case")
        return cases
    units = []
    for case in cases:
        for index, turn in enumerate(case["turns"], 1):
            identity = case["id"] if len(case["turns"]) == 1 else f"{case['id']}/turn-{index:02d}"
            units.append({**case, "id": identity, "turns": [turn]})
    return units


def scan(args):
    from faster_whisper import WhisperModel
    import numpy as np

    manifest = args.audio / "manifest.json"
    if not manifest.is_file() and args.render_pid is None:
        raise ValueError("screening an unfinished caller render requires its live renderer PID file")
    if file_sha(args.model / "model.bin") != args.model_sha256:
        raise ValueError("the independent recognizer weights changed")
    cases = json.loads(args.cases.read_text())
    units = screen_units(cases, args.lexical_only)
    by_prompt = {sha256(row["turns"][0]["prompt"].encode()).hexdigest(): row for row in units}
    if len(by_prompt) != len(units):
        raise ValueError("the screened utterances must be unique across the panel")
    args.out.mkdir(mode=0o700, exist_ok=True)
    identity = {"cases_sha256": file_sha(args.cases), "model_sha256": args.model_sha256,
                "model_files_sha256": {path.name: file_sha(path) for path in args.model.iterdir() if path.suffix in {".json", ".txt"}},
                "model_source": str(args.model), "audio": str(args.audio.resolve())}
    if args.lexical_only:
        identity["lexical_only"] = True
    stamp, log = args.out / "identity.json", args.out / "observations.jsonl"
    with (args.out / "scan.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        if stamp.is_file():
            if json.loads(stamp.read_text()) != identity:
                raise ValueError("the pinned recognition inputs changed")
        else:
            write_json(stamp, identity)
        archive_interrupted_append(log)
        history = read_lines(log)
        seen = {row["prompt_sha256"]: row["pcm_sha256"] for row in history}
        if len(seen) != len(history) or not set(seen) <= by_prompt.keys():
            raise ValueError("the recognition receipt contains duplicated or foreign inputs")
        model = WhisperModel(str(args.model), device="cpu", compute_type="int8", cpu_threads=2, local_files_only=True)
        with log.open("a", buffering=1) as stream:
            while True:
                sealed = manifest.is_file()
                rendered = read_lines(args.audio / "prompts.jsonl")
                if len({row["prompt_sha256"] for row in rendered}) != len(rendered):
                    raise ValueError("the frozen render contains duplicate prompt receipts")
                for clip in rendered:
                    key, digest = clip["prompt_sha256"], clip["pcm_sha256"]
                    if key in seen:
                        if seen[key] != digest:
                            raise ValueError("the original Talker recording changed after recognition")
                        continue
                    case = by_prompt[key]
                    transcript = ""
                    if digest:
                        pcm = (args.audio / f"{key}.pcm").read_bytes()
                        if sha256(pcm).hexdigest() != digest or len(pcm) != clip["samples"] * 2:
                            raise ValueError(f"the rendered PCM changed for {case['id']}")
                        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
                        segments, _ = model.transcribe(samples, language="en", beam_size=5, condition_on_previous_text=False)
                        transcript = " ".join(segment.text.strip() for segment in segments)
                    row = {"id": case["id"], "prompt_sha256": key, "pcm_sha256": digest, "transcript": transcript,
                           "strict_tokens_match": words(transcript) == words(case["turns"][0]["prompt"])}
                    if not args.lexical_only:
                        row["markers"] = utterance_context(case, transcript)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    seen[key] = digest
                if sealed:
                    inventory = load_audio_inventory(cases, manifest)
                    if len(seen) != len(units) or any(item["pcm_sha256"] != seen.get(item["prompt_sha256"])
                                                     for case in inventory.values() for item in case["utterances"]):
                        raise ValueError("the final audio manifest differs from screened PCM")
                    write_json(args.out / "sealed.json", {**identity, "audio_manifest_sha256": file_sha(manifest),
                                                          "observations_sha256": file_sha(log), "attempted": len(seen)})
                    return
                if not manifest.is_file():
                    if args.render_pid is None:
                        raise ValueError("the sealed caller audio manifest disappeared during screening")
                    try:
                        os.kill(int(args.render_pid.read_text()), 0)
                    except ProcessLookupError:
                        if not manifest.is_file():
                            raise
                time.sleep(5)


def summarize(args):
    cases = {row["id"]: row for row in screen_units(json.loads(args.cases.read_text()), args.lexical_only)}
    panel_sha = file_sha(args.cases)
    captures, models = [], []
    for root in args.scan:
        identity = json.loads((root / "identity.json").read_text())
        if identity["cases_sha256"] != panel_sha or bool(identity.get("lexical_only")) != args.lexical_only:
            raise ValueError("the recognizer did not use the frozen panel and requested review mode")
        observations = read_lines(root / "observations.jsonl")
        indexed = {row["id"]: row for row in observations}
        if len(indexed) != len(observations) or not set(indexed) <= cases.keys():
            raise ValueError("the recognizer recorded duplicated or foreign cases")
        captures.append(indexed)
        models.append(identity["model_sha256"])
    if len(set(models)) != 2 or len(captures) != 2:
        raise ValueError("the joined screen requires two different recognizers")
    counts = defaultdict(Counter)
    rows = []
    for name, case in cases.items():
        left, right = (items.get(name) for items in captures)
        reviewed = left is not None and right is not None
        if reviewed and (left["pcm_sha256"], left["prompt_sha256"]) != (right["pcm_sha256"], right["prompt_sha256"]):
            raise ValueError(f"the recognizers read different caller audio for {name}")
        if args.lexical_only:
            both = bool(reviewed and left["strict_tokens_match"] and right["strict_tokens_match"])
            either = bool(reviewed and (left["strict_tokens_match"] or right["strict_tokens_match"]))
            cohort = f"affect.{case['affect']}" if "affect" in case else f"slice.{case['slice']}"
            for cell in ("overall", cohort):
                counts[cell].update({"registered": 1, "paired": int(reviewed),
                                     "exact_both": int(both), "exact_either": int(either)})
            rows.append({"id": name, "paired": reviewed, "exact_both": both, "exact_either": either})
            continue
        both = bool(reviewed and all(left["markers"].values()) and all(right["markers"].values()))
        for cell in ("overall", f"affect.{case['affect']}", f"intent.{case['variant']}", f"source.{case['recording_source']}"):
            counts[cell].update({"registered": 1, "paired": int(reviewed), "all_markers_in_both": int(both)})
        rows.append({"id": name, "paired": reviewed, "both_recovered_context_markers": both})
    scope = "automatic caller-audio exact-word screen" if args.lexical_only else "automatic caller-audio marker screen"
    write_json(args.out, {"scope": f"{scope} for two independent recognizers",
                         "cases_sha256": panel_sha, "model_sha256": models, "counts": counts, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True)
    scanner = actions.add_parser("scan")
    scanner.set_defaults(run=scan)
    for name in ("cases", "audio", "model", "out"):
        scanner.add_argument(f"--{name}", type=Path, required=True)
    scanner.add_argument("--render-pid", type=Path, help="Required when caller audio is still being rendered")
    scanner.add_argument("--model-sha256", required=True)
    scanner.add_argument("--lexical-only", action="store_true")
    join = actions.add_parser("summarize")
    join.set_defaults(run=summarize)
    for name in ("cases", "out"):
        join.add_argument(f"--{name}", type=Path, required=True)
    join.add_argument("--scan", type=Path, action="append", required=True)
    join.add_argument("--lexical-only", action="store_true")
    args = parser.parse_args()
    args.run(args)
