"""Check which authored argument values are recoverable from frozen caller audio."""

import argparse
from calendar import month_abbr, month_name
from collections import defaultdict
from datetime import date
import json
from pathlib import Path
import re

import numpy as np
from num2words import num2words

from prepare_argument_development import speak_date, speak_tag
from score_tool_horizon import load_audio_inventory
from tool_horizon_recording import file_sha, write_json


def words(text):
    text = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", text.casefold())
    return re.findall(r"[a-z]+|[0-9]+", text)


def file_words(path):
    stem = Path(path).stem
    stems = (stem, stem.replace("-", " hyphen "))
    return [f"{name} {extension}" for name in stems for extension in ("txt", "dot txt", "t x t", "dot t x t")]


def phrases(action):
    args = action["arguments"]
    if action["tool"] == "safe_math_eval":
        total, removed = (int(value) for value in args["expression"].split("-"))
        return {"starting_amount": [str(total), num2words(total)], "subtracted_amount": [str(removed), num2words(removed)]}
    path = file_words(args["path"])
    if args["action"] == "read":
        return {"filename": path}
    tag, stamp = args["content"].split(" | ")
    label, digits = tag.split("-")
    when = date.fromisoformat(stamp)
    return {"identifier": [tag, speak_tag(label, int(digits)), label + " " + " ".join(digits),
                           label + " " + num2words(int(digits))],
            "date": [stamp, speak_date(when), f"{month_name[when.month]} {when.day} {when.year}",
                     f"{month_abbr[when.month]} {when.day} {when.year}",
                     f"{month_name[when.month]} {num2words(when.day, to='ordinal')} {when.year}",
                     f"{month_name[when.month]} {when.day} twenty {num2words(when.year % 100)}"],
            "filename": path}


def matching_values(observed, fields):
    tokens = words(observed)
    offset = 0
    results = {}
    for name, aliases in fields.items():
        matches = []
        for alias in aliases:
            phrase = words(alias)
            matches.extend((index, index + len(phrase)) for index in range(offset, len(tokens) - len(phrase) + 1)
                           if tokens[index:index + len(phrase)] == phrase)
        results[name] = bool(matches)
        if matches:
            _, offset = min(matches)
    return results


def main():
    from faster_whisper import WhisperModel

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "inputs", "model", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--model-sha256", required=True)
    args = parser.parse_args()
    if file_sha(args.model / "model.bin") != args.model_sha256:
        raise ValueError("the independent recognizer weights changed")
    cases = json.loads(args.cases.read_text())
    inventory = load_audio_inventory(cases, args.inputs)
    model = WhisperModel(str(args.model), device="cpu", compute_type="int8", cpu_threads=2, local_files_only=True)
    fields = {row["group_id"]: phrases(row["turns"][0]["required"][0]) for row in cases if row["variant"] == "direct"}
    summary = defaultdict(lambda: {"attempted": 0, "captured": 0, "all_argument_markers": 0, "strict_token_match": 0})
    observations = []
    for row in cases:
        name = row["id"]
        range_info = inventory[name]["utterances"][0]
        pcm_sha = range_info["pcm_sha256"]
        text = ""
        if pcm_sha:
            audio = args.inputs.parent / (range_info["prompt_sha256"] + ".pcm")
            if file_sha(audio) != pcm_sha:
                raise ValueError(f"the original Talker capture changed for {name}")
            samples = np.frombuffer(audio.read_bytes(), dtype="<i2").astype(np.float32) / 32_768
            segments, _ = model.transcribe(samples, language="en", beam_size=5, condition_on_previous_text=False)
            text = " ".join(segment.text.strip() for segment in segments)
        found = matching_values(text, fields[row["group_id"]])
        all_markers = all(found.values())
        token_match = words(text) == words(row["turns"][0]["prompt"])
        counts = summary[f"{row['split']}.{row['variant']}"]
        counts["attempted"] += 1
        counts["captured"] += bool(pcm_sha)
        counts["all_argument_markers"] += all_markers
        counts["strict_token_match"] += token_match
        observations.append({"id": name, "pcm_sha256": pcm_sha, "transcript": text, "argument_markers": found,
                             "all_argument_markers": all_markers, "strict_token_match": token_match})
    write_json(args.out, {"scope": "independent caller audio screen for the authored development cohort",
                          "cases_sha256": file_sha(args.cases), "audio_inventory_sha256": file_sha(args.inputs),
                          "model_sha256": args.model_sha256, "summary": summary, "observations": observations})
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
