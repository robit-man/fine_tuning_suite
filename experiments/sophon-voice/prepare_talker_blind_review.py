"""Build a blind listening worksheet from sealed matched Talker waveforms."""

import argparse
import csv
from html import escape
import json
from pathlib import Path
from random import Random
from shutil import copyfile

from audit_opening_breath import digest, write_json
from score_shared_talker import load_runs
from training_suite.sophon_speech import MARKUP


def prepare(args):
    panel = json.loads(args.panel.read_text())
    cohorts = json.loads(args.cohorts.read_text())
    if cohorts.get("panel_sha256", digest(args.panel)) != digest(args.panel):
        raise ValueError("listening cohorts differ from their sealed panel")
    arms = cohorts["arms"]
    runs = load_runs(args.comparison, args.panel, args.voice_sha256, arms)
    delivery = {entry["id"]: (family, entry["level"])
                for family, group in cohorts.get("delivery_controls", {}).items() for entry in group}
    listener_cues = cohorts.get("listener_cues", {})
    rng = Random(args.seed)
    rng.shuffle(panel)
    if args.limit:
        panel = panel[:args.limit]
    args.out.mkdir(mode=0o700)
    (args.out / "audio").mkdir()
    # Keep the review key outside the directory served to the listener.
    if args.key.resolve().is_relative_to(args.out.resolve()):
        raise ValueError("the answer key must stay outside the listening directory")
    manifest, key = [], []
    sections = ['<!doctype html><meta charset="utf-8"><title>Talker listening review</title>',
                '<style>body{max-width:47rem;margin:2rem auto;padding:0 1rem;font:1rem system-ui}',
                'audio{display:block;width:100%;margin:.3rem 0 1rem}section{margin-bottom:2rem}</style>',
                '<h1>Talker listening review</h1>',
                '<p>Listen at the same device volume. Record the first audible word before opening the transcript. '
                'Then use the <a href="review.csv">worksheet</a> to record naturalness and any missing or extra speech.</p>']
    fieldnames = ["case", "take", "first_word_heard", "all_words_present", "naturalness_1_to_5",
                  "cue_heard", "unwanted_sound", "tail_artifact", "notes"]
    with (args.out / "review.csv").open("x", newline="") as output:
        worksheet = csv.DictWriter(output, fieldnames=fieldnames)
        worksheet.writeheader()
        for index, (identifier, _, text) in enumerate(panel, 1):
            case = f"case-{index:03d}"
            order = list(arms)
            rng.shuffle(order)
            sections.append(f'<section><h2>Case {index}</h2>')
            takes = []
            for slot, arm in enumerate(order):
                label = chr(ord("A") + slot)
                expected = runs[arm][1][identifier]["waveform_sha256"]
                original = args.comparison / arm / f"{identifier}.wav"
                if digest(original) != expected:
                    raise ValueError(f"listener audio differs from the native capture: {arm}/{identifier}")
                file = f"audio/{case}-{label}.wav"
                copyfile(original, args.out / file)
                sections.append(f'<label>Take {label}<audio controls preload="none" src="{file}"></audio></label>')
                takes.append({"take": label, "file": file, "sha256": expected})
                key.append({"case": case, "take": label, "arm": arm, "original_case": identifier})
                worksheet.writerow({"case": case, "take": label})
            family, level = delivery.get(identifier, (None, None))
            hint = listener_cues.get(family)
            sections.append(f'<details><summary>Reference text and cue</summary><p>{escape(MARKUP.sub("", text))}</p>')
            if hint and level != "plain":
                sections.append(f'<p>{escape(hint)}</p>')
            sections.append('</details></section>')
            manifest.append({"case": case, "takes": takes})
    (args.out / "index.html").write_text("\n".join(sections) + "\n", encoding="utf-8")
    write_json(args.out / "audio.json", {"audio": manifest})
    answer = {"panel_sha256": digest(args.panel), "cohorts_sha256": digest(args.cohorts), "seed": args.seed,
              "listening_audio_manifest_sha256": digest(args.out / "audio.json"), "key": key}
    write_json(args.key, answer)
    args.key.chmod(0o600)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("comparison", "panel", "cohorts", "out", "key"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--voice-sha256", required=True)
    parser.add_argument("--seed", default=20261208, type=int)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("the optional review limit must be nonnegative")
    prepare(args)
