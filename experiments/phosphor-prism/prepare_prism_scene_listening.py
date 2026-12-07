"""Package and score blind listening review of registered Prism scene replies."""

import argparse
import csv
import json
from pathlib import Path
from random import Random
from secrets import randbits
from shutil import copyfile

from replay_prism_visual_history import digest, verified_audio, write_json
from score_prism_scene_speech import capture_pcm, spoken_words, turns


ARMS = ("stock", "combined")
IDENTITY = ("clip", "caller_wav", "reply_wav")
COLUMNS = (*IDENTITY, "outcome", "words_heard")


def prepare(run, panel_path, panel_sha256, paired_sha256, output, seed):
    paired_path = run / "spoken-pair.json"
    if digest(panel_path) != panel_sha256 or digest(paired_path) != paired_sha256:
        raise ValueError("the panel or paired results changed")
    panel = json.loads(panel_path.read_text())
    paired = json.loads(paired_path.read_text())
    ordered = [(episode["id"], index) for episode in panel["episodes"] for index in range(1, len(episode["expected"]) + 1)]
    clips_by_arm = {arm: {(name, index): row for name, index, row in turns(run / arm / "replay", panel)} for arm in ARMS}
    pairs = {(item["episode"], item["turn"]): item for item in paired["pairs"]}
    if (len(ordered) != len(set(ordered)) or len(pairs) != len(paired["pairs"]) or set(pairs) != set(ordered)
            or len(ordered) != paired["registered_cases"]):
        raise ValueError("the paired results do not cover the frozen panel")
    for prompt in panel["prompts"]:
        verified_audio(panel_path.parent, prompt)

    public = output / "listening"
    audio = public / "audio"
    output.mkdir(mode=0o700)
    audio.mkdir(mode=0o700, parents=True)
    random = Random(seed)
    random.shuffle(ordered)
    clips = {}
    sheet = public / "ratings.csv"
    with sheet.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        for pair_number, (name, index) in enumerate(ordered, 1):
            pair = pairs[name, index]
            hashes = [pair[arm]["committed_pcm_sha256"] for arm in ARMS]
            pcm_matched = hashes[0] is not None and hashes[0] == hashes[1]
            if type(pair["committed_pcm_identical"]) is not bool or pair["committed_pcm_identical"] != pcm_matched:
                raise ValueError(f"invalid committed PCM match for {name}/{index}")
            prompt = panel["prompts"][index - 1]
            caller = f"audio/pair-{pair_number:03d}-caller.wav"
            copyfile(panel_path.parent / prompt["path"], public / caller)
            for side, arm in zip(("a", "b"), random.sample(ARMS, len(ARMS)), strict=True):
                row = clips_by_arm[arm][name, index]
                if row["expected"] != pair[arm]["expected"]:
                    raise ValueError(f"paired answer changed for {arm}/{name}/{index}")
                clip = f"pair-{pair_number:03d}-{side}"
                speaker = row["speaker_capture"]
                reply = f"audio/{clip}.wav" if speaker is not None else ""
                if reply:
                    source = run / arm / "replay" / name / f"speaker-{index}.wav"
                    capture_pcm(source, speaker)
                    copyfile(source, public / reply)
                identity = {"clip": clip, "caller_wav": caller, "reply_wav": reply}
                writer.writerow(identity)
                clips[clip] = {**identity, "arm": arm, "episode": name, "turn": index, "expected": row["expected"],
                               "caller_sha256": prompt["sha256"], "reply_sha256": speaker["sha256"] if speaker else None,
                               "pcm_matched": pcm_matched}
    (public / "instructions.txt").write_text(
        "Listen to each caller and reply at the same playback volume. Enter exactly the words you hear.\n"
        "Set outcome to heard, unintelligible, or silent. Use heard only with words.\n"
        "A blank reply path means playback was missing. Mark it silent.\n"
        "Leave outcomes and words blank for clips you have yet to review. Save a separate CSV copy.\n",
        encoding="utf-8",
    )
    write_json(output / "private-key.json", {"seed": seed, "panel_sha256": panel_sha256, "paired_sha256": paired_sha256,
                                             "worksheet_sha256": digest(sheet), "registered_pairs": len(ordered), "clips": clips})


def read_sheet(path, clips):
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("unexpected scene listening worksheet columns")
        for row in reader:
            clip = row["clip"]
            if (None in row or any(value is None for value in row.values()) or clip in seen or clip not in clips
                    or any(row[field] != clips[clip][field] for field in IDENTITY)):
                raise ValueError(f"duplicate, changed, or foreign listening item: {clip}")
            seen.add(clip)
            outcome, words = row["outcome"].strip(), spoken_words(row["words_heard"])
            if (outcome not in {"", "heard", "unintelligible", "silent"} or bool(words) != (outcome == "heard")
                    or (not row["reply_wav"] and outcome not in {"", "silent"})):
                raise ValueError(f"invalid listening judgment: {clip}")
            yield clip, outcome, row["words_heard"].strip()


def score(packet, ratings, reviewer):
    if not reviewer.strip():
        raise ValueError("an independent reviewer ID is required")
    key_path = packet / "private-key.json"
    key = json.loads(key_path.read_text())
    clips = key["clips"]
    public = packet / "listening"
    template = public / "ratings.csv"
    if digest(template) != key["worksheet_sha256"]:
        raise ValueError("the blank worksheet changed")
    blank = list(read_sheet(template, clips))
    if {clip for clip, _, _ in blank} != set(clips) or any(outcome or words for _, outcome, words in blank):
        raise ValueError("the blank worksheet must keep the complete blinded inventory")
    if len(clips) != key["registered_pairs"] * len(ARMS):
        raise ValueError("incomplete listening packet")
    judgments = {clip: (outcome, words) for clip, outcome, words in read_sheet(ratings, clips)}
    rows = []
    for clip, item in clips.items():
        for path_key, hash_key in (("caller_wav", "caller_sha256"), ("reply_wav", "reply_sha256")):
            if item[path_key]:
                path = (public / item[path_key]).resolve()
                if not path.is_relative_to(public.resolve()) or digest(path) != item[hash_key]:
                    raise ValueError(f"listening WAV changed: {clip}")
        outcome, words = judgments.get(clip, ("", ""))
        rows.append({**item, "outcome": outcome or "unreviewed", "words_heard": words,
                     "human_exact": outcome == "heard" and spoken_words(words) == item["expected"]})
    return {"scope": "Independent blinded transcription of the original virtual speaker WAVs.",
            "reviewer": reviewer, "ratings_sha256": digest(ratings), "key_sha256": digest(key_path),
            "registered_replies": len(rows), "completed_judgments": sum(row["outcome"] != "unreviewed" for row in rows),
            "scores_by_arm": {arm: {"registered": sum(row["arm"] == arm for row in rows),
                                    "human_exact": sum(row["arm"] == arm and row["human_exact"] for row in rows),
                                    "matched_pcm_human_exact": sum(row["arm"] == arm and row["pcm_matched"] and row["human_exact"] for row in rows)}
                              for arm in ARMS}, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("prepare")
    for name in ("run", "panel", "out"):
        stage.add_argument(f"--{name}", required=True, type=Path)
    stage.add_argument("--panel-sha256", required=True)
    stage.add_argument("--paired-sha256", required=True)
    stage.add_argument("--seed", type=int)
    review = commands.add_parser("score")
    for name in ("packet", "ratings", "out"):
        review.add_argument(f"--{name}", required=True, type=Path)
    review.add_argument("--reviewer", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.run, args.panel, args.panel_sha256, args.paired_sha256, args.out,
                args.seed if args.seed is not None else randbits(64))
    else:
        write_json(args.out, score(args.packet, args.ratings, args.reviewer))
