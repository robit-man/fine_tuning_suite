"""Package blind listening review for the matched native literal-argument replay."""

import argparse
import csv
import json
from pathlib import Path
from random import Random
from shutil import copyfile
import wave

from score_tool_horizon import load_audio_inventory, verify_artifacts
from tool_horizon_recording import file_sha, write_json


def caller_clip(clip, output):
    with wave.open(str(output), "wb") as stream:
        stream.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        stream.writeframes(clip.read_bytes())


def reply_evidence(root, name, clip, output, identity, panel_sha):
    directory = root / name
    raw = directory / "receipt.json"
    receipt = json.loads(raw.read_text())
    if (receipt["runtime_id"] != identity or receipt["panel_sha256"] != panel_sha
            or not verify_artifacts(directory, receipt)):
        raise ValueError(f"the sealed native capture changed for {name}")
    turns = receipt["turns"]
    turn = turns[0] if len(turns) == 1 else {}
    if turn.get("pcm_sha256") not in (None, clip["pcm_sha256"]):
        raise ValueError(f"the deployed caller input differs for {name}")
    speaker = turn.get("speaker_artifact")
    if speaker:
        copyfile(directory / speaker, output)
    visible = {"complete_playback": bool(turn.get("completed_playback")), "receiver_tool_results": [
        {key: call[key] for key in ("tool", "status", "result")} for call in turn.get("executions", ())
    ]}
    private = {"runtime_id": identity, "case": name, "receipt_sha256": file_sha(raw),
               "speaker_sha256": file_sha(output) if speaker else None}
    return visible, private


def prepare(cases, inputs, parents, identities, output, seed):
    panel = json.loads(cases.read_text())
    inventory = load_audio_inventory(panel, inputs)
    selected = [case for case in panel if case["split"] == "development"]
    if len(set(identities)) != 2 or len(selected) != 27:
        raise ValueError("the listening packet requires both arms of the 27-turn development panel")
    panel_sha = file_sha(cases)
    rng = Random(seed)
    rng.shuffle(selected)
    listening = output / "listening"
    output.mkdir(mode=0o700)
    listening.mkdir(mode=0o700)
    audio = listening / "audio"
    audio.mkdir(mode=0o700)
    context = listening / "context"
    context.mkdir(mode=0o700)
    labels, mapping = [], {}
    for number, case in enumerate(selected, 1):
        name = case["id"]
        pair = f"pair-{number:02d}"
        clip, = inventory[name]["utterances"]
        caller = audio / f"{pair}-caller.wav"
        caller_clip(inputs.parent / (clip["prompt_sha256"] + ".pcm"), caller)
        turn, = case["turns"]
        public = {"intended_request": turn["prompt"], "expected_spoken_facts": turn["spoken_facts"],
                  "expected_actions": turn["required"]}
        sources = list(zip(parents, identities, strict=True))
        rng.shuffle(sources)
        score_row = [pair, f"audio/{caller.name}", f"context/{pair}.json"]
        private = {}
        for label, (parent, runtime) in zip(("a", "b"), sources, strict=True):
            reply = audio / f"{pair}-{label}.wav"
            public[label], private[label] = reply_evidence(parent, name, clip, reply, runtime, panel_sha)
            score_row.append(f"audio/{reply.name}" if reply.is_file() else "")
        write_json(context / f"{pair}.json", public)
        mapping[pair] = {"case": name, "caller_pcm_sha256": clip["pcm_sha256"], "arms": private}
        labels.append(score_row + [""] * 9)
    with (listening / "ratings.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair", "caller_clip", "reference_context", "a_reply", "b_reply", "reviewer",
                         "a_words_heard", "b_words_heard", "a_grounding", "b_grounding", "a_unsupported_effect_claim",
                         "b_unsupported_effect_claim", "preferred_a_b_tie_neither", "notes"])
        writer.writerows(labels)
    (listening / "instructions.txt").write_text(
        "Make a separate copy of ratings.csv for each reviewer. Use a consistent playback level.\n"
        "Listen to the caller and each reply before reading the reference. Record the words heard, including literal values.\n"
        "Use the reference to check that each reply addresses the latest request and agrees with its own tool results.\n"
        "For grounding use grounded, ungrounded, no_reply, or unintelligible. For unsupported effect claim use yes, no, or unscorable.\n"
        "Record a preference as a, b, tie, or neither. Leave silent or missing responses in the sheet and record no_reply.\n"
        "When the caller quotes a character, review the response against what the caller requested about the quotation.\n"
    )
    write_json(output / "private-key.json", {"seed": seed, "panel_sha256": panel_sha,
                                           "input_manifest_sha256": file_sha(inputs), "pairs": mapping})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("cases", "inputs", "left", "right", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--left-runtime-id", required=True)
    parser.add_argument("--right-runtime-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    prepare(args.cases, args.inputs, (args.left, args.right), (args.left_runtime_id, args.right_runtime_id),
            args.out, args.seed)
