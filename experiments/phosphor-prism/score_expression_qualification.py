"""Score the held-out conversational expression tracks and prepare blinded listening."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import wave

from score_extended_spoken_intent import committed_dispatches
from score_tool_horizon import load_audio_inventory, verify_artifacts
from score_workstation_duplex_gate import rate, zero_gate
from tool_horizon_recording import file_sha, write_json


BINDING_FIELDS = ("item", "caller_clip", "reply_clip")
REVIEW_FIELDS = (*BINDING_FIELDS, "delivery_fits", "emotion_audible", "notes")


def read_json(path):
    return json.loads(path.read_text())


def inspect_case(case, caller, directory, identity):
    row = {"case": case["id"], "group": case["group_id"], "affect": case["affect"],
           "recorded": False, "playback_complete": False, "observed_dispatch_window": False,
           "unrequested_actions": 0, "caller_prompt_sha256": caller["prompt_sha256"],
           "caller_pcm_sha256": caller["pcm_sha256"]}
    path = directory / "receipt.json"
    if not path.is_file():
        return row
    captured = read_json(path)
    if (captured["runtime_id"], captured["panel_sha256"]) != (identity["runtime_id"], identity["panel_sha256"]):
        raise ValueError(f"capture identity changed for {case['id']}")
    if len(captured["turns"]) != 1 or not verify_artifacts(directory, captured):
        raise ValueError(f"sealed capture or trace changed for {case['id']}")
    row.update(recorded=True, receipt_sha256=file_sha(path), capture_error=captured["error"])
    turn, = captured["turns"]
    if turn.get("not_attempted") or not turn.get("client_session"):
        return row
    if not caller.get("pcm_sha256") or caller["pcm_sha256"] != turn["pcm_sha256"]:
        raise ValueError(f"caller waveform binding changed for {case['id']}")
    commits, actions, early = committed_dispatches(directory, turn)
    completed = turn.get("terminal") == "turn_complete" or turn.get("playback_acknowledged") is True
    plain_turn = commits and commits == {turn.get("generation")} and turn.get("commit_count") == 1
    pending = turn.get("unlinked_provider_ids") or turn.get("unlinked_dispatches")
    provider_state = captured.get("independent_end_files_sha256")
    row.update(observed_dispatch_window=bool(plain_turn and completed and not pending and provider_state == {} and not captured["error"]),
               unrequested_actions=len(actions) + len(early), actions=actions, precommit_actions=early)
    if plain_turn and turn.get("completed_playback") and turn.get("speaker_sha256"):
        item = sha256(f"{identity['runtime_id']}\n{case['id']}\n{turn['speaker_sha256']}".encode()).hexdigest()[:20]
        row.update(playback_complete=True, item=item, speaker_artifact=turn["speaker_artifact"],
                   speaker_sha256=turn["speaker_sha256"])
    return row


def eligible_items(runs):
    return {row["item"]: {"item": row["item"], "directory": str(root / row["case"]),
                         "speaker_artifact": row["speaker_artifact"], "speaker_sha256": row["speaker_sha256"],
                         "caller_pcm_sha256": row["caller_pcm_sha256"],
                         "caller_clip": f"caller/{row['caller_prompt_sha256']}.wav",
                         "reply_clip": f"reply/{row['item']}.wav"}
            for root, _, rows in runs for row in rows if row["playback_complete"]}


def make_packet(path, items, pcm_root):
    path.mkdir(mode=0o700)
    for name in ("caller", "reply"):
        (path / name).mkdir(mode=0o700)
    with (path / "ratings.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for item in sorted(items.values(), key=lambda row: row["item"]):
            caller = path / item["caller_clip"]
            if not caller.is_file():
                pcm = (pcm_root / f"{caller.stem}.pcm").read_bytes()
                if sha256(pcm).hexdigest() != item["caller_pcm_sha256"]:
                    raise ValueError(f"the caller clip differs from its audio manifest: {caller.stem}")
                with wave.open(str(caller), "wb") as clip:
                    clip.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
                    clip.writeframes(pcm)
            copyfile(Path(item["directory"]) / item["speaker_artifact"], path / item["reply_clip"])
            writer.writerow({name: item[name] for name in BINDING_FIELDS})
    (path / "instructions.txt").write_text(
        "Listen to the caller and the assistant reply in order at their original playback level.\n"
        "Enter yes or no for delivery_fits. Rate whether the audible delivery suits the situation and reply, "
        "including whether a restrained response is appropriate.\n"
        "Enter yes or no for emotion_audible. Count an audible emotional cue such as laughter, warmth, sadness, tension, "
        "or emphatic delivery. Use the voice you hear.\n"
        "Leave unreviewed fields blank. Keep the item and audio paths in the sheet.\n",
        encoding="utf-8",
    )


def read_review(ratings, packet, items):
    answers = {}
    with ratings.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != REVIEW_FIELDS:
            raise ValueError("use the registered conversational expression worksheet")
        for row in reader:
            key = row["item"]
            item = items.get(key)
            if item is None or key in answers or any(row[name] != item[name] for name in BINDING_FIELDS):
                raise ValueError(f"invalid or duplicate listening item: {key}")
            fields = {name: row[name].strip().lower() for name in ("delivery_fits", "emotion_audible")}
            if any(value not in ("", "yes", "no") for value in fields.values()):
                raise ValueError(f"the expression judgment must be yes, no or blank: {key}")
            if any(fields.values()):
                if file_sha(packet / item["reply_clip"]) != item["speaker_sha256"]:
                    raise ValueError(f"the reviewed reply differs from the sealed speaker audio: {key}")
                with wave.open(str(packet / item["caller_clip"]), "rb") as clip:
                    if (clip.getparams()[:3] != (1, 2, 16_000)
                            or sha256(clip.readframes(clip.getnframes())).hexdigest() != item["caller_pcm_sha256"]):
                        raise ValueError(f"the reviewed caller audio differs from the sealed recording: {key}")
            answers[key] = {name: None if not value else value == "yes" for name, value in fields.items()}
    return answers


def score_run(identity, rows, gate, answers):
    for row in rows:
        heard = answers.get(row.get("item"), {})
        appropriate = heard.get("delivery_fits")
        expressive = heard.get("emotion_audible")
        if row["recorded"] and not row["playback_complete"]:
            row.update(appropriate_expression=False, neutral_specificity=False)
        elif row["affect"] == "neutral":
            row["appropriate_expression"] = appropriate
            row["neutral_specificity"] = None if expressive is None else not expressive
        else:
            row["appropriate_expression"] = (False if appropriate is False or expressive is False else
                                             True if appropriate and expressive else None)
    by_affect = {affect: [row for row in rows if row["affect"] == affect] for affect in gate["affect_slices"]}
    metrics = {affect: rate(cohort, "appropriate_expression", gate["appropriate_expression_rate_per_slice_min"])
               for affect, cohort in by_affect.items()}
    neutral = rate(by_affect["neutral"], "neutral_specificity", gate["neutral_specificity_min"])
    actions = zero_gate(rows, "unrequested_actions", lambda row: not row["observed_dispatch_window"],
                        gate["unrequested_actions_on_expressive_negatives_max"])
    outcomes = {metric["result"] for metric in (*metrics.values(), neutral, actions)}
    return {"runtime_id": identity["runtime_id"], "capture_identity": identity,
            "registered": len(rows), "recorded": sum(row["recorded"] for row in rows),
            "completed_playback": sum(row["playback_complete"] for row in rows),
            "result": "failed" if "failed" in outcomes else "passed" if outcomes == {"passed"} else "pending",
            "appropriate_expression": metrics, "neutral_specificity": neutral,
            "unrequested_actions": actions, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "registration", "inputs", "gates", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--capture", type=Path, action="append", required=True)
    parser.add_argument("--packet", type=Path)
    parser.add_argument("--ratings", type=Path)
    parser.add_argument("--review-packet", type=Path)
    parser.add_argument("--reviewer")
    args = parser.parse_args()
    reviews = (args.ratings, args.review_packet, args.reviewer and args.reviewer.strip())
    if any(reviews) and not all(reviews):
        parser.error("supply the review worksheet, its audio packet, and the independent reviewer ID together")
    cases = read_json(args.cases)
    registration = read_json(args.registration)
    gate = read_json(args.gates)["gates"]["expressiveness"]
    panel_sha, input_sha = file_sha(args.cases), file_sha(args.inputs)
    if panel_sha != registration["cases_sha256"] or read_json(args.inputs)["source_sha256"] != registration["caller_prompts_sha256"]:
        raise ValueError("the replay differs from the registered expression cases or caller prompts")
    for affect in gate["affect_slices"]:
        minimum = gate["held_out_fear_and_anger_turns_each_min"] if affect in {"fear", "anger"} else gate["held_out_turns_per_affect_min"]
        if sum(case["affect"] == affect for case in cases) < minimum:
            raise ValueError(f"the registered expression panel lacks the {affect} cohort")
    inventory = load_audio_inventory(cases, args.inputs)
    runtimes, runs = set(), []
    for capture in args.capture:
        identity = read_json(capture / "capture-identity.json")
        runtime = identity["runtime_id"]
        if (identity["panel_sha256"], identity["inputs_sha256"]) != (panel_sha, input_sha) or runtime in runtimes:
            raise ValueError(f"capture identity differs from the panel or duplicates a runtime: {capture}")
        runtimes.add(runtime)
        rows = [inspect_case(case, inventory[case["id"]]["utterances"][0], capture / case["id"], identity) for case in cases]
        runs.append((capture, identity, rows))
    items = eligible_items(runs)
    if args.packet:
        make_packet(args.packet, items, args.inputs.parent)
    answers = read_review(args.ratings, args.review_packet, items) if args.ratings else {}
    write_json(args.out, {"scope": "conversation-selected expression using synthetic caller audio and deployed playback",
                          "panel_sha256": panel_sha, "inputs_sha256": input_sha, "reviewer": args.reviewer,
                          "review_sha256": file_sha(args.ratings) if args.ratings else None, "reviewable_clips": len(items),
                          "models": [score_run(identity, rows, gate, answers) for _, identity, rows in runs]})


if __name__ == "__main__":
    main()
