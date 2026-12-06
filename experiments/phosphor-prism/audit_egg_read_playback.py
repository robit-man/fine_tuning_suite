"""Prepare final-reply audio and independent transcripts alongside verified tool effects."""

import argparse
from collections import Counter
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path

from faster_whisper import WhisperModel

from egg_intent_effects import assess_effect
from prepare_egg_expression_listening import crop_final_reply, final_reply_duration, read_arm


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def review_arm(folder, output, model):
    rows = read_arm(folder)
    if not rows:
        raise ValueError(f"missing production replay for {folder.name}")
    output.mkdir(mode=0o700)
    results = []
    for name, (row, events) in rows.items():
        witness = folder / f"{name}.witness.json"
        if digest(witness) != row["witness_sha256"]:
            raise ValueError(f"tool witness changed for {name}")
        state = json.loads(witness.read_text())
        effect = assess_effect(row, events, state["before"], state["after"])
        if effect != row["effect_evidence"]:
            raise ValueError(f"independent read result did not reproduce for {name}")
        entry = {"case": name, "request": row["prompt"], "tool": row["expected_tool"], "effect": effect,
                 "unexpected_call": row["unexpected_call"], "completed_reply": row["completed_speaker_reply"],
                 "missed_deadline": row["missed_replay_deadline"], "observed_result": None, "audio": None}
        if effect["verified"]:
            receipt, = [item for item in events if item["event"] == "tool_result" and item["status"] == "ok"
                        and item["name"] == row["expected_tool"]]
            entry["observed_result"] = receipt["validation_effect"]
        duration = final_reply_duration(row, events)
        if duration is not None and (speaker := row.get("speaker")) and speaker["captured_audible_pcm"]:
            filename = f"{name}.speaker.wav"
            if speaker["capture_path"] != filename:
                raise ValueError(f"speaker capture path differs from the case identifier: {name}")
            clip = output / f"{name}.wav"
            if capture := crop_final_reply(folder / filename, speaker["sha256"], duration, clip):
                segments, _ = model.transcribe(str(clip), language="en", beam_size=5,
                                               condition_on_previous_text=False, vad_filter=True)
                text = " ".join(segment.text.strip() for segment in segments)
                entry["audio"] = {**capture, "file": clip.name, "transcript": text}
        results.append(entry)
    counts = Counter()
    for entry in results:
        counts["attempted"] += 1
        counts["verified_native_effects"] += int(entry["effect"]["verified"])
        counts["captures_transcribed"] += int(entry["audio"] is not None)
        counts["verified_effects_with_capture"] += int(entry["effect"]["verified"] and entry["audio"] is not None)
        counts["unexpected_calls"] += int(entry["unexpected_call"])
    return {"details": results, "counts": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("run", "out", "model"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--arm", action="append", choices=("reference", "trained-speech-act", "verified-integer"))
    args = parser.parse_args()
    arms = args.arm or ("reference", "trained-speech-act")
    model = WhisperModel(str(args.model), device="cpu", compute_type="int8", cpu_threads=3, local_files_only=True)
    args.out.mkdir(mode=0o700)
    result = {
        "scope": "Digital speaker captures with an independent CPU ASR screen. Semantic grounding requires review.",
        "faster_whisper": version("faster-whisper"), "model_sha256": digest(args.model / "model.bin"), "arms": {},
    }
    for arm in arms:
        result["arms"][arm] = review_arm(args.run / arm, args.out / arm, model)
    (args.out / "review.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({name: arm["counts"] for name, arm in result["arms"].items()}))


if __name__ == "__main__":
    main()
