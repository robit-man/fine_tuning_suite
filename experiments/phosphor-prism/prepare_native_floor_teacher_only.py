"""Reuse archived natural-conversation teacher probabilities in native audio fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import wave

from collect_duplexjev_turn_teacher import LABELS, LETTERS, natural_examples, original_question
from prepare_native_floor_alignment import digest
from training_suite.training.audio_bridge_data import AUDIO_BRIDGE_DATASET_SCHEMA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher-receipt", "windows", "inventory", "base-manifest", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    base = [json.loads(line) for line in args.base_manifest.read_text().splitlines()]
    archive = [json.loads(line) for line in args.teacher_receipt.read_text().splitlines()]
    archived = {row["id"]: row for row in archive}
    if len(archived) != len(archive) or any(row["partition"] != "train" or row["label"] != "teacher_only" for row in archive):
        raise ValueError("natural native distillation requires unique training-only original teacher rows")
    windows_sha, inventory_sha = digest(args.windows), digest(args.inventory)
    if any(row["source_receipt_sha256"] != windows_sha or row["source_inventory_sha256"] != inventory_sha for row in archive):
        raise ValueError("archived natural teacher source inventory changed")
    heldout_groups = {row.get("group") for row in base if row["split"] != "train" and row.get("group")}
    if heldout_groups & {row["meeting"] for row in archive}:
        raise ValueError("natural teacher training and held-out groups overlap")
    seen = {row.get("source_pcm_sha256") for row in base}
    audio_hashes = {row.get("audio_sha256") for row in base}
    identifiers = {row["id"] for row in base}
    question, order = original_question("", 0)
    question = question.removeprefix("The user said: \n\n")
    output = args.output
    recordings = output / "recordings"
    recordings.mkdir(parents=True, exist_ok=False)
    matched = set()
    added = 0
    teacher_sha = digest(args.teacher_receipt)
    delays = sorted({row["checkpoint_delay_ms"] for row in archive})
    with (output / "manifest.jsonl").open("x", buffering=1) as manifest:
        for row in base:
            manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
        for source, pcm in natural_examples(args.windows, args.inventory, partition="train", limit=0, seconds=6., delays=delays):
            row = archived.get(source["id"])
            if row is None or row["pcm_sha256"] != source["pcm_sha256"] or row["source_audio_sha256"] != source["source_audio_sha256"]:
                raise ValueError("natural acoustic prefix differs from the original teacher receipt")
            if source["id"] in matched:
                raise ValueError("duplicate natural acoustic teacher event")
            matched.add(source["id"])
            pcm_sha = hashlib.sha256(pcm).hexdigest()
            if pcm_sha not in seen:
                identifier = "floor-" + pcm_sha
                if identifier in identifiers:
                    raise ValueError("native floor record ID collision")
                filename = recordings / (pcm_sha + ".wav")
                with wave.open(str(filename), "wb") as stream:
                    stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    stream.writeframes(pcm)
                audio_sha = digest(filename)
                if audio_sha in audio_hashes:
                    filename.unlink()
                    seen.add(pcm_sha)
                    continue
                probabilities = row["teacher_probabilities"]
                category = max(LABELS, key=probabilities.get)
                target = LETTERS[order.index(LABELS.index(category))]
                record = {"schema": AUDIO_BRIDGE_DATASET_SCHEMA, "id": identifier, "audio": str(filename.resolve()),
                          "audio_sha256": audio_sha, "current_visual_input": False, "split": "train",
                          "group": row["meeting"], "source": "original natural-conversation teacher distribution",
                          "transcript": "", "objective": "native_floor_decision", "assistant_target": target,
                          "native_floor_instruction": question, "floor_label": "teacher_only", "floor_target": category,
                          "floor_event_id": row["id"], "teacher_probabilities": probabilities, "source_pcm_sha256": pcm_sha,
                          "teacher_receipt_sha256": teacher_sha, "checkpoint_delay_ms": row["checkpoint_delay_ms"]}
                manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
                seen.add(pcm_sha)
                identifiers.add(identifier)
                audio_hashes.add(audio_sha)
                added += 1
            if len(matched) % 20 == 0 or len(matched) == len(archive):
                print(json.dumps({"done": len(matched), "total": len(archive), "added": added}), flush=True)
    if matched != set(archived):
        raise ValueError("not all archived natural teacher prefixes were recovered")
    report = {"base_records": len(base), "teacher_records": len(archive), "new_teacher_only_records": added,
              "duplicate_pcm": len(archive) - added, "manifest_sha256": digest(output / "manifest.jsonl"),
              "teacher_receipt_sha256": teacher_sha, "base_manifest_sha256": digest(args.base_manifest)}
    (output / "dataset_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
