"""Stage listener-supported neutral and directed speech on fitting-only CREMA-D scripts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

import pyarrow.parquet as pq

from audit_opening_breath import digest, read_pinned, write_json
from prepare_crema_strength_pairs import (MIN_AGREEMENT, MIN_EXPECTED_VOTES, actor_split, prompt_summary, stage_audio,
                                          voice_ballots)
from prepare_nonverbal_breath_review import verify_snapshot
from training_suite.training.sophon_voice.data import transcript_digest


DIRECTIONS = {"ANG": "anger", "FEA": "fear", "HAP": "happiness", "SAD": "sadness"}
MIN_DIRECTED_LEVEL = 60.
PAIRS_PER_DIRECTION_PER_SCRIPT = 2


def fitting_script(code):
    return sha256(f"crema-endpoints-v1:{code}".encode()).digest()[0] < 192


def rows(dataset, snapshot):
    columns = ["actor_id", "sentence_code", "sentence", "emotion_code", "intensity_code", "source_file"]
    for file in snapshot["files"]:
        shard = file["path"]
        if not shard.endswith(".parquet"):
            continue
        cursor = 0
        reader = pq.ParquetFile(dataset / shard)
        for batch in reader.iter_batches(columns=columns):
            for record in batch.to_pylist():
                yield {**record, "shard": shard, "row": cursor}
                cursor += 1


def select(records, ballots, excluded):
    by_actor_script = defaultdict(list)
    omitted = Counter()
    for row in records:
        emotion = row["emotion_code"]
        if emotion not in DIRECTIONS and emotion != "NEU":
            continue
        if actor_split(row["actor_id"]) != "train" or not fitting_script(row["sentence_code"]):
            omitted["reserved_actor_or_script"] += 1
            continue
        if transcript_digest(row["sentence"]) in excluded:
            omitted["existing_or_protected_transcript"] += 1
            continue
        key = Path(row["source_file"]).stem
        if not ballots.get(key):
            omitted["missing_voice_ballots"] += 1
            continue
        outcome = prompt_summary(row, ballots)
        recognized = outcome["expected_emotion_levels"]
        if len(recognized) < MIN_EXPECTED_VOTES or outcome["expected_emotion_agreement"] < MIN_AGREEMENT:
            omitted["insufficient_expected_emotion_votes"] += 1
            continue
        intensity = mean(recognized)
        if emotion != "NEU" and intensity < MIN_DIRECTED_LEVEL:
            omitted["below_directed_level_floor"] += 1
            continue
        by_actor_script[row["actor_id"], row["sentence_code"]].append((row, outcome, intensity))
    by_script_direction = defaultdict(list)
    for (actor, script), takes in by_actor_script.items():
        neutral = [item for item in takes if item[0]["emotion_code"] == "NEU"]
        if not neutral:
            omitted["missing_agreed_neutral"] += 1
            continue
        base, base_votes, _ = min(neutral, key=lambda item: (-item[1]["expected_emotion_agreement"], item[1]["id"]))
        for code, direction in DIRECTIONS.items():
            directed = [item for item in takes if item[0]["emotion_code"] == code]
            if not directed:
                continue
            target, ratings, intensity = min(directed, key=lambda item: (-item[2], item[1]["id"]))
            if base["sentence"] != target["sentence"]:
                raise ValueError("Matched actor and sentence code have different transcripts")
            by_script_direction[script, direction].append({
                "actor": actor, "script": script, "direction": direction, "text": base["sentence"],
                "text_sha256": transcript_digest(base["sentence"]), "neutral": base_votes, "directed": ratings,
                "directed_mean_strength": intensity, "source_rows": [base, target],
            })
    selected, coverage = [], []
    for (script, direction), candidates in sorted(by_script_direction.items()):
        ranked = sorted(candidates, key=lambda item: (-item["directed_mean_strength"], item["actor"]))
        chosen = ranked[:PAIRS_PER_DIRECTION_PER_SCRIPT]
        coverage.append({"script": script, "direction": direction, "eligible": len(ranked), "staged": len(chosen)})
        selected.extend(chosen)
    return selected, coverage, omitted


def stage(args):
    publisher = read_pinned(args.publisher / "receipt.json", args.publisher_sha256)
    ratings = next(item for item in publisher["files"] if item["file"] == "finishedResponses.csv")
    ratings_path = args.publisher / ratings["file"]
    if publisher["repository"] != "CheyneyComputerScience/CREMA-D" or digest(ratings_path) != ratings["sha256"]:
        raise ValueError("The publisher listener votes changed")
    snapshot = read_pinned(args.snapshots, args.snapshots_sha256)["crema-d"]
    verify_snapshot(args.dataset, snapshot)
    grade = read_pinned(args.graded_registration, args.graded_registration_sha256)
    protected = read_pinned(args.provider, grade["held_provider_panel_sha256"])
    excluded = {row["text_sha256"] for row in grade["rows"]}
    excluded.update(transcript_digest(row["text"]) for row in protected["cases"].values())
    ballots, totals = voice_ballots(ratings_path)
    selected, coverage, omitted = select(rows(args.dataset, snapshot), ballots, excluded)
    if not selected:
        raise ValueError("No listener-supported fitting endpoints met admission")
    args.out.mkdir(mode=0o700)
    (args.out / "audio").mkdir()
    sources = {Path(source["source_file"]).stem: source for pair in selected for source in pair.pop("source_rows")}
    audio = stage_audio(args.dataset, snapshot, sources, args.out)
    review, catalog = [], []
    for key, source in sorted(sources.items()):
        asset = audio[key]
        text = source["sentence"]
        review.append({"parent": key, "speaker": source["actor_id"], "annotation": text,
                       "review_stratum": source["emotion_code"],
                       "playback": {"file": asset["file"], "sha256": asset["sha256"]}})
        catalog.append({"id": key, "text": text, "file": asset["file"], "samples": asset["samples"],
                        "waveform_sha256": asset["sha256"], "sample_rate_hz": asset["sample_rate_hz"],
                        "language": "en", "max_arrival_gap_ms": None})
    write_json(args.out / "ctc-input.json", {"review": review})
    write_json(args.out / "whisper-input.json", {"cases": catalog})
    write_json(args.out / "registration.json", {
        "scope": "Research fitting only. Listener-voted directed endpoints and matching neutral speech with no inferred intermediate grades.",
        "publisher_sha256": args.publisher_sha256, "snapshots_sha256": args.snapshots_sha256,
        "listener_counts": totals, "provider_protection_sha256": grade["held_provider_panel_sha256"],
        "synthetic_training_registration_sha256": args.graded_registration_sha256,
        "directed_mean_strength_floor": MIN_DIRECTED_LEVEL, "pairs_per_script_direction": PAIRS_PER_DIRECTION_PER_SCRIPT,
        "audio": audio, "selected": selected, "coverage": coverage, "omitted_take_counts": dict(omitted),
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("dataset", "publisher", "snapshots", "graded-registration", "provider", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("publisher", "snapshots", "graded-registration"):
        parser.add_argument(f"--{name}-sha256", required=True)
    stage(parser.parse_args())
